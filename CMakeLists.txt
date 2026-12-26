cmake_minimum_required(VERSION 3.16)
project(neutralino_vk LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Vulkan REQUIRED)
find_program(GLSLC_EXECUTABLE glslc REQUIRED)

set(SHADER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
set(SPV_DIR "${CMAKE_CURRENT_BINARY_DIR}/spv")
file(MAKE_DIRECTORY "${SPV_DIR}")

file(GLOB SHADER_SOURCES "${SHADER_DIR}/*.comp")
set(SPV_FILES "")
foreach(SHADER ${SHADER_SOURCES})
    get_filename_component(SHADER_NAME ${SHADER} NAME)
    if(SHADER_NAME STREQUAL "moe_vq_gemm.comp" OR SHADER_NAME STREQUAL "moe_vq_gemm_nowmma.comp" OR SHADER_NAME STREQUAL "moe_vq_b4.comp")
        continue()
    endif()
    set(SPV_FILE "${SPV_DIR}/${SHADER_NAME}.spv")
    add_custom_command(
        OUTPUT "${SPV_FILE}"
        COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3 -O "${SHADER}" -o "${SPV_FILE}"
        DEPENDS "${SHADER}"
        COMMENT "Compiling shader ${SHADER_NAME}"
    )
    list(APPEND SPV_FILES "${SPV_FILE}")
endforeach()

foreach(RATE 4 5 6 7 8)
    set(SPV_FILE "${SPV_DIR}/moe_vq_r${RATE}.comp.spv")
    add_custom_command(
        OUTPUT "${SPV_FILE}"
        COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3 -O -DSPEC_RATE=${RATE} "${SHADER_DIR}/moe_vq_batched_gemv.comp" -o "${SPV_FILE}"
        DEPENDS "${SHADER_DIR}/moe_vq_batched_gemv.comp"
        COMMENT "Compiling specialized shader moe_vq_r${RATE}.comp"
    )
    list(APPEND SPV_FILES "${SPV_FILE}")

    set(SPV_GEMM "${SPV_DIR}/moe_vq_gemm_r${RATE}.comp.spv")
    add_custom_command(
        OUTPUT "${SPV_GEMM}"
        COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3 -O -DSPEC_RATE=${RATE} "${SHADER_DIR}/moe_vq_gemm.comp" -o "${SPV_GEMM}"
        DEPENDS "${SHADER_DIR}/moe_vq_gemm.comp"
        COMMENT "Compiling specialized shader moe_vq_gemm_r${RATE}.comp"
    )
    list(APPEND SPV_FILES "${SPV_GEMM}")
    set(SPV_GEMM_NW "${SPV_DIR}/moe_vq_gemm_nowmma_r${RATE}.comp.spv")
    add_custom_command(
        OUTPUT "${SPV_GEMM_NW}"
        COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3 -O -DSPEC_RATE=${RATE} "${SHADER_DIR}/moe_vq_gemm_nowmma.comp" -o "${SPV_GEMM_NW}"
        DEPENDS "${SHADER_DIR}/moe_vq_gemm_nowmma.comp"
        COMMENT "Compiling portable non-WMMA shader moe_vq_gemm_nowmma_r${RATE}.comp"
    )
    list(APPEND SPV_FILES "${SPV_GEMM_NW}")
    set(SPV_B4 "${SPV_DIR}/moe_vq_b4_r${RATE}.comp.spv")
    add_custom_command(
        OUTPUT "${SPV_B4}"
        COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3 -O -DSPEC_RATE=${RATE} "${SHADER_DIR}/moe_vq_b4.comp" -o "${SPV_B4}"
        DEPENDS "${SHADER_DIR}/moe_vq_b4.comp"
        COMMENT "Compiling specialized B<=4 shader moe_vq_b4_r${RATE}.comp"
    )
    list(APPEND SPV_FILES "${SPV_B4}")
endforeach()

foreach(QNAME attn_q4_gemm attn_q5_gemm attn_q4_gemm_nowmma attn_q5_gemm_nowmma)
    set(SPV_SMALL "${SPV_DIR}/${QNAME}_s.comp.spv")
    add_custom_command(
        OUTPUT "${SPV_SMALL}"
        COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3 -O -DBM=64u -DBN=64u -DNW=8u -DWM_R=1u -DWM_N=2u "${SHADER_DIR}/${QNAME}.comp" -o "${SPV_SMALL}"
        DEPENDS "${SHADER_DIR}/${QNAME}.comp"
        COMMENT "Compiling small-batch shader ${QNAME}_s.comp"
    )
    list(APPEND SPV_FILES "${SPV_SMALL}")
endforeach()

add_custom_target(neutralino_shaders ALL DEPENDS ${SPV_FILES})

add_executable(neutralino-vk
    src/cli_args.cpp
    src/fv51_loader.cpp
    src/model_config.cpp
    src/tokenizer.cpp
    src/chat_format.cpp
    src/vk_context.cpp
    src/engine_weights.cpp
    src/engine_pipelines.cpp
    src/engine_forward.cpp
    src/batch_forward.cpp
    src/draft_loader.cpp
    src/draft_runner.cpp
    src/cli_infer.cpp
    src/server_engine.cpp
    src/http_server.cpp
    src/ref_verify.cpp
    src/ref_verify_extra.cpp
    src/main.cpp
)
add_dependencies(neutralino-vk neutralino_shaders)
target_include_directories(neutralino-vk PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(neutralino-vk PRIVATE Vulkan::Vulkan)
target_compile_options(neutralino-vk PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
target_compile_definitions(neutralino-vk PRIVATE NEUTRALINO_SPV_DIR="${SPV_DIR}")

install(TARGETS neutralino-vk RUNTIME DESTINATION bin)
install(FILES ${SPV_FILES} DESTINATION bin/spv)

enable_testing()
add_test(NAME neutralino_vk_version COMMAND neutralino-vk --version)
add_test(NAME neutralino_vk_help COMMAND neutralino-vk --help)
