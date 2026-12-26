#include "cli_args.hpp"
#include "cli_infer.hpp"
#include "fv51_loader.hpp"
#include "http_server.hpp"
#include "ref_verify.hpp"
#include "server_engine.hpp"
#include "vk_context.hpp"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

struct MoePushConsts {
    uint32_t pay_word_offset, scale_offset, rows, cols, bits;
};

struct AttnPushConsts {
    uint32_t rows, cols, group_size;
};

static int run_kernel_bench(neutralino::VkContext& vk, const std::string& spv_dir,
                            const std::string& weights_path, bool run_verify) {
    auto pool = vk.create_descriptor_pool(4, 16);
    auto moe_pipe = vk.create_pipeline(spv_dir + "/moe_vq_gemv.comp.spv", 5, sizeof(MoePushConsts));
    auto attn_pipe = vk.create_pipeline(spv_dir + "/attn_q4_gemv.comp.spv", 4, sizeof(AttnPushConsts));

    const uint32_t rows = 2304, cols = 2304, bits = 4;
    const uint32_t n_vec = cols / 4;
    const VkDeviceSize moe_pay_bytes = (uint64_t(rows) * n_vec * bits) / 8;
    const VkDeviceSize attn_pay_bytes = (uint64_t(3072) * cols) / 8 * 4;

    neutralino::Fv51Weights weights;
    bool real_loaded = false;
    if (!weights_path.empty()) {
        weights.open(weights_path);
        real_loaded = true;
        std::cout << "[FV51] Opened " << weights_path << " (" << weights.tensors().size()
                  << " tensors, format=" << weights.format() << ")\n";
    }

    std::vector<uint8_t> pay_init(moe_pay_bytes, 0x21);
    std::vector<uint16_t> sc_init(rows, 0x3C00);
    std::vector<uint32_t> lut_init(1024, 0x0102FEFFu);
    std::vector<float> x_init(cols, 0.01f);
    if (real_loaded) {
        if (const auto* p = weights.find("L00.moe.gu_pay"); p && p->nbytes >= moe_pay_bytes)
            std::memcpy(pay_init.data(), weights.tensor_bytes(*p), moe_pay_bytes);
        if (const auto* s = weights.find("L00.moe.gu_al"); s && s->nbytes >= rows * 2)
            std::memcpy(sc_init.data(), weights.tensor_bytes(*s), rows * 2);
        if (const auto* l = weights.find("exp_lut_i8"); l && l->nbytes == 4096)
            std::memcpy(lut_init.data(), weights.tensor_bytes(*l), 4096);
    }

    auto buf_pay = vk.create_buffer(moe_pay_bytes, pay_init.data());
    auto buf_sc = vk.create_buffer(rows * 2, sc_init.data());
    auto buf_lut = vk.create_buffer(4096, lut_init.data());
    auto buf_x = vk.create_buffer(cols * 4, x_init.data());
    auto buf_y = vk.create_buffer(rows * 4, nullptr);
    auto moe_ds = vk.allocate_and_bind(pool, moe_pipe.desc_layout, { &buf_pay, &buf_sc, &buf_lut, &buf_x, &buf_y });

    MoePushConsts mpc { 0, 0, rows, cols, bits };
    for (int i = 0; i < 3; ++i) {
        auto cmd = vk.begin_one_shot();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, moe_pipe.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, moe_pipe.layout, 0, 1, &moe_ds, 0, nullptr);
        vkCmdPushConstants(cmd, moe_pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mpc), &mpc);
        vkCmdDispatch(cmd, (rows + 3) / 4, 1, 1);
        vk.end_one_shot_timed_ms(cmd);
    }
    constexpr int iters = 40;
    double moe_ms_sum = 0.0;
    for (int i = 0; i < iters; ++i) {
        auto cmd = vk.begin_one_shot();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, moe_pipe.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, moe_pipe.layout, 0, 1, &moe_ds, 0, nullptr);
        vkCmdPushConstants(cmd, moe_pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mpc), &mpc);
        vkCmdDispatch(cmd, (rows + 3) / 4, 1, 1);
        moe_ms_sum += vk.end_one_shot_timed_ms(cmd);
    }
    const double moe_ms = moe_ms_sum / iters;
    std::cout << "[BENCH] moe_vq_gemv (2304x2304 @ 4-bit VQ): " << moe_ms << " ms/expert | "
              << ((double(moe_pay_bytes) / 1e9) / (moe_ms / 1e3)) << " GB/s\n";

    std::vector<uint8_t> apay(attn_pay_bytes, 0x97);
    std::vector<uint16_t> asc((3072 * cols) / 128, 0x3C00);
    if (real_loaded) {
        if (const auto* p = weights.find("L00.attn.q.pay"); p && p->nbytes == attn_pay_bytes)
            std::memcpy(apay.data(), weights.tensor_bytes(*p), attn_pay_bytes);
        if (const auto* s = weights.find("L00.attn.q.sc"); s && s->nbytes == asc.size() * 2)
            std::memcpy(asc.data(), weights.tensor_bytes(*s), asc.size() * 2);
    }
    auto abuf_pay = vk.create_buffer(attn_pay_bytes, apay.data());
    auto abuf_sc = vk.create_buffer(asc.size() * 2, asc.data());
    auto abuf_y = vk.create_buffer(3072 * 4, nullptr);
    auto attn_ds = vk.allocate_and_bind(pool, attn_pipe.desc_layout, { &abuf_pay, &abuf_sc, &buf_x, &abuf_y });
    AttnPushConsts apc { 3072, cols, 128 };
    double attn_ms_sum = 0.0;
    for (int i = 0; i < iters; ++i) {
        auto cmd = vk.begin_one_shot();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, attn_pipe.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, attn_pipe.layout, 0, 1, &attn_ds, 0, nullptr);
        vkCmdPushConstants(cmd, attn_pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(apc), &apc);
        vkCmdDispatch(cmd, (3072 + 31) / 32, 1, 1);
        attn_ms_sum += vk.end_one_shot_timed_ms(cmd);
    }
    const double attn_ms = attn_ms_sum / iters;
    std::cout << "[BENCH] attn_q4_gemv (3072x2304 @ 4-bit g128): " << attn_ms << " ms | "
              << ((double(attn_pay_bytes) / 1e9) / (attn_ms / 1e3)) << " GB/s\n";

    int rc = 0;
    if (run_verify && real_loaded && !neutralino::verify_all_shaders(vk, weights)) rc = 2;

    vk.destroy_buffer(abuf_y); vk.destroy_buffer(abuf_sc); vk.destroy_buffer(abuf_pay);
    vk.destroy_buffer(buf_y); vk.destroy_buffer(buf_x); vk.destroy_buffer(buf_lut);
    vk.destroy_buffer(buf_sc); vk.destroy_buffer(buf_pay);
    vk.destroy_pipeline(attn_pipe); vk.destroy_pipeline(moe_pipe);
    vkDestroyDescriptorPool(vk.device(), pool, nullptr);
    return rc;
}

int main(int argc, char** argv) {
    try {
        neutralino::CliOptions opts;
        std::string err;
        if (!neutralino::parse_cli_args(argc, argv, opts, err)) {
            std::cerr << "[ERROR] " << err << "\n";
            return 1;
        }
        if (opts.show_help) { neutralino::print_cli_help(argv[0]); return 0; }
        if (opts.show_version) { neutralino::print_cli_version(); return 0; }

        neutralino::resolve_default_paths(opts, argv[0], NEUTRALINO_SPV_DIR);
        if (opts.profile) ::setenv("NEUTRALINO_STAGE_PROF", "1", 1);
        if (!opts.log_file.empty()) {
            if (!std::freopen(opts.log_file.c_str(), "a", stdout) ||
                !std::freopen(opts.log_file.c_str(), "a", stderr)) {
                std::cerr << "[WARN] Failed to open log file: " << opts.log_file << "\n";
            }
        }

        if (opts.model_path.empty() && !opts.bench) {
            std::cerr << "[ERROR] Missing model path. Pass -m <model.weights> or set NEUTRALINO_MODEL (use --help).\n";
            return 1;
        }

        if (opts.serve) {
            neutralino::ServerEngine engine;
            engine.init(opts);
            int rc = neutralino::run_http_server(engine, opts.host, opts.port);
            engine.shutdown();
            return rc;
        }

        neutralino::VkContext vk;
        vk.init();
        std::cout << "[VK] Device: " << vk.device_name()
                  << " | Heap: " << (vk.device_local_bytes() / (1024 * 1024)) << " MB"
                  << " | Unified: " << (vk.has_unified_memory() ? "YES" : "NO")
                  << " | ts_period: " << vk.timestamp_period_ns() << " ns\n";

        if (!opts.prompt.empty()) {
            neutralino::Fv51Weights w;
            w.open(opts.model_path);
            uint32_t max_new = (opts.max_tokens > 0) ? static_cast<uint32_t>(opts.max_tokens) : 128u;
            return neutralino::run_cli_inference(vk, w, opts.model_dir, opts.prompt, max_new, opts.reasoning_effort);
        }

        if (opts.verify && !opts.bench) {
            neutralino::Fv51Weights w;
            w.open(opts.model_path);
            return neutralino::verify_all_shaders(vk, w) ? 0 : 2;
        }

        return run_kernel_bench(vk, opts.spv_dir, opts.model_path, opts.verify);
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << "\n";
        return 1;
    }
}
