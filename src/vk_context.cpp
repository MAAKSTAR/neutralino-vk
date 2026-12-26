#include "vk_context.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace neutralino {
namespace {

void vk_check(VkResult res, const char* msg) {
    if (res != VK_SUCCESS) {
        throw std::runtime_error(std::string(msg) + " (VkResult=" + std::to_string(res) + ")");
    }
}

std::vector<uint32_t> read_spv_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Failed to open SPIR-V shader: " + path);
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0 || (sz % 4) != 0) throw std::runtime_error("Invalid SPIR-V size: " + path);
    ifs.seekg(0, std::ios::beg);
    std::vector<uint32_t> words(static_cast<size_t>(sz) / 4);
    if (!ifs.read(reinterpret_cast<char*>(words.data()), sz)) {
        throw std::runtime_error("Failed to read SPIR-V shader: " + path);
    }
    return words;
}

bool contains_ci(const std::string& hay, const std::string& needle) {
    auto it = std::search(hay.begin(), hay.end(), needle.begin(), needle.end(),
                          [](char a, char b) { return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b)); });
    return it != hay.end();
}

const char* vendor_name(uint32_t vid) {
    switch (vid) {
        case 0x1002u: return "AMD";
        case 0x8086u: return "Intel";
        case 0x10DEu: return "NVIDIA";
        case 0x106Bu: return "Apple";
        default: return "Vulkan";
    }
}

} // namespace

VkContext::~VkContext() { shutdown(); }

void VkContext::probe_capabilities() {
    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(physical_device_, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> exts(ext_count);
    vkEnumerateDeviceExtensionProperties(physical_device_, nullptr, &ext_count, exts.data());
    has_coopmat_ext_ = false;
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0) {
            has_coopmat_ext_ = true;
            break;
        }
    }

    VkPhysicalDeviceMaintenance3Properties m3 {};
    m3.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
    VkPhysicalDeviceSubgroupSizeControlProperties sg_props {};
    sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
    sg_props.pNext = &m3;
    VkPhysicalDeviceProperties2 p2 {};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &sg_props;
    vkGetPhysicalDeviceProperties2(physical_device_, &p2);

    vendor_id_ = p2.properties.vendorID;
    min_ssbo_align_ = std::max<VkDeviceSize>(64, p2.properties.limits.minStorageBufferOffsetAlignment);
    max_alloc_bytes_ = (m3.maxMemoryAllocationSize > 0) ? m3.maxMemoryAllocationSize : (1ULL << 30);
    min_sg_size_ = sg_props.minSubgroupSize;
    max_sg_size_ = sg_props.maxSubgroupSize;
    req_sg32_supported_ = (sg_props.minSubgroupSize <= 32u && sg_props.maxSubgroupSize >= 32u &&
                           (sg_props.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0);

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf {};
    cmf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    VkPhysicalDeviceShaderIntegerDotProductFeatures idpf {};
    idpf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
    idpf.pNext = has_coopmat_ext_ ? static_cast<void*>(&cmf) : nullptr;
    VkPhysicalDeviceSubgroupSizeControlFeatures sgf {};
    sgf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
    sgf.pNext = &idpf;
    VkPhysicalDeviceVulkanMemoryModelFeatures vmmf {};
    vmmf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
    vmmf.pNext = &sgf;
    VkPhysicalDeviceShaderFloat16Int8Features f16i8f {};
    f16i8f.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    f16i8f.pNext = &vmmf;
    VkPhysicalDevice16BitStorageFeatures s16f {};
    s16f.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    s16f.pNext = &f16i8f;
    VkPhysicalDevice8BitStorageFeatures s8f {};
    s8f.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
    s8f.pNext = &s16f;
    VkPhysicalDeviceFeatures2 f2 {};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &s8f;
    vkGetPhysicalDeviceFeatures2(physical_device_, &f2);

    has_f16_ = (f16i8f.shaderFloat16 == VK_TRUE);
    has_i8_ = (f16i8f.shaderInt8 == VK_TRUE);
    has_vmm_ = (vmmf.vulkanMemoryModel == VK_TRUE && vmmf.vulkanMemoryModelDeviceScope == VK_TRUE);
    has_s16_ = (s16f.storageBuffer16BitAccess == VK_TRUE);
    has_s8_ = (s8f.storageBuffer8BitAccess == VK_TRUE);
    has_sg_ctrl_ = (sgf.subgroupSizeControl == VK_TRUE);
    has_full_sg_ = (sgf.computeFullSubgroups == VK_TRUE);
    has_idp_ = (idpf.shaderIntegerDotProduct == VK_TRUE);
    req_sg32_supported_ = req_sg32_supported_ && has_sg_ctrl_;

    if (!has_f16_ || !has_i8_ || !has_s16_ || !has_s8_ || !has_idp_) {
        throw std::runtime_error("GPU lacks required Vulkan 1.3 float16/int8/storage/integerDotProduct features");
    }

    coopmat_16_f16_ = false;
    coopmat_16_i8_ = false;
    if (has_coopmat_ext_ && cmf.cooperativeMatrix == VK_TRUE) {
        auto fn = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
            vkGetInstanceProcAddr(instance_, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
        if (fn) {
            uint32_t cnt = 0;
            if (fn(physical_device_, &cnt, nullptr) == VK_SUCCESS && cnt > 0) {
                std::vector<VkCooperativeMatrixPropertiesKHR> cmps(cnt);
                for (auto& c : cmps) c.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                if (fn(physical_device_, &cnt, cmps.data()) == VK_SUCCESS) {
                    for (const auto& c : cmps) {
                        if (c.scope != VK_SCOPE_SUBGROUP_KHR || c.MSize != 16u || c.NSize != 16u || c.KSize != 16u) continue;
                        if (c.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && c.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            c.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && c.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR) {
                            coopmat_16_f16_ = true;
                        }
                        if (c.AType == VK_COMPONENT_TYPE_SINT8_KHR && c.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                            c.CType == VK_COMPONENT_TYPE_SINT32_KHR && c.ResultType == VK_COMPONENT_TYPE_SINT32_KHR) {
                            coopmat_16_i8_ = true;
                        }
                    }
                }
            }
        }
    }
    const bool force_no_wmma = (std::getenv("NEUTRALINO_NO_WMMA") != nullptr && std::getenv("NEUTRALINO_NO_WMMA")[0] != '0');
    use_wmma_16x16_ = coopmat_16_f16_ && coopmat_16_i8_ && has_vmm_ && !force_no_wmma;
}

void VkContext::init() {
    VkApplicationInfo app {};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "neutralino-vk";
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici {};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    vk_check(vkCreateInstance(&ici, nullptr, &instance_), "vkCreateInstance");

    uint32_t count = 0;
    vk_check(vkEnumeratePhysicalDevices(instance_, &count, nullptr), "vkEnumeratePhysicalDevices");
    if (count == 0) throw std::runtime_error("No Vulkan devices found");
    std::vector<VkPhysicalDevice> devs(count);
    vk_check(vkEnumeratePhysicalDevices(instance_, &count, devs.data()), "vkEnumeratePhysicalDevices");

    const char* dev_env = std::getenv("NEUTRALINO_DEVICE");
    int forced_idx = -1;
    std::string forced_sub;
    if (dev_env && dev_env[0]) {
        char* endp = nullptr;
        long parsed = std::strtol(dev_env, &endp, 10);
        if (endp && *endp == '\0' && parsed >= 0 && parsed < static_cast<long>(count)) forced_idx = static_cast<int>(parsed);
        else forced_sub = dev_env;
    }

    int best_score = -1;
    for (uint32_t i = 0; i < count; ++i) {
        VkPhysicalDeviceProperties props {};
        vkGetPhysicalDeviceProperties(devs[i], &props);
        if (forced_idx >= 0 && static_cast<int>(i) != forced_idx) continue;
        if (!forced_sub.empty() && !contains_ci(props.deviceName, forced_sub)) continue;
        int score = 0;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 30;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 20;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) score = 1;
        if (score > best_score) {
            best_score = score;
            physical_device_ = devs[i];
            device_name_ = props.deviceName;
            timestamp_period_ns_ = props.limits.timestampPeriod;
        }
    }
    if (physical_device_ == VK_NULL_HANDLE) throw std::runtime_error("No suitable Vulkan GPU matched");

    vkGetPhysicalDeviceMemoryProperties(physical_device_, &mem_props_);
    for (uint32_t i = 0; i < mem_props_.memoryHeapCount; ++i) {
        if (mem_props_.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            device_local_bytes_ += mem_props_.memoryHeaps[i].size;
        }
    }
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        const auto f = mem_props_.memoryTypes[i].propertyFlags;
        if ((f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
            unified_memory_ = true;
            break;
        }
    }

    probe_capabilities();

    uint32_t qcount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &qcount, nullptr);
    std::vector<VkQueueFamilyProperties> qprops(qcount);
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &qcount, qprops.data());
    bool found_q = false;
    for (uint32_t i = 0; i < qcount; ++i) {
        if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            compute_family_ = i;
            timestamp_valid_bits_ = qprops[i].timestampValidBits;
            found_q = true;
            if (!(qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) break; // prefer async compute
        }
    }
    if (!found_q) throw std::runtime_error("No compute queue family found");

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci {};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = compute_family_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    void* next_feat = nullptr;
    VkPhysicalDeviceShaderFloat16Int8Features f16i8 { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, next_feat, VK_TRUE, VK_TRUE };
    next_feat = &f16i8;
    VkPhysicalDeviceShaderIntegerDotProductFeatures idp {};
    if (has_idp_) {
        idp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
        idp.shaderIntegerDotProduct = VK_TRUE;
        idp.pNext = next_feat;
        next_feat = &idp;
    }
    VkPhysicalDeviceVulkanMemoryModelFeatures vmm {};
    if (has_vmm_) {
        vmm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
        vmm.vulkanMemoryModel = VK_TRUE;
        vmm.vulkanMemoryModelDeviceScope = VK_TRUE;
        vmm.pNext = next_feat;
        next_feat = &vmm;
    }
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_feat {};
    std::vector<const char*> dev_exts;
    if (use_wmma_16x16_) {
        coop_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        coop_feat.cooperativeMatrix = VK_TRUE;
        coop_feat.pNext = next_feat;
        next_feat = &coop_feat;
        dev_exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    }
    VkPhysicalDeviceSubgroupSizeControlFeatures sg_ctrl {};
    if (has_sg_ctrl_) {
        sg_ctrl.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
        sg_ctrl.subgroupSizeControl = VK_TRUE;
        sg_ctrl.computeFullSubgroups = has_full_sg_ ? VK_TRUE : VK_FALSE;
        sg_ctrl.pNext = next_feat;
        next_feat = &sg_ctrl;
    }
    VkPhysicalDevice16BitStorageFeatures s16 { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, next_feat, VK_TRUE, VK_FALSE, VK_FALSE, VK_FALSE };
    next_feat = &s16;
    VkPhysicalDevice8BitStorageFeatures s8 { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES, next_feat, VK_TRUE, VK_FALSE, VK_FALSE };

    VkDeviceCreateInfo dci {};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &s8;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(dev_exts.size());
    dci.ppEnabledExtensionNames = dev_exts.empty() ? nullptr : dev_exts.data();
    vk_check(vkCreateDevice(physical_device_, &dci, nullptr, &device_), "vkCreateDevice");
    vkGetDeviceQueue(device_, compute_family_, 0, &compute_queue_);

    VkCommandPoolCreateInfo cpci { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, compute_family_ };
    vk_check(vkCreateCommandPool(device_, &cpci, nullptr, &cmd_pool_), "vkCreateCommandPool");
    VkQueryPoolCreateInfo qpci { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 2, 0 };
    vk_check(vkCreateQueryPool(device_, &qpci, nullptr, &query_pool_), "vkCreateQueryPool");
    VkFenceCreateInfo fci { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0 };
    vk_check(vkCreateFence(device_, &fci, nullptr, &fence_), "vkCreateFence");

    std::cout << "[VK] " << vendor_name(vendor_id_) << " | " << device_name_
              << " | sg=" << min_sg_size_ << ".." << max_sg_size_ << (req_sg32_supported_ ? "(req32)" : "(auto)")
              << " | dp4a=" << (has_idp_ ? "ON" : "OFF")
              << " | wmma16=" << (use_wmma_16x16_ ? "ON" : "FALLBACK")
              << " | maxAlloc=" << (max_alloc_bytes_ / (1024 * 1024)) << "MB"
              << " | directUMA/ReBAR=" << (unified_memory_ ? "YES" : "NO(staging)") << "\n";
}

void VkContext::shutdown() {
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
        destroy_buffer(staging_);
        if (fence_ != VK_NULL_HANDLE) vkDestroyFence(device_, fence_, nullptr);
        if (query_pool_ != VK_NULL_HANDLE) vkDestroyQueryPool(device_, query_pool_, nullptr);
        if (cmd_pool_ != VK_NULL_HANDLE) vkDestroyCommandPool(device_, cmd_pool_, nullptr);
        vkDestroyDevice(device_, nullptr);
    }
    fence_ = VK_NULL_HANDLE;
    query_pool_ = VK_NULL_HANDLE;
    cmd_pool_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
    if (instance_ != VK_NULL_HANDLE) { vkDestroyInstance(instance_, nullptr); instance_ = VK_NULL_HANDLE; }
}

uint32_t VkContext::find_memory_type(uint32_t type_filter, VkMemoryPropertyFlags required,
                                     VkMemoryPropertyFlags preferred, bool& got_device_local) const {
    int fallback = -1;
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if (!(type_filter & (1u << i))) continue;
        const auto flags = mem_props_.memoryTypes[i].propertyFlags;
        if ((flags & required) != required) continue;
        if ((flags & preferred) == preferred) {
            got_device_local = (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
            return i;
        }
        if (fallback < 0) fallback = static_cast<int>(i);
    }
    if (fallback < 0) throw std::runtime_error("No compatible Vulkan memory type found");
    got_device_local = (mem_props_.memoryTypes[fallback].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
    return static_cast<uint32_t>(fallback);
}

VkBufferHandle VkContext::create_buffer(VkDeviceSize size, const void* init_data, bool prefer_device_local) {
    VkBufferHandle out;
    out.size = size;
    VkBufferCreateInfo bci { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, size,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_SHARING_MODE_EXCLUSIVE, 0, nullptr };
    vk_check(vkCreateBuffer(device_, &bci, nullptr, &out.buffer), "vkCreateBuffer");
    VkMemoryRequirements req {};
    vkGetBufferMemoryRequirements(device_, out.buffer, &req);
    const VkMemoryPropertyFlags host_req = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags pref = prefer_device_local ? (host_req | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) : host_req;
    const uint32_t mem_idx = find_memory_type(req.memoryTypeBits, host_req, pref, out.is_device_local);
    VkMemoryAllocateInfo mai { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, mem_idx };
    vk_check(vkAllocateMemory(device_, &mai, nullptr, &out.memory), "vkAllocateMemory");
    vk_check(vkBindBufferMemory(device_, out.buffer, out.memory, 0), "vkBindBufferMemory");
    vk_check(vkMapMemory(device_, out.memory, 0, size, 0, &out.mapped), "vkMapMemory");
    if (init_data && size > 0) std::memcpy(out.mapped, init_data, static_cast<size_t>(size));
    return out;
}

void VkContext::ensure_staging(VkDeviceSize min_bytes) {
    if (staging_.buffer != VK_NULL_HANDLE && staging_.size >= min_bytes) return;
    destroy_buffer(staging_);
    const VkDeviceSize cap = std::max<VkDeviceSize>(min_bytes, 64ULL << 20);
    staging_ = create_buffer(cap, nullptr, false);
}

VkBufferHandle VkContext::create_device_buffer(VkDeviceSize size, const void* init_data) {
    // Fast path: UMA / ReBAR maps directly with zero staging copy.
    if (unified_memory_) {
        try {
            VkBufferHandle b = create_buffer(size, init_data, true);
            if (b.is_device_local) return b;
            destroy_buffer(b); // Non-ReBAR dGPU with small BAR -> fall through to pure DEVICE_LOCAL!
        } catch (...) {
            // Fall through to pure DEVICE_LOCAL allocation.
        }
    }
    VkBufferHandle out;
    out.size = size;
    VkBufferCreateInfo bci { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, size,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_SHARING_MODE_EXCLUSIVE, 0, nullptr };
    vk_check(vkCreateBuffer(device_, &bci, nullptr, &out.buffer), "vkCreateBuffer(device)");
    VkMemoryRequirements req {};
    vkGetBufferMemoryRequirements(device_, out.buffer, &req);
    const VkMemoryPropertyFlags dev_req = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    try {
        const uint32_t mem_idx = find_memory_type(req.memoryTypeBits, dev_req, dev_req, out.is_device_local);
        VkMemoryAllocateInfo mai { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, mem_idx };
        vk_check(vkAllocateMemory(device_, &mai, nullptr, &out.memory), "vkAllocateMemory(device)");
        vk_check(vkBindBufferMemory(device_, out.buffer, out.memory, 0), "vkBindBufferMemory(device)");
        if (init_data && size > 0) upload_to_buffer(out, 0, init_data, size);
        return out;
    } catch (...) {
        vkDestroyBuffer(device_, out.buffer, nullptr);
        return create_buffer(size, init_data, true); // ultimate host-visible fallback
    }
}

void VkContext::upload_to_buffer(VkBufferHandle& dst, VkDeviceSize dst_offset, const void* data, VkDeviceSize nbytes) {
    if (!data || nbytes == 0) return;
    if (dst.mapped) {
        std::memcpy(static_cast<uint8_t*>(dst.mapped) + dst_offset, data, static_cast<size_t>(nbytes));
        return;
    }
    const VkDeviceSize kChunk = 64ULL << 20;
    ensure_staging(std::min(nbytes, kChunk));
    const uint8_t* src = static_cast<const uint8_t*>(data);
    VkDeviceSize done = 0;
    while (done < nbytes) {
        const VkDeviceSize take = std::min(nbytes - done, staging_.size);
        std::memcpy(staging_.mapped, src + done, static_cast<size_t>(take));
        VkCommandBuffer cmd = begin_one_shot();
        VkBufferCopy cp { 0, dst_offset + done, take };
        vkCmdCopyBuffer(cmd, staging_.buffer, dst.buffer, 1, &cp);
        end_one_shot_timed_ms(cmd);
        done += take;
    }
}

void VkContext::destroy_buffer(VkBufferHandle& buf) {
    if (device_ == VK_NULL_HANDLE) return;
    if (buf.mapped) { vkUnmapMemory(device_, buf.memory); buf.mapped = nullptr; }
    if (buf.buffer != VK_NULL_HANDLE) { vkDestroyBuffer(device_, buf.buffer, nullptr); buf.buffer = VK_NULL_HANDLE; }
    if (buf.memory != VK_NULL_HANDLE) { vkFreeMemory(device_, buf.memory, nullptr); buf.memory = VK_NULL_HANDLE; }
    buf.size = 0;
}

VkComputePipelineHandle VkContext::create_pipeline(const std::string& spv_path, uint32_t storage_buffer_count, uint32_t push_const_size) {
    VkComputePipelineHandle p;
    auto code = read_spv_file(spv_path);
    VkShaderModuleCreateInfo smci { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, code.size() * sizeof(uint32_t), code.data() };
    vk_check(vkCreateShaderModule(device_, &smci, nullptr, &p.shader), "vkCreateShaderModule");

    std::vector<VkDescriptorSetLayoutBinding> bindings(storage_buffer_count);
    for (uint32_t i = 0; i < storage_buffer_count; ++i) {
        bindings[i] = { i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
    }
    VkDescriptorSetLayoutCreateInfo dslci { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, storage_buffer_count, bindings.data() };
    vk_check(vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &p.desc_layout), "vkCreateDescriptorSetLayout");

    VkPushConstantRange pcr { VK_SHADER_STAGE_COMPUTE_BIT, 0, push_const_size };
    VkPipelineLayoutCreateInfo plci { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &p.desc_layout,
        push_const_size > 0 ? 1u : 0u, push_const_size > 0 ? &pcr : nullptr };
    vk_check(vkCreatePipelineLayout(device_, &plci, nullptr, &p.layout), "vkCreatePipelineLayout");

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req_sg {};
    req_sg.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    req_sg.requiredSubgroupSize = 32;

    VkComputePipelineCreateInfo cpci {};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.flags = (req_sg32_supported_ && has_full_sg_) ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0;
    cpci.stage.pNext = req_sg32_supported_ ? &req_sg : nullptr;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = p.shader;
    cpci.stage.pName = "main";
    cpci.layout = p.layout;
    vk_check(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpci, nullptr, &p.pipeline), "vkCreateComputePipelines");
    return p;
}

void VkContext::destroy_pipeline(VkComputePipelineHandle& pipe) {
    if (device_ == VK_NULL_HANDLE) return;
    if (pipe.pipeline) { vkDestroyPipeline(device_, pipe.pipeline, nullptr); pipe.pipeline = VK_NULL_HANDLE; }
    if (pipe.layout) { vkDestroyPipelineLayout(device_, pipe.layout, nullptr); pipe.layout = VK_NULL_HANDLE; }
    if (pipe.desc_layout) { vkDestroyDescriptorSetLayout(device_, pipe.desc_layout, nullptr); pipe.desc_layout = VK_NULL_HANDLE; }
    if (pipe.shader) { vkDestroyShaderModule(device_, pipe.shader, nullptr); pipe.shader = VK_NULL_HANDLE; }
}

VkDescriptorPool VkContext::create_descriptor_pool(uint32_t max_sets, uint32_t max_buffers) {
    VkDescriptorPoolSize ps { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, max_buffers };
    VkDescriptorPoolCreateInfo pci { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, max_sets, 1, &ps };
    VkDescriptorPool pool = VK_NULL_HANDLE;
    vk_check(vkCreateDescriptorPool(device_, &pci, nullptr, &pool), "vkCreateDescriptorPool");
    return pool;
}

VkDescriptorSet VkContext::allocate_and_bind(VkDescriptorPool pool, VkDescriptorSetLayout layout,
                                             const std::vector<VkBufferHandle*>& buffers) {
    VkDescriptorSetAllocateInfo ai { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, pool, 1, &layout };
    VkDescriptorSet set = VK_NULL_HANDLE;
    vk_check(vkAllocateDescriptorSets(device_, &ai, &set), "vkAllocateDescriptorSets");
    std::vector<VkDescriptorBufferInfo> infos(buffers.size());
    std::vector<VkWriteDescriptorSet> writes(buffers.size());
    for (size_t i = 0; i < buffers.size(); ++i) {
        infos[i] = { buffers[i]->buffer, 0, buffers[i]->size };
        writes[i] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, uint32_t(i), 0, 1,
                      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &infos[i], nullptr };
    }
    vkUpdateDescriptorSets(device_, uint32_t(writes.size()), writes.data(), 0, nullptr);
    return set;
}

VkCommandBuffer VkContext::begin_one_shot() {
    VkCommandBufferAllocateInfo ai { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmd_pool_, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vk_check(vkAllocateCommandBuffers(device_, &ai, &cmd), "vkAllocateCommandBuffers");
    VkCommandBufferBeginInfo bi { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr };
    vk_check(vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer");
    vkCmdResetQueryPool(cmd, query_pool_, 0, 2);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool_, 0);
    return cmd;
}

double VkContext::end_one_shot_timed_ms(VkCommandBuffer cmd) {
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool_, 1);
    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
    vkResetFences(device_, 1, &fence_);
    VkSubmitInfo si { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr };
    vk_check(vkQueueSubmit(compute_queue_, 1, &si, fence_), "vkQueueSubmit");
    vk_check(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    vkFreeCommandBuffers(device_, cmd_pool_, 1, &cmd);
    uint64_t ts[2] = { 0, 0 };
    vk_check(vkGetQueryPoolResults(device_, query_pool_, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
             VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults");
    uint64_t mask = (timestamp_valid_bits_ >= 64u || timestamp_valid_bits_ == 0u) ? ~0ULL : ((1ULL << timestamp_valid_bits_) - 1ULL);
    uint64_t diff = (ts[1] - ts[0]) & mask;
    return (static_cast<double>(diff) * static_cast<double>(timestamp_period_ns_)) * 1e-6;
}

} // namespace neutralino
