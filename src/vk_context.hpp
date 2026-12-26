#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>
#include <vector>

namespace neutralino {

struct VkBufferHandle {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
    bool is_device_local = false;
};

struct VkComputePipelineHandle {
    VkDescriptorSetLayout desc_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkShaderModule shader = VK_NULL_HANDLE;
};

/**
 * Portable Vulkan 1.3 compute context for AMD Radeon (RDNA2/3/3.5/4), Intel Arc/iGPU, and NVIDIA.
 * Supports ReBAR/UMA direct mapping AND pure DEVICE_LOCAL staging uploads for non-ReBAR dGPUs.
 */
class VkContext {
public:
    VkContext() = default;
    ~VkContext();

    VkContext(const VkContext&) = delete;
    VkContext& operator=(const VkContext&) = delete;

    void init();
    void shutdown();

    VkDevice device() const { return device_; }
    VkPhysicalDevice physical_device() const { return physical_device_; }
    VkQueue compute_queue() const { return compute_queue_; }
    uint32_t compute_family() const { return compute_family_; }
    const std::string& device_name() const { return device_name_; }
    uint32_t vendor_id() const { return vendor_id_; }
    float timestamp_period_ns() const { return timestamp_period_ns_; }
    uint64_t device_local_bytes() const { return device_local_bytes_; }
    uint64_t max_alloc_bytes() const { return max_alloc_bytes_; }
    VkDeviceSize min_ssbo_align() const { return min_ssbo_align_; }
    bool has_unified_memory() const { return unified_memory_; }
    bool has_coopmat_16x16_f16() const { return coopmat_16_f16_; }
    bool has_coopmat_16x16_i8() const { return coopmat_16_i8_; }
    bool use_wmma_16x16() const { return use_wmma_16x16_; }
    bool req_sg32_supported() const { return req_sg32_supported_; }

    // Host-visible buffer (UMA/ReBAR direct map when prefer_device_local=true).
    VkBufferHandle create_buffer(VkDeviceSize size, const void* init_data = nullptr, bool prefer_device_local = true);
    // VRAM-first buffer: maps directly on UMA/ReBAR, or allocates pure DEVICE_LOCAL + staging copy on non-ReBAR dGPUs.
    VkBufferHandle create_device_buffer(VkDeviceSize size, const void* init_data = nullptr);
    void upload_to_buffer(VkBufferHandle& dst, VkDeviceSize dst_offset, const void* data, VkDeviceSize nbytes);
    void destroy_buffer(VkBufferHandle& buf);

    VkComputePipelineHandle create_pipeline(
        const std::string& spv_path,
        uint32_t storage_buffer_count,
        uint32_t push_const_size);
    void destroy_pipeline(VkComputePipelineHandle& pipe);

    VkDescriptorPool create_descriptor_pool(uint32_t max_sets, uint32_t max_buffers);
    VkDescriptorSet allocate_and_bind(
        VkDescriptorPool pool,
        VkDescriptorSetLayout layout,
        const std::vector<VkBufferHandle*>& buffers);

    VkCommandBuffer begin_one_shot();
    double end_one_shot_timed_ms(VkCommandBuffer cmd);

private:
    uint32_t find_memory_type(uint32_t type_filter, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred, bool& got_device_local) const;
    void probe_capabilities();
    void ensure_staging(VkDeviceSize min_bytes);

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue compute_queue_ = VK_NULL_HANDLE;
    uint32_t compute_family_ = 0;
    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkQueryPool query_pool_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props_ {};
    VkBufferHandle staging_ {};

    std::string device_name_;
    uint32_t vendor_id_ = 0;
    float timestamp_period_ns_ = 1.0f;
    uint32_t timestamp_valid_bits_ = 64;
    uint64_t device_local_bytes_ = 0;
    uint64_t max_alloc_bytes_ = (1ULL << 30);
    VkDeviceSize min_ssbo_align_ = 64;
    bool unified_memory_ = false;
    bool has_coopmat_ext_ = false;
    bool coopmat_16_f16_ = false;
    bool coopmat_16_i8_ = false;
    bool use_wmma_16x16_ = false;
    bool req_sg32_supported_ = false;
    uint32_t min_sg_size_ = 32;
    uint32_t max_sg_size_ = 32;
    bool has_f16_ = false;
    bool has_i8_ = false;
    bool has_vmm_ = false;
    bool has_s16_ = false;
    bool has_s8_ = false;
    bool has_sg_ctrl_ = false;
    bool has_full_sg_ = false;
    bool has_idp_ = false;
};

} // namespace neutralino
