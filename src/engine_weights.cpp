#include "engine_weights.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace neutralino {
namespace {

constexpr VkDeviceSize kMaxSlabBytes = 1536ULL << 20; // 1.5 GB (well below 4095 MB RADV cap)

inline VkDeviceSize align_up(VkDeviceSize v, VkDeviceSize align) {
    return (v + align - 1) & ~(align - 1);
}

class SlabUploader {
public:
    SlabUploader(VkContext& vk, EngineWeights& ew) : vk_(vk), ew_(ew) {
        ew_.offset_align = vk_.min_ssbo_align();
        const VkDeviceSize safe_alloc = (vk_.max_alloc_bytes() * 3ULL) / 4ULL;
        slab_cap_ = std::max<VkDeviceSize>(64ULL << 20, std::min<VkDeviceSize>(kMaxSlabBytes, safe_alloc & ~((1ULL << 20) - 1ULL)));
    }

    ~SlabUploader() { flush_stage(); }

    BufferSlice alloc_copy(const void* src, VkDeviceSize nbytes, VkDeviceSize range_pad = 0) {
        const VkDeviceSize range = align_up(range_pad > nbytes ? range_pad : nbytes, 4);
        const VkDeviceSize alloc_sz = align_up(range, ew_.offset_align);
        ensure_space(alloc_sz);

        const uint32_t idx = static_cast<uint32_t>(ew_.slabs.size() - 1);
        WeightSlab& slab = ew_.slabs[idx];
        const VkDeviceSize dst_off = slab.used;
        if (slab.handle.mapped) {
            uint8_t* dst = static_cast<uint8_t*>(slab.handle.mapped) + dst_off;
            if (src && nbytes > 0) std::memcpy(dst, src, static_cast<size_t>(nbytes));
            if (range > nbytes) std::memset(dst + nbytes, 0, static_cast<size_t>(range - nbytes));
        } else {
            // Non-ReBAR discrete GPU: batch into host staging vector and DMA in 64 MB chunks.
            if (stage_slab_ != idx || stage_off_ + stage_buf_.size() != dst_off || stage_buf_.size() + alloc_sz > (64ULL << 20)) {
                flush_stage();
                stage_slab_ = idx;
                stage_off_ = dst_off;
            }
            const size_t base = stage_buf_.size();
            stage_buf_.resize(base + static_cast<size_t>(alloc_sz), 0);
            if (src && nbytes > 0) std::memcpy(stage_buf_.data() + base, src, static_cast<size_t>(nbytes));
        }
        BufferSlice s { slab.handle.buffer, dst_off, range, idx };
        slab.used += alloc_sz;
        ew_.total_uploaded_bytes += nbytes;
        return s;
    }

    BufferSlice upload_tensor(const Fv51Weights& w, const std::string& name, bool required = true) {
        const Fv51Tensor* t = w.find(name);
        if (!t) {
            if (required) throw std::runtime_error("Missing required FV51 tensor: " + name);
            return {};
        }
        return alloc_copy(w.tensor_bytes(*t), t->nbytes);
    }

    BufferSlice upload_f32_transposed(const Fv51Weights& w, const std::string& name, uint32_t rows, uint32_t cols) {
        const Fv51Tensor* t = w.find(name);
        if (!t) throw std::runtime_error("Missing required FV51 tensor: " + name);
        const VkDeviceSize expect = static_cast<VkDeviceSize>(rows) * cols * sizeof(float);
        if (t->nbytes != expect) {
            throw std::runtime_error("Unexpected byte size for " + name + ": got " + std::to_string(t->nbytes) +
                                     " expected " + std::to_string(expect));
        }
        const auto* src = reinterpret_cast<const float*>(w.tensor_bytes(*t));
        std::vector<float> tr(static_cast<size_t>(rows) * cols);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = 0; c < cols; ++c) {
                tr[static_cast<size_t>(c) * rows + r] = src[static_cast<size_t>(r) * cols + c];
            }
        }
        return alloc_copy(tr.data(), expect);
    }

    BufferSlice subslice(const BufferSlice& base, VkDeviceSize rel_off, VkDeviceSize range) const {
        if (!base.valid()) throw std::runtime_error("Attempted subslice of invalid BufferSlice");
        if (rel_off + range > base.range) throw std::runtime_error("BufferSlice subslice out of bounds");
        if ((rel_off % ew_.offset_align) != 0) {
            throw std::runtime_error("BufferSlice subslice offset not aligned to device alignment");
        }
        return { base.buffer, base.offset + rel_off, range, base.slab_idx };
    }

private:
    void flush_stage() {
        if (stage_buf_.empty() || stage_slab_ >= ew_.slabs.size()) return;
        vk_.upload_to_buffer(ew_.slabs[stage_slab_].handle, stage_off_, stage_buf_.data(), stage_buf_.size());
        stage_buf_.clear();
    }

    void ensure_space(VkDeviceSize need) {
        if (!ew_.slabs.empty() && ew_.slabs.back().used + need <= ew_.slabs.back().handle.size) return;
        flush_stage();
        const VkDeviceSize cap = std::max(slab_cap_, align_up(need, 1ULL << 20));
        WeightSlab slab;
        slab.handle = vk_.create_device_buffer(cap, nullptr);
        slab.used = 0;
        ew_.slabs.push_back(slab);
    }

    VkContext& vk_;
    EngineWeights& ew_;
    VkDeviceSize slab_cap_ = kMaxSlabBytes;
    uint32_t stage_slab_ = 0;
    VkDeviceSize stage_off_ = 0;
    std::vector<uint8_t> stage_buf_;
};

std::string layer_prefix(uint32_t l) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "L%02u.", l);
    return std::string(buf);
}

std::string side_prefix(uint32_t l) {
    return "side.layers." + std::to_string(l) + ".";
}

} // namespace

EngineWeights upload_engine_weights(VkContext& vk, const Fv51Weights& fv51, const Inkling2Arch& arch) {
    EngineWeights ew;
    SlabUploader up(vk, ew);

    // Zero sentinel slice for unused optional bindings
    std::vector<float> zeros(arch.q_dim, 0.0f);
    ew.dummy_zero = up.alloc_copy(zeros.data(), zeros.size() * sizeof(float));

    // Global embedding, LM head, rotations, norms, codebooks
    ew.embed_sg = up.upload_tensor(fv51, "embed.sg");
    ew.embed_q = up.upload_tensor(fv51, "embed.Q");
    ew.head_sg = up.upload_tensor(fv51, "head.sg");
    ew.head_q = up.upload_tensor(fv51, "head.Q");

    ew.embed_tier_of_tok = up.upload_tensor(fv51, "embed.tier_of_tok");
    if (const Fv51Tensor* tt = fv51.find("embed.tier_of_tok")) {
        const uint8_t* ptr = fv51.tensor_bytes(*tt);
        ew.embed_tiers_host.assign(ptr, ptr + tt->nbytes);
    }
    ew.embed_row_of_tok = up.upload_tensor(fv51, "embed.row_of_tok");
    ew.embed_t0_w = up.upload_tensor(fv51, "embed.t0_w");
    ew.embed_q4_q = up.upload_tensor(fv51, "embed.q4_q");
    ew.embed_q4_sc = up.upload_tensor(fv51, "embed.q4_sc");
    ew.embed_q3_q = up.upload_tensor(fv51, "embed.q3_q");
    ew.embed_q3_sc = up.upload_tensor(fv51, "embed.q3_sc");
    ew.embed_tail_p = up.upload_tensor(fv51, "embed.tail_p");
    ew.embed_tail_al = up.upload_tensor(fv51, "embed.tail_al");

    ew.head_t0_w = up.upload_tensor(fv51, "head.t0_w");
    ew.head_t1_pay = up.upload_tensor(fv51, "head.t1_pay");
    ew.head_t1_sc = up.upload_tensor(fv51, "head.t1_sc");
    ew.head_t2_pay = up.upload_tensor(fv51, "head.t2_pay");
    ew.head_t2_sc = up.upload_tensor(fv51, "head.t2_sc");
    ew.head_t3_pay = up.upload_tensor(fv51, "head.t3_pay");
    ew.head_t3_al = up.upload_tensor(fv51, "head.t3_al");
    // FV51 stores head.inv_perm as tok_id -> head_row; invert to row_to_tok[head_row] = tok_id for scatter writes.
    if (const Fv51Tensor* ip = fv51.find("head.inv_perm")) {
        const auto* tok_to_row = reinterpret_cast<const uint32_t*>(fv51.tensor_bytes(*ip));
        const size_t n = ip->nbytes / sizeof(uint32_t);
        std::vector<uint32_t> row_to_tok(n, 0u);
        for (size_t tok = 0; tok < n; ++tok) {
            uint32_t r = tok_to_row[tok];
            if (r < n) row_to_tok[r] = static_cast<uint32_t>(tok);
        }
        ew.head_inv_perm = up.alloc_copy(row_to_tok.data(), row_to_tok.size() * sizeof(uint32_t));
    } else {
        ew.head_inv_perm = up.upload_tensor(fv51, "head.inv_perm");
    }

    ew.embed_norm_w = up.upload_tensor(fv51, "side.embed_tokens.embed_norm.weight");
    ew.final_input_q = up.upload_tensor(fv51, "side.final_input.query");
    ew.final_norm_w = up.upload_tensor(fv51, "side.norm.weight");

    ew.exp_lut_i8 = up.upload_tensor(fv51, "exp_lut_i8");
    ew.exp_cb128k = up.upload_tensor(fv51, "exp_cb128k");
    ew.vocab_lut_i8 = up.upload_tensor(fv51, "vocab_lut_i8");
    ew.vocab_cb128k = up.upload_tensor(fv51, "vocab_cb128k");

    const BufferSlice all_router_bias = up.upload_tensor(fv51, "router_bias");
    const BufferSlice all_msg_input_q = up.upload_tensor(fv51, "side.message_input.query");

    const VkDeviceSize hidden_bytes = static_cast<VkDeviceSize>(arch.hidden) * sizeof(float);
    const VkDeviceSize bias_row_bytes = static_cast<VkDeviceSize>(arch.n_experts) * sizeof(float);

    static constexpr const char* kGateNames[4] = {
        "q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"
    };

    for (uint32_t l = 0; l < arch.num_layers; ++l) {
        LayerWeightBindings& lb = ew.layers[l];
        const std::string lp = layer_prefix(l);
        const std::string sp = side_prefix(l);
        lb.is_local = arch.is_local[l];
        lb.is_core = (l >= arch.core_start && l < arch.core_end);
        lb.k_bits = arch.k_bits[l];
        lb.v_bits = arch.v_bits[l];

        // Hadamard + orthogonal K x K rotations
        lb.sg_attn_in = up.upload_tensor(fv51, lp + "sg.attn_in");
        lb.q_attn_in = up.upload_tensor(fv51, lp + "Q.attn_in");
        lb.sg_o_in = up.upload_tensor(fv51, lp + "sg.o_in");
        lb.q_o_in = up.upload_tensor(fv51, lp + "Q.o_in");
        lb.sg_gu = up.upload_tensor(fv51, lp + "sg.gu");
        lb.q_gu = up.upload_tensor(fv51, lp + "Q.gu");
        lb.sg_dn = up.upload_tensor(fv51, lp + "sg.dn");
        lb.q_dn = up.upload_tensor(fv51, lp + "Q.dn");

        // MoE quantized payloads & router
        lb.moe_gu_pay = up.upload_tensor(fv51, lp + "moe.gu_pay");
        lb.moe_gu_al = up.upload_tensor(fv51, lp + "moe.gu_al");
        lb.moe_dn_pay = up.upload_tensor(fv51, lp + "moe.dn_pay");
        lb.moe_dn_al = up.upload_tensor(fv51, lp + "moe.dn_al");
        lb.moe_meta = up.upload_tensor(fv51, lp + "moe.meta");
        lb.router_w = up.upload_tensor(fv51, sp + "mlp.gate.weight");
        lb.router_bias = up.subslice(all_router_bias, static_cast<VkDeviceSize>(l) * bias_row_bytes, bias_row_bytes);

        // Attention quantized projections
        lb.q_pay = up.upload_tensor(fv51, lp + "attn.q.pay");
        lb.q_sc = up.upload_tensor(fv51, lp + "attn.q.sc");
        lb.k_pay = up.upload_tensor(fv51, lp + "attn.k.pay");
        lb.k_sc = up.upload_tensor(fv51, lp + "attn.k.sc");
        lb.v_pay = up.upload_tensor(fv51, lp + "attn.v.pay");
        lb.v_sc = up.upload_tensor(fv51, lp + "attn.v.sc");
        lb.o_pay = up.upload_tensor(fv51, lp + "attn.o.pay");
        lb.o_sc = up.upload_tensor(fv51, lp + "attn.o.sc");
        lb.og_pay = up.upload_tensor(fv51, lp + "attn.og.pay");
        lb.og_sc = up.upload_tensor(fv51, lp + "attn.og.sc");
        lb.rel_pay = up.upload_tensor(fv51, lp + "attn.rel.pay");
        lb.rel_sc = up.upload_tensor(fv51, lp + "attn.rel.sc");

        // EoRA adapters (core layers L06..L17, q and o only)
        if (lb.is_core) {
            lb.q_eora_a = up.upload_tensor(fv51, lp + "attn.q.eora_A");
            lb.q_eora_b = up.upload_tensor(fv51, lp + "attn.q.eora_B");
            lb.o_eora_a = up.upload_tensor(fv51, lp + "attn.o.eora_A");
            lb.o_eora_b = up.upload_tensor(fv51, lp + "attn.o.eora_B");
            lb.has_eora = true;
        }

        // Norms, AttnRes queries, sconv (local static vs global static+dynamic)
        if (lb.is_local) {
            lb.input_norm = up.upload_tensor(fv51, sp + "input_layernorm.weight");
            lb.k_sconv_w = up.upload_tensor(fv51, sp + "self_attn.k_proj.sconv.conv1d.weight");
            lb.v_sconv_w = up.upload_tensor(fv51, sp + "self_attn.v_proj.sconv.conv1d.weight");
            if (l > 0) {
                lb.attn_res_q[0] = up.upload_tensor(fv51, sp + "attention_input.query");
                lb.has_attn_res_q = true;
            }
        } else {
            lb.q_input_norm = up.upload_tensor(fv51, sp + "q_input_layernorm.weight");
            lb.k_input_norm = up.upload_tensor(fv51, sp + "k_input_layernorm.weight");
            lb.v_input_norm = up.upload_tensor(fv51, sp + "v_input_layernorm.weight");
            // Global layers store static_weight [4, 1024] -> transpose to [1024, 4] for sconv_k4
            lb.k_sconv_w = up.upload_f32_transposed(fv51, sp + "self_attn.k_proj.sconv.static_weight", arch.sconv_k, arch.kv_dim);
            lb.v_sconv_w = up.upload_f32_transposed(fv51, sp + "self_attn.v_proj.sconv.static_weight", arch.sconv_k, arch.kv_dim);
            lb.k_sconv_wproj = up.upload_tensor(fv51, sp + "self_attn.k_proj.sconv.weight_proj.weight");
            lb.v_sconv_wproj = up.upload_tensor(fv51, sp + "self_attn.v_proj.sconv.weight_proj.weight");
            BufferSlice aq = up.upload_tensor(fv51, sp + "attention_input.query");
            for (uint32_t i = 0; i < 3; ++i) {
                lb.attn_res_q[i] = up.subslice(aq, i * hidden_bytes, hidden_bytes);
            }
            lb.has_attn_res_q = true;
            lb.attn_res_q_is_triple = true;
        }

        lb.mlp_input_q = up.upload_tensor(fv51, sp + "mlp_input.query");
        lb.post_attn_norm = up.upload_tensor(fv51, sp + "post_attention_layernorm.weight");
        lb.post_attn_conv = up.upload_tensor(fv51, sp + "post_attention_convolution.conv1d.weight");
        lb.post_mlp_conv = up.upload_tensor(fv51, sp + "post_mlp_convolution.conv1d.weight");
        lb.q_norm_scale = up.upload_tensor(fv51, sp + "self_attn.q_proj.norm.scale");
        lb.rel_norm_scale = up.upload_tensor(fv51, sp + "self_attn.relative_position_bias.norm.scale");
        // Transpose rel_proj [16, 1024] -> [1024, 16] so fp16_gemv computes rows=1024, cols=16 directly
        lb.rel_proj_t = up.upload_f32_transposed(fv51, sp + "self_attn.relative_position_bias.proj", arch.d_rel, arch.rel_extent);
        lb.sink_proj = up.upload_tensor(fv51, sp + "self_attn.sink_proj.weight");

        // Message gates for looped core layers L06..L17
        if (lb.is_core) {
            const uint32_t core_idx = l - arch.core_start;
            for (uint32_t g = 0; g < 4; ++g) {
                const std::string gp = sp + kGateNames[g] + ".";
                lb.msg_gates[g].down_proj = up.upload_tensor(fv51, gp + "down_proj.weight");
                lb.msg_gates[g].forget_gate_proj = up.upload_tensor(fv51, gp + "forget_gate_proj.weight");
                lb.msg_gates[g].message_gate_proj = up.upload_tensor(fv51, gp + "message_gate_proj.weight");
                const VkDeviceSize off = static_cast<VkDeviceSize>(core_idx * 4u + g) * hidden_bytes;
                lb.msg_input_q[g] = up.subslice(all_msg_input_q, off, hidden_bytes);
            }
        }
    }

    return ew;
}

void destroy_engine_weights(VkContext& vk, EngineWeights& ew) {
    for (auto& slab : ew.slabs) {
        vk.destroy_buffer(slab.handle);
    }
    ew.slabs.clear();
    ew.total_uploaded_bytes = 0;
}

} // namespace neutralino
