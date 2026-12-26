#include "ref_verify_extra.hpp"
#include "lloyd_tables.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace neutralino {
namespace {

inline uint16_t hash16_w(uint16_t x) {
    x ^= uint16_t(x >> 8);
    x = uint16_t(x * 0x88B5u);
    x ^= uint16_t(x >> 7);
    x = uint16_t(x * 0xDB2Du);
    x ^= uint16_t(x >> 9);
    return x;
}

inline void dec_t4(uint16_t s_be16, const int8_t* lut, float out[4]) {
    uint16_t h = hash16_w(s_be16);
    const int8_t* base = lut + (h & 0x3FFu) * 4u;
    uint32_t roll = (h >> 14) & 3u, sgn = (h >> 10) & 0xFu;
    for (uint32_t k = 0; k < 4; ++k) {
        float v = float(base[(k + roll) & 3u]);
        out[k] = ((sgn >> k) & 1u) ? -v : v;
    }
}

inline uint32_t lu32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

inline uint16_t rbe16(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4, uint32_t sh) {
    uint32_t wi = sh >> 5, bi = sh & 31u;
    const uint32_t ws[5] = {w0, w1, w2, w3, w4};
    uint32_t a = ws[wi];
    if (bi <= 16u) return uint16_t((a >> (16u - bi)) & 0xFFFFu);
    return uint16_t(((a << (bi - 16u)) | (ws[wi + 1u] >> (48u - bi))) & 0xFFFFu);
}

float max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

bool rep(const char* name, float err, float tol) {
    bool ok = std::isfinite(err) && err <= tol;
    std::cout << "[VERIFY] " << (ok ? "PASS" : "FAIL") << " " << name
              << " | max_err=" << err << " (tol=" << tol << ")\n";
    return ok;
}

std::vector<float> cpu_moe_expert(const uint8_t* ep, const uint16_t* es, uint32_t bw,
                                  uint32_t rows, uint32_t cols, const int8_t* lut, const float* x) {
    std::vector<float> out(rows);
    uint32_t n_ct = cols >> 6, sb_bytes = 64u * bw;
    for (uint32_t r = 0; r < rows; ++r) {
        uint32_t rt = r >> 5, ln = r & 31u;
        double acc = 0.0;
        for (uint32_t ct = 0; ct < n_ct; ++ct) {
            const uint8_t* sb = ep + (size_t(rt) * n_ct + ct) * sb_bytes;
            const uint8_t* psb = (ct > 0u) ? (sb - sb_bytes) : nullptr;
            uint32_t pw = 0, w0 = 0, w1 = 0, w2 = 0, w3 = 0;
            if (bw == 8u) {
                pw = psb ? lu32(psb + ln * 16u + 12u) : 0u;
                w0 = lu32(sb + ln * 16u); w1 = lu32(sb + ln * 16u + 4u);
                w2 = lu32(sb + ln * 16u + 8u); w3 = lu32(sb + ln * 16u + 12u);
            } else {
                w0 = lu32(sb + ln * 8u); w1 = lu32(sb + ln * 8u + 4u);
                if (bw == 4u) {
                    pw = psb ? lu32(psb + ln * 8u + 4u) : 0u;
                } else if (bw == 5u) {
                    uint32_t pp = psb ? (psb[256u + ln * 2u] | (uint32_t(psb[256u + ln * 2u + 1u]) << 8)) : 0u;
                    pw = psb ? ((lu32(psb + ln * 8u + 4u) << 16) | pp) : 0u;
                    w2 = uint32_t(sb[256u + ln * 2u] | (uint32_t(sb[256u + ln * 2u + 1u]) << 8)) << 16;
                } else if (bw == 6u) {
                    pw = psb ? lu32(psb + 256u + ln * 4u) : 0u;
                    w2 = lu32(sb + 256u + ln * 4u);
                } else {
                    uint32_t pp = psb ? (psb[384u + ln * 2u] | (uint32_t(psb[384u + ln * 2u + 1u]) << 8)) : 0u;
                    pw = psb ? ((lu32(psb + 256u + ln * 4u) << 16) | pp) : 0u;
                    w2 = lu32(sb + 256u + ln * 4u);
                    w3 = uint32_t(sb[384u + ln * 2u] | (uint32_t(sb[384u + ln * 2u + 1u]) << 8)) << 16;
                }
            }
            uint32_t sb_sh = 32u + bw - 16u;
            for (uint32_t t = 0; t < 16u; ++t) {
                float v[4];
                dec_t4(rbe16(pw, w0, w1, w2, w3, sb_sh + t * bw), lut, v);
                for (uint32_t k = 0; k < 4u; ++k) acc += double(v[k]) * double(x[(ct << 6) + (t << 2) + k]);
            }
        }
        out[r] = float(acc * fp16_to_fp32(es[r]) * (1.0 / 32.0));
    }
    return out;
}

bool check_head_t1_q4(VkContext& vk, VkDescriptorPool pool, const Fv51Weights& w) {
    struct HeadPC { uint32_t rows, hidden, tier, perm_offset; float softcap; };
    const uint32_t hidden = 2304, test_rows = 256;
    const auto* p = w.find("head.t1_pay");
    const auto* s = w.find("head.t1_sc");
    const auto* ip = w.find("head.inv_perm");
    const auto* lut = w.find("vocab_lut_i8");
    std::vector<float> x(hidden);
    for (uint32_t i = 0; i < hidden; ++i) x[i] = std::sin(float(i) * 0.031f) * 0.1f;
    uint32_t n_rt = test_rows >> 5, n_ct = hidden >> 6, n_grp = hidden >> 7;
    auto bpay = vk.create_buffer(size_t(n_rt) * n_ct * 1024u, w.tensor_bytes(*p));
    auto bsc = vk.create_buffer(size_t(test_rows) * n_grp * 2u, w.tensor_bytes(*s));
    auto blut = vk.create_buffer(4096, w.tensor_bytes(*lut));
    auto bip = vk.create_buffer(200058 * 4, w.tensor_bytes(*ip));
    auto bx = vk.create_buffer(hidden * 4, x.data());
    auto blogits = vk.create_buffer(200058 * 4, nullptr);
    auto pipe = vk.create_pipeline(std::string(NEUTRALINO_SPV_DIR) + "/lm_head_tiered.comp.spv", 6, sizeof(HeadPC));
    auto ds = vk.allocate_and_bind(pool, pipe.desc_layout, { &bpay, &bsc, &blut, &bip, &bx, &blogits });
    HeadPC pc { test_rows, hidden, 1, 0, 30.0f };
    auto cmd = vk.begin_one_shot();
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, (test_rows + 255) / 256, 1, 1);
    vk.end_one_shot_timed_ms(cmd);

    const uint8_t* pb = w.tensor_bytes(*p);
    const auto* sb = reinterpret_cast<const uint16_t*>(w.tensor_bytes(*s));
    const auto* invp = reinterpret_cast<const uint32_t*>(w.tensor_bytes(*ip));
    const auto* lg = reinterpret_cast<const float*>(blogits.mapped);
    float max_e = 0.0f;
    for (uint32_t r = 0; r < test_rows; ++r) {
        uint32_t rt = r >> 5, rl = r & 31u;
        double acc = 0.0;
        for (uint32_t ct = 0; ct < n_ct; ++ct) {
            double sc = double(fp16_to_fp32(sb[(size_t(rt) * n_grp + (ct >> 1)) * 32u + rl]));
            double ls = 0.0;
            for (uint32_t h = 0; h < 2u; ++h) {
                const uint8_t* ph = pb + (size_t(rt) * n_ct + ct) * 1024u + h * 512u + rl * 16u;
                for (uint32_t bi = 0; bi < 16u; ++bi) {
                    ls += double(LLOYD4[ph[bi] & 0xFu]) * double(x[(ct << 6) + (h << 5) + bi * 2u]);
                    ls += double(LLOYD4[ph[bi] >> 4])   * double(x[(ct << 6) + (h << 5) + bi * 2u + 1u]);
                }
            }
            acc += ls * sc;
        }
        float cpu = std::tanh(float(acc) / 30.0f) * 30.0f;
        max_e = std::max(max_e, std::fabs(lg[invp[r]] - cpu));
    }
    vk.destroy_pipeline(pipe);
    vk.destroy_buffer(blogits); vk.destroy_buffer(bx); vk.destroy_buffer(bip);
    vk.destroy_buffer(blut); vk.destroy_buffer(bsc); vk.destroy_buffer(bpay);
    return rep("lm_head_tiered(t1_q4_sb)", max_e, 1e-4f);
}

bool check_moe_batched(VkContext& vk, VkDescriptorPool pool, const Fv51Weights& w) {
    struct BatchPC { uint32_t rows, cols, is_down, x_per_slot, scale_stride; };
    const auto* meta_t = w.find("L06.moe.meta");
    const auto* gu_p = w.find("L06.moe.gu_pay");
    const auto* gu_a = w.find("L06.moe.gu_al");
    const auto* dn_p = w.find("L06.moe.dn_pay");
    const auto* dn_a = w.find("L06.moe.dn_al");
    const auto* lut_t = w.find("exp_lut_i8");
    const auto* meta = reinterpret_cast<const uint32_t*>(w.tensor_bytes(*meta_t));
    const auto* lut = reinterpret_cast<const int8_t*>(w.tensor_bytes(*lut_t));

    // Pick 8 experts covering ALL 5 bit widths (4,5,6,7,8) for BOTH gu and dn!
    uint32_t top_gu[8] {}, top_dn[8] {};
    uint32_t ng = 0, nd = 0;
    for (uint32_t bw = 4; bw <= 8; ++bw) {
        for (uint32_t e = 0; e < 128; ++e) if (meta[e * 4] == bw && ng < 8) { top_gu[ng++] = e; break; }
        for (uint32_t e = 0; e < 128; ++e) if (meta[e * 4 + 1] == bw && nd < 8) { top_dn[nd++] = e; break; }
    }
    while (ng < 8) top_gu[ng++] = 0;
    while (nd < 8) top_dn[nd++] = 0;

    auto bmeta = vk.create_buffer(meta_t->nbytes, meta);
    auto blut = vk.create_buffer(4096, lut);
    auto pipe = vk.create_pipeline(std::string(NEUTRALINO_SPV_DIR) + "/moe_vq_batched_gemv.comp.spv", 7, sizeof(BatchPC));
    auto qpipe = vk.create_pipeline(std::string(NEUTRALINO_SPV_DIR) + "/quant_x_i8.comp.spv", 2, sizeof(uint32_t));
    bool ok = true;

    // 1. gu (is_down=0, x_per_slot=0, rows=2304, cols=2304)
    {
        const uint32_t rows = 2304, cols = 2304;
        std::vector<float> x(cols);
        for (uint32_t i = 0; i < cols; ++i) x[i] = std::sin(float(i) * 0.021f) * 0.1f;
        auto bpay = vk.create_buffer(gu_p->nbytes, w.tensor_bytes(*gu_p));
        auto bsc = vk.create_buffer(gu_a->nbytes, w.tensor_bytes(*gu_a));
        auto btop = vk.create_buffer(32, top_gu);
        auto bx = vk.create_buffer(cols * 4, x.data());
        auto bxi = vk.create_buffer(145 * 16, nullptr);
        auto by = vk.create_buffer(8 * rows * 4, nullptr);
        auto qds = vk.allocate_and_bind(pool, qpipe.desc_layout, { &bx, &bxi });
        auto ds = vk.allocate_and_bind(pool, pipe.desc_layout, { &bpay, &bsc, &bmeta, &btop, &blut, &bxi, &by });
        BatchPC pc { rows, cols, 0, 0, rows };
        auto cmd = vk.begin_one_shot();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, qpipe.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, qpipe.layout, 0, 1, &qds, 0, nullptr);
        vkCmdPushConstants(cmd, qpipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &cols);
        vkCmdDispatch(cmd, 1, 1, 1);
        VkMemoryBarrier mb { VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT };
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (rows + 255) / 256, 8, 1);
        vk.end_one_shot_timed_ms(cmd);
        const auto* gpu = reinterpret_cast<const float*>(by.mapped);
        float max_e = 0.0f;
        for (uint32_t s = 0; s < 8; ++s) {
            uint32_t e = top_gu[s];
            auto cpu = cpu_moe_expert(w.tensor_bytes(*gu_p) + meta[e * 4 + 2],
                                      reinterpret_cast<const uint16_t*>(w.tensor_bytes(*gu_a)) + e * rows,
                                      meta[e * 4], rows, cols, lut, x.data());
            for (uint32_t r = 0; r < rows; ++r) max_e = std::max(max_e, std::fabs(gpu[s * rows + r] - cpu[r]));
        }
        ok &= rep("moe_vq_batched(gu,4-8b)", max_e, 2e-3f);
        vk.destroy_buffer(by); vk.destroy_buffer(bxi); vk.destroy_buffer(bx); vk.destroy_buffer(btop); vk.destroy_buffer(bsc); vk.destroy_buffer(bpay);
    }

    // 2. dn (is_down=1, x_per_slot=1, rows=2304, cols=1152)
    {
        const uint32_t rows = 2304, cols = 1152;
        std::vector<float> x(8 * cols);
        for (uint32_t i = 0; i < 8 * cols; ++i) x[i] = std::cos(float(i) * 0.017f) * 0.1f;
        auto bpay = vk.create_buffer(dn_p->nbytes, w.tensor_bytes(*dn_p));
        auto bsc = vk.create_buffer(dn_a->nbytes, w.tensor_bytes(*dn_a));
        auto btop = vk.create_buffer(32, top_dn);
        auto bx = vk.create_buffer(8 * cols * 4, x.data());
        auto bxi = vk.create_buffer(8 * 145 * 16, nullptr);
        auto by = vk.create_buffer(8 * rows * 4, nullptr);
        auto qds = vk.allocate_and_bind(pool, qpipe.desc_layout, { &bx, &bxi });
        auto ds = vk.allocate_and_bind(pool, pipe.desc_layout, { &bpay, &bsc, &bmeta, &btop, &blut, &bxi, &by });
        BatchPC pc { rows, cols, 1, 1, rows };
        auto cmd = vk.begin_one_shot();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, qpipe.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, qpipe.layout, 0, 1, &qds, 0, nullptr);
        vkCmdPushConstants(cmd, qpipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &cols);
        vkCmdDispatch(cmd, 1, 8, 1);
        VkMemoryBarrier mb { VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT };
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (rows + 255) / 256, 8, 1);
        vk.end_one_shot_timed_ms(cmd);
        const auto* gpu = reinterpret_cast<const float*>(by.mapped);
        float max_e = 0.0f;
        for (uint32_t s = 0; s < 8; ++s) {
            uint32_t e = top_dn[s];
            auto cpu = cpu_moe_expert(w.tensor_bytes(*dn_p) + meta[e * 4 + 3],
                                      reinterpret_cast<const uint16_t*>(w.tensor_bytes(*dn_a)) + e * rows,
                                      meta[e * 4 + 1], rows, cols, lut, x.data() + s * cols);
            for (uint32_t r = 0; r < rows; ++r) max_e = std::max(max_e, std::fabs(gpu[s * rows + r] - cpu[r]));
        }
        ok &= rep("moe_vq_batched(dn,4-8b)", max_e, 2e-3f);
        vk.destroy_buffer(by); vk.destroy_buffer(bxi); vk.destroy_buffer(bx); vk.destroy_buffer(btop); vk.destroy_buffer(bsc); vk.destroy_buffer(bpay);
    }
    vk.destroy_pipeline(qpipe);

    vk.destroy_pipeline(pipe); vk.destroy_buffer(blut); vk.destroy_buffer(bmeta);
    return ok;
}

bool check_attention_and_sconv(VkContext& vk, VkDescriptorPool pool) {
    bool ok = true;
    // 1. Multi-step sconv_k4 (static and dynamic)
    struct SconvPC { uint32_t dim, is_dynamic, head_dim; };
    {
        const uint32_t dim = 256, hd = 128;
        std::vector<float> w(dim * 4), dw(8);
        for (uint32_t i = 0; i < w.size(); ++i) w[i] = std::sin(float(i) * 0.13f);
        for (uint32_t i = 0; i < 8; ++i) dw[i] = std::cos(float(i) * 0.37f) * 0.5f;
        auto bw = vk.create_buffer(w.size() * 4, w.data());
        auto bdw = vk.create_buffer(dw.size() * 4, dw.data());
        auto pipe = vk.create_pipeline(std::string(NEUTRALINO_SPV_DIR) + "/sconv_k4.comp.spv", 5, sizeof(SconvPC));
        for (uint32_t dyn = 0; dyn <= 1; ++dyn) {
            std::vector<float> st_cpu(dim * 3, 0.0f);
            auto bst = vk.create_buffer(dim * 3 * 4, nullptr);
            std::memset(bst.mapped, 0, dim * 3 * 4);
            auto bx = vk.create_buffer(dim * 4, nullptr);
            auto by = vk.create_buffer(dim * 4, nullptr);
            auto ds = vk.allocate_and_bind(pool, pipe.desc_layout, { &bx, &bw, &bst, &by, &bdw });
            float max_e = 0.0f;
            for (int t = 0; t < 6; ++t) {
                std::vector<float> x(dim), cpu(dim), gpu(dim);
                for (uint32_t i = 0; i < dim; ++i) x[i] = std::sin(float(t * 37 + i) * 0.07f);
                std::memcpy(bx.mapped, x.data(), dim * 4);
                SconvPC pc { dim, dyn, hd };
                auto cmd = vk.begin_one_shot();
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds, 0, nullptr);
                vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cmd, (dim + 255) / 256, 1, 1);
                vk.end_one_shot_timed_ms(cmd);
                std::memcpy(gpu.data(), by.mapped, dim * 4);
                for (uint32_t i = 0; i < dim; ++i) {
                    float s0 = st_cpu[i * 3], s1 = st_cpu[i * 3 + 1], s2 = st_cpu[i * 3 + 2], c = x[i];
                    if (dyn) {
                        uint32_t db = (i / hd) * 4u;
                        float cv = c * (w[i*4] + dw[db]) + s2 * (w[i*4+1] + dw[db+1]) + s1 * (w[i*4+2] + dw[db+2]) + s0 * (w[i*4+3] + dw[db+3]);
                        cpu[i] = (cv + c) / 3.0f;
                    } else {
                        float cv = s0 * w[i*4] + s1 * w[i*4+1] + s2 * w[i*4+2] + c * w[i*4+3];
                        cpu[i] = (cv + c) / std::sqrt(5.0f);
                    }
                    st_cpu[i * 3] = s1; st_cpu[i * 3 + 1] = s2; st_cpu[i * 3 + 2] = c;
                }
                max_e = std::max(max_e, max_diff(gpu, cpu));
            }
            ok &= rep(dyn ? "sconv_k4(dyn,6steps)" : "sconv_k4(static,6steps)", max_e, 1e-5f);
            vk.destroy_buffer(by); vk.destroy_buffer(bx); vk.destroy_buffer(bst);
        }
        vk.destroy_pipeline(pipe); vk.destroy_buffer(bdw); vk.destroy_buffer(bw);
    }

    // 2. attention_swa_gqa (seq_len=8, sink, rel_bias)
    struct SwagqaPC { uint32_t seq_len, window_size, nq, nkv, hd, rel_ext; float scale; };
    {
        const uint32_t T = 8, nq = 24, nkv = 8, hd = 128, re = 16;
        std::vector<float> q(nq * hd), k(T * nkv * hd), v(T * nkv * hd), sk(nq), rb(nq * re);
        for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin(float(i) * 0.03f) * 0.5f;
        for (size_t i = 0; i < k.size(); ++i) k[i] = std::cos(float(i) * 0.02f) * 0.5f;
        for (size_t i = 0; i < v.size(); ++i) v[i] = std::sin(float(i) * 0.05f);
        for (uint32_t i = 0; i < nq; ++i) sk[i] = std::sin(float(i) * 0.7f);
        for (size_t i = 0; i < rb.size(); ++i) rb[i] = std::cos(float(i) * 0.11f) * 0.3f;
        auto bq = vk.create_buffer(q.size() * 4, q.data());
        auto bk = vk.create_buffer(k.size() * 4, k.data());
        auto bv = vk.create_buffer(v.size() * 4, v.data());
        auto bs = vk.create_buffer(sk.size() * 4, sk.data());
        auto br = vk.create_buffer(rb.size() * 4, rb.data());
        auto bo = vk.create_buffer(nq * hd * 4, nullptr);
        auto pipe = vk.create_pipeline(std::string(NEUTRALINO_SPV_DIR) + "/attention_swa_gqa.comp.spv", 6, sizeof(SwagqaPC));
        auto ds = vk.allocate_and_bind(pool, pipe.desc_layout, { &bq, &bk, &bv, &bs, &br, &bo });
        float sc = 1.0f / std::sqrt(float(hd));
        SwagqaPC pc { T, 1024, nq, nkv, hd, re, sc };
        auto cmd = vk.begin_one_shot();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, nq, 1, 1);
        vk.end_one_shot_timed_ms(cmd);
        std::vector<float> gpu(nq * hd), cpu(nq * hd, 0.0f);
        std::memcpy(gpu.data(), bo.mapped, gpu.size() * 4);
        for (uint32_t h = 0; h < nq; ++h) {
            uint32_t kvh = h / (nq / nkv);
            std::vector<double> scores(T);
            double m = sk[h];
            for (uint32_t t = 0; t < T; ++t) {
                double d = 0.0;
                for (uint32_t j = 0; j < hd; ++j) d += double(q[h * hd + j]) * double(k[(t * nkv + kvh) * hd + j]);
                scores[t] = d * sc + rb[h * re + (T - 1 - t)];
                m = std::max(m, scores[t]);
            }
            double den = std::exp(double(sk[h]) - m);
            for (uint32_t t = 0; t < T; ++t) den += std::exp(scores[t] - m);
            for (uint32_t j = 0; j < hd; ++j) {
                double acc = 0.0;
                for (uint32_t t = 0; t < T; ++t) acc += std::exp(scores[t] - m) * double(v[(t * nkv + kvh) * hd + j]);
                cpu[h * hd + j] = float(acc / den);
            }
        }
        ok &= rep("attention_swa_gqa(T=8)", max_diff(gpu, cpu), 1e-5f);
        vk.destroy_pipeline(pipe);
        vk.destroy_buffer(bo); vk.destroy_buffer(br); vk.destroy_buffer(bs);
        vk.destroy_buffer(bv); vk.destroy_buffer(bk); vk.destroy_buffer(bq);
    }
    return ok;
}

} // namespace

bool verify_extra_shaders(VkContext& vk, const Fv51Weights& weights) {
    auto pool = vk.create_descriptor_pool(32, 128);
    bool ok = true;
    ok &= check_head_t1_q4(vk, pool, weights);
    ok &= check_moe_batched(vk, pool, weights);
    ok &= check_attention_and_sconv(vk, pool);
    vkDestroyDescriptorPool(vk.device(), pool, nullptr);
    return ok;
}

} // namespace neutralino
