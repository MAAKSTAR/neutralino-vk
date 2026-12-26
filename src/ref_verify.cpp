#include "ref_verify.hpp"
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

inline uint16_t hash16_wellons(uint16_t x) {
    x ^= uint16_t(x >> 8);
    x = uint16_t(x * 0x88B5u);
    x ^= uint16_t(x >> 7);
    x = uint16_t(x * 0xDB2Du);
    x ^= uint16_t(x >> 9);
    return x;
}

inline void decode_trellis4(uint16_t s_be16, const int8_t* lut, float out[4]) {
    uint16_t h = hash16_wellons(s_be16);
    const int8_t* base = lut + (h & 0x3FFu) * 4u;
    uint32_t roll = (h >> 14) & 3u;
    uint32_t sgn = (h >> 10) & 0xFu;
    for (uint32_t k = 0; k < 4; ++k) {
        float v = float(base[(k + roll) & 3u]);
        out[k] = ((sgn >> k) & 1u) ? -v : v;
    }
}

inline uint32_t load_u32_le(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

inline uint16_t read_be16_words(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4, uint32_t sh) {
    uint32_t wi = sh >> 5, bi = sh & 31u;
    const uint32_t ws[5] = {w0, w1, w2, w3, w4};
    uint32_t a = ws[wi];
    if (bi <= 16u) return uint16_t((a >> (16u - bi)) & 0xFFFFu);
    uint32_t b = ws[wi + 1u];
    return uint16_t(((a << (bi - 16u)) | (b >> (48u - bi))) & 0xFFFFu);
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

bool report(const char* name, float err, float tol) {
    bool ok = std::isfinite(err) && err <= tol;
    std::cout << "[VERIFY] " << (ok ? "PASS" : "FAIL") << " " << name
              << " | max_err=" << err << " (tol=" << tol << ")\n";
    return ok;
}

struct MoePC { uint32_t pay_word_offset, scale_offset, rows, cols, bits; };
struct AttnPC { uint32_t rows, cols, group_size; };
struct EmbPC { uint32_t token_id, hidden; };
struct HeadPC { uint32_t rows, hidden, tier, perm_offset; float softcap; };

bool check_moe_all_bits(VkContext& vk, VkDescriptorPool pool, const Fv51Weights& w) {
    const uint32_t rows = 2304, cols = 2304, n_vec = cols / 4;
    const auto* meta_t = w.find("L00.moe.meta");
    const auto* pay_t = w.find("L00.moe.gu_pay");
    const auto* sc_t = w.find("L00.moe.gu_al");
    const auto* lut_t = w.find("exp_lut_i8");
    if (!meta_t || !pay_t || !sc_t || !lut_t) return false;

    const auto* meta = reinterpret_cast<const uint32_t*>(w.tensor_bytes(*meta_t));
    const uint8_t* pay = w.tensor_bytes(*pay_t);
    const auto* sc = reinterpret_cast<const uint16_t*>(w.tensor_bytes(*sc_t));
    const auto* lut = reinterpret_cast<const int8_t*>(w.tensor_bytes(*lut_t));

    std::vector<float> x(cols);
    for (uint32_t i = 0; i < cols; ++i) x[i] = std::sin(float(i) * 0.017f) * 0.1f;
    auto bx = vk.create_buffer(cols * 4, x.data());
    auto blut = vk.create_buffer(4096, lut);
    auto by = vk.create_buffer(rows * 4, nullptr);
    auto pipe = vk.create_pipeline(std::string(NEUTRALINO_SPV_DIR) + "/moe_vq_gemv.comp.spv", 5, sizeof(MoePC));

    bool all_ok = true;
    for (uint32_t bw = 4; bw <= 8; ++bw) {
        int ex = -1;
        for (int e = 0; e < 128; ++e) if (meta[e * 4] == bw) { ex = e; break; }
        if (ex < 0) continue;
        uint32_t off_b = meta[ex * 4 + 2];
        size_t sz = size_t(rows) * n_vec * bw / 8;
        auto bpay = vk.create_buffer(sz, pay + off_b);
        auto bsc = vk.create_buffer(rows * 2, sc + ex * rows);
        auto ds = vk.allocate_and_bind(pool, pipe.desc_layout, { &bpay, &bsc, &blut, &bx, &by });
        MoePC pc { 0, 0, rows, cols, bw };
        auto cmd = vk.begin_one_shot();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (rows + 3) / 4, 1, 1);
        vk.end_one_shot_timed_ms(cmd);

        std::vector<float> gpu(rows), cpu(rows);
        std::memcpy(gpu.data(), by.mapped, rows * 4);
        const uint8_t* ep = pay + off_b;
        const uint16_t* es = sc + ex * rows;
        const uint32_t n_ct = cols >> 6;
        const uint32_t sb_bytes = 64u * bw;
        const uint32_t start_sh = (bw == 5u) ? 4u : (bw == 6u) ? 2u : (bw == 7u) ? 5u : 0u;
        for (uint32_t r = 0; r < rows; ++r) {
            uint32_t rt = r >> 5, ln = r & 31u;
            double acc = 0.0;
            for (uint32_t ct = 0; ct < n_ct; ++ct) {
                const uint8_t* sb = ep + (size_t(rt) * n_ct + ct) * sb_bytes;
                const uint8_t* nsb = (ct + 1u < n_ct) ? (sb + sb_bytes) : nullptr;
                uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
                uint32_t nw0 = nsb ? load_u32_le(nsb + ln * ((bw == 8u) ? 16u : 8u)) : 0u;
                if (bw == 8u) {
                    w0 = nsb ? 0u : 0u; // unused below; shift-register uses prev ct
                }
                const uint8_t* psb = (ct > 0u) ? (sb - sb_bytes) : nullptr;
                uint32_t prev_w = 0u;
                if (bw == 8u) {
                    prev_w = psb ? load_u32_le(psb + ln * 16u + 12u) : 0u;
                    w0 = load_u32_le(sb + ln * 16u + 0u);
                    w1 = load_u32_le(sb + ln * 16u + 4u);
                    w2 = load_u32_le(sb + ln * 16u + 8u);
                    w3 = load_u32_le(sb + ln * 16u + 12u);
                    for (uint32_t t = 0; t < 16u; ++t) {
                        float v[4];
                        uint32_t sh = 32u + t * 8u - 8u;
                        decode_trellis4(read_be16_words(prev_w, w0, w1, w2, w3, sh), lut, v);
                        uint32_t xb = (ct << 6) + (t << 2);
                        for (uint32_t k = 0; k < 4u; ++k) acc += double(v[k]) * double(x[xb + k]);
                    }
                } else {
                    w0 = load_u32_le(sb + ln * 8u + 0u);
                    w1 = load_u32_le(sb + ln * 8u + 4u);
                    if (bw == 4u) {
                        prev_w = psb ? load_u32_le(psb + ln * 8u + 4u) : 0u;
                        w2 = 0u;
                    } else if (bw == 5u) {
                        uint32_t pp16 = psb ? (uint32_t(psb[256u + ln * 2u]) | (uint32_t(psb[256u + ln * 2u + 1u]) << 8)) : 0u;
                        prev_w = psb ? ((load_u32_le(psb + ln * 8u + 4u) << 16) | pp16) : 0u;
                        uint32_t p16 = uint32_t(sb[256u + ln * 2u]) | (uint32_t(sb[256u + ln * 2u + 1u]) << 8);
                        w2 = p16 << 16;
                    } else if (bw == 6u) {
                        prev_w = psb ? load_u32_le(psb + 256u + ln * 4u) : 0u;
                        w2 = load_u32_le(sb + 256u + ln * 4u);
                    } else {
                        uint32_t pp16 = psb ? (uint32_t(psb[384u + ln * 2u]) | (uint32_t(psb[384u + ln * 2u + 1u]) << 8)) : 0u;
                        prev_w = psb ? ((load_u32_le(psb + 256u + ln * 4u) << 16) | pp16) : 0u;
                        w2 = load_u32_le(sb + 256u + ln * 4u);
                        uint32_t p16 = uint32_t(sb[384u + ln * 2u]) | (uint32_t(sb[384u + ln * 2u + 1u]) << 8);
                        w3 = p16 << 16;
                    }
                    uint32_t shift_base = 32u + bw - 16u;
                    for (uint32_t t = 0; t < 16u; ++t) {
                        float v[4];
                        decode_trellis4(read_be16_words(prev_w, w0, w1, w2, w3, shift_base + t * bw), lut, v);
                        uint32_t xb = (ct << 6) + (t << 2);
                        for (uint32_t k = 0; k < 4u; ++k) acc += double(v[k]) * double(x[xb + k]);
                    }
                }
                (void)nsb; (void)nw0; (void)start_sh;
            }
            cpu[r] = float(acc * fp16_to_fp32(es[r]) * (1.0 / 32.0));
        }
        std::string label = "moe_vq_gemv_" + std::to_string(bw) + "b";
        all_ok &= report(label.c_str(), max_abs_diff(gpu, cpu), 1e-4f);
        vk.destroy_buffer(bpay);
        vk.destroy_buffer(bsc);
    }
    vk.destroy_pipeline(pipe);
    vk.destroy_buffer(by);
    vk.destroy_buffer(blut);
    vk.destroy_buffer(bx);
    return all_ok;
}

bool check_attn_q4_q5(VkContext& vk, VkDescriptorPool pool, const Fv51Weights& w) {
    bool ok = true;
    const uint32_t cols = 2304;
    std::vector<float> x(cols);
    for (uint32_t i = 0; i < cols; ++i) x[i] = std::cos(float(i) * 0.013f) * 0.1f;
    auto bx = vk.create_buffer(cols * 4, x.data());

    // Q4: L00.attn.q (3072 x 2304)
    {
        const uint32_t rows = 3072;
        const auto* p = w.find("L00.attn.q.pay");
        const auto* s = w.find("L00.attn.q.sc");
        auto bpay = vk.create_buffer(p->nbytes, w.tensor_bytes(*p));
        auto bsc = vk.create_buffer(s->nbytes, w.tensor_bytes(*s));
        auto by = vk.create_buffer(rows * 4, nullptr);
        auto pipe = vk.create_pipeline(std::string(NEUTRALINO_SPV_DIR) + "/attn_q4_gemv.comp.spv", 4, sizeof(AttnPC));
        auto ds = vk.allocate_and_bind(pool, pipe.desc_layout, { &bpay, &bsc, &bx, &by });
        AttnPC pc { rows, cols, 128 };
        auto cmd = vk.begin_one_shot();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (rows + 31) / 32, 1, 1);
        vk.end_one_shot_timed_ms(cmd);

        std::vector<float> gpu(rows), cpu(rows);
        std::memcpy(gpu.data(), by.mapped, rows * 4);
        const uint8_t* pb = w.tensor_bytes(*p);
        const auto* sb = reinterpret_cast<const uint16_t*>(w.tensor_bytes(*s));
        const uint32_t n_ct = cols >> 6;
        const uint32_t n_grp = cols >> 7;
        for (uint32_t r = 0; r < rows; ++r) {
            uint32_t rt = r >> 5, rl = r & 31u;
            double acc = 0.0;
            for (uint32_t ct = 0; ct < n_ct; ++ct) {
                double sc = double(fp16_to_fp32(sb[(size_t(rt) * n_grp + (ct >> 1)) * 32u + rl]));
                double ls = 0.0;
                for (uint32_t h = 0; h < 2u; ++h) {
                    const uint8_t* p_h = pb + (size_t(rt) * n_ct + ct) * 1024u + h * 512u + rl * 16u;
                    uint32_t col_h = (ct << 6) + (h << 5);
                    for (uint32_t bi = 0; bi < 16u; ++bi) {
                        uint8_t byte = p_h[bi];
                        ls += double(LLOYD4[byte & 0xFu]) * double(x[col_h + bi * 2u]);
                        ls += double(LLOYD4[byte >> 4])   * double(x[col_h + bi * 2u + 1u]);
                    }
                }
                acc += ls * sc;
            }
            cpu[r] = float(acc);
        }
        ok &= report("attn_q4_gemv(L00.q)", max_abs_diff(gpu, cpu), 1e-4f);
        vk.destroy_pipeline(pipe);
        vk.destroy_buffer(by); vk.destroy_buffer(bsc); vk.destroy_buffer(bpay);
    }

    // Q5: L06.attn.k (1024 x 2304, 1280B superblock, g=64)
    {
        const uint32_t rows = 1024;
        const auto* p = w.find("L06.attn.k.pay");
        const auto* s = w.find("L06.attn.k.sc");
        auto bpay = vk.create_buffer(p->nbytes, w.tensor_bytes(*p));
        auto bsc = vk.create_buffer(s->nbytes, w.tensor_bytes(*s));
        auto by = vk.create_buffer(rows * 4, nullptr);
        auto pipe = vk.create_pipeline(std::string(NEUTRALINO_SPV_DIR) + "/attn_q5_gemv.comp.spv", 4, sizeof(AttnPC));
        auto ds = vk.allocate_and_bind(pool, pipe.desc_layout, { &bpay, &bsc, &bx, &by });
        AttnPC pc { rows, cols, 64 };
        auto cmd = vk.begin_one_shot();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (rows + 31) / 32, 1, 1);
        vk.end_one_shot_timed_ms(cmd);

        std::vector<float> gpu(rows), cpu(rows);
        std::memcpy(gpu.data(), by.mapped, rows * 4);
        const uint8_t* pb = w.tensor_bytes(*p);
        const auto* sb = reinterpret_cast<const uint16_t*>(w.tensor_bytes(*s));
        const uint32_t n_ct = cols >> 6;
        for (uint32_t r = 0; r < rows; ++r) {
            uint32_t rt = r >> 5, rl = r & 31u;
            double acc = 0.0;
            for (uint32_t ct = 0; ct < n_ct; ++ct) {
                const uint8_t* sbp = pb + (size_t(rt) * n_ct + ct) * 1280u;
                double sc = double(fp16_to_fp32(sb[(size_t(rt) * n_ct + ct) * 32u + rl]));
                double ls = 0.0;
                for (uint32_t h = 0; h < 2u; ++h) {
                    const uint8_t* lo_p = sbp + h * 512u + rl * 16u;
                    const uint8_t* hi_p = sbp + 1024u + rl * 8u + h * 4u;
                    uint32_t col_h = (ct << 6) + (h << 5);
                    for (uint32_t wi = 0; wi < 32u; ++wi) {
                        uint32_t lo4 = (lo_p[wi >> 1] >> ((wi & 1u) * 4u)) & 0xFu;
                        uint32_t hi1 = (hi_p[wi >> 3] >> (wi & 7u)) & 1u;
                        ls += double(LLOYD5[lo4 | (hi1 << 4)]) * double(x[col_h + wi]);
                    }
                }
                acc += ls * sc;
            }
            cpu[r] = float(acc);
        }
        ok &= report("attn_q5_gemv(L06.k)", max_abs_diff(gpu, cpu), 1e-4f);
        vk.destroy_pipeline(pipe);
        vk.destroy_buffer(by); vk.destroy_buffer(bsc); vk.destroy_buffer(bpay);
    }

    vk.destroy_buffer(bx);
    return ok;
}

bool check_head_t2_q3(VkContext& vk, VkDescriptorPool pool, const Fv51Weights& w) {
    const uint32_t hidden = 2304, test_rows = 256;
    const auto* p = w.find("head.t2_pay");
    const auto* s = w.find("head.t2_sc");
    const auto* ip = w.find("head.inv_perm");
    const auto* lut = w.find("vocab_lut_i8");
    if (!p || !s || !ip || !lut) return false;

    std::vector<float> x(hidden);
    for (uint32_t i = 0; i < hidden; ++i) x[i] = std::sin(float(i) * 0.023f) * 0.1f;
    // Only upload enough superblocks for first test_rows (256 * 2304 = 589824 w = 144 sb * 1536B)
    uint32_t pay_bytes = 144u * 1536u;
    auto bpay = vk.create_buffer(pay_bytes, w.tensor_bytes(*p));
    auto bsc = vk.create_buffer(test_rows * 18 * 2, w.tensor_bytes(*s));
    auto blut = vk.create_buffer(4096, w.tensor_bytes(*lut));
    auto bip = vk.create_buffer(200058 * 4, w.tensor_bytes(*ip));
    auto bx = vk.create_buffer(hidden * 4, x.data());
    auto blogits = vk.create_buffer(200058 * 4, nullptr);
    auto pipe = vk.create_pipeline(std::string(NEUTRALINO_SPV_DIR) + "/lm_head_tiered.comp.spv", 6, sizeof(HeadPC));
    auto ds = vk.allocate_and_bind(pool, pipe.desc_layout, { &bpay, &bsc, &blut, &bip, &bx, &blogits });
    HeadPC pc { test_rows, hidden, 2, 0, 30.0f };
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
    const uint32_t n_ct = hidden >> 7;
    for (uint32_t r = 0; r < test_rows; ++r) {
        uint32_t rt = r >> 5, rl = r & 31u;
        double acc = 0.0;
        for (uint32_t ct = 0; ct < n_ct; ++ct) {
            const uint8_t* sbp = pb + (size_t(rt) * n_ct + ct) * 1536u;
            double sc = double(fp16_to_fp32(sb[(size_t(rt) * n_ct + ct) * 32u + rl]));
            double ls = 0.0;
            for (uint32_t h = 0; h < 2u; ++h) {
                const uint8_t* lo_p = sbp + h * 512u + rl * 16u;
                const uint8_t* hi_p = sbp + 1024u + rl * 16u + h * 8u;
                uint32_t col_h = (ct << 7) + (h << 6);
                for (uint32_t wi = 0; wi < 64u; ++wi) {
                    uint32_t lo2 = (lo_p[wi >> 2] >> ((wi & 3u) * 2u)) & 3u;
                    uint32_t hi1 = (hi_p[wi >> 3] >> (wi & 7u)) & 1u;
                    ls += double(LLOYD3[lo2 | (hi1 << 2)]) * double(x[col_h + wi]);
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
    return report("lm_head_tiered(t2_q3_sb)", max_e, 3e-4f);
}

bool check_embed_all_tiers(VkContext& vk, VkDescriptorPool pool, const Fv51Weights& w) {
    const uint32_t hidden = 2304;
    const auto* tier_t = w.find("embed.tier_of_tok");
    const auto* row_t = w.find("embed.row_of_tok");
    const auto* t0_t = w.find("embed.t0_w");
    const auto* q4_t = w.find("embed.q4_q");
    const auto* q4s_t = w.find("embed.q4_sc");
    const auto* q3_t = w.find("embed.q3_q");
    const auto* q3s_t = w.find("embed.q3_sc");
    const auto* tl_t = w.find("embed.tail_p");
    const auto* ta_t = w.find("embed.tail_al");
    const auto* vl_t = w.find("vocab_lut_i8");
    const uint8_t* tiers = w.tensor_bytes(*tier_t);
    const auto* rows = reinterpret_cast<const uint32_t*>(w.tensor_bytes(*row_t));

    // Find 1 token id for each tier 0, 1, 2, 3
    uint32_t sample_tok[4] = {0, 0, 0, 0};
    bool found[4] = {false, false, false, false};
    for (uint32_t i = 0; i < 200058; ++i) {
        uint8_t t = tiers[i];
        if (t < 4 && !found[t]) { sample_tok[t] = i; found[t] = true; }
    }

    auto bt = vk.create_buffer((tier_t->nbytes + 3) & ~size_t(3), tiers);
    auto br = vk.create_buffer(row_t->nbytes, rows);
    auto bt0 = vk.create_buffer(t0_t->nbytes, w.tensor_bytes(*t0_t));
    auto bq4 = vk.create_buffer(q4_t->nbytes, w.tensor_bytes(*q4_t));
    auto bq4s = vk.create_buffer(q4s_t->nbytes, w.tensor_bytes(*q4s_t));
    auto bq3 = vk.create_buffer(q3_t->nbytes, w.tensor_bytes(*q3_t));
    auto bq3s = vk.create_buffer(q3s_t->nbytes, w.tensor_bytes(*q3s_t));
    auto btl = vk.create_buffer(tl_t->nbytes, w.tensor_bytes(*tl_t));
    auto bta = vk.create_buffer(ta_t->nbytes, w.tensor_bytes(*ta_t));
    auto bvl = vk.create_buffer(vl_t->nbytes, w.tensor_bytes(*vl_t));
    auto by = vk.create_buffer(hidden * 4, nullptr);
    auto pipe = vk.create_pipeline(std::string(NEUTRALINO_SPV_DIR) + "/embed_tier_lookup.comp.spv", 11, sizeof(EmbPC));
    auto ds = vk.allocate_and_bind(pool, pipe.desc_layout, { &bt, &br, &bt0, &bq4, &bq4s, &bq3, &bq3s, &btl, &bta, &bvl, &by });

    bool ok = true;
    for (uint32_t t = 0; t < 4; ++t) {
        uint32_t tok = sample_tok[t];
        uint32_t r = rows[tok];
        EmbPC pc { tok, hidden };
        auto cmd = vk.begin_one_shot();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, 1, 1, 1);
        vk.end_one_shot_timed_ms(cmd);

        std::vector<float> gpu(hidden), cpu(hidden);
        std::memcpy(gpu.data(), by.mapped, hidden * 4);
        if (t == 3) {
            std::memcpy(cpu.data(), w.tensor_bytes(*t0_t) + size_t(r) * hidden * 4, hidden * 4);
        } else if (t == 0) {
            const uint8_t* p = w.tensor_bytes(*q4_t) + size_t(r) * 1152;
            const auto* s = reinterpret_cast<const uint16_t*>(w.tensor_bytes(*q4s_t)) + size_t(r) * 18;
            for (uint32_t i = 0; i < hidden; ++i) {
                uint32_t q = (i & 1u) ? (p[i >> 1] >> 4) : (p[i >> 1] & 0xFu);
                cpu[i] = LLOYD4[q] * fp16_to_fp32(s[i >> 7]);
            }
        } else if (t == 1) {
            const uint8_t* p = w.tensor_bytes(*q3_t) + size_t(r) * 864;
            const auto* s = reinterpret_cast<const uint16_t*>(w.tensor_bytes(*q3s_t)) + size_t(r) * 18;
            for (uint32_t i = 0; i < hidden; ++i) {
                uint32_t q = read_bits_le(p, uint64_t(i) * 3, 3);
                cpu[i] = LLOYD3[q] * fp16_to_fp32(s[i >> 7]);
            }
        } else {
            const uint8_t* p = w.tensor_bytes(*tl_t) + size_t(r) * 504;
            float al = fp16_to_fp32(reinterpret_cast<const uint16_t*>(w.tensor_bytes(*ta_t))[r]) * (1.0f / 32.0f);
            const auto* vl = reinterpret_cast<const int8_t*>(w.tensor_bytes(*vl_t));
            for (uint32_t v = 0; v < 576; ++v) {
                uint32_t sl = v / 144u, ti = v - sl * 144u;
                uint32_t sh = (999u + 7u * ti) % 1008u;
                uint32_t by = sh >> 3, bi = sh & 7u;
                const uint8_t* sp = p + sl * 126u;
                uint32_t w3 = (uint32_t(sp[by]) << 16) | (uint32_t(sp[(by + 1u) % 126u]) << 8) | uint32_t(sp[(by + 2u) % 126u]);
                float dv[4];
                decode_trellis4(uint16_t((w3 >> (8u - bi)) & 0xFFFFu), vl, dv);
                for (uint32_t k = 0; k < 4; ++k) cpu[v * 4 + k] = dv[k] * al;
            }
        }
        std::string lbl = "embed_tier_" + std::to_string(t) + "(tok=" + std::to_string(tok) + ")";
        ok &= report(lbl.c_str(), max_abs_diff(gpu, cpu), 1e-5f);
    }

    vk.destroy_pipeline(pipe);
    vk.destroy_buffer(by); vk.destroy_buffer(bvl); vk.destroy_buffer(bta); vk.destroy_buffer(btl);
    vk.destroy_buffer(bq3s); vk.destroy_buffer(bq3); vk.destroy_buffer(bq4s); vk.destroy_buffer(bq4);
    vk.destroy_buffer(bt0); vk.destroy_buffer(br); vk.destroy_buffer(bt);
    return ok;
}

} // namespace

bool check_head_t3_trellis(VkContext& vk, VkDescriptorPool pool, const Fv51Weights& w) {
    const uint32_t hidden = 2304, test_rows = 256, n_ct = hidden >> 6;
    const auto* p = w.find("head.t3_pay");
    const auto* s = w.find("head.t3_al");
    const auto* ip = w.find("head.inv_perm");
    const auto* lut = w.find("vocab_lut_i8");
    if (!p || !s || !ip || !lut) return false;
    std::vector<float> x(hidden);
    for (uint32_t i = 0; i < hidden; ++i) x[i] = std::cos(float(i) * 0.019f) * 0.1f;
    size_t pay_bytes = size_t(test_rows >> 5) * n_ct * 512u;
    auto bpay = vk.create_buffer(pay_bytes, w.tensor_bytes(*p));
    auto bsc = vk.create_buffer(test_rows * 2, w.tensor_bytes(*s));
    auto blut = vk.create_buffer(4096, w.tensor_bytes(*lut));
    auto bip = vk.create_buffer(200058 * 4, w.tensor_bytes(*ip));
    auto bx = vk.create_buffer(hidden * 4, x.data());
    auto blogits = vk.create_buffer(200058 * 4, nullptr);
    auto pipe = vk.create_pipeline(std::string(NEUTRALINO_SPV_DIR) + "/lm_head_tiered.comp.spv", 6, sizeof(HeadPC));
    auto ds = vk.allocate_and_bind(pool, pipe.desc_layout, { &bpay, &bsc, &blut, &bip, &bx, &blogits });
    HeadPC pc { test_rows, hidden, 3, 98304u, 30.0f };
    auto cmd = vk.begin_one_shot();
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, (test_rows + 255) / 256, 1, 1);
    vk.end_one_shot_timed_ms(cmd);

    const uint8_t* pb = w.tensor_bytes(*p);
    const auto* sb = reinterpret_cast<const uint16_t*>(w.tensor_bytes(*s));
    const auto* invp = reinterpret_cast<const uint32_t*>(w.tensor_bytes(*ip));
    const auto* vl = reinterpret_cast<const int8_t*>(w.tensor_bytes(*lut));
    const auto* lg = reinterpret_cast<const float*>(blogits.mapped);
    float max_e = 0.0f;
    for (uint32_t r = 0; r < test_rows; ++r) {
        uint32_t rt = r >> 5, ln = r & 31u;
        double acc = 0.0;
        for (uint32_t ct = 0; ct < n_ct; ++ct) {
            const uint8_t* base = pb + (size_t(rt) * n_ct + ct) * 512u + ln * 16u;
            uint32_t prev_w = (ct > 0u) ? load_u32_le(base - 512u + 12u) : 0u;
            uint32_t w0 = load_u32_le(base), w1 = load_u32_le(base + 4), w2 = load_u32_le(base + 8), w3 = load_u32_le(base + 12);
            for (uint32_t t = 0; t < 16u; ++t) {
                float dv[4];
                decode_trellis4(read_be16_words(prev_w, w0, w1, w2, w3, 32u + t * 8u - 8u), vl, dv);
                for (uint32_t k = 0; k < 4u; ++k) acc += double(dv[k]) * double(x[(ct << 6) + (t << 2) + k]);
            }
        }
        float cpu = std::tanh(float(acc * fp16_to_fp32(sb[r]) * (1.0 / 32.0)) / 30.0f) * 30.0f;
        max_e = std::max(max_e, std::fabs(lg[invp[98304u + r]] - cpu));
    }
    vk.destroy_pipeline(pipe);
    vk.destroy_buffer(blogits); vk.destroy_buffer(bx); vk.destroy_buffer(bip);
    vk.destroy_buffer(blut); vk.destroy_buffer(bsc); vk.destroy_buffer(bpay);
    return report("lm_head_tiered(t3_trellis)", max_e, 2e-3f);
}

bool verify_all_shaders(VkContext& vk, const Fv51Weights& weights) {
    auto pool = vk.create_descriptor_pool(16, 64);
    bool ok = true;
    ok &= check_moe_all_bits(vk, pool, weights);
    ok &= check_attn_q4_q5(vk, pool, weights);
    ok &= check_head_t2_q3(vk, pool, weights);
    ok &= check_head_t3_trellis(vk, pool, weights);
    ok &= check_embed_all_tiers(vk, pool, weights);
    ok &= verify_extra_shaders(vk, weights);
    vkDestroyDescriptorPool(vk.device(), pool, nullptr);
    std::cout << "[VERIFY] SUMMARY: " << (ok ? "ALL PASSED" : "SOME FAILED") << "\n";
    return ok;
}

} // namespace neutralino
