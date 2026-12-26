#include "engine_pipelines.hpp"
#include <cstdio>

namespace neutralino {

EnginePipelines load_engine_pipelines(VkContext& vk, const std::string& spv_dir) {
    auto path = [&](const char* name) { return spv_dir + "/" + name; };
    EnginePipelines p {};
    p.embed_tier_lookup   = vk.create_pipeline(path("embed_tier_lookup.comp.spv"),   11, sizeof(EmbedPC));
    p.rmsnorm             = vk.create_pipeline(path("rmsnorm.comp.spv"),              3, sizeof(RmsNormPC));
    p.hadamard_rot        = vk.create_pipeline(path("hadamard_rot.comp.spv"),         5, sizeof(HadamardPC));
    p.attn_q4_gemv        = vk.create_pipeline(path("attn_q4_gemv.comp.spv"),         4, sizeof(AttnGemvPC));
    p.attn_q5_gemv        = vk.create_pipeline(path("attn_q5_gemv.comp.spv"),         4, sizeof(AttnGemvPC));
    p.eora_add            = vk.create_pipeline(path("eora_add.comp.spv"),             5, sizeof(EoraPC));
    p.head_norm_clip      = vk.create_pipeline(path("head_norm_clip.comp.spv"),       3, sizeof(HeadNormPC));
    p.fp16_gemv           = vk.create_pipeline(path("fp16_gemv.comp.spv"),            4, sizeof(Fp16GemvPC));
    p.rel_bias_batch      = vk.create_pipeline(path("rel_bias_batch.comp.spv"),       3, sizeof(RelBiasPC));
    p.sconv_k4            = vk.create_pipeline(path("sconv_k4.comp.spv"),             5, sizeof(SconvPC));
    p.attention_swa_gqa    = vk.create_pipeline(path("attention_swa_gqa.comp.spv"),    6, sizeof(SwagqaPC));
    p.attention_swa_gqa_q8 = vk.create_pipeline(path("attention_swa_gqa_q8.comp.spv"), 8, sizeof(SwagqaQ8PC));
    p.attn_res_mix         = vk.create_pipeline(path("attn_res_mix.comp.spv"),         3, sizeof(AttnResPC));
    p.attn_res_norm        = vk.create_pipeline(path("attn_res_norm.comp.spv"),        5, sizeof(AttnResNormPC));
    p.sconv_norm_kv        = vk.create_pipeline(path("sconv_norm_kv.comp.spv"),        5, sizeof(SconvNormKvPC));
    p.sconv_norm_kv_q8     = vk.create_pipeline(path("sconv_norm_kv_q8.comp.spv"),     6, sizeof(SconvNormKvQ8PC));
    p.moe_route_topk8     = vk.create_pipeline(path("moe_route_topk8.comp.spv"),      6, sizeof(RouterPC));
    p.moe_vq_gemv         = vk.create_pipeline(path("moe_vq_gemv.comp.spv"),          5, sizeof(MoeVqPC));
    p.moe_vq_batched_gemv = vk.create_pipeline(path("moe_vq_batched_gemv.comp.spv"),  7, sizeof(MoeBatchPC));
    for (int i = 0; i < 5; ++i) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "moe_vq_r%d.comp.spv", 4 + i);
        p.moe_vq_r[i] = vk.create_pipeline(path(buf), 7, sizeof(MoeBatchPC));
    }
    p.moe_swiglu_softcap  = vk.create_pipeline(path("moe_swiglu_softcap.comp.spv"),   2, sizeof(SwigluPC));
    p.moe_weighted_sum    = vk.create_pipeline(path("moe_weighted_sum.comp.spv"),     3, sizeof(MoeSumPC));
    p.moe_sum_conv_res    = vk.create_pipeline(path("moe_sum_conv_res.comp.spv"),     5, sizeof(MoeSumPC));
    p.sconv_k4_res        = vk.create_pipeline(path("sconv_k4_res.comp.spv"),         4, sizeof(SconvResPC));
    p.vec_ops             = vk.create_pipeline(path("vec_ops.comp.spv"),              5, sizeof(VecOpsPC));
    p.lm_head_tiered      = vk.create_pipeline(path("lm_head_tiered.comp.spv"),       6, sizeof(LmHeadPC));
    p.lm_head_t12         = vk.create_pipeline(path("lm_head_t12.comp.spv"),          6, sizeof(LmHeadPC));
    p.copy_f32            = vk.create_pipeline(path("copy_f32.comp.spv"),             2, sizeof(CopyF32PC));
    p.quant_x_i8          = vk.create_pipeline(path("quant_x_i8.comp.spv"),           2, sizeof(QuantXi8PC));
    p.msg_gate_prep       = vk.create_pipeline(path("msg_gate_prep.comp.spv"),        3, sizeof(MsgPrepPC));
    p.msg_ar_prep         = vk.create_pipeline(path("msg_ar_prep.comp.spv"),          5, sizeof(MsgPrepPC));
    p.msg_gate_blend_norm = vk.create_pipeline(path("msg_gate_blend_norm.comp.spv"),  6, sizeof(MsgPrepPC));
    p.argmax_f32          = vk.create_pipeline(path("argmax_f32.comp.spv"),           2, sizeof(ArgmaxPC));
    return p;
}

void destroy_engine_pipelines(VkContext& vk, EnginePipelines& p) {
    vk.destroy_pipeline(p.embed_tier_lookup);
    vk.destroy_pipeline(p.rmsnorm);
    vk.destroy_pipeline(p.hadamard_rot);
    vk.destroy_pipeline(p.attn_q4_gemv);
    vk.destroy_pipeline(p.attn_q5_gemv);
    vk.destroy_pipeline(p.eora_add);
    vk.destroy_pipeline(p.head_norm_clip);
    vk.destroy_pipeline(p.fp16_gemv);
    vk.destroy_pipeline(p.rel_bias_batch);
    vk.destroy_pipeline(p.sconv_k4);
    vk.destroy_pipeline(p.attention_swa_gqa);
    vk.destroy_pipeline(p.attention_swa_gqa_q8);
    vk.destroy_pipeline(p.attn_res_mix);
    vk.destroy_pipeline(p.attn_res_norm);
    vk.destroy_pipeline(p.sconv_norm_kv);
    vk.destroy_pipeline(p.sconv_norm_kv_q8);
    vk.destroy_pipeline(p.moe_route_topk8);
    vk.destroy_pipeline(p.moe_vq_gemv);
    vk.destroy_pipeline(p.moe_vq_batched_gemv);
    for (int i = 0; i < 5; ++i) vk.destroy_pipeline(p.moe_vq_r[i]);
    vk.destroy_pipeline(p.moe_swiglu_softcap);
    vk.destroy_pipeline(p.moe_weighted_sum);
    vk.destroy_pipeline(p.moe_sum_conv_res);
    vk.destroy_pipeline(p.sconv_k4_res);
    vk.destroy_pipeline(p.vec_ops);
    vk.destroy_pipeline(p.lm_head_tiered);
    vk.destroy_pipeline(p.lm_head_t12);
    vk.destroy_pipeline(p.copy_f32);
    vk.destroy_pipeline(p.quant_x_i8);
    vk.destroy_pipeline(p.msg_gate_prep);
    vk.destroy_pipeline(p.msg_ar_prep);
    vk.destroy_pipeline(p.msg_gate_blend_norm);
    vk.destroy_pipeline(p.argmax_f32);
}

} // namespace neutralino
