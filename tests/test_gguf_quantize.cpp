#include "llama_voice/gguf_quantize.hpp"

#include <ggml.h>
#include <gguf.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

static bool check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        return false;
    }
    return true;
}

static float cosine_sim(const std::vector<float> & a, const std::vector<float> & b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0f;
    return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb)));
}

static std::vector<float> read_tensor_as_f32(
    const std::string & path,
    const char *        name,
    ggml_type *         out_type = nullptr) {
    ggml_context * ctx = nullptr;
    gguf_init_params gp{true, &ctx};
    gguf_context * gctx = gguf_init_from_file(path.c_str(), gp);
    if (!gctx || !ctx) return {};
    const int64_t tid = gguf_find_tensor(gctx, name);
    ggml_tensor * t   = (tid >= 0) ? ggml_get_tensor(ctx, name) : nullptr;
    std::vector<float> out;
    if (t) {
        if (out_type) *out_type = t->type;
        const size_t nbytes = ggml_nbytes(t);
        const size_t off    = gguf_get_data_offset(gctx) + gguf_get_tensor_offset(gctx, tid);
        std::vector<uint8_t> raw(nbytes);
        std::ifstream fin(path, std::ios::binary);
        fin.seekg(static_cast<std::streamoff>(off));
        fin.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(nbytes));
        const int64_t nel = ggml_nelements(t);
        out.resize(static_cast<size_t>(nel));
        if (t->type == GGML_TYPE_F32) {
            std::memcpy(out.data(), raw.data(), nbytes);
        } else {
            const auto * traits = ggml_get_type_traits(t->type);
            if (traits && traits->to_float) {
                traits->to_float(raw.data(), out.data(), nel);
            }
        }
    }
    gguf_free(gctx);
    ggml_free(ctx);
    return out;
}

} // namespace

int main() {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "llama_voice_test_quantize";
    std::error_code ec;
    std::filesystem::create_directories(tmp_dir, ec);
    const std::string src_path = (tmp_dir / "synth_in.gguf").string();

    // Synthesize a minimal multi-tensor GGUF with:
    //  - blk.0.attn_q.weight [640, 128] F32 (divisible by 32, NOT 256 -> tests K-quant fallback!)
    //  - blk.0.ffn_up.weight [256, 128] F32 (divisible by 256 -> native K-quant!)
    //  - blk.0.attn_q.b      [128]      F32 (bias -> must remain F32 untouched!)
    //  - voice.demo          [256, 1, 32] F32 (3D voice table -> must compact to F16, never below F16!)
    const int64_t ne_q[2] = {640, 128};
    const int64_t ne_u[2] = {256, 128};
    const int64_t ne_b[1] = {128};
    const int64_t ne_v[3] = {256, 1, 32};

    std::vector<float> w_q(static_cast<size_t>(640 * 128));
    std::vector<float> w_u(static_cast<size_t>(256 * 128));
    std::vector<float> b_q(128);
    std::vector<float> v_d(static_cast<size_t>(256 * 32));
    for (size_t i = 0; i < w_q.size(); ++i) w_q[i] = std::sin(static_cast<float>(i) * 0.013f) * 0.5f;
    for (size_t i = 0; i < w_u.size(); ++i) w_u[i] = std::cos(static_cast<float>(i) * 0.017f) * 0.7f;
    for (size_t i = 0; i < b_q.size(); ++i) b_q[i] = static_cast<float>(i) * 0.01f - 0.5f;
    for (size_t i = 0; i < v_d.size(); ++i) v_d[i] = std::sin(static_cast<float>(i) * 0.029f) * 0.25f;

    {
        gguf_context * gctx = gguf_init_empty();
        gguf_set_val_str(gctx, "general.architecture", "test_quant_arch");
        gguf_set_val_u32(gctx, "test.sample_rate", 24000);

        ggml_context * ctx = ggml_init({ggml_tensor_overhead() * 16, nullptr, true});
        ggml_tensor * tq = ggml_new_tensor(ctx, GGML_TYPE_F32, 2, ne_q);
        ggml_set_name(tq, "blk.0.attn_q.weight"); tq->data = w_q.data();
        ggml_tensor * tu = ggml_new_tensor(ctx, GGML_TYPE_F32, 2, ne_u);
        ggml_set_name(tu, "blk.0.ffn_up.weight"); tu->data = w_u.data();
        ggml_tensor * tb = ggml_new_tensor(ctx, GGML_TYPE_F32, 1, ne_b);
        ggml_set_name(tb, "blk.0.attn_q.b"); tb->data = b_q.data();
        ggml_tensor * tv = ggml_new_tensor(ctx, GGML_TYPE_F32, 3, ne_v);
        ggml_set_name(tv, "voice.demo"); tv->data = v_d.data();

        gguf_add_tensor(gctx, tq);
        gguf_add_tensor(gctx, tu);
        gguf_add_tensor(gctx, tb);
        gguf_add_tensor(gctx, tv);
        if (!check(gguf_write_to_file(gctx, src_path.c_str(), false), "write synth_in.gguf")) {
            gguf_free(gctx); ggml_free(ctx);
            return EXIT_FAILURE;
        }
        gguf_free(gctx);
        ggml_free(ctx);
    }

    struct Case {
        const char * target;
        ggml_type    expect_q;
        ggml_type    expect_u;
        float        min_cos;
    };
    const Case cases[] = {
        {"q8_0", GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 0.9999f},
        {"q5_0", GGML_TYPE_Q5_0, GGML_TYPE_Q5_0, 0.9980f},
        {"q4_k", GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, 0.9920f}, // 640%256!=0 -> clean Q4_0 fallback; 256 -> Q4_K!
        {"f16",  GGML_TYPE_F16,  GGML_TYPE_F16,  0.9999f},
    };

    for (const auto & tc : cases) {
        const std::string out_path = (tmp_dir / (std::string("synth_") + tc.target + ".gguf")).string();
        llama_voice::GgufQuantizeOptions opts;
        opts.target_type = tc.target;
        const auto res = llama_voice::quantize_gguf_file(src_path, out_path, opts);
        if (!check(res.ok, res.error.c_str())) return EXIT_FAILURE;
        if (!check(res.quant_tensors == 3 && res.total_tensors == 4, "expected 3/4 tensors quantized")) return EXIT_FAILURE;
        if (!check(res.output_bytes < res.input_bytes, "quantized file must shrink")) return EXIT_FAILURE;

        ggml_type tq_tp = GGML_TYPE_COUNT, tu_tp = GGML_TYPE_COUNT, tb_tp = GGML_TYPE_COUNT, tv_tp = GGML_TYPE_COUNT;
        const auto dq = read_tensor_as_f32(out_path, "blk.0.attn_q.weight", &tq_tp);
        const auto du = read_tensor_as_f32(out_path, "blk.0.ffn_up.weight", &tu_tp);
        const auto db = read_tensor_as_f32(out_path, "blk.0.attn_q.b",      &tb_tp);
        const auto dv = read_tensor_as_f32(out_path, "voice.demo",          &tv_tp);

        const float cq = cosine_sim(w_q, dq);
        const float cu = cosine_sim(w_u, du);
        const float cb = cosine_sim(b_q, db);
        const float cv = cosine_sim(v_d, dv);
        std::printf("[PASS] quantize %-4s: %zu -> %zu B | types=(q:%s, u:%s, b:%s, v:%s) | cos=(%.5f, %.5f, %.5f, %.5f)\n",
                    tc.target, static_cast<size_t>(res.input_bytes), static_cast<size_t>(res.output_bytes),
                    ggml_type_name(tq_tp), ggml_type_name(tu_tp), ggml_type_name(tb_tp), ggml_type_name(tv_tp),
                    cq, cu, cb, cv);
        if (!check(tq_tp == tc.expect_q, "unexpected attn_q quant type")) return EXIT_FAILURE;
        if (!check(tu_tp == tc.expect_u, "unexpected ffn_up quant type")) return EXIT_FAILURE;
        if (!check(tb_tp == GGML_TYPE_F32, "bias must remain F32")) return EXIT_FAILURE;
        if (!check(tv_tp == GGML_TYPE_F16, "voice table must compact to F16")) return EXIT_FAILURE;
        if (!check(cq >= tc.min_cos && cu >= tc.min_cos, "dequant weight cosine below threshold")) return EXIT_FAILURE;
        if (!check(cb > 0.99999f && cv > 0.9999f, "bias/voice parity below threshold")) return EXIT_FAILURE;
    }

    // Verify mixed-precision CodePredictor override (e.g., Q5_0 Talker + Q4_K CodePredictor)
    {
        const std::string mix_in  = (tmp_dir / "mix_in.gguf").string();
        const std::string mix_out = (tmp_dir / "mix_out.gguf").string();
        gguf_context * gctx = gguf_init_empty();
        gguf_set_val_str(gctx, "general.architecture", "qwen3_tts");
        ggml_context * ctx = ggml_init({ggml_tensor_overhead() * 16, nullptr, true});
        ggml_tensor * tk = ggml_new_tensor(ctx, GGML_TYPE_F32, 2, ne_u);
        ggml_set_name(tk, "tk.l0.mlp.up_proj.weight"); tk->data = w_u.data();
        ggml_tensor * cp = ggml_new_tensor(ctx, GGML_TYPE_F32, 2, ne_u);
        ggml_set_name(cp, "cp.l0.mlp.up_proj.weight"); cp->data = w_u.data();
        ggml_tensor * hd = ggml_new_tensor(ctx, GGML_TYPE_F32, 2, ne_u);
        ggml_set_name(hd, "cp.lm_head.0.weight"); hd->data = w_u.data();
        gguf_add_tensor(gctx, tk);
        gguf_add_tensor(gctx, cp);
        gguf_add_tensor(gctx, hd);
        if (!check(gguf_write_to_file(gctx, mix_in.c_str(), false), "write mix_in.gguf")) {
            gguf_free(gctx); ggml_free(ctx); return EXIT_FAILURE;
        }
        gguf_free(gctx); ggml_free(ctx);

        llama_voice::GgufQuantizeOptions mopts;
        mopts.target_type    = "q5_0";
        mopts.cp_target_type = "q4_k";
        const auto mres = llama_voice::quantize_gguf_file(mix_in, mix_out, mopts);
        if (!check(mres.ok && mres.quant_tensors == 3, "mixed-precision quantize must succeed")) return EXIT_FAILURE;
        ggml_type tk_tp = GGML_TYPE_COUNT, cp_tp = GGML_TYPE_COUNT, hd_tp = GGML_TYPE_COUNT;
        const auto d_tk = read_tensor_as_f32(mix_out, "tk.l0.mlp.up_proj.weight", &tk_tp);
        const auto d_cp = read_tensor_as_f32(mix_out, "cp.l0.mlp.up_proj.weight", &cp_tp);
        const auto d_hd = read_tensor_as_f32(mix_out, "cp.lm_head.0.weight", &hd_tp);
        if (!check(tk_tp == GGML_TYPE_Q5_0, "Talker tensor must be Q5_0")) return EXIT_FAILURE;
        if (!check(cp_tp == GGML_TYPE_Q4_K && hd_tp == GGML_TYPE_Q4_K, "CodePredictor tensors must be Q4_K")) return EXIT_FAILURE;
        if (!check(cosine_sim(w_u, d_tk) >= 0.998f && cosine_sim(w_u, d_cp) >= 0.992f && cosine_sim(w_u, d_hd) >= 0.992f,
                   "mixed-precision cosine below threshold")) return EXIT_FAILURE;
        std::printf("[PASS] mixed-precision q5_0 + cp:q4_k -> types=(tk:%s, cp:%s, head:%s)\n",
                    ggml_type_name(tk_tp), ggml_type_name(cp_tp), ggml_type_name(hd_tp));
    }

    // Verify role-aware recipe overrides (attn/ffn/cp_attn/cp_ffn/head) and dec.rvq protection
    {
        const std::string rec_in  = (tmp_dir / "rec_in.gguf").string();
        const std::string rec_out = (tmp_dir / "rec_out.gguf").string();
        gguf_context * gctx = gguf_init_empty();
        gguf_set_val_str(gctx, "general.architecture", "breeze_tts");
        ggml_context * ctx = ggml_init({ggml_tensor_overhead() * 16, nullptr, true});
        auto add_t = [&](const char * nm) {
            ggml_tensor * t = ggml_new_tensor(ctx, GGML_TYPE_F32, 2, ne_u);
            ggml_set_name(t, nm); t->data = w_u.data();
            gguf_add_tensor(gctx, t);
        };
        add_t("bb.blk.0.q.w");
        add_t("bb.blk.0.gate.w");
        add_t("dd.blk.0.q.w");
        add_t("dd.blk.0.gate.w");
        add_t("dd.lm_head.0.w");
        add_t("dec.rvq.0");
        if (!check(gguf_write_to_file(gctx, rec_in.c_str(), false), "write rec_in.gguf")) {
            gguf_free(gctx); ggml_free(ctx); return EXIT_FAILURE;
        }
        gguf_free(gctx); ggml_free(ctx);

        llama_voice::GgufQuantizeOptions ropts;
        ropts.target_type = "q4_k";
        std::string rerr;
        if (!check(llama_voice::apply_quantize_recipe("attn=q5_0,cp_attn=q6_k,cp_ffn=iq4_xs,head=q8_0", ropts, &rerr),
                   rerr.c_str())) return EXIT_FAILURE;
        const auto rres = llama_voice::quantize_gguf_file(rec_in, rec_out, ropts);
        if (!check(rres.ok && rres.quant_tensors == 5 && rres.total_tensors == 6, "role recipe quantize count")) return EXIT_FAILURE;
        ggml_type tp_bq = GGML_TYPE_COUNT, tp_bg = GGML_TYPE_COUNT, tp_dq = GGML_TYPE_COUNT,
                  tp_dg = GGML_TYPE_COUNT, tp_hd = GGML_TYPE_COUNT, tp_rv = GGML_TYPE_COUNT;
        (void) read_tensor_as_f32(rec_out, "bb.blk.0.q.w",    &tp_bq);
        (void) read_tensor_as_f32(rec_out, "bb.blk.0.gate.w", &tp_bg);
        (void) read_tensor_as_f32(rec_out, "dd.blk.0.q.w",    &tp_dq);
        (void) read_tensor_as_f32(rec_out, "dd.blk.0.gate.w", &tp_dg);
        (void) read_tensor_as_f32(rec_out, "dd.lm_head.0.w",  &tp_hd);
        (void) read_tensor_as_f32(rec_out, "dec.rvq.0",       &tp_rv);
        if (!check(tp_bq == GGML_TYPE_Q5_0 && tp_bg == GGML_TYPE_Q4_K &&
                   tp_dq == GGML_TYPE_Q6_K && tp_dg == GGML_TYPE_IQ4_XS &&
                   tp_hd == GGML_TYPE_Q8_0 && tp_rv == GGML_TYPE_F32,
                   "role recipe tensor dtypes mismatch")) return EXIT_FAILURE;
        std::printf("[PASS] role recipe -> types=(bb_q:%s, bb_g:%s, dd_q:%s, dd_g:%s, head:%s, rvq:%s)\n",
                    ggml_type_name(tp_bq), ggml_type_name(tp_bg), ggml_type_name(tp_dq),
                    ggml_type_name(tp_dg), ggml_type_name(tp_hd), ggml_type_name(tp_rv));
    }

    // Verify invalid target returns clean error
    {
        llama_voice::GgufQuantizeOptions bad;
        bad.target_type = "bogus_q99";
        const auto r = llama_voice::quantize_gguf_file(src_path, (tmp_dir / "bad.gguf").string(), bad);
        if (!check(!r.ok && !r.error.empty(), "invalid quant type should fail cleanly")) return EXIT_FAILURE;
    }

    std::filesystem::remove_all(tmp_dir, ec);
    std::printf("PASS: test_gguf_quantize\n");
    return EXIT_SUCCESS;
}
