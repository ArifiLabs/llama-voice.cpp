#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifdef LLAMA_VOICE_USE_VULKAN
#include "ggml-vulkan.h"
#endif
#ifdef LLAMA_VOICE_USE_METAL
#include "ggml-metal.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

struct DiffStats {
    float max_abs = 0.0f;
    float rmse    = 0.0f;
    float snr_db  = 0.0f;
};

DiffStats compare_arrays(const std::vector<float> & a, const std::vector<float> & b) {
    DiffStats s{};
    if (a.size() != b.size()) {
        std::fprintf(stderr, "Size mismatch: %zu vs %zu\n", a.size(), b.size());
        std::exit(EXIT_FAILURE);
    }
    double sum_sq = 0.0;
    double sig_sq = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > s.max_abs) {
            s.max_abs = d;
        }
        sum_sq += static_cast<double>(d) * static_cast<double>(d);
        sig_sq += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    }
    s.rmse = a.empty() ? 0.0f : static_cast<float>(std::sqrt(sum_sq / static_cast<double>(a.size())));
    if (sum_sq == 0.0) {
        s.snr_db = 999.0f;
    } else if (sig_sq == 0.0) {
        s.snr_db = -999.0f;
    } else {
        s.snr_db = static_cast<float>(10.0 * std::log10(sig_sq / sum_sq));
    }
    return s;
}

std::vector<float> make_random_f32(size_t n, uint32_t seed, float lo = -0.5f, float hi = 0.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> out(n);
    for (float & v : out) {
        v = dist(rng);
    }
    return out;
}

struct GraphRunner {
    ggml_backend_t backend = nullptr;

    std::vector<float> run(
        const std::function<ggml_tensor *(ggml_context *, ggml_context *, std::vector<std::pair<ggml_tensor *, std::vector<uint8_t>>> &)> & build_fn,
        double * elapsed_ms = nullptr) {
        const size_t in_ctx_size = ggml_tensor_overhead() * 32;
        std::vector<uint8_t> in_buf(in_ctx_size);
        ggml_context * ctx_in = ggml_init({in_ctx_size, in_buf.data(), true});

        const size_t gf_ctx_size = ggml_tensor_overhead() * 128 + ggml_graph_overhead();
        std::vector<uint8_t> gf_buf(gf_ctx_size);
        ggml_context * ctx_gf = ggml_init({gf_ctx_size, gf_buf.data(), true});

        std::vector<std::pair<ggml_tensor *, std::vector<uint8_t>>> inputs;
        ggml_tensor * out = build_fn(ctx_in, ctx_gf, inputs);
        ggml_set_output(out);

        ggml_backend_buffer_t in_b = ggml_backend_alloc_ctx_tensors(ctx_in, backend);
        if (!in_b) {
            std::fprintf(stderr, "FAIL: ggml_backend_alloc_ctx_tensors failed on %s\n", ggml_backend_name(backend));
            std::exit(EXIT_FAILURE);
        }
        for (auto & [t, bytes] : inputs) {
            ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
        }

        ggml_cgraph * gf = ggml_new_graph(ctx_gf);
        ggml_build_forward_expand(gf, out);

        ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!ggml_gallocr_alloc_graph(allocr, gf)) {
            std::fprintf(stderr, "FAIL: ggml_gallocr_alloc_graph failed on %s\n", ggml_backend_name(backend));
            std::exit(EXIT_FAILURE);
        }

        // Warmup once so lazy Vulkan shader compilation does not pollute steady-state timing
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "FAIL: warmup ggml_backend_graph_compute failed on %s\n", ggml_backend_name(backend));
            std::exit(EXIT_FAILURE);
        }
        ggml_backend_synchronize(backend);

        const auto t0 = std::chrono::steady_clock::now();
        const ggml_status st = ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);
        const auto t1 = std::chrono::steady_clock::now();
        if (st != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "FAIL: ggml_backend_graph_compute returned %d on %s\n", static_cast<int>(st), ggml_backend_name(backend));
            std::exit(EXIT_FAILURE);
        }
        if (elapsed_ms) {
            *elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }

        std::vector<float> result(ggml_nelements(out));
        ggml_backend_tensor_get(out, result.data(), 0, result.size() * sizeof(float));

        ggml_gallocr_free(allocr);
        ggml_backend_buffer_free(in_b);
        ggml_free(ctx_gf);
        ggml_free(ctx_in);
        return result;
    }
};

template <typename T>
std::vector<uint8_t> to_bytes(const std::vector<T> & v) {
    std::vector<uint8_t> b(v.size() * sizeof(T));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

std::vector<uint8_t> f32_to_f16_bytes(const std::vector<float> & v) {
    std::vector<ggml_fp16_t> h(v.size());
    ggml_fp32_to_fp16_row(v.data(), h.data(), static_cast<int64_t>(v.size()));
    return to_bytes(h);
}

bool check_test(const char * name, const std::vector<float> & ref, const std::vector<float> & cand, float tol_max_abs, float min_snr_db, double vk_ms, double cpu_ms) {
    const auto d = compare_arrays(ref, cand);
    const bool ok = std::isfinite(d.max_abs) && d.max_abs <= tol_max_abs && d.snr_db >= min_snr_db;
    std::printf(
        "  [%s] %-36s max_abs=%.3e rmse=%.3e snr=%6.1fdB | vk=%6.3f ms cpu=%6.3f ms\n",
        ok ? "PASS" : "FAIL", name, d.max_abs, d.rmse, d.snr_db, vk_ms, cpu_ms);
    return ok;
}

} // namespace

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 8);

#if !defined(LLAMA_VOICE_USE_VULKAN) && !defined(LLAMA_VOICE_USE_METAL)
    std::printf("SKIP: test_ggml_vulkan (built without Vulkan or Metal)\n");
    ggml_backend_free(cpu);
    return EXIT_SUCCESS;
#else
    ggml_backend_t vk = nullptr;
#ifdef LLAMA_VOICE_USE_VULKAN
    int dev_count = 0;
    try {
        dev_count = ggml_backend_vk_reg() ? ggml_backend_vk_get_device_count() : 0;
    } catch (...) {
        dev_count = 0;
    }
    if (dev_count > 0) {
        char desc[256] = {};
        ggml_backend_vk_get_device_description(0, desc, sizeof(desc));
        size_t mem_free = 0, mem_total = 0;
        ggml_backend_vk_get_device_memory(0, &mem_free, &mem_total);
        std::printf("Vulkan0: %s (free %.1f MiB / total %.1f MiB, devices=%d)\n",
                    desc,
                    static_cast<double>(mem_free) / (1024.0 * 1024.0),
                    static_cast<double>(mem_total) / (1024.0 * 1024.0),
                    dev_count);
        vk = ggml_backend_vk_init(0);
    }
#elif defined(LLAMA_VOICE_USE_METAL)
    vk = ggml_backend_metal_init();
    if (vk && !ggml_backend_metal_supports_family(vk, 7)) {
        std::printf("SKIP: test_ggml_vulkan (Metal device lacks Apple7/simdgroup_matrix — paravirtual VM)\n");
        ggml_backend_free(vk);
        vk = nullptr;
    }
    if (vk) {
        std::printf("Metal0: %s\n", ggml_backend_name(vk));
    }
#endif
    if (!vk) {
        if (std::getenv("LLAMA_VOICE_REQUIRE_VULKAN")) {
            std::fprintf(stderr, "FAIL: no GPU backend available\n");
            ggml_backend_free(cpu);
            return EXIT_FAILURE;
        }
        std::printf("SKIP: test_ggml_vulkan (no GPU device available in this environment)\n");
        ggml_backend_free(cpu);
        return EXIT_SUCCESS;
    }

    GraphRunner run_cpu{cpu};
    GraphRunner run_vk{vk};
    bool all_ok = true;

    // 1. Qwen3-24L FFN MUL_MAT: [2048, 1024] x [1024, 108] (F16 weights x F32 activations)
    {
        constexpr int64_t K = 1024, M = 2048, N = 108;
        auto w_f32 = make_random_f32(K * M, 101, -0.25f, 0.25f);
        auto x_f32 = make_random_f32(K * N, 102, -0.5f, 0.5f);
        auto w_f16 = f32_to_f16_bytes(w_f32);
        auto x_b   = to_bytes(x_f32);

        auto build = [&](ggml_context * ctx_in, ggml_context * ctx, auto & ins) {
            auto * w = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F16, K, M);
            auto * x = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, K, N);
            ins.push_back({w, w_f16});
            ins.push_back({x, x_b});
            return ggml_mul_mat(ctx, w, x);
        };
        double t_cpu = 0, t_vk = 0;
        auto ref  = run_cpu.run(build, &t_cpu);
        auto cand = run_vk.run(build, &t_vk);
        all_ok &= check_test("MUL_MAT (Qwen3 FFN F16xF32)", ref, cand, 6e-2f, 48.0f, t_vk, t_cpu);
    }

    // 2. Qwen3 QK-Norm + NeoX RoPE (head_dim=128, n_heads=12, seq=108, theta=1e6)
    {
        constexpr int64_t D = 128, H = 12, S = 108;
        auto q_f32 = make_random_f32(D * H * S, 201, -1.0f, 1.0f);
        auto w_f32 = make_random_f32(D, 202, 0.5f, 1.5f);
        std::vector<int32_t> pos(S);
        for (int64_t i = 0; i < S; ++i) pos[i] = static_cast<int32_t>(231 + i);

        auto build = [&](ggml_context * ctx_in, ggml_context * ctx, auto & ins) {
            auto * q   = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, D, H, S);
            auto * w   = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, D);
            auto * p   = ggml_new_tensor_1d(ctx_in, GGML_TYPE_I32, S);
            ins.push_back({q, to_bytes(q_f32)});
            ins.push_back({w, to_bytes(w_f32)});
            ins.push_back({p, to_bytes(pos)});
            auto * norm = ggml_mul(ctx, ggml_rms_norm(ctx, q, 1e-6f), w);
            return ggml_rope_ext(ctx, norm, p, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, 1000000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        };
        double t_cpu = 0, t_vk = 0;
        auto ref  = run_cpu.run(build, &t_cpu);
        auto cand = run_vk.run(build, &t_vk);
        all_ok &= check_test("RMS_NORM + ROPE_EXT (Qwen3 NEOX)", ref, cand, 1e-4f, 90.0f, t_vk, t_cpu);
    }

    // 3. Non-causal GQA 2:1 FLASH_ATTN_EXT with Reverb polish attention bias mask
    {
        constexpr int64_t D = 128, Hq = 12, Hkv = 6, Nq = 128, Nkv = 320;
        auto q_f32 = make_random_f32(D * Nq * Hq, 301, -0.5f, 0.5f);
        auto k_f32 = make_random_f32(D * Nkv * Hkv, 302, -0.5f, 0.5f);
        auto v_f32 = make_random_f32(D * Nkv * Hkv, 303, -0.5f, 0.5f);
        std::vector<float> mask_f32(Nkv * Nq, 0.0f);
        for (int64_t r = 0; r < Nq; ++r) {
            for (int64_t c = 40; c < 232; ++c) {
                mask_f32[r * Nkv + c] = 0.8f; // polish_bias over reference frames
            }
        }
        auto q_b    = to_bytes(q_f32);
        auto k_f16  = f32_to_f16_bytes(k_f32);
        auto v_f16  = f32_to_f16_bytes(v_f32);
        auto m_f16  = f32_to_f16_bytes(mask_f32);

        auto build = [&](ggml_context * ctx_in, ggml_context * ctx, auto & ins) {
            auto * q = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, D, Nq, Hq, 1);
            auto * k = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F16, D, Nkv, Hkv, 1);
            auto * v = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F16, D, Nkv, Hkv, 1);
            auto * m = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F16, Nkv, Nq, 1, 1);
            ins.push_back({q, q_b});
            ins.push_back({k, k_f16});
            ins.push_back({v, v_f16});
            ins.push_back({m, m_f16});
            const float scale = 1.0f / std::sqrt(static_cast<float>(D));
            return ggml_flash_attn_ext(ctx, q, k, v, m, scale, 0.0f, 0.0f);
        };
        double t_cpu = 0, t_vk = 0;
        auto ref  = run_cpu.run(build, &t_cpu);
        auto cand = run_vk.run(build, &t_vk);
        all_ok &= check_test("FLASH_ATTN_EXT (GQA 2:1 + bias)", ref, cand, 2e-3f, 52.0f, t_vk, t_cpu);
    }

    // 4. Higgs DAC Dilated Conv1d (K=7, C=64, d=3, p=9, L=256) using F32 im2col + mul_mat
    {
        constexpr int64_t K = 7, IC = 64, OC = 64, L = 256;
        constexpr int S = 1, D = 3, P = 9;
        auto w_f32 = make_random_f32(K * IC * OC, 401, -0.2f, 0.2f);
        auto x_f32 = make_random_f32(L * IC, 402, -0.5f, 0.5f);
        auto w_b   = to_bytes(w_f32);
        auto x_b   = to_bytes(x_f32);

        auto build = [&](ggml_context * ctx_in, ggml_context * ctx, auto & ins) {
            auto * w = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, K, IC, OC);
            auto * x = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, L, IC, 1);
            ins.push_back({w, w_b});
            ins.push_back({x, x_b});
            auto * im2col = ggml_im2col(ctx, w, x, S, 0, P, 0, D, 0, false, GGML_TYPE_F32);
            auto * mm = ggml_mul_mat(ctx,
                ggml_reshape_2d(ctx, w, K * IC, OC),
                ggml_reshape_2d(ctx, im2col, im2col->ne[0], im2col->ne[1] * im2col->ne[2]));
            // mm is [OC, L] -> transpose to [L, OC]
            return ggml_cont(ctx, ggml_transpose(ctx, mm));
        };
        double t_cpu = 0, t_vk = 0;
        auto ref  = run_cpu.run(build, &t_cpu);
        auto cand = run_vk.run(build, &t_vk);
        all_ok &= check_test("CONV_1D (Higgs DAC dilated F32)", ref, cand, 2e-3f, 65.0f, t_vk, t_cpu);
    }

    // 5. Higgs DAC Upsample: MUL_MAT + COL2IM_1D vs direct CONV_TRANSPOSE_1D (C_in=128, C_out=64, K=4, s=2, p=1)
    {
        constexpr int64_t IC = 128, OC = 64, K = 4, L = 256;
        constexpr int S = 2, P = 1;
        auto w_ct  = make_random_f32(K * OC * IC, 501, -0.2f, 0.2f); // [K, OC, IC]
        auto x_f32 = make_random_f32(L * IC, 502, -0.5f, 0.5f);      // [L, IC]

        // Pre-pack w_ct [K, OC, IC] -> w_gemm [IC, K*OC] where row (oc*K + k) holds ic=0..IC-1
        std::vector<float> w_gemm(IC * K * OC);
        for (int64_t ic = 0; ic < IC; ++ic) {
            for (int64_t oc = 0; oc < OC; ++oc) {
                for (int64_t k = 0; k < K; ++k) {
                    const float val = w_ct[k + oc * K + ic * (K * OC)];
                    w_gemm[ic + (oc * K + k) * IC] = val;
                }
            }
        }
        auto w_ct_b   = to_bytes(w_ct);
        auto w_gemm_b = to_bytes(w_gemm);
        auto x_b      = to_bytes(x_f32);

        // Reference via ggml_conv_transpose_1d (p=0) + crop [P : P + L*S]
        auto build_ct = [&](ggml_context * ctx_in, ggml_context * ctx, auto & ins) {
            auto * w = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, K, OC, IC);
            auto * x = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, L, IC);
            ins.push_back({w, w_ct_b});
            ins.push_back({x, x_b});
            auto * y = ggml_conv_transpose_1d(ctx, w, x, S, 0, 1);
            return ggml_cont(ctx, ggml_view_2d(ctx, y, L * S, OC, y->nb[1], P * sizeof(float)));
        };

        // Fast GEMM + COL2IM_1D path
        auto build_col2im = [&](ggml_context * ctx_in, ggml_context * ctx, auto & ins) {
            auto * w = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, IC, K * OC);
            auto * x = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, L, IC);
            ins.push_back({w, w_gemm_b});
            ins.push_back({x, x_b});
            auto * xt  = ggml_cont(ctx, ggml_transpose(ctx, x)); // [IC, L]
            auto * col = ggml_mul_mat(ctx, w, xt);               // [K*OC, L]
            return ggml_col2im_1d(ctx, col, S, OC, P);           // [L*S, OC]
        };

        double t_ct_cpu = 0, t_ct_vk = 0, t_c2i_cpu = 0, t_c2i_vk = 0;
        auto ref_ct   = run_cpu.run(build_ct, &t_ct_cpu);
        auto vk_ct    = run_vk.run(build_ct, &t_ct_vk);
        auto cpu_c2i  = run_cpu.run(build_col2im, &t_c2i_cpu);
        auto vk_c2i   = run_vk.run(build_col2im, &t_c2i_vk);

        all_ok &= check_test("CONV_TRANSPOSE_1D (Vulkan vs CPU)", ref_ct, vk_ct, 1e-4f, 110.0f, t_ct_vk, t_ct_cpu);
        all_ok &= check_test("GEMM+COL2IM_1D (Vulkan vs CT ref)", ref_ct, vk_c2i, 2e-3f, 65.0f, t_c2i_vk, t_c2i_cpu);
        all_ok &= check_test("GEMM+COL2IM_1D (CPU vs CT ref)", ref_ct, cpu_c2i, 1e-4f, 110.0f, t_c2i_cpu, t_ct_cpu);
    }

    // 6. Higgs DAC Snake1D: y = x + (1/alpha) * sin(alpha * x)^2
    {
        constexpr int64_t C = 64, L = 1024;
        auto x_f32     = make_random_f32(L * C, 601, -2.0f, 2.0f);
        auto alpha_f32 = make_random_f32(C, 602, 0.25f, 3.0f);
        std::vector<float> inv_alpha_f32(C);
        for (int64_t c = 0; c < C; ++c) inv_alpha_f32[c] = 1.0f / (alpha_f32[c] + 1e-9f);

        std::vector<float> scalar_ref(L * C);
        for (int64_t c = 0; c < C; ++c) {
            const float a = alpha_f32[c];
            const float inv_a = inv_alpha_f32[c];
            for (int64_t i = 0; i < L; ++i) {
                const float v = x_f32[c * L + i];
                const float s = std::sin(a * v);
                scalar_ref[c * L + i] = v + inv_a * s * s;
            }
        }

        auto x_b  = to_bytes(x_f32);
        auto a_b  = to_bytes(alpha_f32);
        auto ia_b = to_bytes(inv_alpha_f32);
        auto build = [&](ggml_context * ctx_in, ggml_context * ctx, auto & ins) {
            auto * x  = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, L, C);
            auto * a  = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 1, C);
            auto * ia = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 1, C);
            ins.push_back({x, x_b});
            ins.push_back({a, a_b});
            ins.push_back({ia, ia_b});
            auto * ax  = ggml_mul(ctx, x, a);
            auto * s2  = ggml_sqr(ctx, ggml_sin(ctx, ax));
            return ggml_add(ctx, x, ggml_mul(ctx, s2, ia));
        };
        double t_cpu = 0, t_vk = 0;
        auto cpu_out = run_cpu.run(build, &t_cpu);
        auto vk_out  = run_vk.run(build, &t_vk);
        all_ok &= check_test("Snake1D (Vulkan vs scalar FP32)", scalar_ref, vk_out, 1e-5f, 120.0f, t_vk, t_cpu);
        all_ok &= check_test("Snake1D (CPU vs scalar FP32)", scalar_ref, cpu_out, 1e-5f, 120.0f, t_cpu, t_cpu);
    }

    ggml_backend_free(vk);
    ggml_backend_free(cpu);

    if (!all_ok) {
        std::fprintf(stderr, "FAIL: one or more ggml-vulkan parity checks failed\n");
        return EXIT_FAILURE;
    }
    std::printf("PASS: test_ggml_vulkan (all Phase 1 primitives verified on Vulkan0)\n");
    return EXIT_SUCCESS;
#endif
}
