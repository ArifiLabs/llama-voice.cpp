#include "llama_voice/srota_turn.hpp"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifdef LLAMA_VOICE_USE_VULKAN
#include "ggml-vulkan.h"
#endif
#ifdef LLAMA_VOICE_USE_CUDA
#include "ggml-cuda.h"
#endif
#ifdef LLAMA_VOICE_USE_METAL
#include "ggml-metal.h"
#endif
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace llama_voice {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline uint32_t get_u32_kv(const gguf_context * ctx, const char * key, uint32_t def) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0) return def;
    return gguf_get_val_u32(ctx, idx);
}

inline float get_f32_kv(const gguf_context * ctx, const char * key, float def) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0) return def;
    return gguf_get_val_f32(ctx, idx);
}

inline float sigmoid_f(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

inline ggml_tensor * layer_norm(ggml_context * ctx, ggml_tensor * x,
                                ggml_tensor * w, ggml_tensor * b, float eps = 1e-5f) {
    ggml_tensor * h = ggml_norm(ctx, x, eps);
    h = ggml_mul(ctx, h, w);
    return ggml_add(ctx, h, b);
}

inline ggml_tensor * linear_bias(ggml_context * ctx, ggml_tensor * x,
                                 ggml_tensor * w, ggml_tensor * b) {
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    return b ? ggml_add(ctx, y, b) : y;
}

struct EncLayerWeights {
    ggml_tensor * ln1_w = nullptr, * ln1_b = nullptr;
    ggml_tensor * qkv_w = nullptr, * qkv_b = nullptr;
    ggml_tensor * out_w = nullptr, * out_b = nullptr;
    ggml_tensor * ln2_w = nullptr, * ln2_b = nullptr;
    ggml_tensor * fc1_w = nullptr, * fc1_b = nullptr;
    ggml_tensor * fc2_w = nullptr, * fc2_b = nullptr;
};

struct FusLayerWeights {
    ggml_tensor * ln1_w  = nullptr, * ln1_b  = nullptr;
    ggml_tensor * qkv_w  = nullptr, * qkv_b  = nullptr;
    ggml_tensor * proj_w = nullptr, * proj_b = nullptr;
    ggml_tensor * ln2_w  = nullptr, * ln2_b  = nullptr;
    ggml_tensor * fc1_w  = nullptr, * fc1_b  = nullptr;
    ggml_tensor * fc2_w  = nullptr, * fc2_b  = nullptr;
};

} // namespace

struct SrotaTurnModel::StreamCache {
    const void * model_id   = nullptr;
    bool         use_va_hint = true;
    int          B_enc      = 0;

    // Incremental causal log-mel cache per channel (0 = user, 1 = agent)
    int                  mel_frames_done = 0;
    float                mel_run_max[2]  = {-std::numeric_limits<float>::infinity(),
                                            -std::numeric_limits<float>::infinity()};
    std::vector<float>   mel_chunks[2]; // chunk-padded [n_chunks_cap * n_mels * chunk_mel]

    // Immutable completed-chunk K/V caches (0 .. cached_chunks - 1 -> F_done = cached_chunks * 13 frames)
    int cached_chunks = 0;
    std::vector<std::vector<ggml_fp16_t>> enc_k; // [enc_layers], layout [enc_dh, F_done, enc_h, B_enc]
    std::vector<std::vector<ggml_fp16_t>> enc_v;
    std::vector<std::vector<ggml_fp16_t>> fus_k; // [fus_layers], layout [fus_dh, 2*F_done, fus_h]
    std::vector<std::vector<ggml_fp16_t>> fus_v;

    // Finalized frame outputs [0 .. F_done - 1]
    std::vector<float> user_eot, user_int, agent_eot, agent_int;

    void clear() {
        mel_frames_done = 0;
        mel_run_max[0]  = -std::numeric_limits<float>::infinity();
        mel_run_max[1]  = -std::numeric_limits<float>::infinity();
        mel_chunks[0].clear();
        mel_chunks[1].clear();
        cached_chunks = 0;
        enc_k.clear();
        enc_v.clear();
        fus_k.clear();
        fus_v.clear();
        user_eot.clear();
        user_int.clear();
        agent_eot.clear();
        agent_int.clear();
    }
};

struct SrotaTurnModel::Impl {
    SrotaTurnConfig     cfg;
    ggml_backend_t      backend       = nullptr;
    bool                owns_backend  = false;
    std::string         bname         = "none";
    ggml_context *      wctx          = nullptr;
    ggml_backend_buffer_t wbuf        = nullptr;
    ggml_gallocr_t      own_allocr    = nullptr;
    ggml_gallocr_t      shared_allocr = nullptr;
    size_t              wbytes        = 0;
    int                 cpu_threads   = 4;

    // Host mel front-end (exact 400 = 16 x 5 x 5 mixed-radix FFT + embedded Slaney filterbank)
    std::vector<float>  mel_filters; // [n_mels * 201]
    std::vector<int>    mel_lo;      // [n_mels] sparse non-zero start bin
    std::vector<int>    mel_hi;      // [n_mels] sparse non-zero end bin
    float               hann400[400]       = {};
    float               tw16_re[8]         = {};
    float               tw16_im[8]         = {};
    float               tw400_re[25][16]   = {};
    float               tw400_im[25][16]   = {};
    float               tw25_re[5][5]      = {};
    float               tw25_im[5][5]      = {};
    float               w5_re[5][5]        = {};
    float               w5_im[5][5]        = {};

    // Encoder tensors
    ggml_tensor * enc_pos_emb  = nullptr;
    ggml_tensor * conv2d1_w    = nullptr, * conv2d1_b = nullptr;
    ggml_tensor * conv2d2_w    = nullptr, * conv2d2_b = nullptr;
    ggml_tensor * conv2d3_w    = nullptr, * conv2d3_b = nullptr;
    ggml_tensor * enc_conv_out = nullptr;
    std::vector<EncLayerWeights> enc_layers;
    ggml_tensor * enc_ln_post_w = nullptr, * enc_ln_post_b = nullptr;
    ggml_tensor * enc_proj1_w   = nullptr, * enc_proj1_b   = nullptr;
    ggml_tensor * enc_proj2_w   = nullptr, * enc_proj2_b   = nullptr;

    // Fusion tensors
    ggml_tensor * fus_in_proj_w  = nullptr, * fus_in_proj_b  = nullptr;
    ggml_tensor * fus_in_norm_w  = nullptr, * fus_in_norm_b  = nullptr;
    ggml_tensor * fus_channel_emb = nullptr;
    ggml_tensor * fus_hint_proj_w = nullptr, * fus_hint_proj_b = nullptr;
    ggml_tensor * fus_hint_token  = nullptr;
    std::vector<FusLayerWeights> fus_layers;
    ggml_tensor * fus_norm_w     = nullptr, * fus_norm_b     = nullptr;
    ggml_tensor * fus_spk_w      = nullptr, * fus_spk_b      = nullptr;

    ~Impl() { reset(); }

    void reset() {
        if (own_allocr) {
            ggml_gallocr_free(own_allocr);
            own_allocr = nullptr;
        }
        if (wbuf) {
            ggml_backend_buffer_free(wbuf);
            wbuf = nullptr;
        }
        if (wctx) {
            ggml_free(wctx);
            wctx = nullptr;
        }
        if (backend && owns_backend) {
            ggml_backend_free(backend);
        }
        enc_layers.clear();
        fus_layers.clear();
        mel_filters.clear();
        mel_lo.clear();
        mel_hi.clear();
        backend      = nullptr;
        owns_backend = false;
        bname        = "none";
        wbytes       = 0;
    }

    ggml_gallocr_t active_allocr() {
        if (shared_allocr) return shared_allocr;
        if (!own_allocr) {
            own_allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        }
        return own_allocr;
    }

    void init_fft400() {
        for (int n = 0; n < 400; ++n) {
            hann400[n] = static_cast<float>(0.5 * (1.0 - std::cos(2.0 * kPi * n / 400.0)));
        }
        for (int k = 0; k < 8; ++k) {
            const double a = -2.0 * kPi * static_cast<double>(k) / 16.0;
            tw16_re[k] = static_cast<float>(std::cos(a));
            tw16_im[k] = static_cast<float>(std::sin(a));
        }
        for (int r = 0; r < 25; ++r) {
            for (int k1 = 0; k1 < 16; ++k1) {
                const double a = -2.0 * kPi * static_cast<double>(r * k1) / 400.0;
                tw400_re[r][k1] = static_cast<float>(std::cos(a));
                tw400_im[r][k1] = static_cast<float>(std::sin(a));
            }
        }
        for (int r = 0; r < 5; ++r) {
            for (int k = 0; k < 5; ++k) {
                const double a25 = -2.0 * kPi * static_cast<double>(r * k) / 25.0;
                tw25_re[r][k] = static_cast<float>(std::cos(a25));
                tw25_im[r][k] = static_cast<float>(std::sin(a25));
                const double a5  = -2.0 * kPi * static_cast<double>(r * k) / 5.0;
                w5_re[r][k]   = static_cast<float>(std::cos(a5));
                w5_im[r][k]   = static_cast<float>(std::sin(a5));
            }
        }
    }

    // Exact 400-point mixed-radix (16 x 5 x 5) FFT power spectrum [0..200]
    void fft400_mag2(const float * x, float * mag2) const {
        float u_re[25][16], u_im[25][16];
        static constexpr int bitrev16[16] = {0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};
        for (int n2 = 0; n2 < 25; ++n2) {
            float r[16], im[16];
            for (int j = 0; j < 16; ++j) {
                r[j]  = x[25 * bitrev16[j] + n2];
                im[j] = 0.0f;
            }
            for (int i = 0; i < 16; i += 2) {
                const float a = r[i], b = r[i + 1];
                r[i] = a + b; r[i + 1] = a - b;
            }
            for (int len = 4; len <= 16; len <<= 1) {
                const int half = len >> 1;
                const int step = 16 / len;
                for (int i = 0; i < 16; i += len) {
                    for (int j = 0; j < half; ++j) {
                        const float wr = tw16_re[j * step];
                        const float wi = tw16_im[j * step];
                        const float tr = wr * r[i + j + half] - wi * im[i + j + half];
                        const float ti = wr * im[i + j + half] + wi * r[i + j + half];
                        const float ur = r[i + j], ui = im[i + j];
                        r[i + j]        = ur + tr; im[i + j]        = ui + ti;
                        r[i + j + half] = ur - tr; im[i + j + half] = ui - ti;
                    }
                }
            }
            for (int k1 = 0; k1 < 16; ++k1) {
                const float wr = tw400_re[n2][k1], wi = tw400_im[n2][k1];
                u_re[n2][k1] = r[k1] * wr - im[k1] * wi;
                u_im[n2][k1] = r[k1] * wi + im[k1] * wr;
            }
        }
        for (int k1 = 0; k1 < 16; ++k1) {
            float t_re[5][5], t_im[5][5];
            for (int b = 0; b < 5; ++b) {
                for (int c = 0; c < 5; ++c) {
                    float sr = 0.0f, si = 0.0f;
                    for (int a = 0; a < 5; ++a) {
                        const float xr = u_re[5 * a + b][k1];
                        const float xi = u_im[5 * a + b][k1];
                        const float wr = w5_re[a][c], wi = w5_im[a][c];
                        sr += xr * wr - xi * wi;
                        si += xr * wi + xi * wr;
                    }
                    const float tr = tw25_re[b][c], ti = tw25_im[b][c];
                    t_re[b][c] = sr * tr - si * ti;
                    t_im[b][c] = sr * ti + si * tr;
                }
            }
            for (int c = 0; c < 5; ++c) {
                for (int d = 0; d < 5; ++d) {
                    const int bin = k1 + 16 * (c + 5 * d);
                    if (bin > 200) continue;
                    float sr = 0.0f, si = 0.0f;
                    for (int b = 0; b < 5; ++b) {
                        const float wr = w5_re[b][d], wi = w5_im[b][d];
                        sr += t_re[b][c] * wr - t_im[b][c] * wi;
                        si += t_re[b][c] * wi + t_im[b][c] * wr;
                    }
                    mag2[bin] = sr * sr + si * si;
                }
            }
        }
    }

    // Strictly causal left-aligned Whisper 128-bin log-mel matching srota_turn.encoder.LogMel(causal=True).
    // Supports BOTH full-buffer computation (from_mel=0) AND O(delta) incremental appends (from_mel>0)!
    // Uses sparse mel bounds [mel_lo, mel_hi) + multi-threaded frame FFTs (kill-switch: GGML_ARIFI_SROTA_FAST_MEL=0).
    void compute_causal_mel_range(
        std::span<const float> wav,
        int                    from_mel,
        int                    to_mel,
        float &                run_max,
        float *                dst) const {
        if (to_mel <= from_mel) return;
        const int n_mels    = static_cast<int>(cfg.num_mel_bins);
        const int chunk_mel = static_cast<int>(cfg.enc_frames_per_chunk * 8u); // 104
        const int n_samp    = static_cast<int>(wav.size());
        const int count     = to_mel - from_mel;

        const char * env_fm = std::getenv("GGML_ARIFI_SROTA_FAST_MEL");
        const bool fast_mel = !(env_fm && std::strcmp(env_fm, "0") == 0) &&
                              (mel_lo.size() == static_cast<size_t>(n_mels));

        // Phase 1: compute raw log10 mel spectra + per-frame max (embarrassingly parallel across frames!)
        std::vector<float> raw_logs(static_cast<size_t>(count) * static_cast<size_t>(n_mels));
        std::vector<float> fmax_arr(static_cast<size_t>(count), -std::numeric_limits<float>::infinity());

        auto worker = [&](int idx_b, int idx_e) {
            float frame[400];
            float mag2[201];
            for (int li = idx_b; li < idx_e; ++li) {
                const int m     = from_mel + li;
                const int start = m * 160 - 240;
                for (int k = 0; k < 400; ++k) {
                    const int idx = start + k;
                    const float s = (idx >= 0 && idx < n_samp) ? wav[static_cast<size_t>(idx)] : 0.0f;
                    frame[k] = s * hann400[k];
                }
                fft400_mag2(frame, mag2);

                float fmax = -std::numeric_limits<float>::infinity();
                float * out_row = raw_logs.data() + static_cast<size_t>(li) * static_cast<size_t>(n_mels);
                for (int f = 0; f < n_mels; ++f) {
                    const float * fb = mel_filters.data() + static_cast<size_t>(f) * 201u;
                    const int blo = fast_mel ? mel_lo[static_cast<size_t>(f)] : 0;
                    const int bhi = fast_mel ? mel_hi[static_cast<size_t>(f)] : 201;
                    float acc = 0.0f;
                    for (int b = blo; b < bhi; ++b) acc += fb[b] * mag2[b];
                    const float lv = std::log10(acc > 1e-10f ? acc : 1e-10f);
                    out_row[f] = lv;
                    if (lv > fmax) fmax = lv;
                }
                fmax_arr[static_cast<size_t>(li)] = fmax;
            }
        };

        const int n_thr = (fast_mel && count >= 48) ? std::clamp(cpu_threads, 1, 6) : 1;
        if (n_thr > 1) {
            std::vector<std::thread> workers;
            workers.reserve(static_cast<size_t>(n_thr - 1));
            for (int t = 1; t < n_thr; ++t) {
                workers.emplace_back(worker, (t * count) / n_thr, ((t + 1) * count) / n_thr);
            }
            worker(0, count / n_thr);
            for (auto & th : workers) th.join();
        } else {
            worker(0, count);
        }

        // Phase 2: strictly causal running max + write into chunk-padded layout [chunk, mel, t]
        for (int li = 0; li < count; ++li) {
            const int m = from_mel + li;
            if (fmax_arr[static_cast<size_t>(li)] > run_max) {
                run_max = fmax_arr[static_cast<size_t>(li)];
            }
            const float floor_v = run_max - 8.0f;
            const int c = m / chunk_mel;
            const int t = m % chunk_mel;
            float * chunk_base = dst + static_cast<size_t>(c) * static_cast<size_t>(n_mels * chunk_mel);
            const float * in_row = raw_logs.data() + static_cast<size_t>(li) * static_cast<size_t>(n_mels);
            for (int f = 0; f < n_mels; ++f) {
                const float v = in_row[f] > floor_v ? in_row[f] : floor_v;
                chunk_base[static_cast<size_t>(f) * static_cast<size_t>(chunk_mel) + static_cast<size_t>(t)] =
                    (v + 4.0f) * 0.25f;
            }
        }
    }

    void compute_causal_mel_chunks(std::span<const float> wav, int n_mel, int n_chunks, float * dst) const {
        const int n_mels = static_cast<int>(cfg.num_mel_bins);
        const int chunk_mel = static_cast<int>(cfg.enc_frames_per_chunk * 8u); // 104
        std::memset(dst, 0, static_cast<size_t>(n_chunks) * static_cast<size_t>(n_mels * chunk_mel) * sizeof(float));
        float run_max = -std::numeric_limits<float>::infinity();
        compute_causal_mel_range(wav, 0, n_mel, run_max, dst);
    }

    // Helper: append [dh, n_add, nh, nb] fp16 slices onto [dh, n_old, nh, nb] host KV buffer (preserving dim-1 contiguity)
    static void append_kv_f16(
        std::vector<ggml_fp16_t> & dst,
        int                        n_old,
        const ggml_fp16_t *        src,
        int                        n_src_stride_t,
        int                        n_add,
        int                        dh,
        int                        nh,
        int                        nb) {
        const int n_new = n_old + n_add;
        std::vector<ggml_fp16_t> merged(static_cast<size_t>(dh) * static_cast<size_t>(n_new) *
                                        static_cast<size_t>(nh) * static_cast<size_t>(nb));
        const size_t row_bytes = static_cast<size_t>(dh) * sizeof(ggml_fp16_t);
        for (int b = 0; b < nb; ++b) {
            for (int h = 0; h < nh; ++h) {
                const size_t hb = static_cast<size_t>(b * nh + h);
                ggml_fp16_t * out_p = merged.data() + hb * static_cast<size_t>(n_new) * static_cast<size_t>(dh);
                if (n_old > 0) {
                    const ggml_fp16_t * old_p = dst.data() + hb * static_cast<size_t>(n_old) * static_cast<size_t>(dh);
                    std::memcpy(out_p, old_p, static_cast<size_t>(n_old) * row_bytes);
                }
                const ggml_fp16_t * add_p = src + hb * static_cast<size_t>(n_src_stride_t) * static_cast<size_t>(dh);
                std::memcpy(out_p + static_cast<size_t>(n_old) * static_cast<size_t>(dh),
                            add_p, static_cast<size_t>(n_add) * row_bytes);
            }
        }
        dst.swap(merged);
    }

    // Exact incremental Mel + completed-chunk K/V cached streaming forward pass!
    // Computes ONLY the active tail chunk(s) through Conv2d + 18-layer Encoder + 4-layer Fusion
    // while attending to immutable completed-chunk F16 K/V caches (zero approximation!).
    SrotaTurnResult run_streaming_step(
        StreamCache &          cache,
        std::span<const float> ch0_pcm,
        std::span<const float> ch1_pcm,
        std::span<const float> agent_va_50hz,
        bool                   use_va_hint) {

        const char * env_sc = std::getenv("GGML_ARIFI_SROTA_STREAM_CACHE");
        if (env_sc && std::strcmp(env_sc, "0") == 0) {
            return run_forward(ch0_pcm, ch1_pcm, agent_va_50hz, use_va_hint);
        }

        SrotaTurnResult res;
        res.fps          = cfg.fps;
        res.used_va_hint = use_va_hint;

        const size_t n_samp = use_va_hint ? ch0_pcm.size() : std::max(ch0_pcm.size(), ch1_pcm.size());
        const int n_mel = static_cast<int>(n_samp / 160u);
        const int n_out = n_mel / 8;
        if (n_out <= 0) return res;

        const auto t_start = std::chrono::steady_clock::now();

        const int chunk_mel = static_cast<int>(cfg.enc_frames_per_chunk * 8u); // 104
        const int fpc       = static_cast<int>(cfg.enc_frames_per_chunk);       // 13
        const int n_chunks  = (n_mel + chunk_mel - 1) / chunk_mel;
        const int B_enc     = use_va_hint ? 1 : 2;
        const int n_mels    = static_cast<int>(cfg.num_mel_bins);
        const size_t one_chunk_floats = static_cast<size_t>(n_mels * chunk_mel);

        // Reset cache if model/mode changed or audio length shrank
        if (cache.model_id != static_cast<const void *>(this) ||
            cache.use_va_hint != use_va_hint ||
            cache.B_enc != B_enc ||
            n_mel < cache.mel_frames_done) {
            cache.clear();
            cache.model_id    = static_cast<const void *>(this);
            cache.use_va_hint = use_va_hint;
            cache.B_enc       = B_enc;
            cache.enc_k.resize(cfg.enc_layers);
            cache.enc_v.resize(cfg.enc_layers);
            cache.fus_k.resize(cfg.fus_layers);
            cache.fus_v.resize(cfg.fus_layers);
        }

        // 1. O(delta) incremental causal Mel update (only computes newly arrived mel frames!)
        const size_t need_mel_floats = static_cast<size_t>(n_chunks) * one_chunk_floats;
        if (cache.mel_chunks[0].size() < need_mel_floats) {
            cache.mel_chunks[0].resize(need_mel_floats, 0.0f);
        }
        if (n_mel > cache.mel_frames_done) {
            compute_causal_mel_range(ch0_pcm, cache.mel_frames_done, n_mel,
                                     cache.mel_run_max[0], cache.mel_chunks[0].data());
            if (!use_va_hint) {
                if (cache.mel_chunks[1].size() < need_mel_floats) {
                    cache.mel_chunks[1].resize(need_mel_floats, 0.0f);
                }
                if (!ch1_pcm.empty()) {
                    compute_causal_mel_range(ch1_pcm, cache.mel_frames_done, n_mel,
                                             cache.mel_run_max[1], cache.mel_chunks[1].data());
                } else {
                    std::vector<float> sil(n_samp, 0.0f);
                    compute_causal_mel_range(sil, cache.mel_frames_done, n_mel,
                                             cache.mel_run_max[1], cache.mel_chunks[1].data());
                }
            }
            cache.mel_frames_done = n_mel;
        }

        const int F_done        = cache.cached_chunks * fpc;
        const int n_tail        = n_out - F_done;
        const int n_tail_chunks = n_chunks - cache.cached_chunks;
        if (n_tail <= 0 || n_tail_chunks <= 0) {
            // Exact same frame count as already cached!
            res.n_frames  = F_done;
            res.user_eot  = cache.user_eot;
            res.user_int  = cache.user_int;
            res.agent_eot = cache.agent_eot;
            res.agent_int = cache.agent_int;
            res.total_ms  = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
            return res;
        }

        // How many complete chunks can be permanently committed to K/V cache after this forward pass?
        // A chunk c is permanently complete once ALL 104 of its mel frames (m < (c+1)*104) are present!
        const int total_complete_chunks = n_mel / chunk_mel;
        const int commit_chunks = std::max(0, total_complete_chunks - cache.cached_chunks);
        const int commit_frames = commit_chunks * fpc;

        // Pack ONLY the tail chunk(s) mel tensor: [chunk_mel, n_mels, 1, B_enc * n_tail_chunks]
        const int N_bc = B_enc * n_tail_chunks;
        std::vector<float> tail_mel(static_cast<size_t>(N_bc) * one_chunk_floats, 0.0f);
        const size_t chunk_off = static_cast<size_t>(cache.cached_chunks) * one_chunk_floats;
        const size_t copy_floats = static_cast<size_t>(n_tail_chunks) * one_chunk_floats;
        std::memcpy(tail_mel.data(), cache.mel_chunks[0].data() + chunk_off, copy_floats * sizeof(float));
        if (!use_va_hint) {
            std::memcpy(tail_mel.data() + copy_floats, cache.mel_chunks[1].data() + chunk_off, copy_floats * sizeof(float));
        }

        // Compute agent VA fraction for tail frames [F_done .. n_out - 1]
        std::vector<float> va_tail;
        if (use_va_hint) {
            va_tail.assign(static_cast<size_t>(n_tail), 0.0f);
            const int n50 = static_cast<int>(agent_va_50hz.size());
            std::vector<double> cs(static_cast<size_t>(n50) + 1u, 0.0);
            for (int i = 0; i < n50; ++i) cs[static_cast<size_t>(i + 1)] = cs[static_cast<size_t>(i)] + static_cast<double>(agent_va_50hz[static_cast<size_t>(i)]);
            for (int r = 0; r < n_tail; ++r) {
                const int t = F_done + r;
                int e0 = static_cast<int>(std::llround(static_cast<double>(t) / static_cast<double>(cfg.fps) * 50.0));
                int e1 = static_cast<int>(std::llround(static_cast<double>(t + 1) / static_cast<double>(cfg.fps) * 50.0));
                e0 = std::clamp(e0, 0, n50);
                e1 = std::clamp(e1, 0, n50);
                const int w = std::max(1, e1 - e0);
                va_tail[static_cast<size_t>(r)] = static_cast<float>((cs[static_cast<size_t>(e1)] - cs[static_cast<size_t>(e0)]) / static_cast<double>(w));
            }
        }

        const auto t_mel_done = std::chrono::steady_clock::now();
        res.mel_ms = std::chrono::duration<double, std::milli>(t_mel_done - t_start).count();

        // 2. Build incremental GGML compute graph over tail frames attending to cached K/V
        const int enc_d   = static_cast<int>(cfg.enc_d_model);
        const int enc_h   = static_cast<int>(cfg.enc_heads);
        const int enc_dh  = enc_d / enc_h;
        const int ds_h    = static_cast<int>(cfg.enc_downsample_dim);
        const int fus_d   = static_cast<int>(cfg.fus_d_model);
        const int fus_h   = static_cast<int>(cfg.fus_heads);
        const int fus_dh  = fus_d / fus_h;
        const int N2_tot  = 2 * n_out;
        const int N2_done = 2 * F_done;
        const int N2_tail = 2 * n_tail;
        const int enc_pad_q = static_cast<int>(GGML_PAD(n_tail, 64));
        const int fus_pad_q = static_cast<int>(GGML_PAD(N2_tail, 64));

        const size_t n_nodes_est = 192u + cfg.enc_layers * 44u + cfg.fus_layers * 44u;
        const size_t ctx_mem = ggml_tensor_overhead() * n_nodes_est + ggml_graph_overhead_custom(n_nodes_est, false) + 256u * 1024u;
        std::vector<uint8_t> gmem(ctx_mem);
        ggml_context * gctx = ggml_init({ctx_mem, gmem.data(), /*no_alloc=*/true});
        if (!gctx) throw std::runtime_error("SrotaTurnModel: ggml_init failed");
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, n_nodes_est, false);

        ggml_tensor * t_mel = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, chunk_mel, n_mels, 1, N_bc);
        ggml_set_input(t_mel);
        ggml_tensor * t_enc_mask = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, n_out, enc_pad_q);
        ggml_set_input(t_enc_mask);
        ggml_tensor * t_fus_mask = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, N2_tot, fus_pad_q);
        ggml_set_input(t_fus_mask);
        ggml_tensor * t_fus_pos = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, N2_tail);
        ggml_set_input(t_fus_pos);

        ggml_tensor * t_va_frac = nullptr;
        if (use_va_hint) {
            t_va_frac = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, 1, n_tail);
            ggml_set_input(t_va_frac);
        }

        std::vector<ggml_tensor *> t_enc_k_in(cfg.enc_layers, nullptr), t_enc_v_in(cfg.enc_layers, nullptr);
        std::vector<ggml_tensor *> t_enc_k_out(cfg.enc_layers, nullptr), t_enc_v_out(cfg.enc_layers, nullptr);
        std::vector<ggml_tensor *> t_fus_k_in(cfg.fus_layers, nullptr), t_fus_v_in(cfg.fus_layers, nullptr);
        std::vector<ggml_tensor *> t_fus_k_out(cfg.fus_layers, nullptr), t_fus_v_out(cfg.fus_layers, nullptr);

        // 2a. Causal 3x Conv2d stem ONLY on tail chunk(s) (1 chunk instead of 8!)
        ggml_tensor * x = ggml_conv_2d(gctx, conv2d1_w, t_mel, 2, 2, 1, 1, 1, 1);
        x = ggml_gelu_erf(gctx, ggml_add(gctx, x, ggml_reshape_4d(gctx, conv2d1_b, 1, 1, ds_h, 1)));
        x = ggml_conv_2d(gctx, conv2d2_w, x, 2, 2, 1, 1, 1, 1);
        x = ggml_gelu_erf(gctx, ggml_add(gctx, x, ggml_reshape_4d(gctx, conv2d2_b, 1, 1, ds_h, 1)));
        x = ggml_conv_2d(gctx, conv2d3_w, x, 2, 2, 1, 1, 1, 1);
        x = ggml_gelu_erf(gctx, ggml_add(gctx, x, ggml_reshape_4d(gctx, conv2d3_b, 1, 1, ds_h, 1)));

        const int h_out = static_cast<int>(x->ne[1]);
        x = ggml_cont(gctx, ggml_permute(gctx, x, 2, 0, 1, 3));
        x = ggml_reshape_3d(gctx, x, static_cast<int64_t>(h_out * ds_h), fpc, N_bc);
        x = ggml_mul_mat(gctx, enc_conv_out, x);
        x = ggml_add(gctx, x, enc_pos_emb);
        x = ggml_reshape_3d(gctx, x, enc_d, static_cast<int64_t>(n_tail_chunks * fpc), B_enc);
        if (n_tail < n_tail_chunks * fpc) {
            x = ggml_cont(gctx, ggml_view_3d(gctx, x, enc_d, n_tail, B_enc, x->nb[1], x->nb[2], 0));
        }

        // 2b. 18 causal encoder layers over n_tail queries attending to [F_done + n_tail] K/V
        const float enc_scale = 1.0f / std::sqrt(static_cast<float>(enc_dh));
        for (uint32_t l = 0; l < cfg.enc_layers; ++l) {
            const auto & lw = enc_layers[l];
            ggml_tensor * h   = layer_norm(gctx, x, lw.ln1_w, lw.ln1_b, 1e-5f);
            ggml_tensor * qkv = linear_bias(gctx, h, lw.qkv_w, lw.qkv_b);

            const size_t qkv_nb1 = qkv->nb[1];
            const size_t qkv_nb2 = qkv->nb[2];
            const size_t off_d   = static_cast<size_t>(enc_d) * sizeof(float);

            ggml_tensor * q = ggml_cont(gctx, ggml_view_3d(gctx, qkv, enc_d, n_tail, B_enc, qkv_nb1, qkv_nb2, 0));
            ggml_tensor * k = ggml_cont(gctx, ggml_view_3d(gctx, qkv, enc_d, n_tail, B_enc, qkv_nb1, qkv_nb2, off_d));
            ggml_tensor * v = ggml_cont(gctx, ggml_view_3d(gctx, qkv, enc_d, n_tail, B_enc, qkv_nb1, qkv_nb2, 2u * off_d));

            q = ggml_permute(gctx, ggml_reshape_4d(gctx, q, enc_dh, enc_h, n_tail, B_enc), 0, 2, 1, 3);
            ggml_tensor * k_new = ggml_cast(gctx,
                                            ggml_cont(gctx, ggml_permute(gctx, ggml_reshape_4d(gctx, k, enc_dh, enc_h, n_tail, B_enc), 0, 2, 1, 3)),
                                            GGML_TYPE_F16);
            ggml_tensor * v_new = ggml_cast(gctx,
                                            ggml_cont(gctx, ggml_permute(gctx, ggml_reshape_4d(gctx, v, enc_dh, enc_h, n_tail, B_enc), 0, 2, 1, 3)),
                                            GGML_TYPE_F16);

            if (commit_frames > 0) {
                t_enc_k_out[l] = k_new;
                t_enc_v_out[l] = v_new;
                ggml_set_output(k_new);
                ggml_set_output(v_new);
            }

            ggml_tensor * k_full = k_new;
            ggml_tensor * v_full = v_new;
            if (F_done > 0) {
                t_enc_k_in[l] = ggml_new_tensor_4d(gctx, GGML_TYPE_F16, enc_dh, F_done, enc_h, B_enc);
                t_enc_v_in[l] = ggml_new_tensor_4d(gctx, GGML_TYPE_F16, enc_dh, F_done, enc_h, B_enc);
                ggml_set_input(t_enc_k_in[l]);
                ggml_set_input(t_enc_v_in[l]);
                k_full = ggml_concat(gctx, t_enc_k_in[l], k_new, 1);
                v_full = ggml_concat(gctx, t_enc_v_in[l], v_new, 1);
            }

            ggml_tensor * ao = ggml_flash_attn_ext(gctx, q, k_full, v_full, t_enc_mask, enc_scale, 0.0f, 0.0f);
            ao = ggml_reshape_3d(gctx, ao, enc_d, n_tail, B_enc);
            x  = ggml_add(gctx, x, linear_bias(gctx, ao, lw.out_w, lw.out_b));

            ggml_tensor * h2 = layer_norm(gctx, x, lw.ln2_w, lw.ln2_b, 1e-5f);
            ggml_tensor * ff = linear_bias(gctx, ggml_gelu_erf(gctx, linear_bias(gctx, h2, lw.fc1_w, lw.fc1_b)), lw.fc2_w, lw.fc2_b);
            x = ggml_add(gctx, x, ff);
        }

        // Encoder post projection
        x = layer_norm(gctx, x, enc_ln_post_w, enc_ln_post_b, 1e-5f);
        x = linear_bias(gctx, ggml_gelu_erf(gctx, linear_bias(gctx, x, enc_proj1_w, enc_proj1_b)), enc_proj2_w, enc_proj2_b);

        // 2c. Fusion front-end over n_tail frames
        ggml_tensor * fx = layer_norm(gctx, linear_bias(gctx, x, fus_in_proj_w, fus_in_proj_b), fus_in_norm_w, fus_in_norm_b, 1e-5f);
        ggml_tensor * tok = nullptr;
        if (!use_va_hint) {
            fx  = ggml_add(gctx, fx, ggml_reshape_3d(gctx, fus_channel_emb, fus_d, 1, 2));
            tok = ggml_cont(gctx, ggml_permute(gctx, fx, 0, 2, 1, 3));
            tok = ggml_reshape_2d(gctx, tok, fus_d, N2_tail);
        } else {
            ggml_tensor * ch0_emb = ggml_view_1d(gctx, fus_channel_emb, fus_d, 0);
            ggml_tensor * ch1_emb = ggml_view_1d(gctx, fus_channel_emb, fus_d, static_cast<size_t>(fus_d) * sizeof(float));
            ggml_tensor * ch0 = ggml_add(gctx, ggml_reshape_2d(gctx, fx, fus_d, n_tail), ch0_emb);
            ggml_tensor * ch1 = linear_bias(gctx, t_va_frac, fus_hint_proj_w, fus_hint_proj_b);
            ch1 = ggml_add(gctx, ch1, fus_hint_token);
            ch1 = ggml_add(gctx, ch1, ch1_emb);
            ggml_tensor * ch0_3d = ggml_reshape_3d(gctx, ch0, fus_d, 1, n_tail);
            ggml_tensor * ch1_3d = ggml_reshape_3d(gctx, ch1, fus_d, 1, n_tail);
            tok = ggml_reshape_2d(gctx, ggml_concat(gctx, ch0_3d, ch1_3d, 1), fus_d, N2_tail);
        }

        // 2d. 4-layer causal interleaved RoPE fusion transformer over N2_tail queries attending to [N2_done + N2_tail] K/V
        const float fus_scale = 1.0f / std::sqrt(static_cast<float>(fus_dh));
        for (uint32_t l = 0; l < cfg.fus_layers; ++l) {
            const auto & lw = fus_layers[l];
            ggml_tensor * h   = layer_norm(gctx, tok, lw.ln1_w, lw.ln1_b, 1e-5f);
            ggml_tensor * qkv = linear_bias(gctx, h, lw.qkv_w, lw.qkv_b);

            const size_t qkv_nb1 = qkv->nb[1];
            const size_t off_d   = static_cast<size_t>(fus_d) * sizeof(float);

            ggml_tensor * q = ggml_reshape_3d(gctx, ggml_cont(gctx, ggml_view_2d(gctx, qkv, fus_d, N2_tail, qkv_nb1, 0)), fus_dh, fus_h, N2_tail);
            ggml_tensor * k = ggml_reshape_3d(gctx, ggml_cont(gctx, ggml_view_2d(gctx, qkv, fus_d, N2_tail, qkv_nb1, off_d)), fus_dh, fus_h, N2_tail);
            ggml_tensor * v = ggml_reshape_3d(gctx, ggml_cont(gctx, ggml_view_2d(gctx, qkv, fus_d, N2_tail, qkv_nb1, 2u * off_d)), fus_dh, fus_h, N2_tail);

            q = ggml_rope_ext(gctx, q, t_fus_pos, nullptr, fus_dh, 0, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(gctx, k, t_fus_pos, nullptr, fus_dh, 0, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            ggml_tensor * qp = ggml_permute(gctx, q, 0, 2, 1, 3);
            ggml_tensor * k_new = ggml_cast(gctx, ggml_cont(gctx, ggml_permute(gctx, k, 0, 2, 1, 3)), GGML_TYPE_F16);
            ggml_tensor * v_new = ggml_cast(gctx, ggml_cont(gctx, ggml_permute(gctx, v, 0, 2, 1, 3)), GGML_TYPE_F16);

            if (commit_frames > 0) {
                t_fus_k_out[l] = k_new;
                t_fus_v_out[l] = v_new;
                ggml_set_output(k_new);
                ggml_set_output(v_new);
            }

            ggml_tensor * k_full = k_new;
            ggml_tensor * v_full = v_new;
            if (N2_done > 0) {
                t_fus_k_in[l] = ggml_new_tensor_3d(gctx, GGML_TYPE_F16, fus_dh, N2_done, fus_h);
                t_fus_v_in[l] = ggml_new_tensor_3d(gctx, GGML_TYPE_F16, fus_dh, N2_done, fus_h);
                ggml_set_input(t_fus_k_in[l]);
                ggml_set_input(t_fus_v_in[l]);
                k_full = ggml_concat(gctx, t_fus_k_in[l], k_new, 1);
                v_full = ggml_concat(gctx, t_fus_v_in[l], v_new, 1);
            }

            ggml_tensor * ao = ggml_flash_attn_ext(gctx, qp, k_full, v_full, t_fus_mask, fus_scale, 0.0f, 0.0f);
            ao  = ggml_reshape_2d(gctx, ao, fus_d, N2_tail);
            tok = ggml_add(gctx, tok, linear_bias(gctx, ao, lw.proj_w, lw.proj_b));

            ggml_tensor * h2 = layer_norm(gctx, tok, lw.ln2_w, lw.ln2_b, 1e-5f);
            ggml_tensor * ff = linear_bias(gctx, ggml_gelu_erf(gctx, linear_bias(gctx, h2, lw.fc1_w, lw.fc1_b)), lw.fc2_w, lw.fc2_b);
            tok = ggml_add(gctx, tok, ff);
        }

        tok = layer_norm(gctx, tok, fus_norm_w, fus_norm_b, 1e-5f);
        ggml_tensor * logits = linear_bias(gctx, tok, fus_spk_w, fus_spk_b);
        ggml_set_output(logits);
        ggml_build_forward_expand(gf, logits);
        if (commit_frames > 0) {
            for (uint32_t l = 0; l < cfg.enc_layers; ++l) {
                ggml_build_forward_expand(gf, t_enc_k_out[l]);
                ggml_build_forward_expand(gf, t_enc_v_out[l]);
            }
            for (uint32_t l = 0; l < cfg.fus_layers; ++l) {
                ggml_build_forward_expand(gf, t_fus_k_out[l]);
                ggml_build_forward_expand(gf, t_fus_v_out[l]);
            }
        }

        ggml_gallocr_t ga = active_allocr();
        if (!ggml_gallocr_alloc_graph(ga, gf)) {
            ggml_free(gctx);
            throw std::runtime_error("SrotaTurnModel: ggml_gallocr_alloc_graph failed (streaming)");
        }

        // Upload inputs + cached KV
        ggml_backend_tensor_set(t_mel, tail_mel.data(), 0, tail_mel.size() * sizeof(float));

        const ggml_fp16_t f16_zero = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t f16_ninf = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
        const int enc_lctx = static_cast<int>(cfg.enc_left_context_frames);
        std::vector<ggml_fp16_t> enc_mask_host(static_cast<size_t>(n_out) * static_cast<size_t>(enc_pad_q), f16_zero);
        for (int r = 0; r < n_tail; ++r) {
            const int i = F_done + r;
            ggml_fp16_t * row = enc_mask_host.data() + static_cast<size_t>(r) * static_cast<size_t>(n_out);
            for (int j = 0; j < n_out; ++j) {
                const bool allow = (j <= i) && ((i - j) <= enc_lctx);
                row[j] = allow ? f16_zero : f16_ninf;
            }
        }
        ggml_backend_tensor_set(t_enc_mask, enc_mask_host.data(), 0, enc_mask_host.size() * sizeof(ggml_fp16_t));

        const int fus_lctx = std::max(1, static_cast<int>(std::lround(static_cast<double>(cfg.fus_left_context_s) * static_cast<double>(cfg.fps))));
        std::vector<ggml_fp16_t> fus_mask_host(static_cast<size_t>(N2_tot) * static_cast<size_t>(fus_pad_q), f16_zero);
        for (int r = 0; r < N2_tail; ++r) {
            const int i  = N2_done + r;
            const int ti = i >> 1;
            ggml_fp16_t * row = fus_mask_host.data() + static_cast<size_t>(r) * static_cast<size_t>(N2_tot);
            for (int j = 0; j < N2_tot; ++j) {
                const int tj   = j >> 1;
                const int diff = ti - tj;
                const bool allow = (diff >= 0) && (diff < fus_lctx);
                row[j] = allow ? f16_zero : f16_ninf;
            }
        }
        ggml_backend_tensor_set(t_fus_mask, fus_mask_host.data(), 0, fus_mask_host.size() * sizeof(ggml_fp16_t));

        std::vector<int32_t> pos_host(static_cast<size_t>(N2_tail));
        for (int r = 0; r < N2_tail; ++r) pos_host[static_cast<size_t>(r)] = (N2_done + r) >> 1;
        ggml_backend_tensor_set(t_fus_pos, pos_host.data(), 0, pos_host.size() * sizeof(int32_t));

        if (use_va_hint) {
            ggml_backend_tensor_set(t_va_frac, va_tail.data(), 0, va_tail.size() * sizeof(float));
        }
        if (F_done > 0) {
            for (uint32_t l = 0; l < cfg.enc_layers; ++l) {
                ggml_backend_tensor_set(t_enc_k_in[l], cache.enc_k[l].data(), 0, cache.enc_k[l].size() * sizeof(ggml_fp16_t));
                ggml_backend_tensor_set(t_enc_v_in[l], cache.enc_v[l].data(), 0, cache.enc_v[l].size() * sizeof(ggml_fp16_t));
            }
            for (uint32_t l = 0; l < cfg.fus_layers; ++l) {
                ggml_backend_tensor_set(t_fus_k_in[l], cache.fus_k[l].data(), 0, cache.fus_k[l].size() * sizeof(ggml_fp16_t));
                ggml_backend_tensor_set(t_fus_v_in[l], cache.fus_v[l].data(), 0, cache.fus_v[l].size() * sizeof(ggml_fp16_t));
            }
        }

        const auto t_comp0 = std::chrono::steady_clock::now();
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            ggml_free(gctx);
            throw std::runtime_error("SrotaTurnModel: ggml_backend_graph_compute failed (streaming)");
        }
        const auto t_comp1 = std::chrono::steady_clock::now();

        std::vector<float> logits_host(static_cast<size_t>(2 * N2_tail));
        ggml_backend_tensor_get(logits, logits_host.data(), 0, logits_host.size() * sizeof(float));

        // Commit newly completed chunk(s) into K/V caches & finalized output history
        if (commit_frames > 0) {
            std::vector<ggml_fp16_t> tmp_ek(static_cast<size_t>(enc_dh) * static_cast<size_t>(n_tail) *
                                            static_cast<size_t>(enc_h) * static_cast<size_t>(B_enc));
            for (uint32_t l = 0; l < cfg.enc_layers; ++l) {
                ggml_backend_tensor_get(t_enc_k_out[l], tmp_ek.data(), 0, tmp_ek.size() * sizeof(ggml_fp16_t));
                append_kv_f16(cache.enc_k[l], F_done, tmp_ek.data(), n_tail, commit_frames, enc_dh, enc_h, B_enc);
                ggml_backend_tensor_get(t_enc_v_out[l], tmp_ek.data(), 0, tmp_ek.size() * sizeof(ggml_fp16_t));
                append_kv_f16(cache.enc_v[l], F_done, tmp_ek.data(), n_tail, commit_frames, enc_dh, enc_h, B_enc);
            }
            std::vector<ggml_fp16_t> tmp_fk(static_cast<size_t>(fus_dh) * static_cast<size_t>(N2_tail) *
                                            static_cast<size_t>(fus_h));
            for (uint32_t l = 0; l < cfg.fus_layers; ++l) {
                ggml_backend_tensor_get(t_fus_k_out[l], tmp_fk.data(), 0, tmp_fk.size() * sizeof(ggml_fp16_t));
                append_kv_f16(cache.fus_k[l], N2_done, tmp_fk.data(), N2_tail, 2 * commit_frames, fus_dh, fus_h, 1);
                ggml_backend_tensor_get(t_fus_v_out[l], tmp_fk.data(), 0, tmp_fk.size() * sizeof(ggml_fp16_t));
                append_kv_f16(cache.fus_v[l], N2_done, tmp_fk.data(), N2_tail, 2 * commit_frames, fus_dh, fus_h, 1);
            }
            for (int r = 0; r < commit_frames; ++r) {
                const size_t i0 = static_cast<size_t>(2 * r) * 2u;
                const size_t i1 = static_cast<size_t>(2 * r + 1) * 2u;
                cache.user_eot.push_back(sigmoid_f(logits_host[i0]));
                cache.user_int.push_back(sigmoid_f(logits_host[i0 + 1u]));
                cache.agent_eot.push_back(sigmoid_f(logits_host[i1]));
                cache.agent_int.push_back(sigmoid_f(logits_host[i1 + 1u]));
            }
            cache.cached_chunks += commit_chunks;
        }
        ggml_free(gctx);

        // Assemble full [0 .. n_out - 1] output vectors (cached prefix + fresh tail)
        res.n_frames = n_out;
        res.user_eot.resize(static_cast<size_t>(n_out));
        res.user_int.resize(static_cast<size_t>(n_out));
        res.agent_eot.resize(static_cast<size_t>(n_out));
        res.agent_int.resize(static_cast<size_t>(n_out));
        if (F_done > 0) {
            std::memcpy(res.user_eot.data(),  cache.user_eot.data(),  static_cast<size_t>(F_done) * sizeof(float));
            std::memcpy(res.user_int.data(),  cache.user_int.data(),  static_cast<size_t>(F_done) * sizeof(float));
            std::memcpy(res.agent_eot.data(), cache.agent_eot.data(), static_cast<size_t>(F_done) * sizeof(float));
            std::memcpy(res.agent_int.data(), cache.agent_int.data(), static_cast<size_t>(F_done) * sizeof(float));
        }
        for (int r = 0; r < n_tail; ++r) {
            const size_t i0 = static_cast<size_t>(2 * r) * 2u;
            const size_t i1 = static_cast<size_t>(2 * r + 1) * 2u;
            res.user_eot[static_cast<size_t>(F_done + r)]  = sigmoid_f(logits_host[i0]);
            res.user_int[static_cast<size_t>(F_done + r)]  = sigmoid_f(logits_host[i0 + 1u]);
            res.agent_eot[static_cast<size_t>(F_done + r)] = sigmoid_f(logits_host[i1]);
            res.agent_int[static_cast<size_t>(F_done + r)] = sigmoid_f(logits_host[i1 + 1u]);
        }

        res.encode_ms = std::chrono::duration<double, std::milli>(t_comp1 - t_comp0).count();
        res.total_ms  = std::chrono::duration<double, std::milli>(t_comp1 - t_start).count();
        return res;
    }

    SrotaTurnResult run_forward(
        std::span<const float> ch0_pcm,
        std::span<const float> ch1_pcm,
        std::span<const float> agent_va_50hz,
        bool                   use_va_hint) {

        SrotaTurnResult res;
        res.fps          = cfg.fps;
        res.used_va_hint = use_va_hint;

        const size_t n_samp = use_va_hint ? ch0_pcm.size() : std::max(ch0_pcm.size(), ch1_pcm.size());
        const int n_mel = static_cast<int>(n_samp / 160u);
        const int n_out = n_mel / 8;
        if (n_out <= 0) return res;

        const auto t_start = std::chrono::steady_clock::now();

        const int chunk_mel = static_cast<int>(cfg.enc_frames_per_chunk * 8u); // 104
        const int fpc       = static_cast<int>(cfg.enc_frames_per_chunk);       // 13
        const int n_chunks  = (n_mel + chunk_mel - 1) / chunk_mel;
        const int B_enc     = use_va_hint ? 1 : 2;
        const int N_bc      = B_enc * n_chunks;
        const int n_mels    = static_cast<int>(cfg.num_mel_bins);

        // 1. Causal log-mel features on CPU
        const size_t per_ch_mel = static_cast<size_t>(n_chunks) * static_cast<size_t>(n_mels * chunk_mel);
        std::vector<float> mel_host(static_cast<size_t>(B_enc) * per_ch_mel, 0.0f);
        compute_causal_mel_chunks(ch0_pcm, n_mel, n_chunks, mel_host.data());
        if (!use_va_hint) {
            if (!ch1_pcm.empty()) {
                compute_causal_mel_chunks(ch1_pcm, n_mel, n_chunks, mel_host.data() + per_ch_mel);
            } else {
                // Zero-audio channel still passes through exact log10(1e-10) = -10 -> (-10 + 4) / 4 = -1.5!
                std::vector<float> sil(n_samp, 0.0f);
                compute_causal_mel_chunks(sil, n_mel, n_chunks, mel_host.data() + per_ch_mel);
            }
        }

        // Compute agent VA fraction per 80 ms output frame if using fast VA hint mode
        std::vector<float> va_frac;
        if (use_va_hint) {
            va_frac.assign(static_cast<size_t>(n_out), 0.0f);
            const int n50 = static_cast<int>(agent_va_50hz.size());
            std::vector<double> cs(static_cast<size_t>(n50) + 1u, 0.0);
            for (int i = 0; i < n50; ++i) cs[static_cast<size_t>(i + 1)] = cs[static_cast<size_t>(i)] + static_cast<double>(agent_va_50hz[static_cast<size_t>(i)]);
            for (int t = 0; t < n_out; ++t) {
                int e0 = static_cast<int>(std::llround(static_cast<double>(t) / static_cast<double>(cfg.fps) * 50.0));
                int e1 = static_cast<int>(std::llround(static_cast<double>(t + 1) / static_cast<double>(cfg.fps) * 50.0));
                e0 = std::clamp(e0, 0, n50);
                e1 = std::clamp(e1, 0, n50);
                const int w = std::max(1, e1 - e0);
                va_frac[static_cast<size_t>(t)] = static_cast<float>((cs[static_cast<size_t>(e1)] - cs[static_cast<size_t>(e0)]) / static_cast<double>(w));
            }
        }

        const auto t_mel_done = std::chrono::steady_clock::now();
        res.mel_ms = std::chrono::duration<double, std::milli>(t_mel_done - t_start).count();

        // 2. Build single unified GGML compute graph (Conv2d stem -> 18 enc layers -> 4 stereo fusion layers -> speaker_head)
        const int enc_d   = static_cast<int>(cfg.enc_d_model);
        const int enc_h   = static_cast<int>(cfg.enc_heads);
        const int enc_dh  = enc_d / enc_h;
        const int ds_h    = static_cast<int>(cfg.enc_downsample_dim);
        const int fus_d   = static_cast<int>(cfg.fus_d_model);
        const int fus_h   = static_cast<int>(cfg.fus_heads);
        const int fus_dh  = fus_d / fus_h;
        const int N2      = 2 * n_out;
        const int enc_pad_q = static_cast<int>(GGML_PAD(n_out, 64));
        const int fus_pad_q = static_cast<int>(GGML_PAD(N2, 64));

        const size_t n_nodes_est = 128u + cfg.enc_layers * 36u + cfg.fus_layers * 36u;
        const size_t ctx_mem = ggml_tensor_overhead() * n_nodes_est + ggml_graph_overhead_custom(n_nodes_est, false) + 256u * 1024u;
        std::vector<uint8_t> gmem(ctx_mem);
        ggml_init_params gparams{ctx_mem, gmem.data(), /*no_alloc=*/true};
        ggml_context * gctx = ggml_init(gparams);
        if (!gctx) throw std::runtime_error("SrotaTurnModel: ggml_init failed");

        ggml_cgraph * gf = ggml_new_graph_custom(gctx, n_nodes_est, false);

        ggml_tensor * t_mel = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, chunk_mel, n_mels, 1, N_bc);
        ggml_set_input(t_mel);

        ggml_tensor * t_enc_mask = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, n_out, enc_pad_q);
        ggml_set_input(t_enc_mask);

        ggml_tensor * t_fus_mask = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, N2, fus_pad_q);
        ggml_set_input(t_fus_mask);

        ggml_tensor * t_fus_pos = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, N2);
        ggml_set_input(t_fus_pos);

        ggml_tensor * t_va_frac = nullptr;
        if (use_va_hint) {
            t_va_frac = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, 1, n_out);
            ggml_set_input(t_va_frac);
        }

        // 2a. Causal 3x Conv2d stem (k=3, s=2, p=1) + GELU(erf)
        ggml_tensor * x = ggml_conv_2d(gctx, conv2d1_w, t_mel, 2, 2, 1, 1, 1, 1);
        x = ggml_gelu_erf(gctx, ggml_add(gctx, x, ggml_reshape_4d(gctx, conv2d1_b, 1, 1, ds_h, 1)));
        x = ggml_conv_2d(gctx, conv2d2_w, x, 2, 2, 1, 1, 1, 1);
        x = ggml_gelu_erf(gctx, ggml_add(gctx, x, ggml_reshape_4d(gctx, conv2d2_b, 1, 1, ds_h, 1)));
        x = ggml_conv_2d(gctx, conv2d3_w, x, 2, 2, 1, 1, 1, 1);
        x = ggml_gelu_erf(gctx, ggml_add(gctx, x, ggml_reshape_4d(gctx, conv2d3_b, 1, 1, ds_h, 1)));

        // [W=13, H=16, OC=480, N_bc] -> permute -> [H=16, OC=480, W=13, N_bc] -> [7680, 13, N_bc]
        const int h_out = static_cast<int>(x->ne[1]); // 16
        x = ggml_cont(gctx, ggml_permute(gctx, x, 2, 0, 1, 3));
        x = ggml_reshape_3d(gctx, x, static_cast<int64_t>(h_out * ds_h), fpc, N_bc);
        x = ggml_mul_mat(gctx, enc_conv_out, x); // [896, 13, N_bc]
        x = ggml_add(gctx, x, enc_pos_emb);      // + [896, 13] broadcast

        // Unpack chunks per batch channel -> [896, n_chunks*13, B_enc] -> slice first n_out frames
        x = ggml_reshape_3d(gctx, x, enc_d, static_cast<int64_t>(n_chunks * fpc), B_enc);
        if (n_out < n_chunks * fpc) {
            x = ggml_cont(gctx, ggml_view_3d(gctx, x, enc_d, n_out, B_enc, x->nb[1], x->nb[2], 0));
        }

        // 2b. 18 causal pre-LN encoder transformer layers (fused QKV + FlashAttention)
        const float enc_scale = 1.0f / std::sqrt(static_cast<float>(enc_dh));
        for (uint32_t l = 0; l < cfg.enc_layers; ++l) {
            const auto & lw = enc_layers[l];
            ggml_tensor * h   = layer_norm(gctx, x, lw.ln1_w, lw.ln1_b, 1e-5f);
            ggml_tensor * qkv = linear_bias(gctx, h, lw.qkv_w, lw.qkv_b); // [3*896, n_out, B_enc]

            const size_t qkv_nb1 = qkv->nb[1];
            const size_t qkv_nb2 = qkv->nb[2];
            const size_t off_d   = static_cast<size_t>(enc_d) * sizeof(float);

            ggml_tensor * q = ggml_cont(gctx, ggml_view_3d(gctx, qkv, enc_d, n_out, B_enc, qkv_nb1, qkv_nb2, 0));
            ggml_tensor * k = ggml_cont(gctx, ggml_view_3d(gctx, qkv, enc_d, n_out, B_enc, qkv_nb1, qkv_nb2, off_d));
            ggml_tensor * v = ggml_cont(gctx, ggml_view_3d(gctx, qkv, enc_d, n_out, B_enc, qkv_nb1, qkv_nb2, 2u * off_d));

            q = ggml_permute(gctx, ggml_reshape_4d(gctx, q, enc_dh, enc_h, n_out, B_enc), 0, 2, 1, 3);
            k = ggml_cpy(gctx,
                         ggml_permute(gctx, ggml_reshape_4d(gctx, k, enc_dh, enc_h, n_out, B_enc), 0, 2, 1, 3),
                         ggml_new_tensor_4d(gctx, GGML_TYPE_F16, enc_dh, n_out, enc_h, B_enc));
            v = ggml_cpy(gctx,
                         ggml_permute(gctx, ggml_reshape_4d(gctx, v, enc_dh, enc_h, n_out, B_enc), 0, 2, 1, 3),
                         ggml_new_tensor_4d(gctx, GGML_TYPE_F16, enc_dh, n_out, enc_h, B_enc));

            ggml_tensor * ao = ggml_flash_attn_ext(gctx, q, k, v, t_enc_mask, enc_scale, 0.0f, 0.0f);
            ao = ggml_reshape_3d(gctx, ao, enc_d, n_out, B_enc);
            x  = ggml_add(gctx, x, linear_bias(gctx, ao, lw.out_w, lw.out_b));

            ggml_tensor * h2 = layer_norm(gctx, x, lw.ln2_w, lw.ln2_b, 1e-5f);
            ggml_tensor * ff = linear_bias(gctx, ggml_gelu_erf(gctx, linear_bias(gctx, h2, lw.fc1_w, lw.fc1_b)), lw.fc2_w, lw.fc2_b);
            x = ggml_add(gctx, x, ff);
        }

        // Encoder post projection: LN -> proj1 -> GELU(erf) -> proj2 [1024, n_out, B_enc]
        x = layer_norm(gctx, x, enc_ln_post_w, enc_ln_post_b, 1e-5f);
        x = linear_bias(gctx, ggml_gelu_erf(gctx, linear_bias(gctx, x, enc_proj1_w, enc_proj1_b)), enc_proj2_w, enc_proj2_b);

        // 2c. Fusion front-end + stereo interleaving (or fast agent VA-hint injection)
        ggml_tensor * fx = layer_norm(gctx, linear_bias(gctx, x, fus_in_proj_w, fus_in_proj_b), fus_in_norm_w, fus_in_norm_b, 1e-5f);
        ggml_tensor * tok = nullptr;
        if (!use_va_hint) {
            // Stereo [512, n_out, 2] + channel_emb [512, 1, 2] -> interleave [512, 2, n_out] -> [512, 2*n_out]
            fx  = ggml_add(gctx, fx, ggml_reshape_3d(gctx, fus_channel_emb, fus_d, 1, 2));
            tok = ggml_cont(gctx, ggml_permute(gctx, fx, 0, 2, 1, 3));
            tok = ggml_reshape_2d(gctx, tok, fus_d, N2);
        } else {
            ggml_tensor * ch0_emb = ggml_view_1d(gctx, fus_channel_emb, fus_d, 0);
            ggml_tensor * ch1_emb = ggml_view_1d(gctx, fus_channel_emb, fus_d, static_cast<size_t>(fus_d) * sizeof(float));
            ggml_tensor * ch0 = ggml_add(gctx, ggml_reshape_2d(gctx, fx, fus_d, n_out), ch0_emb);
            ggml_tensor * ch1 = linear_bias(gctx, t_va_frac, fus_hint_proj_w, fus_hint_proj_b);
            ch1 = ggml_add(gctx, ch1, fus_hint_token);
            ch1 = ggml_add(gctx, ch1, ch1_emb);
            ggml_tensor * ch0_3d = ggml_reshape_3d(gctx, ch0, fus_d, 1, n_out);
            ggml_tensor * ch1_3d = ggml_reshape_3d(gctx, ch1, fus_d, 1, n_out);
            tok = ggml_reshape_2d(gctx, ggml_concat(gctx, ch0_3d, ch1_3d, 1), fus_d, N2);
        }

        // 2d. 4-layer causal interleaved RoPE fusion transformer
        const float fus_scale = 1.0f / std::sqrt(static_cast<float>(fus_dh));
        for (uint32_t l = 0; l < cfg.fus_layers; ++l) {
            const auto & lw = fus_layers[l];
            ggml_tensor * h   = layer_norm(gctx, tok, lw.ln1_w, lw.ln1_b, 1e-5f);
            ggml_tensor * qkv = linear_bias(gctx, h, lw.qkv_w, lw.qkv_b); // [3*512, N2]

            const size_t qkv_nb1 = qkv->nb[1];
            const size_t off_d   = static_cast<size_t>(fus_d) * sizeof(float);

            ggml_tensor * q = ggml_reshape_3d(gctx, ggml_cont(gctx, ggml_view_2d(gctx, qkv, fus_d, N2, qkv_nb1, 0)), fus_dh, fus_h, N2);
            ggml_tensor * k = ggml_reshape_3d(gctx, ggml_cont(gctx, ggml_view_2d(gctx, qkv, fus_d, N2, qkv_nb1, off_d)), fus_dh, fus_h, N2);
            ggml_tensor * v = ggml_reshape_3d(gctx, ggml_cont(gctx, ggml_view_2d(gctx, qkv, fus_d, N2, qkv_nb1, 2u * off_d)), fus_dh, fus_h, N2);

            // Standard interleaved RoPE (mode 0) with frame index pos = token_idx // 2
            q = ggml_rope_ext(gctx, q, t_fus_pos, nullptr, fus_dh, 0, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(gctx, k, t_fus_pos, nullptr, fus_dh, 0, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            ggml_tensor * qp = ggml_permute(gctx, q, 0, 2, 1, 3);
            ggml_tensor * kp = ggml_cpy(gctx, ggml_permute(gctx, k, 0, 2, 1, 3),
                                        ggml_new_tensor_3d(gctx, GGML_TYPE_F16, fus_dh, N2, fus_h));
            ggml_tensor * vp = ggml_cpy(gctx, ggml_permute(gctx, v, 0, 2, 1, 3),
                                        ggml_new_tensor_3d(gctx, GGML_TYPE_F16, fus_dh, N2, fus_h));

            ggml_tensor * ao = ggml_flash_attn_ext(gctx, qp, kp, vp, t_fus_mask, fus_scale, 0.0f, 0.0f);
            ao  = ggml_reshape_2d(gctx, ao, fus_d, N2);
            tok = ggml_add(gctx, tok, linear_bias(gctx, ao, lw.proj_w, lw.proj_b));

            ggml_tensor * h2 = layer_norm(gctx, tok, lw.ln2_w, lw.ln2_b, 1e-5f);
            ggml_tensor * ff = linear_bias(gctx, ggml_gelu_erf(gctx, linear_bias(gctx, h2, lw.fc1_w, lw.fc1_b)), lw.fc2_w, lw.fc2_b);
            tok = ggml_add(gctx, tok, ff);
        }

        tok = layer_norm(gctx, tok, fus_norm_w, fus_norm_b, 1e-5f);
        ggml_tensor * logits = linear_bias(gctx, tok, fus_spk_w, fus_spk_b); // [2, N2] -> (eot, int) per interleaved (t, ch)
        ggml_set_output(logits);
        ggml_build_forward_expand(gf, logits);

        ggml_gallocr_t ga = active_allocr();
        if (!ggml_gallocr_alloc_graph(ga, gf)) {
            ggml_free(gctx);
            throw std::runtime_error("SrotaTurnModel: ggml_gallocr_alloc_graph failed");
        }

        // Fill graph inputs
        ggml_backend_tensor_set(t_mel, mel_host.data(), 0, mel_host.size() * sizeof(float));

        const ggml_fp16_t f16_zero = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t f16_ninf = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
        const int enc_lctx = static_cast<int>(cfg.enc_left_context_frames);
        std::vector<ggml_fp16_t> enc_mask_host(static_cast<size_t>(n_out) * static_cast<size_t>(enc_pad_q), f16_zero);
        for (int i = 0; i < n_out; ++i) {
            ggml_fp16_t * row = enc_mask_host.data() + static_cast<size_t>(i) * static_cast<size_t>(n_out);
            for (int j = 0; j < n_out; ++j) {
                const bool allow = (j <= i) && ((i - j) <= enc_lctx);
                row[j] = allow ? f16_zero : f16_ninf;
            }
        }
        ggml_backend_tensor_set(t_enc_mask, enc_mask_host.data(), 0, enc_mask_host.size() * sizeof(ggml_fp16_t));

        const int fus_lctx = std::max(1, static_cast<int>(std::lround(static_cast<double>(cfg.fus_left_context_s) * static_cast<double>(cfg.fps))));
        std::vector<ggml_fp16_t> fus_mask_host(static_cast<size_t>(N2) * static_cast<size_t>(fus_pad_q), f16_zero);
        for (int i = 0; i < N2; ++i) {
            const int ti = i >> 1;
            ggml_fp16_t * row = fus_mask_host.data() + static_cast<size_t>(i) * static_cast<size_t>(N2);
            for (int j = 0; j < N2; ++j) {
                const int tj = j >> 1;
                const int diff = ti - tj;
                const bool allow = (diff >= 0) && (diff < fus_lctx);
                row[j] = allow ? f16_zero : f16_ninf;
            }
        }
        ggml_backend_tensor_set(t_fus_mask, fus_mask_host.data(), 0, fus_mask_host.size() * sizeof(ggml_fp16_t));

        std::vector<int32_t> pos_host(static_cast<size_t>(N2));
        for (int i = 0; i < N2; ++i) pos_host[static_cast<size_t>(i)] = i >> 1;
        ggml_backend_tensor_set(t_fus_pos, pos_host.data(), 0, pos_host.size() * sizeof(int32_t));

        if (use_va_hint) {
            ggml_backend_tensor_set(t_va_frac, va_frac.data(), 0, va_frac.size() * sizeof(float));
        }

        const auto t_comp0 = std::chrono::steady_clock::now();
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            ggml_free(gctx);
            throw std::runtime_error("SrotaTurnModel: ggml_backend_graph_compute failed");
        }
        const auto t_comp1 = std::chrono::steady_clock::now();

        std::vector<float> logits_host(static_cast<size_t>(2 * N2));
        ggml_backend_tensor_get(logits, logits_host.data(), 0, logits_host.size() * sizeof(float));
        ggml_free(gctx);

        res.n_frames = n_out;
        res.user_eot.resize(static_cast<size_t>(n_out));
        res.user_int.resize(static_cast<size_t>(n_out));
        res.agent_eot.resize(static_cast<size_t>(n_out));
        res.agent_int.resize(static_cast<size_t>(n_out));
        for (int t = 0; t < n_out; ++t) {
            const size_t i0 = static_cast<size_t>(2 * t) * 2u;
            const size_t i1 = static_cast<size_t>(2 * t + 1) * 2u;
            res.user_eot[static_cast<size_t>(t)]  = sigmoid_f(logits_host[i0]);
            res.user_int[static_cast<size_t>(t)]  = sigmoid_f(logits_host[i0 + 1u]);
            res.agent_eot[static_cast<size_t>(t)] = sigmoid_f(logits_host[i1]);
            res.agent_int[static_cast<size_t>(t)] = sigmoid_f(logits_host[i1 + 1u]);
        }

        res.encode_ms = std::chrono::duration<double, std::milli>(t_comp1 - t_comp0).count();
        res.total_ms  = std::chrono::duration<double, std::milli>(t_comp1 - t_start).count();
        return res;
    }
};

SrotaTurnModel::SrotaTurnModel() : impl_(std::make_unique<Impl>()) {}
SrotaTurnModel::~SrotaTurnModel() = default;
SrotaTurnModel::SrotaTurnModel(SrotaTurnModel &&) noexcept = default;
SrotaTurnModel & SrotaTurnModel::operator=(SrotaTurnModel &&) noexcept = default;

bool SrotaTurnModel::is_loaded() const noexcept { return impl_ && impl_->wbuf != nullptr; }
const SrotaTurnConfig & SrotaTurnModel::config() const noexcept { return impl_->cfg; }
const std::string & SrotaTurnModel::backend_name() const noexcept { return impl_->bname; }
void * SrotaTurnModel::raw_backend() const noexcept { return impl_ ? impl_->backend : nullptr; }
size_t SrotaTurnModel::weight_bytes() const noexcept { return impl_ ? impl_->wbytes : 0; }
void SrotaTurnModel::set_shared_allocr(void * shared) noexcept {
    if (impl_) impl_->shared_allocr = static_cast<ggml_gallocr_t>(shared);
}
void SrotaTurnModel::unload() {
    if (impl_) impl_->reset();
}

bool SrotaTurnModel::load(const std::string & gguf_path, SrotaTurnLoadOptions opts, std::string * err) {
    impl_->reset();
    if (opts.shared_backend) {
        impl_->backend      = static_cast<ggml_backend_t>(opts.shared_backend);
        impl_->owns_backend = false;
        impl_->bname        = ggml_backend_name(impl_->backend);
    } else {
        if (opts.use_vulkan) {
#ifdef LLAMA_VOICE_USE_CUDA
            if (!impl_->backend) impl_->backend = ggml_backend_cuda_init(opts.gpu_device);
#endif
#ifdef LLAMA_VOICE_USE_VULKAN
            if (!impl_->backend) impl_->backend = ggml_backend_vk_init(static_cast<size_t>(opts.gpu_device));
#endif
#ifdef LLAMA_VOICE_USE_METAL
            if (!impl_->backend) impl_->backend = ggml_backend_metal_init();
#endif
        }
        if (!impl_->backend) {
            impl_->backend = ggml_backend_cpu_init();
            ggml_backend_cpu_set_n_threads(impl_->backend, std::max(1, opts.cpu_threads));
        }
        impl_->owns_backend = true;
        impl_->bname        = impl_->backend ? ggml_backend_name(impl_->backend) : "none";
    }
    if (!impl_->backend) {
        if (err) *err = "SrotaTurnModel: failed to initialize backend";
        return false;
    }

    ggml_context * meta_ctx = nullptr;
    gguf_init_params gp{/*no_alloc=*/true, &meta_ctx};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!gctx || !meta_ctx) {
        if (err) *err = "SrotaTurnModel: failed to open GGUF: " + gguf_path;
        if (gctx) gguf_free(gctx);
        if (meta_ctx) ggml_free(meta_ctx);
        return false;
    }

    auto & c = impl_->cfg;
    c.sample_rate             = get_u32_kv(gctx, "srota_turn.sample_rate", 16000);
    c.fps                     = get_f32_kv(gctx, "srota_turn.fps", 12.5f);
    c.num_mel_bins            = get_u32_kv(gctx, "srota_turn.num_mel_bins", 128);
    c.enc_d_model             = get_u32_kv(gctx, "srota_turn.enc_d_model", 896);
    c.enc_layers              = get_u32_kv(gctx, "srota_turn.enc_layers", 18);
    c.enc_heads               = get_u32_kv(gctx, "srota_turn.enc_heads", 14);
    c.enc_ffn_dim             = get_u32_kv(gctx, "srota_turn.enc_ffn_dim", 3584);
    c.enc_downsample_dim      = get_u32_kv(gctx, "srota_turn.enc_downsample_dim", 480);
    c.enc_output_dim          = get_u32_kv(gctx, "srota_turn.enc_output_dim", 1024);
    c.enc_frames_per_chunk    = get_u32_kv(gctx, "srota_turn.enc_frames_per_chunk", 13);
    c.enc_left_context_frames = get_u32_kv(gctx, "srota_turn.enc_left_context_frames", 104);
    c.fus_d_model             = get_u32_kv(gctx, "srota_turn.fus_d_model", 512);
    c.fus_layers              = get_u32_kv(gctx, "srota_turn.fus_layers", 4);
    c.fus_heads               = get_u32_kv(gctx, "srota_turn.fus_heads", 8);
    c.fus_ffn_dim             = get_u32_kv(gctx, "srota_turn.fus_ffn_dim", 2048);
    c.fus_left_context_s      = get_f32_kv(gctx, "srota_turn.fus_left_context_s", 20.0f);

    const int64_t n_tensors = gguf_get_n_tensors(gctx);
    const size_t wctx_sz = ggml_tensor_overhead() * (static_cast<size_t>(n_tensors) + 16u);
    impl_->wctx = ggml_init({wctx_sz, nullptr, /*no_alloc=*/true});
    if (!impl_->wctx) {
        if (err) *err = "SrotaTurnModel: ggml_init(wctx) failed";
        gguf_free(gctx);
        ggml_free(meta_ctx);
        return false;
    }

    // Create device tensors for every tensor except host-side mel_filters & optional vap_head
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        if (std::strcmp(name, "mel_filters") == 0 ||
            std::strcmp(name, "fus.vap_head.w") == 0 ||
            std::strcmp(name, "fus.vap_head.b") == 0) {
            continue;
        }
        ggml_tensor * src = ggml_get_tensor(meta_ctx, name);
        if (!src) continue;
        ggml_tensor * dst = ggml_dup_tensor(impl_->wctx, src);
        ggml_set_name(dst, name);
    }

    impl_->wbuf = ggml_backend_alloc_ctx_tensors(impl_->wctx, impl_->backend);
    if (!impl_->wbuf) {
        if (err) *err = "SrotaTurnModel: backend weight allocation failed";
        gguf_free(gctx);
        ggml_free(meta_ctx);
        impl_->reset();
        return false;
    }
    impl_->wbytes = ggml_backend_buffer_get_size(impl_->wbuf);

    std::ifstream ifs(gguf_path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "SrotaTurnModel: cannot reopen GGUF for streaming read";
        gguf_free(gctx);
        ggml_free(meta_ctx);
        impl_->reset();
        return false;
    }

    const size_t data_off = gguf_get_data_offset(gctx);
    std::vector<uint8_t> staging;
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        const size_t off  = data_off + gguf_get_tensor_offset(gctx, i);
        const size_t sz   = gguf_get_tensor_size(gctx, i);
        if (std::strcmp(name, "mel_filters") == 0) {
            impl_->mel_filters.resize(sz / sizeof(float));
            ifs.seekg(static_cast<std::streamoff>(off));
            ifs.read(reinterpret_cast<char *>(impl_->mel_filters.data()), static_cast<std::streamsize>(sz));
            continue;
        }
        ggml_tensor * dst = ggml_get_tensor(impl_->wctx, name);
        if (!dst) continue;
        staging.resize(sz);
        ifs.seekg(static_cast<std::streamoff>(off));
        ifs.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(sz));
        ggml_backend_tensor_set(dst, staging.data(), 0, sz);
    }

    gguf_free(gctx);
    ggml_free(meta_ctx);

    auto req = [&](const std::string & nm) -> ggml_tensor * {
        ggml_tensor * t = ggml_get_tensor(impl_->wctx, nm.c_str());
        if (!t && err) *err = "SrotaTurnModel: missing tensor " + nm;
        return t;
    };

    impl_->enc_pos_emb   = req("enc.pos_emb");
    impl_->conv2d1_w     = req("enc.conv2d1.w");
    impl_->conv2d1_b     = req("enc.conv2d1.b");
    impl_->conv2d2_w     = req("enc.conv2d2.w");
    impl_->conv2d2_b     = req("enc.conv2d2.b");
    impl_->conv2d3_w     = req("enc.conv2d3.w");
    impl_->conv2d3_b     = req("enc.conv2d3.b");
    impl_->enc_conv_out  = req("enc.conv_out.w");
    impl_->enc_ln_post_w = req("enc.ln_post.w");
    impl_->enc_ln_post_b = req("enc.ln_post.b");
    impl_->enc_proj1_w   = req("enc.proj1.w");
    impl_->enc_proj1_b   = req("enc.proj1.b");
    impl_->enc_proj2_w   = req("enc.proj2.w");
    impl_->enc_proj2_b   = req("enc.proj2.b");

    impl_->enc_layers.resize(c.enc_layers);
    for (uint32_t l = 0; l < c.enc_layers; ++l) {
        const std::string p = "enc." + std::to_string(l) + ".";
        auto & lw = impl_->enc_layers[l];
        lw.ln1_w = req(p + "ln1.w"); lw.ln1_b = req(p + "ln1.b");
        lw.qkv_w = req(p + "qkv.w"); lw.qkv_b = req(p + "qkv.b");
        lw.out_w = req(p + "out.w"); lw.out_b = req(p + "out.b");
        lw.ln2_w = req(p + "ln2.w"); lw.ln2_b = req(p + "ln2.b");
        lw.fc1_w = req(p + "fc1.w"); lw.fc1_b = req(p + "fc1.b");
        lw.fc2_w = req(p + "fc2.w"); lw.fc2_b = req(p + "fc2.b");
        if (!lw.ln1_w || !lw.qkv_w || !lw.out_w || !lw.fc1_w || !lw.fc2_w) {
            impl_->reset();
            return false;
        }
    }

    impl_->fus_in_proj_w   = req("fus.in_proj.w");
    impl_->fus_in_proj_b   = req("fus.in_proj.b");
    impl_->fus_in_norm_w   = req("fus.in_norm.w");
    impl_->fus_in_norm_b   = req("fus.in_norm.b");
    impl_->fus_channel_emb = req("fus.channel_emb");
    impl_->fus_hint_proj_w = req("fus.hint_proj.w");
    impl_->fus_hint_proj_b = req("fus.hint_proj.b");
    impl_->fus_hint_token  = req("fus.hint_token");
    impl_->fus_norm_w      = req("fus.norm.w");
    impl_->fus_norm_b      = req("fus.norm.b");
    impl_->fus_spk_w       = req("fus.speaker_head.w");
    impl_->fus_spk_b       = req("fus.speaker_head.b");

    impl_->fus_layers.resize(c.fus_layers);
    for (uint32_t l = 0; l < c.fus_layers; ++l) {
        const std::string p = "fus." + std::to_string(l) + ".";
        auto & lw = impl_->fus_layers[l];
        lw.ln1_w  = req(p + "ln1.w");  lw.ln1_b  = req(p + "ln1.b");
        lw.qkv_w  = req(p + "qkv.w");  lw.qkv_b  = req(p + "qkv.b");
        lw.proj_w = req(p + "proj.w"); lw.proj_b = req(p + "proj.b");
        lw.ln2_w  = req(p + "ln2.w");  lw.ln2_b  = req(p + "ln2.b");
        lw.fc1_w  = req(p + "fc1.w");  lw.fc1_b  = req(p + "fc1.b");
        lw.fc2_w  = req(p + "fc2.w");  lw.fc2_b  = req(p + "fc2.b");
        if (!lw.ln1_w || !lw.qkv_w || !lw.proj_w || !lw.fc1_w || !lw.fc2_w) {
            impl_->reset();
            return false;
        }
    }

    if (!impl_->enc_pos_emb || !impl_->conv2d1_w || !impl_->enc_conv_out ||
        !impl_->fus_in_proj_w || !impl_->fus_spk_w || impl_->mel_filters.size() != c.num_mel_bins * 201u) {
        if (err && err->empty()) *err = "SrotaTurnModel: incomplete GGUF weights or mel filterbank";
        impl_->reset();
        return false;
    }

    impl_->init_fft400();
    impl_->cpu_threads = std::clamp(opts.cpu_threads, 1, 6);
    impl_->mel_lo.assign(c.num_mel_bins, 0);
    impl_->mel_hi.assign(c.num_mel_bins, 201);
    for (uint32_t f = 0; f < c.num_mel_bins; ++f) {
        const float * row = impl_->mel_filters.data() + static_cast<size_t>(f) * 201u;
        int lo = 0;
        while (lo < 201 && row[lo] == 0.0f) ++lo;
        int hi = 201;
        while (hi > lo && row[hi - 1] == 0.0f) --hi;
        impl_->mel_lo[f] = lo;
        impl_->mel_hi[f] = hi;
    }
    return true;
}

std::shared_ptr<SrotaTurnModel::StreamCache> SrotaTurnModel::create_stream_cache() const {
    return std::make_shared<StreamCache>();
}

SrotaTurnResult SrotaTurnModel::infer_streaming_step(
    StreamCache &          cache,
    std::span<const float> user_pcm_16k,
    std::span<const float> agent_pcm_16k,
    std::span<const float> agent_va_50hz,
    bool                   use_va_hint) {
    if (!is_loaded()) throw std::runtime_error("SrotaTurnModel not loaded");
    return impl_->run_streaming_step(cache, user_pcm_16k, agent_pcm_16k, agent_va_50hz, use_va_hint);
}

SrotaTurnResult SrotaTurnModel::infer_stereo(
    std::span<const float> user_pcm_16k,
    std::span<const float> agent_pcm_16k) {
    if (!is_loaded()) throw std::runtime_error("SrotaTurnModel not loaded");
    return impl_->run_forward(user_pcm_16k, agent_pcm_16k, {}, /*use_va_hint=*/false);
}

SrotaTurnResult SrotaTurnModel::infer_with_agent_va(
    std::span<const float> user_pcm_16k,
    std::span<const float> agent_va_50hz) {
    if (!is_loaded()) throw std::runtime_error("SrotaTurnModel not loaded");
    return impl_->run_forward(user_pcm_16k, {}, agent_va_50hz, /*use_va_hint=*/true);
}

} // namespace llama_voice
