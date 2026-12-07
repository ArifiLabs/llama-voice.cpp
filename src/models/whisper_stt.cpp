#include "llama_voice/whisper_stt.hpp"
#include "llama_voice/reverb_tts.hpp"
#include "llama_voice/higgs_encoder.hpp"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#ifdef LLAMA_VOICE_USE_VULKAN
#include "ggml-vulkan.h"
#endif
#ifdef LLAMA_VOICE_USE_METAL
#include "ggml-metal.h"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace llama_voice {

namespace {

constexpr double kPi = 3.14159265358979323846;

uint32_t get_u32_kv(gguf_context * gctx, const char * key, uint32_t def) {
    const int64_t id = gguf_find_key(gctx, key);
    return (id >= 0) ? gguf_get_val_u32(gctx, id) : def;
}

bool get_bool_kv(gguf_context * gctx, const char * key, bool def) {
    const int64_t id = gguf_find_key(gctx, key);
    return (id >= 0) ? gguf_get_val_bool(gctx, id) : def;
}

ggml_tensor * req_tensor(ggml_context * ctx, const std::string & name, std::string * err) {
    ggml_tensor * t = ggml_get_tensor(ctx, name.c_str());
    if (!t && err) *err = "Missing Whisper GGUF tensor: " + name;
    return t;
}

// Build inverse GPT-2 bytes_to_unicode() table: unicode codepoint -> raw byte [0..255]
std::unordered_map<uint32_t, uint8_t> build_gpt2_unicode_to_byte() {
    std::array<bool, 256> direct{};
    for (int b = '!'; b <= '~'; ++b) direct[static_cast<size_t>(b)] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) direct[static_cast<size_t>(b)] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) direct[static_cast<size_t>(b)] = true;

    std::unordered_map<uint32_t, uint8_t> map;
    uint32_t extra = 256;
    for (int b = 0; b < 256; ++b) {
        if (direct[static_cast<size_t>(b)]) {
            map[static_cast<uint32_t>(b)] = static_cast<uint8_t>(b);
        } else {
            map[extra++] = static_cast<uint8_t>(b);
        }
    }
    return map;
}

std::string decode_gpt2_bpe_string(const std::string & s, const std::unordered_map<uint32_t, uint8_t> & u2b) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const uint8_t c0 = static_cast<uint8_t>(s[i]);
        uint32_t cp = 0;
        size_t len = 1;
        if (c0 < 0x80) {
            cp = c0;
        } else if ((c0 & 0xE0) == 0xC0 && i + 1 < s.size()) {
            cp = ((c0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3Fu);
            len = 2;
        } else if ((c0 & 0xF0) == 0xE0 && i + 2 < s.size()) {
            cp = ((c0 & 0x0Fu) << 12) | ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 6) |
                 (static_cast<uint8_t>(s[i + 2]) & 0x3Fu);
            len = 3;
        } else if ((c0 & 0xF8) == 0xF0 && i + 3 < s.size()) {
            cp = ((c0 & 0x07u) << 18) | ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 12) |
                 ((static_cast<uint8_t>(s[i + 2]) & 0x3Fu) << 6) | (static_cast<uint8_t>(s[i + 3]) & 0x3Fu);
            len = 4;
        }
        auto it = u2b.find(cp);
        if (it != u2b.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out.append(s, i, len);
        }
        i += len;
    }
    return out;
}

struct EncLayerWeights {
    ggml_tensor * ln1_w = nullptr, * ln1_b = nullptr;
    ggml_tensor * q_w = nullptr, * q_b = nullptr;
    ggml_tensor * k_w = nullptr;
    ggml_tensor * v_w = nullptr, * v_b = nullptr;
    ggml_tensor * qkv_w = nullptr, * qkv_b = nullptr; // load-time fused [D, 3*D], 0 extra VRAM!
    ggml_tensor * o_w = nullptr, * o_b = nullptr;
    ggml_tensor * ln2_w = nullptr, * ln2_b = nullptr;
    ggml_tensor * fc1_w = nullptr, * fc1_b = nullptr;
    ggml_tensor * fc2_w = nullptr, * fc2_b = nullptr;
};

struct DecLayerWeights {
    ggml_tensor * ln1_w = nullptr, * ln1_b = nullptr;
    ggml_tensor * sq_w = nullptr, * sq_b = nullptr;
    ggml_tensor * sk_w = nullptr;
    ggml_tensor * sv_w = nullptr, * sv_b = nullptr;
    ggml_tensor * sqkv_w = nullptr, * sqkv_b = nullptr; // load-time fused [D, 3*D], 0 extra VRAM!
    ggml_tensor * so_w = nullptr, * so_b = nullptr;
    ggml_tensor * ln_x_w = nullptr, * ln_x_b = nullptr;
    ggml_tensor * xq_w = nullptr, * xq_b = nullptr;
    ggml_tensor * xk_w = nullptr;
    ggml_tensor * xv_w = nullptr, * xv_b = nullptr;
    ggml_tensor * xkv_w = nullptr, * xkv_b = nullptr;   // load-time fused [D, 2*D], 0 extra VRAM!
    ggml_tensor * xo_w = nullptr, * xo_b = nullptr;
    ggml_tensor * ln2_w = nullptr, * ln2_b = nullptr;
    ggml_tensor * fc1_w = nullptr, * fc1_b = nullptr;
    ggml_tensor * fc2_w = nullptr, * fc2_b = nullptr;
};

ggml_tensor * ln_2d(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    ggml_tensor * n = ggml_norm(ctx, x, 1e-5f);
    n = ggml_mul(ctx, n, ggml_reshape_2d(ctx, w, w->ne[0], 1));
    return ggml_add(ctx, n, ggml_reshape_2d(ctx, b, b->ne[0], 1));
}

ggml_tensor * lin_2d(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    if (b) {
        y = ggml_add(ctx, y, ggml_reshape_2d(ctx, b, b->ne[0], 1));
    }
    return y;
}

} // namespace

struct WhisperSttModel::Impl {
    WhisperConfig cfg;
    std::string   backend_name_str;
    int           cpu_threads = 8;

    ggml_backend_t        backend      = nullptr;
    bool                  owns_backend = true;
    ggml_context *        ctx_weights  = nullptr;
    ggml_backend_buffer_t buf_weights  = nullptr;

    // Persistent GPU KV caches (cross-attention KV + decoder self-attention KV)
    ggml_context *        ctx_kv       = nullptr;
    ggml_backend_buffer_t buf_kv       = nullptr;
    std::vector<ggml_tensor *> cross_k; // [Dh, n_audio_ctx, H] F16 per dec layer
    std::vector<ggml_tensor *> cross_v; // [Dh, n_audio_ctx, H] F16 per dec layer
    std::vector<ggml_tensor *> self_k;  // [Dh, n_text_ctx, H]  F16 per dec layer
    std::vector<ggml_tensor *> self_v;  // [Dh, n_text_ctx, H]  F16 per dec layer

    ggml_gallocr_t allocr_enc     = nullptr;
    ggml_gallocr_t allocr_dec_pre = nullptr;
    ggml_gallocr_t allocr_dec_1   = nullptr;

    // Static-shape cached Encoder graph (always [2*n_audio_ctx, n_mels])
    std::vector<uint8_t> enc_cache_buf;
    ggml_context *       enc_cache_ctx  = nullptr;
    ggml_cgraph *        enc_cache_gf   = nullptr;
    ggml_tensor *        enc_cache_mel  = nullptr;

    // Static-shape cached 1-Token Decoder graph (ggml_set_rows + bucketed win_len, zero per-token alloc!)
    std::vector<uint8_t> dec1_cache_buf;
    ggml_context *       dec1_cache_ctx    = nullptr;
    ggml_cgraph *        dec1_cache_gf     = nullptr;
    ggml_tensor *        dec1_cache_tok    = nullptr;
    ggml_tensor *        dec1_cache_pos    = nullptr;
    ggml_tensor *        dec1_cache_mask   = nullptr;
    ggml_tensor *        dec1_cache_logits = nullptr;
    int64_t              dec1_cache_win    = 0;

    // Host mel frontend tables (400-pt Hann + exact mixed-radix 400=16x5x5 FFT twiddles + Slaney mel filterbank)
    std::vector<float> mel_filters; // [n_mels * 201]
    std::array<float, 400> hann400{};
    std::vector<float> dft_cos;     // [201 * 400] (used only if GGML_ARIFI_WHISPER_FAST_MEL=0)
    std::vector<float> dft_sin;     // [201 * 400]
    // Mixed-radix 400 = 16 x 25 (25 = 5 x 5) FFT precomputed twiddles:
    float tw16_re[8]{}, tw16_im[8]{};
    float tw400_re[25][16]{}, tw400_im[25][16]{};
    float tw25_re[5][5]{}, tw25_im[5][5]{};
    float w5_re[5][5]{}, w5_im[5][5]{};

    // Tokenizer
    std::vector<std::string>              vocab_raw;
    std::unordered_map<uint32_t, uint8_t> u2b;

    // Weight pointers
    ggml_tensor * enc_conv1_w = nullptr, * enc_conv1_b = nullptr;
    ggml_tensor * enc_conv2_w = nullptr, * enc_conv2_b = nullptr;
    ggml_tensor * enc_pos_emb = nullptr;
    std::vector<EncLayerWeights> enc_layers;
    ggml_tensor * enc_ln_w = nullptr, * enc_ln_b = nullptr;

    ggml_tensor * dec_tok_emb = nullptr;
    ggml_tensor * dec_pos_emb = nullptr;
    std::vector<DecLayerWeights> dec_layers;
    ggml_tensor * dec_ln_w = nullptr, * dec_ln_b = nullptr;

    ~Impl() { reset(); }

    static bool use_fast_mel_fft() {
        static const bool en = []() {
            const char * e = std::getenv("GGML_ARIFI_WHISPER_FAST_MEL");
            return !(e && std::strcmp(e, "0") == 0);
        }();
        return en;
    }

    static bool use_cached_graphs() {
        static const bool en = []() {
            const char * e = std::getenv("GGML_ARIFI_WHISPER_CACHED_GRAPH");
            return !(e && std::strcmp(e, "0") == 0);
        }();
        return en;
    }

    static bool use_fused_qkv() {
        const char * e = std::getenv("GGML_ARIFI_WHISPER_FUSED_QKV");
        return !(e && std::strcmp(e, "0") == 0);
    }

    bool qkv_fused = false;

    void init_dft_tables() {
        for (int n = 0; n < 400; ++n) {
            hann400[static_cast<size_t>(n)] = static_cast<float>(0.5 * (1.0 - std::cos(2.0 * kPi * n / 400.0)));
        }
        // Mixed-radix 400 = 16 x 25 (25 = 5 x 5) twiddles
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
        if (!use_fast_mel_fft()) {
            dft_cos.resize(201u * 400u);
            dft_sin.resize(201u * 400u);
            for (int k = 0; k < 201; ++k) {
                for (int n = 0; n < 400; ++n) {
                    const double ang = -2.0 * kPi * static_cast<double>(k * n) / 400.0;
                    dft_cos[static_cast<size_t>(k) * 400u + static_cast<size_t>(n)] = static_cast<float>(std::cos(ang));
                    dft_sin[static_cast<size_t>(k) * 400u + static_cast<size_t>(n)] = static_cast<float>(std::sin(ang));
                }
            }
        }
    }

    // Exact 400-point real-input Cooley-Tukey FFT (400 = 16 x 5 x 5) -> mag2[0..200] (~30x fewer FLOPs than O(N^2) DFT!)
    void fft400_mag2(const float * x, float * mag2) const {
        // Cooley-Tukey decomposition: n = 25*n1 + n2 (n1 in 0..15, n2 in 0..24), k = k1 + 16*k2 (k1 in 0..15, k2 in 0..24)
        // Step 1: 25 independent 16-pt radix-2 FFTs over n1 (stride 25) -> U[n2][k1]
        float u_re[25][16], u_im[25][16];
        static constexpr int bitrev16[16] = {0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};
        for (int n2 = 0; n2 < 25; ++n2) {
            float r[16], im[16];
            for (int j = 0; j < 16; ++j) {
                r[j]  = x[25 * bitrev16[j] + n2];
                im[j] = 0.0f;
            }
            // len = 2
            for (int i = 0; i < 16; i += 2) {
                const float a = r[i], b = r[i + 1];
                r[i] = a + b; r[i + 1] = a - b;
            }
            // len = 4, 8, 16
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
            // Step 2: Multiply by W_400^(n2 * k1)
            for (int k1 = 0; k1 < 16; ++k1) {
                const float wr = tw400_re[n2][k1], wi = tw400_im[n2][k1];
                u_re[n2][k1] = r[k1] * wr - im[k1] * wi;
                u_im[n2][k1] = r[k1] * wi + im[k1] * wr;
            }
        }
        // Step 3: 16 independent 25-pt (5 x 5) FFTs over n2 -> X[k1 + 16*k2] (only bins 0..200 needed!)
        for (int k1 = 0; k1 < 16; ++k1) {
            // n2 = 5*a + b (a,b in 0..4), k2 = c + 5*d (c,d in 0..4)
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
                    const int k2 = c + 5 * d;
                    const int bin = k1 + 16 * k2;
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

    void reset() {
        auto free_a = [](ggml_gallocr_t & a) { if (a) { ggml_gallocr_free(a); a = nullptr; } };
        if (enc_cache_ctx)  { ggml_free(enc_cache_ctx);  enc_cache_ctx  = nullptr; }
        enc_cache_gf = nullptr; enc_cache_mel = nullptr;
        if (dec1_cache_ctx) { ggml_free(dec1_cache_ctx); dec1_cache_ctx = nullptr; }
        dec1_cache_gf = nullptr; dec1_cache_tok = nullptr; dec1_cache_pos = nullptr;
        dec1_cache_mask = nullptr; dec1_cache_logits = nullptr; dec1_cache_win = 0;
        free_a(allocr_enc);
        free_a(allocr_dec_pre);
        free_a(allocr_dec_1);
        if (buf_kv) { ggml_backend_buffer_free(buf_kv); buf_kv = nullptr; }
        if (ctx_kv) { ggml_free(ctx_kv); ctx_kv = nullptr; }
        if (buf_weights) { ggml_backend_buffer_free(buf_weights); buf_weights = nullptr; }
        if (ctx_weights) { ggml_free(ctx_weights); ctx_weights = nullptr; }
        if (backend) {
            if (owns_backend) ggml_backend_free(backend);
            backend = nullptr;
            owns_backend = true;
        }
        cross_k.clear();
        cross_v.clear();
        self_k.clear();
        self_v.clear();
        enc_layers.clear();
        dec_layers.clear();
        mel_filters.clear();
        vocab_raw.clear();
    }

    // Exact OpenAI Whisper 30s log-mel spectrogram -> GGML layout [T_mel=3000, n_mels]
    std::vector<float> compute_log_mel(std::span<const float> audio_16k) const {
        constexpr int kNfft   = 400;
        constexpr int kHop    = 160;
        constexpr int kPad    = kNfft / 2; // 200
        constexpr int kBins   = kNfft / 2 + 1; // 201
        const int n_frames    = static_cast<int>(cfg.n_audio_ctx * 2); // 3000
        const int n_samples   = n_frames * kHop; // 480000 (30.0s)
        const int n_mels      = static_cast<int>(cfg.n_mels);

        // Pad/trim to 30s + center reflect-pad by 200 on both ends
        const int N_in = std::min<int>(static_cast<int>(audio_16k.size()), n_samples);
        std::vector<float> padded(static_cast<size_t>(n_samples + 2 * kPad), 0.0f);
        if (N_in > 0) {
            std::memcpy(padded.data() + kPad, audio_16k.data(), static_cast<size_t>(N_in) * sizeof(float));
            // Left reflect pad (matching torch.stft center=True reflect mode)
            const int lim_l = std::min(kPad, N_in - 1);
            for (int i = 0; i < lim_l; ++i) {
                padded[static_cast<size_t>(kPad - 1 - i)] = audio_16k[static_cast<size_t>(i + 1)];
            }
            // Right reflect pad only matters if audio fills the 30s window
            if (N_in == n_samples) {
                for (int i = 0; i < kPad; ++i) {
                    padded[static_cast<size_t>(kPad + n_samples + i)] = audio_16k[static_cast<size_t>(n_samples - 2 - i)];
                }
            }
        }

        // Only compute STFT on frames that overlap actual non-zero audio!
        const int active_frames = std::min(n_frames, (N_in + kPad + kHop - 1) / kHop + 2);
        std::vector<float> mel(static_cast<size_t>(n_mels) * static_cast<size_t>(n_frames), 0.0f);

        const int nw = std::max(1, std::min(cpu_threads, active_frames));
        auto worker = [&](int tid) {
            std::array<float, kNfft> win_x{};
            std::array<float, kBins> mag2{};
            for (int t = tid; t < active_frames; t += nw) {
                const float * src = padded.data() + static_cast<size_t>(t) * kHop;
                for (int n = 0; n < kNfft; ++n) {
                    win_x[static_cast<size_t>(n)] = src[n] * hann400[static_cast<size_t>(n)];
                }
                if (use_fast_mel_fft()) {
                    fft400_mag2(win_x.data(), mag2.data());
                } else {
                    for (int k = 0; k < kBins; ++k) {
                        const float * c_row = dft_cos.data() + static_cast<size_t>(k) * kNfft;
                        const float * s_row = dft_sin.data() + static_cast<size_t>(k) * kNfft;
                        float re = 0.0f, im = 0.0f;
                        for (int n = 0; n < kNfft; ++n) {
                            re += win_x[static_cast<size_t>(n)] * c_row[n];
                            im += win_x[static_cast<size_t>(n)] * s_row[n];
                        }
                        mag2[static_cast<size_t>(k)] = re * re + im * im;
                    }
                }
                for (int m = 0; m < n_mels; ++m) {
                    const float * mf = mel_filters.data() + static_cast<size_t>(m) * kBins;
                    float acc = 0.0f;
                    for (int k = 0; k < kBins; ++k) acc += mf[k] * mag2[static_cast<size_t>(k)];
                    mel[static_cast<size_t>(m) * static_cast<size_t>(n_frames) + static_cast<size_t>(t)] = acc;
                }
            }
        };
        if (nw == 1) {
            worker(0);
        } else {
            std::vector<std::thread> pool;
            for (int th = 1; th < nw; ++th) pool.emplace_back(worker, th);
            worker(0);
            for (auto & th : pool) th.join();
        }

        float max_log = -std::numeric_limits<float>::infinity();
        for (float & v : mel) {
            v = std::log10(std::max(v, 1e-10f));
            if (v > max_log) max_log = v;
        }
        const float floor_v = max_log - 8.0f;
        for (float & v : mel) {
            v = (std::max(v, floor_v) + 4.0f) * 0.25f;
        }
        return mel;
    }

    // Build & allocate the fixed-shape [2*n_audio_ctx, n_mels] Whisper encoder graph ONCE!
    void ensure_enc_graph_cached() {
        if (enc_cache_gf) return;
        const int64_t T_mel = static_cast<int64_t>(cfg.n_audio_ctx * 2); // 3000
        const int64_t T_ctx = static_cast<int64_t>(cfg.n_audio_ctx);     // 1500
        const int64_t M     = static_cast<int64_t>(cfg.n_mels);
        const int64_t D     = static_cast<int64_t>(cfg.n_audio_state);
        const int64_t H     = static_cast<int64_t>(cfg.n_audio_head);
        const int64_t Dh    = D / H;
        const float   scale = 1.0f / std::sqrt(static_cast<float>(Dh));

        const size_t max_nodes = 2048;
        const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        enc_cache_buf.resize(ctx_size);
        enc_cache_ctx = ggml_init({ctx_size, enc_cache_buf.data(), true});
        ggml_context * ctx = enc_cache_ctx;

        ggml_tensor * t_mel = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T_mel, M);
        ggml_set_input(t_mel);

        const ggml_type im1_t = (qkv_fused && enc_conv1_w->type == GGML_TYPE_F16) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        ggml_tensor * im1 = ggml_im2col(ctx, enc_conv1_w, ggml_reshape_3d(ctx, t_mel, T_mel, M, 1), 1, 0, 1, 0, 1, 0, false, im1_t);
        ggml_tensor * c1  = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, enc_conv1_w, 3 * M, D), ggml_reshape_2d(ctx, im1, 3 * M, T_mel));
        c1 = ggml_gelu_erf(ctx, ggml_add(ctx, c1, ggml_reshape_2d(ctx, enc_conv1_b, D, 1))); // [D, 3000]
        ggml_tensor * c1_t = ggml_cont(ctx, ggml_transpose(ctx, c1)); // [3000, D]

        const ggml_type im2_t = (qkv_fused && enc_conv2_w->type == GGML_TYPE_F16) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        ggml_tensor * im2 = ggml_im2col(ctx, enc_conv2_w, ggml_reshape_3d(ctx, c1_t, T_mel, D, 1), 2, 0, 1, 0, 1, 0, false, im2_t);
        ggml_tensor * x   = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, enc_conv2_w, 3 * D, D), ggml_reshape_2d(ctx, im2, 3 * D, T_ctx));
        x = ggml_gelu_erf(ctx, ggml_add(ctx, x, ggml_reshape_2d(ctx, enc_conv2_b, D, 1))); // [D, 1500]
        x = ggml_add(ctx, x, enc_pos_emb); // [D, 1500]

        for (size_t l = 0; l < enc_layers.size(); ++l) {
            const auto & lw = enc_layers[l];
            ggml_tensor * h = ln_2d(ctx, x, lw.ln1_w, lw.ln1_b);
            ggml_tensor * q = nullptr;
            ggml_tensor * k = nullptr;
            ggml_tensor * v = nullptr;
            if (lw.qkv_w) {
                ggml_tensor * qkv = lin_2d(ctx, h, lw.qkv_w, lw.qkv_b); // [3*D, T_ctx]
                q = ggml_view_3d(ctx, qkv, Dh, H, T_ctx, Dh * sizeof(float), qkv->nb[1], 0);
                k = ggml_view_3d(ctx, qkv, Dh, H, T_ctx, Dh * sizeof(float), qkv->nb[1], static_cast<size_t>(D) * sizeof(float));
                v = ggml_view_3d(ctx, qkv, Dh, H, T_ctx, Dh * sizeof(float), qkv->nb[1], static_cast<size_t>(2 * D) * sizeof(float));
            } else {
                q = ggml_reshape_3d(ctx, lin_2d(ctx, h, lw.q_w, lw.q_b), Dh, H, T_ctx);
                k = ggml_reshape_3d(ctx, lin_2d(ctx, h, lw.k_w, nullptr), Dh, H, T_ctx);
                v = ggml_reshape_3d(ctx, lin_2d(ctx, h, lw.v_w, lw.v_b), Dh, H, T_ctx);
            }

            ggml_tensor * qp = ggml_permute(ctx, q, 0, 2, 1, 3);
            ggml_tensor * kp = ggml_cpy(ctx, ggml_permute(ctx, k, 0, 2, 1, 3), ggml_new_tensor_3d(ctx, GGML_TYPE_F16, Dh, T_ctx, H));
            ggml_tensor * vp = ggml_cpy(ctx, ggml_permute(ctx, v, 0, 2, 1, 3), ggml_new_tensor_3d(ctx, GGML_TYPE_F16, Dh, T_ctx, H));
            ggml_tensor * ao = ggml_flash_attn_ext(ctx, qp, kp, vp, nullptr, scale, 0.0f, 0.0f);
            ao = ggml_reshape_2d(ctx, ao, D, T_ctx);
            x  = ggml_add(ctx, x, lin_2d(ctx, ao, lw.o_w, lw.o_b));

            ggml_tensor * h2 = ln_2d(ctx, x, lw.ln2_w, lw.ln2_b);
            ggml_tensor * ff = ggml_gelu_erf(ctx, lin_2d(ctx, h2, lw.fc1_w, lw.fc1_b));
            x  = ggml_add(ctx, x, lin_2d(ctx, ff, lw.fc2_w, lw.fc2_b));
        }
        ggml_tensor * enc_out = ln_2d(ctx, x, enc_ln_w, enc_ln_b); // [D, 1500]

        const int64_t DD  = static_cast<int64_t>(cfg.n_text_state);
        const int64_t DH  = static_cast<int64_t>(cfg.n_text_head);
        const int64_t DDh = DD / DH;
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        for (size_t l = 0; l < dec_layers.size(); ++l) {
            const auto & dl = dec_layers[l];
            ggml_tensor * xk = nullptr;
            ggml_tensor * xv = nullptr;
            if (dl.xkv_w) {
                ggml_tensor * xkv = lin_2d(ctx, enc_out, dl.xkv_w, dl.xkv_b); // [2*DD, T_ctx]
                xk = ggml_view_3d(ctx, xkv, DDh, DH, T_ctx, DDh * sizeof(float), xkv->nb[1], 0);
                xv = ggml_view_3d(ctx, xkv, DDh, DH, T_ctx, DDh * sizeof(float), xkv->nb[1], static_cast<size_t>(DD) * sizeof(float));
            } else {
                xk = ggml_reshape_3d(ctx, lin_2d(ctx, enc_out, dl.xk_w, nullptr), DDh, DH, T_ctx);
                xv = ggml_reshape_3d(ctx, lin_2d(ctx, enc_out, dl.xv_w, dl.xv_b), DDh, DH, T_ctx);
            }
            ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_permute(ctx, xk, 0, 2, 1, 3), cross_k[l]));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_permute(ctx, xv, 0, 2, 1, 3), cross_v[l]));
        }
        if (!ggml_gallocr_alloc_graph(allocr_enc, gf)) {
            ggml_free(enc_cache_ctx);
            enc_cache_ctx = nullptr;
            throw std::runtime_error("WhisperSttModel: cached encoder gallocr failed");
        }
        enc_cache_gf  = gf;
        enc_cache_mel = t_mel;
    }

    // Run Whisper encoder + precompute all decoder Cross-Attention K & V directly into GPU buf_kv!
    void run_encoder(const std::vector<float> & mel) {
        if (use_cached_graphs()) {
            ensure_enc_graph_cached();
            ggml_backend_tensor_set(enc_cache_mel, mel.data(), 0, mel.size() * sizeof(float));
            const ggml_status st = ggml_backend_graph_compute(backend, enc_cache_gf);
            if (st != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("WhisperSttModel: cached encoder graph_compute failed");
            }
            return;
        }
        const int64_t T_mel = static_cast<int64_t>(cfg.n_audio_ctx * 2); // 3000
        const int64_t T_ctx = static_cast<int64_t>(cfg.n_audio_ctx);     // 1500
        const int64_t M     = static_cast<int64_t>(cfg.n_mels);
        const int64_t D     = static_cast<int64_t>(cfg.n_audio_state);
        const int64_t H     = static_cast<int64_t>(cfg.n_audio_head);
        const int64_t Dh    = D / H;
        const float   scale = 1.0f / std::sqrt(static_cast<float>(Dh));

        const size_t max_nodes = 2048;
        const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        std::vector<uint8_t> ctx_buf(ctx_size);
        ggml_context * ctx = ggml_init({ctx_size, ctx_buf.data(), true});

        ggml_tensor * t_mel = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T_mel, M);
        ggml_set_input(t_mel);

        // Conv1 (K=3, stride=1, pad=1) + GELU
        ggml_tensor * im1 = ggml_im2col(ctx, enc_conv1_w, ggml_reshape_3d(ctx, t_mel, T_mel, M, 1), 1, 0, 1, 0, 1, 0, false, GGML_TYPE_F32);
        ggml_tensor * c1  = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, enc_conv1_w, 3 * M, D), ggml_reshape_2d(ctx, im1, 3 * M, T_mel));
        c1 = ggml_gelu_erf(ctx, ggml_add(ctx, c1, ggml_reshape_2d(ctx, enc_conv1_b, D, 1))); // [D, 3000]
        ggml_tensor * c1_t = ggml_cont(ctx, ggml_transpose(ctx, c1)); // [3000, D]

        // Conv2 (K=3, stride=2, pad=1) + GELU
        ggml_tensor * im2 = ggml_im2col(ctx, enc_conv2_w, ggml_reshape_3d(ctx, c1_t, T_mel, D, 1), 2, 0, 1, 0, 1, 0, false, GGML_TYPE_F32);
        ggml_tensor * x   = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, enc_conv2_w, 3 * D, D), ggml_reshape_2d(ctx, im2, 3 * D, T_ctx));
        x = ggml_gelu_erf(ctx, ggml_add(ctx, x, ggml_reshape_2d(ctx, enc_conv2_b, D, 1))); // [D, 1500]
        x = ggml_add(ctx, x, enc_pos_emb); // [D, 1500]

        for (size_t l = 0; l < enc_layers.size(); ++l) {
            const auto & lw = enc_layers[l];
            ggml_tensor * h = ln_2d(ctx, x, lw.ln1_w, lw.ln1_b);
            ggml_tensor * q = nullptr;
            ggml_tensor * k = nullptr;
            ggml_tensor * v = nullptr;
            if (lw.qkv_w) {
                ggml_tensor * qkv = lin_2d(ctx, h, lw.qkv_w, lw.qkv_b);
                q = ggml_view_3d(ctx, qkv, Dh, H, T_ctx, Dh * sizeof(float), qkv->nb[1], 0);
                k = ggml_view_3d(ctx, qkv, Dh, H, T_ctx, Dh * sizeof(float), qkv->nb[1], static_cast<size_t>(D) * sizeof(float));
                v = ggml_view_3d(ctx, qkv, Dh, H, T_ctx, Dh * sizeof(float), qkv->nb[1], static_cast<size_t>(2 * D) * sizeof(float));
            } else {
                q = ggml_reshape_3d(ctx, lin_2d(ctx, h, lw.q_w, lw.q_b), Dh, H, T_ctx);
                k = ggml_reshape_3d(ctx, lin_2d(ctx, h, lw.k_w, nullptr), Dh, H, T_ctx);
                v = ggml_reshape_3d(ctx, lin_2d(ctx, h, lw.v_w, lw.v_b), Dh, H, T_ctx);
            }

            ggml_tensor * qp = ggml_permute(ctx, q, 0, 2, 1, 3); // [Dh, T_ctx, H]
            ggml_tensor * kp = ggml_cpy(ctx, ggml_permute(ctx, k, 0, 2, 1, 3), ggml_new_tensor_3d(ctx, GGML_TYPE_F16, Dh, T_ctx, H));
            ggml_tensor * vp = ggml_cpy(ctx, ggml_permute(ctx, v, 0, 2, 1, 3), ggml_new_tensor_3d(ctx, GGML_TYPE_F16, Dh, T_ctx, H));
            ggml_tensor * ao = ggml_flash_attn_ext(ctx, qp, kp, vp, nullptr, scale, 0.0f, 0.0f); // [Dh, H, T_ctx]
            ao = ggml_reshape_2d(ctx, ao, D, T_ctx);
            x  = ggml_add(ctx, x, lin_2d(ctx, ao, lw.o_w, lw.o_b));

            ggml_tensor * h2 = ln_2d(ctx, x, lw.ln2_w, lw.ln2_b);
            ggml_tensor * ff = ggml_gelu_erf(ctx, lin_2d(ctx, h2, lw.fc1_w, lw.fc1_b));
            x  = ggml_add(ctx, x, lin_2d(ctx, ff, lw.fc2_w, lw.fc2_b));
        }
        ggml_tensor * enc_out = ln_2d(ctx, x, enc_ln_w, enc_ln_b); // [D, 1500]

        // Project and store all decoder cross-attention K & V once into persistent buf_kv!
        const int64_t DD  = static_cast<int64_t>(cfg.n_text_state);
        const int64_t DH  = static_cast<int64_t>(cfg.n_text_head);
        const int64_t DDh = DD / DH;
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        for (size_t l = 0; l < dec_layers.size(); ++l) {
            const auto & dl = dec_layers[l];
            ggml_tensor * xk = nullptr;
            ggml_tensor * xv = nullptr;
            if (dl.xkv_w) {
                ggml_tensor * xkv = lin_2d(ctx, enc_out, dl.xkv_w, dl.xkv_b);
                xk = ggml_view_3d(ctx, xkv, DDh, DH, T_ctx, DDh * sizeof(float), xkv->nb[1], 0);
                xv = ggml_view_3d(ctx, xkv, DDh, DH, T_ctx, DDh * sizeof(float), xkv->nb[1], static_cast<size_t>(DD) * sizeof(float));
            } else {
                xk = ggml_reshape_3d(ctx, lin_2d(ctx, enc_out, dl.xk_w, nullptr), DDh, DH, T_ctx);
                xv = ggml_reshape_3d(ctx, lin_2d(ctx, enc_out, dl.xv_w, dl.xv_b), DDh, DH, T_ctx);
            }
            ggml_tensor * ck = ggml_cpy(ctx, ggml_permute(ctx, xk, 0, 2, 1, 3), cross_k[l]);
            ggml_tensor * cv = ggml_cpy(ctx, ggml_permute(ctx, xv, 0, 2, 1, 3), cross_v[l]);
            ggml_build_forward_expand(gf, ck);
            ggml_build_forward_expand(gf, cv);
        }

        if (!ggml_gallocr_alloc_graph(allocr_enc, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("WhisperSttModel: encoder gallocr failed");
        }
        ggml_backend_tensor_set(t_mel, mel.data(), 0, mel.size() * sizeof(float));
        const ggml_status st = ggml_backend_graph_compute(backend, gf);
        if (st != GGML_STATUS_SUCCESS) {
            ggml_free(ctx);
            throw std::runtime_error("WhisperSttModel: encoder graph_compute failed");
        }
        ggml_free(ctx);
    }

    // Build & cache bucketed static-shape 1-token Whisper decoder graph (zero per-token ggml_init/gallocr!)
    void ensure_dec1_graph_cached(int64_t min_kv) {
        int64_t want_win = 64;
        if (min_kv > 256)      want_win = static_cast<int64_t>(cfg.n_text_ctx);
        else if (min_kv > 128) want_win = std::min<int64_t>(256, cfg.n_text_ctx);
        else if (min_kv > 64)  want_win = std::min<int64_t>(128, cfg.n_text_ctx);
        else                   want_win = std::min<int64_t>(64,  cfg.n_text_ctx);
        if (dec1_cache_gf && dec1_cache_win == want_win) return;

        if (dec1_cache_ctx) { ggml_free(dec1_cache_ctx); dec1_cache_ctx = nullptr; }
        dec1_cache_gf = nullptr;

        const int64_t D     = static_cast<int64_t>(cfg.n_text_state);
        const int64_t H     = static_cast<int64_t>(cfg.n_text_head);
        const int64_t Dh    = D / H;
        const float   scale = 1.0f / std::sqrt(static_cast<float>(Dh));
        const size_t  max_nodes = 2048;
        const size_t  ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        dec1_cache_buf.resize(ctx_size);
        dec1_cache_ctx = ggml_init({ctx_size, dec1_cache_buf.data(), true});
        ggml_context * ctx = dec1_cache_ctx;

        ggml_tensor * t_tok  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_tensor * t_pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_tensor * t_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, want_win, 64, 1, 1);
        ggml_set_input(t_tok);
        ggml_set_input(t_pos);
        ggml_set_input(t_mask);

        ggml_tensor * tok_e = ggml_get_rows(ctx, dec_tok_emb, t_tok); // [D, 1]
        ggml_tensor * pos_e = ggml_get_rows(ctx, dec_pos_emb, t_pos); // [D, 1]
        ggml_tensor * x     = ggml_add(ctx, tok_e, pos_e);            // [D, 1]

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        for (size_t l = 0; l < dec_layers.size(); ++l) {
            const auto & dl = dec_layers[l];
            ggml_tensor * h  = ln_2d(ctx, x, dl.ln1_w, dl.ln1_b);
            ggml_tensor * sq = nullptr;
            ggml_tensor * sk = nullptr;
            ggml_tensor * sv = nullptr;
            if (dl.sqkv_w) {
                ggml_tensor * qkv = lin_2d(ctx, h, dl.sqkv_w, dl.sqkv_b); // [3*D, 1]
                sq = ggml_view_3d(ctx, qkv, Dh, 1, H, Dh * sizeof(float), Dh * sizeof(float), 0);
                sk = ggml_view_3d(ctx, qkv, Dh, 1, H, Dh * sizeof(float), Dh * sizeof(float), static_cast<size_t>(D) * sizeof(float));
                sv = ggml_view_3d(ctx, qkv, Dh, 1, H, Dh * sizeof(float), Dh * sizeof(float), static_cast<size_t>(2 * D) * sizeof(float));
            } else {
                sq = ggml_reshape_3d(ctx, lin_2d(ctx, h, dl.sq_w, dl.sq_b), Dh, 1, H);
                sk = ggml_reshape_3d(ctx, lin_2d(ctx, h, dl.sk_w, nullptr), Dh, 1, H);
                sv = ggml_reshape_3d(ctx, lin_2d(ctx, h, dl.sv_w, dl.sv_b), Dh, 1, H);
            }

            ggml_tensor * sk_win = ggml_view_3d(ctx, self_k[l], Dh, want_win, H, self_k[l]->nb[1], self_k[l]->nb[2], 0);
            ggml_tensor * sv_win = ggml_view_3d(ctx, self_v[l], Dh, want_win, H, self_v[l]->nb[1], self_v[l]->nb[2], 0);
            ggml_tensor * sk_upd = ggml_set_rows(ctx, sk_win, sk, t_pos);
            ggml_tensor * sv_upd = ggml_set_rows(ctx, sv_win, sv, t_pos);
            ggml_build_forward_expand(gf, sk_upd);
            ggml_build_forward_expand(gf, sv_upd);

            ggml_tensor * sao = ggml_flash_attn_ext(ctx, sq, sk_upd, sv_upd, t_mask, scale, 0.0f, 0.0f); // [Dh, H, 1]
            sao = ggml_reshape_2d(ctx, sao, D, 1);
            x   = ggml_add(ctx, x, lin_2d(ctx, sao, dl.so_w, dl.so_b));

            ggml_tensor * hx  = ln_2d(ctx, x, dl.ln_x_w, dl.ln_x_b);
            ggml_tensor * xq  = ggml_reshape_3d(ctx, lin_2d(ctx, hx, dl.xq_w, dl.xq_b), Dh, 1, H);
            ggml_tensor * xao = ggml_flash_attn_ext(ctx, xq, cross_k[l], cross_v[l], nullptr, scale, 0.0f, 0.0f);
            xao = ggml_reshape_2d(ctx, xao, D, 1);
            x   = ggml_add(ctx, x, lin_2d(ctx, xao, dl.xo_w, dl.xo_b));

            ggml_tensor * h2 = ln_2d(ctx, x, dl.ln2_w, dl.ln2_b);
            ggml_tensor * ff = ggml_gelu_erf(ctx, lin_2d(ctx, h2, dl.fc1_w, dl.fc1_b));
            x   = ggml_add(ctx, x, lin_2d(ctx, ff, dl.fc2_w, dl.fc2_b));
        }

        x = ln_2d(ctx, x, dec_ln_w, dec_ln_b);
        ggml_tensor * logits = ggml_mul_mat(ctx, dec_tok_emb, x); // [n_vocab, 1]
        ggml_set_output(logits);
        ggml_build_forward_expand(gf, logits);

        if (!ggml_gallocr_alloc_graph(allocr_dec_1, gf)) {
            ggml_free(dec1_cache_ctx);
            dec1_cache_ctx = nullptr;
            throw std::runtime_error("WhisperSttModel: cached dec1 gallocr failed");
        }
        dec1_cache_gf     = gf;
        dec1_cache_tok    = t_tok;
        dec1_cache_pos    = t_pos;
        dec1_cache_mask   = t_mask;
        dec1_cache_logits = logits;
        dec1_cache_win    = want_win;
    }

    // Run one decoder step (prefill n_tok > 1 or incremental 1-token decode) -> logits [n_vocab]
    std::vector<float> run_decoder_step(const std::vector<int32_t> & tokens, int n_past) {
        const int64_t N     = static_cast<int64_t>(tokens.size());
        const int64_t N_kv  = static_cast<int64_t>(n_past) + N;
        if (N == 1 && use_cached_graphs()) {
            ensure_dec1_graph_cached(N_kv);
            const int32_t tok_id = tokens[0];
            const int32_t pos_id = static_cast<int32_t>(n_past);
            ggml_backend_tensor_set(dec1_cache_tok, &tok_id, 0, sizeof(int32_t));
            ggml_backend_tensor_set(dec1_cache_pos, &pos_id, 0, sizeof(int32_t));
            // Update only row 0 of [win_len, 64] mask (win_len * 2 bytes = 128 bytes for win=64!)
            std::vector<ggml_fp16_t> mrow(static_cast<size_t>(dec1_cache_win), ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity()));
            const ggml_fp16_t zero_f16 = ggml_fp32_to_fp16(0.0f);
            for (int64_t j = 0; j < N_kv; ++j) mrow[static_cast<size_t>(j)] = zero_f16;
            ggml_backend_tensor_set(dec1_cache_mask, mrow.data(), 0, mrow.size() * sizeof(ggml_fp16_t));
            const ggml_status st = ggml_backend_graph_compute(backend, dec1_cache_gf);
            if (st != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("WhisperSttModel: cached dec1 graph_compute failed");
            }
            std::vector<float> out(cfg.n_vocab);
            ggml_backend_tensor_get(dec1_cache_logits, out.data(), 0, out.size() * sizeof(float));
            return out;
        }
        const int64_t D     = static_cast<int64_t>(cfg.n_text_state);
        const int64_t H     = static_cast<int64_t>(cfg.n_text_head);
        const int64_t Dh    = D / H;
        const float   scale = 1.0f / std::sqrt(static_cast<float>(Dh));
        const bool    need_mask = (N > 1);
        const int64_t N_pad = GGML_PAD(N, 64);

        const size_t max_nodes = 2048;
        const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        std::vector<uint8_t> ctx_buf(ctx_size);
        ggml_context * ctx = ggml_init({ctx_size, ctx_buf.data(), true});

        ggml_tensor * t_tok  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N);
        ggml_set_input(t_tok);
        ggml_tensor * t_mask = nullptr;
        if (need_mask) {
            t_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, N_kv, N_pad, 1, 1);
            ggml_set_input(t_mask);
        }

        ggml_tensor * tok_e = ggml_get_rows(ctx, dec_tok_emb, t_tok); // [D, N]
        ggml_tensor * pos_e = ggml_view_2d(ctx, dec_pos_emb, D, N, dec_pos_emb->nb[1], static_cast<size_t>(n_past) * dec_pos_emb->nb[1]);
        ggml_tensor * x     = ggml_add(ctx, tok_e, pos_e); // [D, N]

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);

        for (size_t l = 0; l < dec_layers.size(); ++l) {
            const auto & dl = dec_layers[l];

            // 1. Causal Self-Attention with GPU KV cache
            ggml_tensor * h  = ln_2d(ctx, x, dl.ln1_w, dl.ln1_b);
            ggml_tensor * sq = nullptr;
            ggml_tensor * sk = nullptr;
            ggml_tensor * sv = nullptr;
            if (dl.sqkv_w) {
                ggml_tensor * qkv = lin_2d(ctx, h, dl.sqkv_w, dl.sqkv_b); // [3*D, N]
                sq = ggml_view_3d(ctx, qkv, Dh, H, N, Dh * sizeof(float), qkv->nb[1], 0);
                sk = ggml_view_3d(ctx, qkv, Dh, H, N, Dh * sizeof(float), qkv->nb[1], static_cast<size_t>(D) * sizeof(float));
                sv = ggml_view_3d(ctx, qkv, Dh, H, N, Dh * sizeof(float), qkv->nb[1], static_cast<size_t>(2 * D) * sizeof(float));
            } else {
                sq = ggml_reshape_3d(ctx, lin_2d(ctx, h, dl.sq_w, dl.sq_b), Dh, H, N);
                sk = ggml_reshape_3d(ctx, lin_2d(ctx, h, dl.sk_w, nullptr), Dh, H, N);
                sv = ggml_reshape_3d(ctx, lin_2d(ctx, h, dl.sv_w, dl.sv_b), Dh, H, N);
            }

            // Store new K, V slices into persistent self_k[l] / self_v[l] [Dh, n_text_ctx, H] F16
            ggml_tensor * sk_dst = ggml_view_3d(ctx, self_k[l], Dh, N, H, self_k[l]->nb[1], self_k[l]->nb[2],
                                                static_cast<size_t>(n_past) * self_k[l]->nb[1]);
            ggml_tensor * sv_dst = ggml_view_3d(ctx, self_v[l], Dh, N, H, self_v[l]->nb[1], self_v[l]->nb[2],
                                                static_cast<size_t>(n_past) * self_v[l]->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_permute(ctx, sk, 0, 2, 1, 3), sk_dst));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_permute(ctx, sv, 0, 2, 1, 3), sv_dst));

            ggml_tensor * sk_all = ggml_view_3d(ctx, self_k[l], Dh, N_kv, H, self_k[l]->nb[1], self_k[l]->nb[2], 0);
            ggml_tensor * sv_all = ggml_view_3d(ctx, self_v[l], Dh, N_kv, H, self_v[l]->nb[1], self_v[l]->nb[2], 0);
            ggml_tensor * sq_p   = ggml_permute(ctx, sq, 0, 2, 1, 3); // [Dh, N, H]
            ggml_tensor * sao    = ggml_flash_attn_ext(ctx, sq_p, sk_all, sv_all, t_mask, scale, 0.0f, 0.0f); // [Dh, H, N]
            sao = ggml_reshape_2d(ctx, sao, D, N);
            x   = ggml_add(ctx, x, lin_2d(ctx, sao, dl.so_w, dl.so_b));

            // 2. Cross-Attention using precomputed GPU cross_k[l], cross_v[l]
            ggml_tensor * hx   = ln_2d(ctx, x, dl.ln_x_w, dl.ln_x_b);
            ggml_tensor * xq   = ggml_reshape_3d(ctx, lin_2d(ctx, hx, dl.xq_w, dl.xq_b), Dh, H, N);
            ggml_tensor * xq_p = ggml_permute(ctx, xq, 0, 2, 1, 3); // [Dh, N, H]
            ggml_tensor * xao  = ggml_flash_attn_ext(ctx, xq_p, cross_k[l], cross_v[l], nullptr, scale, 0.0f, 0.0f); // [Dh, H, N]
            xao = ggml_reshape_2d(ctx, xao, D, N);
            x   = ggml_add(ctx, x, lin_2d(ctx, xao, dl.xo_w, dl.xo_b));

            // 3. FFN
            ggml_tensor * h2 = ln_2d(ctx, x, dl.ln2_w, dl.ln2_b);
            ggml_tensor * ff = ggml_gelu_erf(ctx, lin_2d(ctx, h2, dl.fc1_w, dl.fc1_b));
            x   = ggml_add(ctx, x, lin_2d(ctx, ff, dl.fc2_w, dl.fc2_b));
        }

        x = ln_2d(ctx, x, dec_ln_w, dec_ln_b); // [D, N]
        ggml_tensor * last_h = (N > 1)
            ? ggml_cont(ctx, ggml_view_2d(ctx, x, D, 1, x->nb[1], static_cast<size_t>(N - 1) * x->nb[1]))
            : x;
        ggml_tensor * logits = ggml_mul_mat(ctx, dec_tok_emb, last_h); // [n_vocab, 1]
        ggml_set_output(logits);
        ggml_build_forward_expand(gf, logits);

        ggml_gallocr_t alloc = need_mask ? allocr_dec_pre : allocr_dec_1;
        if (!ggml_gallocr_alloc_graph(alloc, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("WhisperSttModel: decoder gallocr failed");
        }

        ggml_backend_tensor_set(t_tok, tokens.data(), 0, tokens.size() * sizeof(int32_t));
        if (need_mask) {
            std::vector<float> mf32(static_cast<size_t>(N_kv * N_pad), -std::numeric_limits<float>::infinity());
            for (int64_t i = 0; i < N; ++i) {
                for (int64_t j = 0; j <= n_past + i; ++j) {
                    mf32[static_cast<size_t>(i * N_kv + j)] = 0.0f;
                }
            }
            std::vector<ggml_fp16_t> mf16(mf32.size());
            ggml_fp32_to_fp16_row(mf32.data(), mf16.data(), static_cast<int64_t>(mf32.size()));
            ggml_backend_tensor_set(t_mask, mf16.data(), 0, mf16.size() * sizeof(ggml_fp16_t));
        }

        const ggml_status st = ggml_backend_graph_compute(backend, gf);
        if (st != GGML_STATUS_SUCCESS) {
            ggml_free(ctx);
            throw std::runtime_error("WhisperSttModel: decoder graph_compute failed");
        }
        std::vector<float> out(cfg.n_vocab);
        ggml_backend_tensor_get(logits, out.data(), 0, out.size() * sizeof(float));
        ggml_free(ctx);
        return out;
    }
};

WhisperSttModel::WhisperSttModel() : impl_(std::make_unique<Impl>()) {}
WhisperSttModel::~WhisperSttModel() = default;
WhisperSttModel::WhisperSttModel(WhisperSttModel &&) noexcept = default;
WhisperSttModel & WhisperSttModel::operator=(WhisperSttModel &&) noexcept = default;

bool WhisperSttModel::is_whisper_gguf(const std::string & gguf_path) {
    gguf_init_params gp{true, nullptr};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!gctx) return false;
    bool is_w = false;
    const int64_t id = gguf_find_key(gctx, "general.architecture");
    if (id >= 0) {
        const char * arch = gguf_get_val_str(gctx, id);
        if (arch && std::strcmp(arch, "whisper") == 0) is_w = true;
    }
    gguf_free(gctx);
    return is_w;
}

bool WhisperSttModel::is_loaded() const noexcept {
    return impl_ && impl_->backend != nullptr && impl_->buf_weights != nullptr;
}

void WhisperSttModel::unload() {
    if (impl_) impl_->reset();
}

const WhisperConfig & WhisperSttModel::config() const noexcept { return impl_->cfg; }
const std::string & WhisperSttModel::backend_name() const noexcept { return impl_->backend_name_str; }
void * WhisperSttModel::raw_backend() const noexcept { return impl_ ? static_cast<void *>(impl_->backend) : nullptr; }

bool WhisperSttModel::load(const std::string & gguf_path, WhisperLoadOptions opts, std::string * err) {
    impl_->reset();
    impl_->cpu_threads = std::max(1, opts.cpu_threads);

    if (opts.shared_backend) {
        impl_->backend      = static_cast<ggml_backend_t>(opts.shared_backend);
        impl_->owns_backend = false;
    } else {
        impl_->backend      = static_cast<ggml_backend_t>(create_shared_gpu_backend(opts.use_vulkan, opts.gpu_device, impl_->cpu_threads));
        impl_->owns_backend = true;
    }
    if (!impl_->backend) {
        if (err) *err = "Failed to initialize backend for WhisperSttModel";
        return false;
    }
    impl_->backend_name_str = ggml_backend_name(impl_->backend);

    ggml_context * ctx_meta = nullptr;
    gguf_init_params gp{true, &ctx_meta};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!gctx || !ctx_meta) {
        if (err) *err = "Failed to open Whisper GGUF: " + gguf_path;
        if (gctx) gguf_free(gctx);
        impl_->reset();
        return false;
    }

    auto & c = impl_->cfg;
    c.n_mels          = get_u32_kv(gctx, "whisper.n_mels", 80);
    c.n_vocab         = get_u32_kv(gctx, "whisper.n_vocab", 51865);
    c.n_audio_ctx     = get_u32_kv(gctx, "whisper.n_audio_ctx", 1500);
    c.n_audio_state   = get_u32_kv(gctx, "whisper.n_audio_state", 384);
    c.n_audio_head    = get_u32_kv(gctx, "whisper.n_audio_head", 6);
    c.n_audio_layer   = get_u32_kv(gctx, "whisper.n_audio_layer", 4);
    c.n_audio_ffn     = get_u32_kv(gctx, "whisper.n_audio_ffn", c.n_audio_state * 4);
    c.n_text_ctx      = get_u32_kv(gctx, "whisper.n_text_ctx", 448);
    c.n_text_state    = get_u32_kv(gctx, "whisper.n_text_state", c.n_audio_state);
    c.n_text_head     = get_u32_kv(gctx, "whisper.n_text_head", c.n_audio_head);
    c.n_text_layer    = get_u32_kv(gctx, "whisper.n_text_layer", c.n_audio_layer);
    c.n_text_ffn      = get_u32_kv(gctx, "whisper.n_text_ffn", c.n_text_state * 4);
    c.is_multilingual = get_bool_kv(gctx, "whisper.is_multilingual", true);
    c.sot_id          = static_cast<int32_t>(get_u32_kv(gctx, "whisper.sot_id", 50258));
    c.eot_id          = static_cast<int32_t>(get_u32_kv(gctx, "whisper.eot_id", 50257));
    c.transcribe_id   = static_cast<int32_t>(get_u32_kv(gctx, "whisper.transcribe_id", 50359));
    c.translate_id    = static_cast<int32_t>(get_u32_kv(gctx, "whisper.translate_id", 50358));
    c.notimestamps_id = static_cast<int32_t>(get_u32_kv(gctx, "whisper.notimestamps_id", 50363));
    c.nospeech_id     = static_cast<int32_t>(get_u32_kv(gctx, "whisper.nospeech_id", 50362));
    c.ts_begin_id     = static_cast<int32_t>(get_u32_kv(gctx, "whisper.ts_begin_id", 50364));

    c.lang_to_id.clear();
    const int64_t lc_key = gguf_find_key(gctx, "whisper.lang_codes");
    const int64_t li_key = gguf_find_key(gctx, "whisper.lang_ids");
    if (lc_key >= 0 && li_key >= 0) {
        const size_t n = std::min(gguf_get_arr_n(gctx, lc_key), gguf_get_arr_n(gctx, li_key));
        const uint32_t * ids = static_cast<const uint32_t *>(gguf_get_arr_data(gctx, li_key));
        for (size_t i = 0; i < n; ++i) {
            c.lang_to_id[gguf_get_arr_str(gctx, lc_key, i)] = static_cast<int32_t>(ids[i]);
        }
    }

    const int64_t tok_key = gguf_find_key(gctx, "tokenizer.ggml.tokens");
    if (tok_key >= 0) {
        const size_t n = gguf_get_arr_n(gctx, tok_key);
        impl_->vocab_raw.resize(n);
        for (size_t i = 0; i < n; ++i) {
            impl_->vocab_raw[i] = gguf_get_arr_str(gctx, tok_key, i);
        }
    }
    impl_->u2b = build_gpt2_unicode_to_byte();
    impl_->init_dft_tables();

    // Load-time zero-VRAM raw-byte QKV/KV fusion (GGML_ARIFI_WHISPER_FUSED_QKV=0|1, works on F16/Q8_0/Q5_0/etc.)
    struct FusedGroup {
        std::string              name;
        std::vector<std::string> src_names; // empty entry = zero-fill D floats (for biasless K)
        bool                     is_bias = false;
        int64_t                  zero_len = 0;
        ggml_tensor *            dst = nullptr;
    };
    std::vector<FusedGroup> fused_groups;
    std::unordered_map<std::string, bool> skipped_names;
    const bool want_fuse = Impl::use_fused_qkv();
    bool can_fuse = want_fuse;

    auto check_same_w = [&](const std::string & a, const std::string & b, const std::string & d = "") -> bool {
        ggml_tensor * ta = ggml_get_tensor(ctx_meta, a.c_str());
        ggml_tensor * tb = ggml_get_tensor(ctx_meta, b.c_str());
        if (!ta || !tb || ta->type != tb->type || ta->ne[0] != tb->ne[0]) return false;
        if (!d.empty()) {
            ggml_tensor * td = ggml_get_tensor(ctx_meta, d.c_str());
            if (!td || ta->type != td->type || ta->ne[0] != td->ne[0]) return false;
        }
        return true;
    };

    if (can_fuse) {
        for (uint32_t l = 0; l < c.n_audio_layer && can_fuse; ++l) {
            const std::string p = "encoder.layers." + std::to_string(l);
            if (!check_same_w(p + ".self_attn.q_proj.weight", p + ".self_attn.k_proj.weight", p + ".self_attn.v_proj.weight")) {
                can_fuse = false;
            }
        }
        for (uint32_t l = 0; l < c.n_text_layer && can_fuse; ++l) {
            const std::string p = "decoder.layers." + std::to_string(l);
            if (!check_same_w(p + ".self_attn.q_proj.weight", p + ".self_attn.k_proj.weight", p + ".self_attn.v_proj.weight") ||
                !check_same_w(p + ".encoder_attn.k_proj.weight", p + ".encoder_attn.v_proj.weight")) {
                can_fuse = false;
            }
        }
    }
    impl_->qkv_fused = can_fuse;

    const int64_t n_tensors = gguf_get_n_tensors(gctx);
    std::unordered_map<std::string, int64_t> name_to_tid;
    name_to_tid.reserve(static_cast<size_t>(n_tensors));
    for (int64_t i = 0; i < n_tensors; ++i) {
        name_to_tid[gguf_get_tensor_name(gctx, i)] = i;
    }

    if (can_fuse) {
        for (uint32_t l = 0; l < c.n_audio_layer; ++l) {
            const std::string p = "encoder.layers." + std::to_string(l);
            const std::string qw = p + ".self_attn.q_proj.weight";
            const std::string kw = p + ".self_attn.k_proj.weight";
            const std::string vw = p + ".self_attn.v_proj.weight";
            const std::string qb = p + ".self_attn.q_proj.bias";
            const std::string vb = p + ".self_attn.v_proj.bias";
            skipped_names[qw] = skipped_names[kw] = skipped_names[vw] = true;
            skipped_names[qb] = skipped_names[vb] = true;
            fused_groups.push_back({p + ".self_attn.qkv_proj.weight", {qw, kw, vw}, false, 0, nullptr});
            fused_groups.push_back({p + ".self_attn.qkv_proj.bias",   {qb, "", vb}, true,  static_cast<int64_t>(c.n_audio_state), nullptr});
        }
        for (uint32_t l = 0; l < c.n_text_layer; ++l) {
            const std::string p = "decoder.layers." + std::to_string(l);
            const std::string sqw = p + ".self_attn.q_proj.weight";
            const std::string skw = p + ".self_attn.k_proj.weight";
            const std::string svw = p + ".self_attn.v_proj.weight";
            const std::string sqb = p + ".self_attn.q_proj.bias";
            const std::string svb = p + ".self_attn.v_proj.bias";
            const std::string xkw = p + ".encoder_attn.k_proj.weight";
            const std::string xvw = p + ".encoder_attn.v_proj.weight";
            const std::string xvb = p + ".encoder_attn.v_proj.bias";
            skipped_names[sqw] = skipped_names[skw] = skipped_names[svw] = true;
            skipped_names[sqb] = skipped_names[svb] = true;
            skipped_names[xkw] = skipped_names[xvw] = skipped_names[xvb] = true;
            fused_groups.push_back({p + ".self_attn.qkv_proj.weight",   {sqw, skw, svw}, false, 0, nullptr});
            fused_groups.push_back({p + ".self_attn.qkv_proj.bias",     {sqb, "",  svb}, true,  static_cast<int64_t>(c.n_text_state), nullptr});
            fused_groups.push_back({p + ".encoder_attn.kv_proj.weight", {xkw, xvw},      false, 0, nullptr});
            fused_groups.push_back({p + ".encoder_attn.kv_proj.bias",   {"",  xvb},      true,  static_cast<int64_t>(c.n_text_state), nullptr});
        }
    }
    // Host-only mel_filters never needs GPU VRAM!
    skipped_names["mel_filters"] = true;

    const size_t wctx_sz = ggml_tensor_overhead() * (static_cast<size_t>(n_tensors) + fused_groups.size() + 32u);
    impl_->ctx_weights = ggml_init({wctx_sz, nullptr, true});
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * cname = gguf_get_tensor_name(gctx, i);
        if (skipped_names.count(cname)) continue;
        ggml_tensor * src = ggml_get_tensor(ctx_meta, cname);
        if (!src) continue;
        ggml_tensor * dst = ggml_dup_tensor(impl_->ctx_weights, src);
        ggml_set_name(dst, cname);
    }
    for (auto & fg : fused_groups) {
        if (fg.is_bias) {
            int64_t total_n = 0;
            for (const auto & sn : fg.src_names) {
                total_n += sn.empty() ? fg.zero_len : ggml_get_tensor(ctx_meta, sn.c_str())->ne[0];
            }
            fg.dst = ggml_new_tensor_1d(impl_->ctx_weights, GGML_TYPE_F32, total_n);
        } else {
            ggml_tensor * t0 = ggml_get_tensor(ctx_meta, fg.src_names[0].c_str());
            int64_t rows = 0;
            for (const auto & sn : fg.src_names) rows += ggml_get_tensor(ctx_meta, sn.c_str())->ne[1];
            fg.dst = ggml_new_tensor_2d(impl_->ctx_weights, t0->type, t0->ne[0], rows);
        }
        ggml_set_name(fg.dst, fg.name.c_str());
    }

    impl_->buf_weights = ggml_backend_alloc_ctx_tensors(impl_->ctx_weights, impl_->backend);
    if (!impl_->buf_weights) {
        if (err) *err = "Failed to allocate Whisper weights on " + impl_->backend_name_str;
        gguf_free(gctx);
        ggml_free(ctx_meta);
        impl_->reset();
        return false;
    }
    ggml_backend_buffer_set_usage(impl_->buf_weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::ifstream fin(gguf_path, std::ios::binary);
    if (!fin) {
        if (err) *err = "Failed to open Whisper GGUF for streaming: " + gguf_path;
        gguf_free(gctx);
        ggml_free(ctx_meta);
        impl_->reset();
        return false;
    }

    const size_t data_offset = gguf_get_data_offset(gctx);
    std::vector<uint8_t> staging;
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * cname = gguf_get_tensor_name(gctx, i);
        if (std::strcmp(cname, "mel_filters") == 0) {
            const size_t nbytes = gguf_get_tensor_size(gctx, i);
            const size_t offset = data_offset + gguf_get_tensor_offset(gctx, i);
            impl_->mel_filters.resize(nbytes / sizeof(float));
            fin.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
            if (!fin.read(reinterpret_cast<char *>(impl_->mel_filters.data()), static_cast<std::streamsize>(nbytes))) {
                if (err) *err = "Short read on Whisper mel_filters";
                gguf_free(gctx);
                ggml_free(ctx_meta);
                impl_->reset();
                return false;
            }
            continue;
        }
        if (skipped_names.count(cname)) continue;
        ggml_tensor * t = ggml_get_tensor(impl_->ctx_weights, cname);
        if (!t) continue;
        const size_t nbytes = ggml_nbytes(t);
        const size_t offset = data_offset + gguf_get_tensor_offset(gctx, i);
        staging.resize(nbytes);
        fin.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        if (!fin.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(nbytes))) {
            if (err) *err = std::string("Short read on Whisper tensor: ") + cname;
            gguf_free(gctx);
            ggml_free(ctx_meta);
            impl_->reset();
            return false;
        }
        ggml_backend_tensor_set(t, staging.data(), 0, nbytes);
    }
    for (const auto & fg : fused_groups) {
        size_t dst_off = 0;
        for (const auto & sn : fg.src_names) {
            if (sn.empty()) {
                const size_t nb = static_cast<size_t>(fg.zero_len) * sizeof(float);
                staging.assign(nb, 0u);
                ggml_backend_tensor_set(fg.dst, staging.data(), dst_off, nb);
                dst_off += nb;
            } else {
                const int64_t tid = name_to_tid.at(sn);
                const size_t nb   = gguf_get_tensor_size(gctx, tid);
                const size_t off  = data_offset + gguf_get_tensor_offset(gctx, tid);
                staging.resize(nb);
                fin.seekg(static_cast<std::streamoff>(off), std::ios::beg);
                if (!fin.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(nb))) {
                    if (err) *err = "Short read on Whisper fused tensor: " + sn;
                    gguf_free(gctx);
                    ggml_free(ctx_meta);
                    impl_->reset();
                    return false;
                }
                ggml_backend_tensor_set(fg.dst, staging.data(), dst_off, nb);
                dst_off += nb;
            }
        }
    }
    gguf_free(gctx);
    ggml_free(ctx_meta);

    if (impl_->mel_filters.size() != static_cast<size_t>(c.n_mels) * 201u) {
        if (err) *err = "Invalid or missing mel_filters tensor in Whisper GGUF";
        impl_->reset();
        return false;
    }

    ggml_context * ctx_w = impl_->ctx_weights;
    // Bind encoder & decoder weight pointers
    impl_->enc_conv1_w = req_tensor(ctx_w, "encoder.conv1.weight", err);
    impl_->enc_conv1_b = req_tensor(ctx_w, "encoder.conv1.bias", err);
    impl_->enc_conv2_w = req_tensor(ctx_w, "encoder.conv2.weight", err);
    impl_->enc_conv2_b = req_tensor(ctx_w, "encoder.conv2.bias", err);
    impl_->enc_pos_emb = req_tensor(ctx_w, "encoder.embed_positions.weight", err);
    impl_->enc_ln_w    = req_tensor(ctx_w, "encoder.layer_norm.weight", err);
    impl_->enc_ln_b    = req_tensor(ctx_w, "encoder.layer_norm.bias", err);
    if (!impl_->enc_conv1_w || !impl_->enc_conv2_w || !impl_->enc_pos_emb || !impl_->enc_ln_w) {
        impl_->reset();
        return false;
    }

    impl_->enc_layers.resize(c.n_audio_layer);
    for (uint32_t l = 0; l < c.n_audio_layer; ++l) {
        const std::string p = "encoder.layers." + std::to_string(l);
        auto & lw = impl_->enc_layers[l];
        lw.ln1_w = req_tensor(ctx_w, p + ".self_attn_layer_norm.weight", err);
        lw.ln1_b = req_tensor(ctx_w, p + ".self_attn_layer_norm.bias", err);
        if (can_fuse) {
            lw.qkv_w = req_tensor(ctx_w, p + ".self_attn.qkv_proj.weight", err);
            lw.qkv_b = req_tensor(ctx_w, p + ".self_attn.qkv_proj.bias", err);
        } else {
            lw.q_w = req_tensor(ctx_w, p + ".self_attn.q_proj.weight", err);
            lw.q_b = req_tensor(ctx_w, p + ".self_attn.q_proj.bias", err);
            lw.k_w = req_tensor(ctx_w, p + ".self_attn.k_proj.weight", err);
            lw.v_w = req_tensor(ctx_w, p + ".self_attn.v_proj.weight", err);
            lw.v_b = req_tensor(ctx_w, p + ".self_attn.v_proj.bias", err);
        }
        lw.o_w   = req_tensor(ctx_w, p + ".self_attn.out_proj.weight", err);
        lw.o_b   = req_tensor(ctx_w, p + ".self_attn.out_proj.bias", err);
        lw.ln2_w = req_tensor(ctx_w, p + ".final_layer_norm.weight", err);
        lw.ln2_b = req_tensor(ctx_w, p + ".final_layer_norm.bias", err);
        lw.fc1_w = req_tensor(ctx_w, p + ".fc1.weight", err);
        lw.fc1_b = req_tensor(ctx_w, p + ".fc1.bias", err);
        lw.fc2_w = req_tensor(ctx_w, p + ".fc2.weight", err);
        lw.fc2_b = req_tensor(ctx_w, p + ".fc2.bias", err);
        if (!lw.ln1_w || (!lw.qkv_w && (!lw.q_w || !lw.k_w || !lw.v_w)) || !lw.o_w || !lw.fc1_w || !lw.fc2_w) {
            impl_->reset();
            return false;
        }
    }

    impl_->dec_tok_emb = req_tensor(ctx_w, "decoder.embed_tokens.weight", err);
    impl_->dec_pos_emb = req_tensor(ctx_w, "decoder.embed_positions.weight", err);
    impl_->dec_ln_w    = req_tensor(ctx_w, "decoder.layer_norm.weight", err);
    impl_->dec_ln_b    = req_tensor(ctx_w, "decoder.layer_norm.bias", err);
    if (!impl_->dec_tok_emb || !impl_->dec_pos_emb || !impl_->dec_ln_w) {
        impl_->reset();
        return false;
    }

    impl_->dec_layers.resize(c.n_text_layer);
    for (uint32_t l = 0; l < c.n_text_layer; ++l) {
        const std::string p = "decoder.layers." + std::to_string(l);
        auto & dl = impl_->dec_layers[l];
        dl.ln1_w  = req_tensor(ctx_w, p + ".self_attn_layer_norm.weight", err);
        dl.ln1_b  = req_tensor(ctx_w, p + ".self_attn_layer_norm.bias", err);
        if (can_fuse) {
            dl.sqkv_w = req_tensor(ctx_w, p + ".self_attn.qkv_proj.weight", err);
            dl.sqkv_b = req_tensor(ctx_w, p + ".self_attn.qkv_proj.bias", err);
        } else {
            dl.sq_w   = req_tensor(ctx_w, p + ".self_attn.q_proj.weight", err);
            dl.sq_b   = req_tensor(ctx_w, p + ".self_attn.q_proj.bias", err);
            dl.sk_w   = req_tensor(ctx_w, p + ".self_attn.k_proj.weight", err);
            dl.sv_w   = req_tensor(ctx_w, p + ".self_attn.v_proj.weight", err);
            dl.sv_b   = req_tensor(ctx_w, p + ".self_attn.v_proj.bias", err);
        }
        dl.so_w   = req_tensor(ctx_w, p + ".self_attn.out_proj.weight", err);
        dl.so_b   = req_tensor(ctx_w, p + ".self_attn.out_proj.bias", err);
        dl.ln_x_w = req_tensor(ctx_w, p + ".encoder_attn_layer_norm.weight", err);
        dl.ln_x_b = req_tensor(ctx_w, p + ".encoder_attn_layer_norm.bias", err);
        dl.xq_w   = req_tensor(ctx_w, p + ".encoder_attn.q_proj.weight", err);
        dl.xq_b   = req_tensor(ctx_w, p + ".encoder_attn.q_proj.bias", err);
        if (can_fuse) {
            dl.xkv_w = req_tensor(ctx_w, p + ".encoder_attn.kv_proj.weight", err);
            dl.xkv_b = req_tensor(ctx_w, p + ".encoder_attn.kv_proj.bias", err);
        } else {
            dl.xk_w   = req_tensor(ctx_w, p + ".encoder_attn.k_proj.weight", err);
            dl.xv_w   = req_tensor(ctx_w, p + ".encoder_attn.v_proj.weight", err);
            dl.xv_b   = req_tensor(ctx_w, p + ".encoder_attn.v_proj.bias", err);
        }
        dl.xo_w   = req_tensor(ctx_w, p + ".encoder_attn.out_proj.weight", err);
        dl.xo_b   = req_tensor(ctx_w, p + ".encoder_attn.out_proj.bias", err);
        dl.ln2_w  = req_tensor(ctx_w, p + ".final_layer_norm.weight", err);
        dl.ln2_b  = req_tensor(ctx_w, p + ".final_layer_norm.bias", err);
        dl.fc1_w  = req_tensor(ctx_w, p + ".fc1.weight", err);
        dl.fc1_b  = req_tensor(ctx_w, p + ".fc1.bias", err);
        dl.fc2_w  = req_tensor(ctx_w, p + ".fc2.weight", err);
        dl.fc2_b  = req_tensor(ctx_w, p + ".fc2.bias", err);
        if (!dl.ln1_w || (!dl.sqkv_w && (!dl.sq_w || !dl.sk_w || !dl.sv_w)) || !dl.xq_w ||
            (!dl.xkv_w && (!dl.xk_w || !dl.xv_w)) || !dl.fc1_w || !dl.fc2_w) {
            impl_->reset();
            return false;
        }
    }

    // Allocate persistent GPU KV caches (cross-attention + self-attention, F16)
    const size_t n_kv_tensors = static_cast<size_t>(c.n_text_layer) * 4u + 4u;
    impl_->ctx_kv = ggml_init({ggml_tensor_overhead() * n_kv_tensors, nullptr, true});
    const int64_t DH  = static_cast<int64_t>(c.n_text_head);
    const int64_t DDh = static_cast<int64_t>(c.n_text_state) / DH;
    impl_->cross_k.resize(c.n_text_layer);
    impl_->cross_v.resize(c.n_text_layer);
    impl_->self_k.resize(c.n_text_layer);
    impl_->self_v.resize(c.n_text_layer);
    for (uint32_t l = 0; l < c.n_text_layer; ++l) {
        impl_->cross_k[l] = ggml_new_tensor_3d(impl_->ctx_kv, GGML_TYPE_F16, DDh, c.n_audio_ctx, DH);
        impl_->cross_v[l] = ggml_new_tensor_3d(impl_->ctx_kv, GGML_TYPE_F16, DDh, c.n_audio_ctx, DH);
        impl_->self_k[l]  = ggml_new_tensor_3d(impl_->ctx_kv, GGML_TYPE_F16, DDh, c.n_text_ctx, DH);
        impl_->self_v[l]  = ggml_new_tensor_3d(impl_->ctx_kv, GGML_TYPE_F16, DDh, c.n_text_ctx, DH);
    }
    impl_->buf_kv = ggml_backend_alloc_ctx_tensors(impl_->ctx_kv, impl_->backend);
    if (!impl_->buf_kv) {
        if (err) *err = "Failed to allocate Whisper KV cache on " + impl_->backend_name_str;
        impl_->reset();
        return false;
    }

    const auto buft = ggml_backend_get_default_buffer_type(impl_->backend);
    impl_->allocr_enc     = ggml_gallocr_new(buft);
    impl_->allocr_dec_pre = ggml_gallocr_new(buft);
    impl_->allocr_dec_1   = ggml_gallocr_new(buft);
    if (!impl_->allocr_enc || !impl_->allocr_dec_pre || !impl_->allocr_dec_1) {
        impl_->reset();
        return false;
    }
    return true;
}

std::string WhisperSttModel::decode_tokens(std::span<const int32_t> tokens) const {
    if (!impl_) return {};
    std::string out;
    for (int32_t id : tokens) {
        if (id < 0 || id >= impl_->cfg.eot_id || static_cast<size_t>(id) >= impl_->vocab_raw.size()) continue;
        out += decode_gpt2_bpe_string(impl_->vocab_raw[static_cast<size_t>(id)], impl_->u2b);
    }
    size_t a = 0;
    while (a < out.size() && std::isspace(static_cast<unsigned char>(out[a]))) ++a;
    size_t b = out.size();
    while (b > a && std::isspace(static_cast<unsigned char>(out[b - 1]))) --b;
    return out.substr(a, b - a);
}

namespace {

std::string format_ts_srt(double sec, char sep) {
    if (sec < 0.0) sec = 0.0;
    const int64_t total_ms = static_cast<int64_t>(std::llround(sec * 1000.0));
    const int64_t hrs = total_ms / 3600000;
    const int64_t min = (total_ms / 60000) % 60;
    const int64_t s   = (total_ms / 1000) % 60;
    const int64_t ms  = total_ms % 1000;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%02lld:%02lld:%02lld%c%03lld",
                  static_cast<long long>(hrs), static_cast<long long>(min),
                  static_cast<long long>(s), sep, static_cast<long long>(ms));
    return buf;
}

std::string escape_json_str(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c >= 0x20) out.push_back(static_cast<char>(c));
    }
    return out;
}

// Find lowest-RMS silence boundary in [min_sec, max_sec] within chunk `src` (16 kHz)
size_t find_vad_split_sample(std::span<const float> chunk_16k, double min_sec = 20.0, double max_sec = 30.0) {
    const size_t sr = 16000;
    const size_t n = chunk_16k.size();
    const size_t lo = std::min(n, static_cast<size_t>(min_sec * sr));
    const size_t hi = std::min(n, static_cast<size_t>(max_sec * sr));
    const size_t win = 3200; // 200 ms window
    const size_t hop = 800;  // 50 ms step
    if (hi <= lo + win) return n;

    double best_energy = std::numeric_limits<double>::infinity();
    size_t best_pos = hi;
    // Scan backward from hi to lo so we take the latest silence boundary (closest to 30s) on ties
    for (size_t pos = hi - win; ; ) {
        double e = 0.0;
        for (size_t i = 0; i < win; ++i) {
            const double v = chunk_16k[pos + i];
            e += v * v;
        }
        if (e < best_energy) {
            best_energy = e;
            best_pos = pos + win / 2;
        }
        if (pos < lo + hop) break;
        pos -= hop;
    }
    return best_pos;
}

} // namespace

std::string WhisperSttModel::format_srt(const std::vector<WhisperSegment> & segments) {
    std::string out;
    int idx = 1;
    for (const auto & seg : segments) {
        if (seg.text.empty()) continue;
        out += std::to_string(idx++) + "\n";
        out += format_ts_srt(seg.start_s, ',') + " --> " + format_ts_srt(seg.end_s, ',') + "\n";
        out += seg.text + "\n\n";
    }
    return out;
}

std::string WhisperSttModel::format_vtt(const std::vector<WhisperSegment> & segments) {
    std::string out = "WEBVTT\n\n";
    for (const auto & seg : segments) {
        if (seg.text.empty()) continue;
        out += format_ts_srt(seg.start_s, '.') + " --> " + format_ts_srt(seg.end_s, '.') + "\n";
        out += seg.text + "\n\n";
    }
    return out;
}

std::string WhisperSttModel::format_verbose_json(const WhisperResult & result, const std::string & language) {
    std::string out = "{\"task\":\"transcribe\",\"language\":\"" + escape_json_str(language.empty() ? "en" : language) + "\"";
    char num[64];
    std::snprintf(num, sizeof(num), ",\"duration\":%.3f", result.audio_s);
    out += num;
    out += ",\"text\":\"" + escape_json_str(result.text) + "\",\"segments\":[";
    bool first = true;
    int id = 0;
    for (const auto & seg : result.segments) {
        if (seg.text.empty()) continue;
        if (!first) out += ",";
        first = false;
        std::snprintf(num, sizeof(num), "{\"id\":%d,\"start\":%.2f,\"end\":%.2f,\"text\":\"",
                      id++, seg.start_s, seg.end_s);
        out += num;
        out += escape_json_str(seg.text) + "\"}";
    }
    out += "]}";
    return out;
}

WhisperResult WhisperSttModel::transcribe(
    std::span<const float>   audio,
    uint32_t                 sample_rate,
    WhisperTranscribeOptions opts) {
    if (!is_loaded()) throw std::runtime_error("WhisperSttModel::transcribe called before load()");
    WhisperResult total_res;
    if (audio.empty()) return total_res;

    const auto t_start = std::chrono::steady_clock::now();
    std::vector<float> wav16;
    std::span<const float> src = audio;
    if (sample_rate != 16000) {
        wav16 = HiggsCodecEncoder::resample_sinc(audio, static_cast<int>(sample_rate), 16000, false);
        src   = wav16;
    }
    total_res.audio_s = static_cast<double>(src.size()) / 16000.0;

    const auto & c = impl_->cfg;
    const size_t chunk_samples = static_cast<size_t>(c.n_audio_ctx) * 2u * 160u; // 480000 (30s)
    const bool use_ts = opts.timestamps && (c.ts_begin_id > c.eot_id) &&
                        (static_cast<uint32_t>(c.ts_begin_id + 1500) < c.n_vocab);

    // Build prompt tokens once
    std::vector<int32_t> prompt;
    prompt.push_back(c.sot_id);
    if (c.is_multilingual) {
        auto it = c.lang_to_id.find(opts.language.empty() ? "en" : opts.language);
        if (it == c.lang_to_id.end()) it = c.lang_to_id.find("en");
        if (it != c.lang_to_id.end()) prompt.push_back(it->second);
        prompt.push_back(opts.translate && c.translate_id > 0 ? c.translate_id : c.transcribe_id);
    }
    if (!use_ts && c.notimestamps_id > 0) {
        prompt.push_back(c.notimestamps_id);
    }

    const int max_gen = std::min<int>(
        opts.max_tokens > 0 ? opts.max_tokens : 224,
        static_cast<int>(c.n_text_ctx) - static_cast<int>(prompt.size()) - 1);

    std::string full_text;
    size_t off = 0;
    while (off < src.size()) {
        const size_t rem = src.size() - off;
        size_t len = std::min(chunk_samples, rem);
        if (!use_ts && opts.vad_longform && rem > chunk_samples) {
            len = find_vad_split_sample(src.subspan(off, chunk_samples), 20.0, 30.0);
        }
        const double chunk_off_s = static_cast<double>(off) / 16000.0;
        const double chunk_dur_s = static_cast<double>(len) / 16000.0;
        const int32_t max_ts_id  = use_ts
            ? std::min<int32_t>(static_cast<int32_t>(c.n_vocab) - 1,
                                c.ts_begin_id + static_cast<int32_t>(std::ceil(chunk_dur_s / 0.02)) + 2)
            : c.ts_begin_id;

        const auto tm0 = std::chrono::steady_clock::now();
        auto mel = impl_->compute_log_mel(src.subspan(off, len));
        const auto tm1 = std::chrono::steady_clock::now();
        impl_->run_encoder(mel);
        const auto te1 = std::chrono::steady_clock::now();

        auto pick_best_plain = [&](const std::vector<float> & logits, bool allow_eot) -> int32_t {
            int32_t best = c.eot_id;
            float best_v = -std::numeric_limits<float>::infinity();
            const int32_t limit = std::min<int32_t>(static_cast<int32_t>(logits.size()), c.eot_id + 1);
            for (int32_t id = 0; id < limit; ++id) {
                if (id == c.eot_id && !allow_eot) continue;
                if (logits[static_cast<size_t>(id)] > best_v) {
                    best_v = logits[static_cast<size_t>(id)];
                    best   = id;
                }
            }
            return best;
        };

        // OpenAI Whisper ApplyTimestampRules-compatible greedy selector
        int32_t last_ts_id = c.ts_begin_id;
        auto pick_best_ts = [&](const std::vector<float> & logits, const std::vector<int32_t> & gen) -> int32_t {
            const int32_t vocab_lim = static_cast<int32_t>(logits.size());
            const int32_t ts_hi     = std::min<int32_t>(vocab_lim - 1, max_ts_id);
            const bool is_first     = gen.empty();
            const bool last_was_ts  = !gen.empty() && gen.back() >= c.ts_begin_id;
            const bool prev2_was_ts = gen.size() >= 2 && gen[gen.size() - 2] >= c.ts_begin_id;

            // Step 0: must pick opening timestamp anywhere within the chunk duration
            if (is_first) {
                int32_t best = c.ts_begin_id;
                float best_v = -std::numeric_limits<float>::infinity();
                for (int32_t id = c.ts_begin_id; id <= ts_hi; ++id) {
                    if (logits[static_cast<size_t>(id)] > best_v) {
                        best_v = logits[static_cast<size_t>(id)];
                        best   = id;
                    }
                }
                return best;
            }

            // Right after an opening timestamp (<|t0|> at step 1 or after a closing <|t_prev|>): must emit text
            if (last_was_ts && (gen.size() == 1 || prev2_was_ts)) {
                return pick_best_plain(logits, /*allow_eot=*/false);
            }

            // Right after a closing timestamp (preceded by text): must emit EOT or next opening timestamp >= last_ts_id
            if (last_was_ts && !prev2_was_ts) {
                int32_t best = c.eot_id;
                float best_v = logits[static_cast<size_t>(c.eot_id)];
                for (int32_t id = std::max(c.ts_begin_id, last_ts_id); id <= ts_hi; ++id) {
                    if (logits[static_cast<size_t>(id)] > best_v) {
                        best_v = logits[static_cast<size_t>(id)];
                        best   = id;
                    }
                }
                return best;
            }

            // Inside text: compare best text token vs timestamp probability mass (logsumexp of valid timestamps)
            int32_t best_text = 0;
            float best_text_v = -std::numeric_limits<float>::infinity();
            for (int32_t id = 0; id < c.eot_id && id < vocab_lim; ++id) {
                if (logits[static_cast<size_t>(id)] > best_text_v) {
                    best_text_v = logits[static_cast<size_t>(id)];
                    best_text   = id;
                }
            }
            int32_t best_ts = std::min(ts_hi, std::max(c.ts_begin_id, last_ts_id + 1));
            float best_ts_v = -std::numeric_limits<float>::infinity();
            const int32_t ts_lo = std::max(c.ts_begin_id, last_ts_id + 1);
            for (int32_t id = ts_lo; id <= ts_hi; ++id) {
                if (logits[static_cast<size_t>(id)] > best_ts_v) {
                    best_ts_v = logits[static_cast<size_t>(id)];
                    best_ts   = id;
                }
            }
            // Sum timestamp probability mass in log-space (exact OpenAI Whisper rule)
            double ts_lse = -std::numeric_limits<double>::infinity();
            if (best_ts_v > -1e30f) {
                double sum_exp = 0.0;
                for (int32_t id = ts_lo; id <= ts_hi; ++id) {
                    sum_exp += std::exp(static_cast<double>(logits[static_cast<size_t>(id)] - best_ts_v));
                }
                ts_lse = static_cast<double>(best_ts_v) + std::log(std::max(sum_exp, 1e-12));
            }
            if (ts_lse > static_cast<double>(best_text_v)) {
                return best_ts;
            }
            return best_text;
        };

        // Prefill prompt tokens -> first generated token
        auto logits = impl_->run_decoder_step(prompt, 0);
        int n_past  = static_cast<int>(prompt.size());
        std::vector<int32_t> gen;
        int32_t next_tok = use_ts ? pick_best_ts(logits, gen) : pick_best_plain(logits, /*allow_eot=*/true);

        for (int step = 0; step < max_gen && next_tok != c.eot_id; ++step) {
            gen.push_back(next_tok);
            total_res.tokens.push_back(next_tok);
            if (use_ts && next_tok >= c.ts_begin_id) {
                last_ts_id = next_tok;
            }
            const size_t gsz = gen.size();
            if (gsz >= 6 && gen[gsz - 1] == gen[gsz - 2] && gen[gsz - 2] == gen[gsz - 3] &&
                gen[gsz - 3] == gen[gsz - 4] && gen[gsz - 4] == gen[gsz - 5]) {
                break;
            }
            if (gsz >= 9 &&
                gen[gsz - 1] == gen[gsz - 4] && gen[gsz - 2] == gen[gsz - 5] && gen[gsz - 3] == gen[gsz - 6] &&
                gen[gsz - 4] == gen[gsz - 7] && gen[gsz - 5] == gen[gsz - 8] && gen[gsz - 6] == gen[gsz - 9]) {
                break;
            }
            logits   = impl_->run_decoder_step({next_tok}, n_past);
            n_past  += 1;
            next_tok = use_ts ? pick_best_ts(logits, gen) : pick_best_plain(logits, /*allow_eot=*/true);
        }
        const auto td1 = std::chrono::steady_clock::now();

        total_res.mel_ms    += std::chrono::duration<double, std::milli>(tm1 - tm0).count();
        total_res.encode_ms += std::chrono::duration<double, std::milli>(te1 - tm1).count();
        total_res.decode_ms += std::chrono::duration<double, std::milli>(td1 - te1).count();

        double last_closed_ts_s = 0.0;
        if (use_ts) {
            // Parse paired timestamp segments: <|t_start|> text... <|t_end|>
            double cur_start = 0.0;
            bool has_start = false;
            std::vector<int32_t> seg_toks;
            for (int32_t id : gen) {
                if (id >= c.ts_begin_id) {
                    const double ts_s = static_cast<double>(id - c.ts_begin_id) * 0.02;
                    if (!has_start) {
                        cur_start = ts_s;
                        has_start = true;
                        seg_toks.clear();
                    } else if (!seg_toks.empty()) {
                        const std::string stext = decode_tokens(seg_toks);
                        if (!stext.empty()) {
                            WhisperSegment seg;
                            seg.start_s = chunk_off_s + cur_start;
                            seg.end_s   = chunk_off_s + std::min(ts_s, chunk_dur_s);
                            if (seg.end_s < seg.start_s) seg.end_s = seg.start_s;
                            seg.text    = stext;
                            seg.tokens  = seg_toks;
                            total_res.segments.push_back(std::move(seg));
                            if (!full_text.empty()) full_text += " ";
                            full_text += stext;
                        }
                        last_closed_ts_s = ts_s;
                        has_start = false;
                        seg_toks.clear();
                    } else {
                        cur_start = ts_s;
                    }
                } else if (id >= 0 && id < c.eot_id) {
                    if (!has_start) {
                        cur_start = 0.0;
                        has_start = true;
                    }
                    seg_toks.push_back(id);
                }
            }
            if (!seg_toks.empty()) {
                const std::string stext = decode_tokens(seg_toks);
                if (!stext.empty()) {
                    WhisperSegment seg;
                    seg.start_s = chunk_off_s + cur_start;
                    seg.end_s   = chunk_off_s + chunk_dur_s;
                    seg.text    = stext;
                    seg.tokens  = seg_toks;
                    total_res.segments.push_back(std::move(seg));
                    if (!full_text.empty()) full_text += " ";
                    full_text += stext;
                }
            }
        } else {
            const std::string chunk_text = decode_tokens(gen);
            if (!chunk_text.empty()) {
                WhisperSegment seg;
                seg.start_s = chunk_off_s;
                seg.end_s   = chunk_off_s + chunk_dur_s;
                seg.text    = chunk_text;
                seg.tokens  = gen;
                total_res.segments.push_back(std::move(seg));
                if (!full_text.empty()) full_text += " ";
                full_text += chunk_text;
            }
        }

        // Advance seek offset cleanly: if timestamp-seeking on >30s audio found a closed segment boundary, seek there!
        if (use_ts && rem > chunk_samples && last_closed_ts_s >= 5.0 && last_closed_ts_s < 29.5) {
            off += static_cast<size_t>(std::llround(last_closed_ts_s * 16000.0));
        } else if (use_ts && opts.vad_longform && rem > chunk_samples) {
            off += find_vad_split_sample(src.subspan(off, chunk_samples), 20.0, 30.0);
        } else {
            off += len;
        }
    }

    total_res.text     = std::move(full_text);
    total_res.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    return total_res;
}

} // namespace llama_voice
