#include "llama_voice/wakeword.hpp"

#include <ggml.h>
#include <gguf.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <unordered_map>

namespace llama_voice {

namespace {

constexpr float kPi = 3.14159265358979323846f;

inline float emb_act(float x) noexcept {
    // exact branchless embedding_model.tflite activation: max(-0.4, LeakyReLU(x, 0.2)) = max(-0.4, max(x, 0.2*x))
    const float lrelu = (x > 0.2f * x) ? x : (0.2f * x);
    return (lrelu > -0.4f) ? lrelu : -0.4f;
}

inline float sigmoid_f(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

// Precomputed 512-point radix-2 FFT tables (identical to melspectrogram.tflite STFT to 5.6e-8)
struct Fft512Tables {
    std::array<uint16_t, 512> bitrev{};
    std::array<float, 256>    tw_re{};
    std::array<float, 256>    tw_im{};

    Fft512Tables() {
        for (int i = 0; i < 512; ++i) {
            int rev = 0;
            for (int b = 0; b < 9; ++b) {
                rev = (rev << 1) | ((i >> b) & 1);
            }
            bitrev[static_cast<size_t>(i)] = static_cast<uint16_t>(rev);
        }
        for (int k = 0; k < 256; ++k) {
            const double ang = -2.0 * 3.14159265358979323846 * static_cast<double>(k) / 512.0;
            tw_re[static_cast<size_t>(k)] = static_cast<float>(std::cos(ang));
            tw_im[static_cast<size_t>(k)] = static_cast<float>(std::sin(ang));
        }
    }
};

const Fft512Tables & fft512_tables() {
    static const Fft512Tables kTables;
    return kTables;
}

// Compute 257-bin power spectrum of a real 512-sample windowed frame via in-place radix-2 FFT.
void rfft512_power(const float * x_win, float * power_257) noexcept {
    const auto & tbl = fft512_tables();
    alignas(64) float re[512];
    alignas(64) float im[512];

    for (int i = 0; i < 512; ++i) {
        re[i] = x_win[tbl.bitrev[static_cast<size_t>(i)]];
        im[i] = 0.0f;
    }

    for (int len = 2; len <= 512; len <<= 1) {
        const int half = len >> 1;
        const int step = 512 / len;
        for (int i = 0; i < 512; i += len) {
            for (int j = 0; j < half; ++j) {
                const int tw = j * step;
                const float wr = tbl.tw_re[static_cast<size_t>(tw)];
                const float wi = tbl.tw_im[static_cast<size_t>(tw)];
                const int u = i + j;
                const int v = u + half;
                const float tr = re[v] * wr - im[v] * wi;
                const float ti = re[v] * wi + im[v] * wr;
                re[v] = re[u] - tr;
                im[v] = im[u] - ti;
                re[u] += tr;
                im[u] += ti;
            }
        }
    }

    for (int b = 0; b < 257; ++b) {
        power_257[b] = re[b] * re[b] + im[b] * im[b];
    }
}

// Cache- and SIMD-friendly SGEMM: C[M, N] = act(A[M, K] * B[K, N] + bias[N])
// B is pre-packed row-major [K, N] so inner loops over N (always 24, 48, 72, or 96!)
// auto-vectorize cleanly into contiguous AVX-512 / AVX2 FMA streams with 4-row register blocking.
void sgemm_bias_act(
    const float * __restrict A,
    const float * __restrict B,
    const float * __restrict bias,
    float * __restrict C,
    int M, int K, int N,
    bool apply_emb_act) noexcept {

    int m = 0;
    for (; m + 4 <= M; m += 4) {
        const float * a0 = A + static_cast<size_t>(m + 0) * K;
        const float * a1 = A + static_cast<size_t>(m + 1) * K;
        const float * a2 = A + static_cast<size_t>(m + 2) * K;
        const float * a3 = A + static_cast<size_t>(m + 3) * K;
        float * c0 = C + static_cast<size_t>(m + 0) * N;
        float * c1 = C + static_cast<size_t>(m + 1) * N;
        float * c2 = C + static_cast<size_t>(m + 2) * N;
        float * c3 = C + static_cast<size_t>(m + 3) * N;

        // Tile N in chunks of 24 (exact divisor of 24, 48, 72, 96!) so 4*24 floats live in registers/L1
        for (int n0 = 0; n0 < N; n0 += 24) {
            const int nb = std::min(24, N - n0);
            alignas(64) float acc0[24];
            alignas(64) float acc1[24];
            alignas(64) float acc2[24];
            alignas(64) float acc3[24];
            for (int j = 0; j < nb; ++j) {
                const float bv = bias[n0 + j];
                acc0[j] = bv;
                acc1[j] = bv;
                acc2[j] = bv;
                acc3[j] = bv;
            }
            for (int k = 0; k < K; ++k) {
                const float * bw = B + static_cast<size_t>(k) * N + n0;
                const float v0 = a0[k];
                const float v1 = a1[k];
                const float v2 = a2[k];
                const float v3 = a3[k];
                for (int j = 0; j < nb; ++j) {
                    const float w = bw[j];
                    acc0[j] += v0 * w;
                    acc1[j] += v1 * w;
                    acc2[j] += v2 * w;
                    acc3[j] += v3 * w;
                }
            }
            if (apply_emb_act) {
                for (int j = 0; j < nb; ++j) {
                    c0[n0 + j] = emb_act(acc0[j]);
                    c1[n0 + j] = emb_act(acc1[j]);
                    c2[n0 + j] = emb_act(acc2[j]);
                    c3[n0 + j] = emb_act(acc3[j]);
                }
            } else {
                for (int j = 0; j < nb; ++j) {
                    c0[n0 + j] = acc0[j];
                    c1[n0 + j] = acc1[j];
                    c2[n0 + j] = acc2[j];
                    c3[n0 + j] = acc3[j];
                }
            }
        }
    }

    for (; m < M; ++m) {
        const float * a0 = A + static_cast<size_t>(m) * K;
        float * c0 = C + static_cast<size_t>(m) * N;
        for (int n0 = 0; n0 < N; n0 += 24) {
            const int nb = std::min(24, N - n0);
            alignas(64) float acc0[24];
            for (int j = 0; j < nb; ++j) acc0[j] = bias[n0 + j];
            for (int k = 0; k < K; ++k) {
                const float * bw = B + static_cast<size_t>(k) * N + n0;
                const float v0 = a0[k];
                for (int j = 0; j < nb; ++j) acc0[j] += v0 * bw[j];
            }
            if (apply_emb_act) {
                for (int j = 0; j < nb; ++j) c0[n0 + j] = emb_act(acc0[j]);
            } else {
                for (int j = 0; j < nb; ++j) c0[n0 + j] = acc0[j];
            }
        }
    }
}

// Fast im2col + packed SGEMM Conv2D (NHWC, stride=(1,1), SAME or VALID)
// w_packed is pre-transposed to [Kh * Kw * Cin, Cout].
void conv2d_nhwc_fast(
    const float * in, int H, int W, int Cin,
    const float * w_packed, const float * bias,
    int Cout, int Kh, int Kw,
    bool pad_same, bool apply_emb_act,
    float * col_buf,
    float * out, int & out_H, int & out_W) noexcept {

    const int pad_h = pad_same ? (Kh - 1) / 2 : 0;
    const int pad_w = pad_same ? (Kw - 1) / 2 : 0;
    out_H = pad_same ? H : (H - Kh + 1);
    out_W = pad_same ? W : (W - Kw + 1);
    const int K = Kh * Kw * Cin;
    const int M = out_H * out_W;

    if (Kh == 1 && Kw == 3 && pad_same) {
        // Interior pixels (x in [1..W-2]) are already contiguous 3*Cin slices in NHWC!
        for (int y = 0; y < H; ++y) {
            const float * row_in = in + static_cast<size_t>(y * W) * Cin;
            float * col_row = col_buf + static_cast<size_t>(y * W) * K;
            // x = 0: [zeros, in[0], in[1]]
            std::memset(col_row, 0, static_cast<size_t>(Cin) * sizeof(float));
            std::memcpy(col_row + Cin, row_in, static_cast<size_t>(2 * Cin) * sizeof(float));
            // x = 1 .. W-2: contiguous copy of 3*Cin
            for (int x = 1; x < W - 1; ++x) {
                std::memcpy(col_row + static_cast<size_t>(x) * K,
                            row_in + static_cast<size_t>(x - 1) * Cin,
                            static_cast<size_t>(K) * sizeof(float));
            }
            // x = W-1: [in[W-2], in[W-1], zeros]
            float * last = col_row + static_cast<size_t>(W - 1) * K;
            std::memcpy(last, row_in + static_cast<size_t>(W - 2) * Cin, static_cast<size_t>(2 * Cin) * sizeof(float));
            std::memset(last + 2 * Cin, 0, static_cast<size_t>(Cin) * sizeof(float));
        }
    } else if (Kh == 3 && Kw == 1 && !pad_same) {
        for (int y = 0; y < out_H; ++y) {
            const float * r0 = in + static_cast<size_t>((y + 0) * W) * Cin;
            const float * r1 = in + static_cast<size_t>((y + 1) * W) * Cin;
            const float * r2 = in + static_cast<size_t>((y + 2) * W) * Cin;
            for (int x = 0; x < W; ++x) {
                float * dst = col_buf + static_cast<size_t>(y * W + x) * K;
                std::memcpy(dst,           r0 + static_cast<size_t>(x) * Cin, static_cast<size_t>(Cin) * sizeof(float));
                std::memcpy(dst + Cin,     r1 + static_cast<size_t>(x) * Cin, static_cast<size_t>(Cin) * sizeof(float));
                std::memcpy(dst + 2 * Cin, r2 + static_cast<size_t>(x) * Cin, static_cast<size_t>(Cin) * sizeof(float));
            }
        }
    } else {
        for (int y = 0; y < out_H; ++y) {
            for (int x = 0; x < out_W; ++x) {
                float * dst = col_buf + static_cast<size_t>(y * out_W + x) * K;
                int k_off = 0;
                for (int ky = 0; ky < Kh; ++ky) {
                    const int iy = y + ky - pad_h;
                    for (int kx = 0; kx < Kw; ++kx) {
                        const int ix = x + kx - pad_w;
                        if (iy < 0 || iy >= H || ix < 0 || ix >= W) {
                            std::memset(dst + k_off, 0, static_cast<size_t>(Cin) * sizeof(float));
                        } else {
                            std::memcpy(dst + k_off,
                                        in + static_cast<size_t>(iy * W + ix) * Cin,
                                        static_cast<size_t>(Cin) * sizeof(float));
                        }
                        k_off += Cin;
                    }
                }
            }
        }
    }

    sgemm_bias_act(col_buf, w_packed, bias, out, M, K, Cout, apply_emb_act);
}

void maxpool2d_nhwc(
    const float * in, int H, int W, int C,
    int kh, int kw, int sh, int sw,
    float * out, int & out_H, int & out_W) noexcept {
    out_H = (H - kh) / sh + 1;
    out_W = (W - kw) / sw + 1;
    for (int y = 0; y < out_H; ++y) {
        for (int x = 0; x < out_W; ++x) {
            float * dst = out + static_cast<size_t>(y * out_W + x) * C;
            for (int c = 0; c < C; ++c) dst[c] = -1e30f;
            for (int ky = 0; ky < kh; ++ky) {
                for (int kx = 0; kx < kw; ++kx) {
                    const float * src = in + static_cast<size_t>((y * sh + ky) * W + (x * sw + kx)) * C;
                    for (int c = 0; c < C; ++c) {
                        if (src[c] > dst[c]) dst[c] = src[c];
                    }
                }
            }
        }
    }
}

void fc_vec(const float * __restrict x, int in_d, const float * __restrict w, const float * __restrict b, int out_d, float * __restrict y) noexcept {
    for (int o = 0; o < out_d; ++o) {
        const float * row = w + static_cast<size_t>(o) * in_d;
        float acc = b[o];
        for (int i = 0; i < in_d; ++i) acc += x[i] * row[i];
        y[o] = acc;
    }
}

void layernorm_relu(float * x, int d, const float * gamma, const float * beta) noexcept {
    float mean = 0.0f;
    for (int i = 0; i < d; ++i) mean += x[i];
    mean /= static_cast<float>(d);
    float var = 0.0f;
    for (int i = 0; i < d; ++i) {
        const float diff = x[i] - mean;
        var += diff * diff;
    }
    var /= static_cast<float>(d);
    const float inv = 1.0f / std::sqrt(var + 1e-5f);
    for (int i = 0; i < d; ++i) {
        const float v = (x[i] - mean) * inv * gamma[i] + beta[i];
        x[i] = (v > 0.0f) ? v : 0.0f;
    }
}

std::string make_phrase(const std::string & id) {
    std::string out;
    bool cap = true;
    for (char c : id) {
        if (c == '_' || c == '-') {
            out.push_back(' ');
            cap = true;
        } else {
            out.push_back(cap ? static_cast<char>(std::toupper(static_cast<unsigned char>(c))) : c);
            cap = false;
        }
    }
    return out;
}

struct MlpHead {
    int in_dim = 1536;
    int hidden = 128;
    bool has_ln = true;
    std::vector<float> fc1_w, fc1_b, ln1_w, ln1_b;
    std::vector<float> fc2_w, fc2_b, ln2_w, ln2_b;
    std::vector<float> fc3_w, fc3_b;

    float run(const float * x) const noexcept {
        alignas(64) float h1[256];
        alignas(64) float h2[256];
        fc_vec(x, in_dim, fc1_w.data(), fc1_b.data(), hidden, h1);
        if (has_ln) {
            layernorm_relu(h1, hidden, ln1_w.data(), ln1_b.data());
        } else {
            for (int i = 0; i < hidden; ++i) if (h1[i] < 0.0f) h1[i] = 0.0f;
        }
        fc_vec(h1, hidden, fc2_w.data(), fc2_b.data(), hidden, h2);
        if (has_ln) {
            layernorm_relu(h2, hidden, ln2_w.data(), ln2_b.data());
        } else {
            for (int i = 0; i < hidden; ++i) if (h2[i] < 0.0f) h2[i] = 0.0f;
        }
        float logit = 0.0f;
        fc_vec(h2, hidden, fc3_w.data(), fc3_b.data(), 1, &logit);
        return sigmoid_f(logit);
    }
};

struct ConvWeights {
    int cout = 0, kh = 0, kw = 0, cin = 0;
    std::vector<float> w_packed; // [Kh * Kw * Cin, Cout]
    std::vector<float> b;
};

struct ClassifierEntry {
    WakeWordModelInfo info;
    MlpHead           primary;
    MlpHead           stage2;
};

bool load_f32_tensor(ggml_context * ctx, const std::string & name, std::vector<float> & dst, std::string * err) {
    ggml_tensor * t = ggml_get_tensor(ctx, name.c_str());
    if (!t || t->type != GGML_TYPE_F32) {
        if (err) *err = "Missing or non-F32 GGUF tensor: " + name;
        return false;
    }
    const size_t n = static_cast<size_t>(ggml_nelements(t));
    dst.resize(n);
    std::memcpy(dst.data(), t->data, n * sizeof(float));
    return true;
}

} // namespace

struct WakeWordEngine::Impl {
    bool                           loaded = false;
    std::array<float, 512>         stft_window{};
    std::vector<float>             mel_fb;      // [257, 32]
    std::vector<float>             mel_fb_t;    // [32, 257] transposed for SIMD dot products!
    std::array<ConvWeights, 20>    emb_convs;
    std::array<float, 32>          zero_mel_row{};
    std::array<float, 96>          zero_emb{};
    std::vector<WakeWordModelInfo> model_infos;
    std::unordered_map<std::string, ClassifierEntry> classifiers;
};

WakeWordEngine::WakeWordEngine() : impl_(std::make_unique<Impl>()) {}
WakeWordEngine::~WakeWordEngine() = default;
WakeWordEngine::WakeWordEngine(WakeWordEngine &&) noexcept = default;
WakeWordEngine & WakeWordEngine::operator=(WakeWordEngine &&) noexcept = default;

bool WakeWordEngine::is_loaded() const noexcept {
    return impl_ && impl_->loaded;
}

const std::vector<WakeWordModelInfo> & WakeWordEngine::models() const noexcept {
    return impl_->model_infos;
}

bool WakeWordEngine::has_model(const std::string & name) const noexcept {
    return impl_ && impl_->classifiers.find(name) != impl_->classifiers.end();
}

void WakeWordEngine::unload() {
    if (!impl_) return;
    impl_->loaded = false;
    impl_->mel_fb.clear();
    impl_->mel_fb_t.clear();
    impl_->model_infos.clear();
    impl_->classifiers.clear();
}

bool WakeWordEngine::load(const std::string & gguf_path, std::string * err) {
    unload();
    ggml_context * ctx = nullptr;
    gguf_init_params params{false, &ctx};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), params);
    if (!gctx || !ctx) {
        if (err) *err = "Failed to load openWakeWord GGUF: " + gguf_path;
        if (gctx) gguf_free(gctx);
        if (ctx) ggml_free(ctx);
        return false;
    }

    auto cleanup = [&]() {
        gguf_free(gctx);
        ggml_free(ctx);
    };

    // Load 512-sample analysis window (prefer compact mel.stft_window; fallback to row 0 of mel.stft_real/imag)
    std::vector<float> win_vec;
    if (ggml_get_tensor(ctx, "mel.stft_window")) {
        if (!load_f32_tensor(ctx, "mel.stft_window", win_vec, err) || win_vec.size() != 512) {
            if (err && err->empty()) *err = "Invalid mel.stft_window size";
            cleanup();
            return false;
        }
        std::memcpy(impl_->stft_window.data(), win_vec.data(), 512 * sizeof(float));
    } else {
        std::vector<float> stft_re, stft_im;
        if (!load_f32_tensor(ctx, "mel.stft_real", stft_re, err) ||
            !load_f32_tensor(ctx, "mel.stft_imag", stft_im, err) ||
            stft_re.size() < 512 || stft_im.size() < 512) {
            cleanup();
            return false;
        }
        float max_re = 0.0f, max_im = 0.0f;
        for (int i = 0; i < 512; ++i) {
            max_re = std::max(max_re, std::fabs(stft_re[i]));
            max_im = std::max(max_im, std::fabs(stft_im[i]));
        }
        const float * src = (max_re >= max_im) ? stft_re.data() : stft_im.data();
        std::memcpy(impl_->stft_window.data(), src, 512 * sizeof(float));
    }

    if (!load_f32_tensor(ctx, "mel.filterbank", impl_->mel_fb, err) || impl_->mel_fb.size() != 257 * 32) {
        if (err && err->empty()) *err = "Invalid mel.filterbank size";
        cleanup();
        return false;
    }
    impl_->mel_fb_t.resize(32 * 257);
    for (int b = 0; b < 257; ++b) {
        for (int m = 0; m < 32; ++m) {
            impl_->mel_fb_t[static_cast<size_t>(m) * 257 + b] = impl_->mel_fb[static_cast<size_t>(b) * 32 + m];
        }
    }

    // 20 sequential Conv2D layers in Google speech_embedding model: pack [Cout, K] -> [K, Cout]
    for (int i = 0; i < 20; ++i) {
        const std::string wn = "emb.conv." + std::to_string(i) + ".weight";
        const std::string bn = "emb.conv." + std::to_string(i) + ".bias";
        ggml_tensor * wt = ggml_get_tensor(ctx, wn.c_str());
        if (!wt) {
            if (err) *err = "Missing embedding conv tensor: " + wn;
            cleanup();
            return false;
        }
        auto & c = impl_->emb_convs[static_cast<size_t>(i)];
        // GGUF reversed dims: ne[0]=Cin, ne[1]=Kw, ne[2]=Kh, ne[3]=Cout
        c.cin  = static_cast<int>(wt->ne[0]);
        c.kw   = static_cast<int>(wt->ne[1]);
        c.kh   = static_cast<int>(wt->ne[2]);
        c.cout = static_cast<int>(wt->ne[3]);
        std::vector<float> raw_w;
        if (!load_f32_tensor(ctx, wn, raw_w, err) || !load_f32_tensor(ctx, bn, c.b, err)) {
            cleanup();
            return false;
        }
        const int K = c.kh * c.kw * c.cin;
        c.w_packed.resize(static_cast<size_t>(K) * c.cout);
        for (int oc = 0; oc < c.cout; ++oc) {
            const float * src = raw_w.data() + static_cast<size_t>(oc) * K;
            for (int k = 0; k < K; ++k) {
                c.w_packed[static_cast<size_t>(k) * c.cout + oc] = src[k];
            }
        }
    }

    const int64_t mid = gguf_find_key(gctx, "oww.models");
    if (mid < 0) {
        if (err) *err = "GGUF missing oww.models metadata array";
        cleanup();
        return false;
    }
    const size_t n_models = gguf_get_arr_n(gctx, mid);
    for (size_t mi = 0; mi < n_models; ++mi) {
        const std::string mname = gguf_get_arr_str(gctx, mid, mi);
        const std::string pfx   = "oww." + mname;

        auto get_u32 = [&](const std::string & k, uint32_t def) -> uint32_t {
            const int64_t idx = gguf_find_key(gctx, k.c_str());
            return (idx >= 0) ? gguf_get_val_u32(gctx, idx) : def;
        };
        auto get_f32 = [&](const std::string & k, float def) -> float {
            const int64_t idx = gguf_find_key(gctx, k.c_str());
            return (idx >= 0) ? gguf_get_val_f32(gctx, idx) : def;
        };
        auto get_bool = [&](const std::string & k, bool def) -> bool {
            const int64_t idx = gguf_find_key(gctx, k.c_str());
            return (idx >= 0) ? gguf_get_val_bool(gctx, idx) : def;
        };

        ClassifierEntry ce;
        ce.info.name          = mname;
        ce.info.phrase        = make_phrase(mname);
        ce.info.in_dim        = static_cast<int>(get_u32(pfx + ".in_dim", 1536));
        ce.info.hidden        = static_cast<int>(get_u32(pfx + ".hidden", 128));
        ce.info.has_ln        = get_bool(pfx + ".has_ln", true);
        ce.info.has_stage2    = get_bool(pfx + ".has_stage2", false);
        ce.info.stage2_hidden = static_cast<int>(get_u32(pfx + ".stage2_hidden", 64));
        ce.info.stage2_thresh = get_f32(pfx + ".stage2_thresh", 0.5f);

        ce.primary.in_dim = ce.info.in_dim;
        ce.primary.hidden = ce.info.hidden;
        ce.primary.has_ln = ce.info.has_ln;
        if (!load_f32_tensor(ctx, pfx + ".fc1.weight", ce.primary.fc1_w, err) ||
            !load_f32_tensor(ctx, pfx + ".fc1.bias",   ce.primary.fc1_b, err) ||
            !load_f32_tensor(ctx, pfx + ".fc2.weight", ce.primary.fc2_w, err) ||
            !load_f32_tensor(ctx, pfx + ".fc2.bias",   ce.primary.fc2_b, err) ||
            !load_f32_tensor(ctx, pfx + ".fc3.weight", ce.primary.fc3_w, err) ||
            !load_f32_tensor(ctx, pfx + ".fc3.bias",   ce.primary.fc3_b, err)) {
            cleanup();
            return false;
        }
        if (ce.primary.has_ln) {
            if (!load_f32_tensor(ctx, pfx + ".ln1.weight", ce.primary.ln1_w, err) ||
                !load_f32_tensor(ctx, pfx + ".ln1.bias",   ce.primary.ln1_b, err) ||
                !load_f32_tensor(ctx, pfx + ".ln2.weight", ce.primary.ln2_w, err) ||
                !load_f32_tensor(ctx, pfx + ".ln2.bias",   ce.primary.ln2_b, err)) {
                cleanup();
                return false;
            }
        }
        if (ce.info.has_stage2) {
            ce.stage2.in_dim = ce.info.in_dim;
            ce.stage2.hidden = ce.info.stage2_hidden;
            ce.stage2.has_ln = true;
            if (!load_f32_tensor(ctx, pfx + ".s2.fc1.weight", ce.stage2.fc1_w, err) ||
                !load_f32_tensor(ctx, pfx + ".s2.fc1.bias",   ce.stage2.fc1_b, err) ||
                !load_f32_tensor(ctx, pfx + ".s2.ln1.weight", ce.stage2.ln1_w, err) ||
                !load_f32_tensor(ctx, pfx + ".s2.ln1.bias",   ce.stage2.ln1_b, err) ||
                !load_f32_tensor(ctx, pfx + ".s2.fc2.weight", ce.stage2.fc2_w, err) ||
                !load_f32_tensor(ctx, pfx + ".s2.fc2.bias",   ce.stage2.fc2_b, err) ||
                !load_f32_tensor(ctx, pfx + ".s2.ln2.weight", ce.stage2.ln2_w, err) ||
                !load_f32_tensor(ctx, pfx + ".s2.ln2.bias",   ce.stage2.ln2_b, err) ||
                !load_f32_tensor(ctx, pfx + ".s2.fc3.weight", ce.stage2.fc3_w, err) ||
                !load_f32_tensor(ctx, pfx + ".s2.fc3.bias",   ce.stage2.fc3_b, err)) {
                cleanup();
                return false;
            }
        }

        impl_->model_infos.push_back(ce.info);
        impl_->classifiers.emplace(mname, std::move(ce));
    }

    cleanup();
    impl_->loaded = true;

    // Precompute exact zero-silence steady-state mel & embedding once (eliminates 8s cold-start work!)
    std::array<float, 1760> zeros{};
    std::array<float, 8 * 32> zmel{};
    compute_mels_1760(zeros.data(), zmel.data());
    std::memcpy(impl_->zero_mel_row.data(), zmel.data(), 32 * sizeof(float));

    std::array<float, 76 * 32> zmel_patch{};
    for (int f = 0; f < 76; ++f) {
        std::memcpy(zmel_patch.data() + static_cast<size_t>(f) * 32, impl_->zero_mel_row.data(), 32 * sizeof(float));
    }
    compute_embedding(zmel_patch.data(), impl_->zero_emb.data());

    return true;
}

void WakeWordEngine::compute_mels_1760(const float * samples_1760, float * out_8x32) const {
    // 1760 samples, kernel 512, stride 160 -> 8 frames via exact 512-pt windowed RFFT (50x faster than direct DFT!)
    constexpr int n_frames = 8;
    constexpr int n_bins   = 257;
    constexpr int k_len    = 512;
    constexpr int stride   = 160;
    constexpr int n_mels   = 32;
    constexpr float kLog10Factor = 10.0f * 0.4342944622039795f;

    alignas(64) float win_frame[k_len];
    alignas(64) float power[n_bins];
    float max_db = -1e30f;

    const float * win = impl_->stft_window.data();
    const float * fbt = impl_->mel_fb_t.data();

    for (int f = 0; f < n_frames; ++f) {
        const float * frame = samples_1760 + f * stride;
        for (int k = 0; k < k_len; ++k) {
            win_frame[k] = frame[k] * win[k];
        }
        rfft512_power(win_frame, power);

        float * mel_row = out_8x32 + f * n_mels;
        for (int m = 0; m < n_mels; ++m) {
            const float * fb_row = fbt + static_cast<size_t>(m) * n_bins;
            float acc = 0.0f;
            for (int b = 0; b < n_bins; ++b) {
                acc += power[b] * fb_row[b];
            }
            const float db = std::log(std::max(acc, 1e-10f)) * kLog10Factor;
            mel_row[m] = db;
            if (db > max_db) max_db = db;
        }
    }

    const float floor_db = max_db - 80.0f;
    for (int i = 0; i < n_frames * n_mels; ++i) {
        const float clamped = std::max(out_8x32[i], floor_db);
        // openWakeWord mel transform: (mels / 10) + 2
        out_8x32[i] = (clamped * 0.1f) + 2.0f;
    }
}

void WakeWordEngine::compute_embedding(const float * mel_76x32, float * out_96) const {
    // Reused thread-local scratch buffers (zero per-frame heap allocations!)
    // Max activation size: 74 * 32 * 24 = 56,832 floats (222 KB)
    // Max im2col size:     74 * 32 * 72 = 170,496 floats (666 KB)
    struct EmbScratch {
        std::vector<float> a;
        std::vector<float> b;
        std::vector<float> col;
        EmbScratch() : a(65536, 0.0f), b(65536, 0.0f), col(196608, 0.0f) {}
    };
    thread_local EmbScratch sc;

    // Op 0: PAD width by (1, 1): [76, 32, 1] -> [76, 34, 1]
    int H = 76, W = 34, C = 1;
    std::memset(sc.a.data(), 0, static_cast<size_t>(H * W) * sizeof(float));
    for (int y = 0; y < 76; ++y) {
        std::memcpy(sc.a.data() + y * 34 + 1, mel_76x32 + y * 32, 32 * sizeof(float));
    }

    float * cur = sc.a.data();
    float * nxt = sc.b.data();

    auto run_conv = [&](int idx, bool pad_same, bool act) {
        const auto & c = impl_->emb_convs[static_cast<size_t>(idx)];
        int oh = 0, ow = 0;
        conv2d_nhwc_fast(cur, H, W, C, c.w_packed.data(), c.b.data(), c.cout, c.kh, c.kw, pad_same, act, sc.col.data(), nxt, oh, ow);
        H = oh;
        W = ow;
        C = c.cout;
        std::swap(cur, nxt);
    };

    auto run_pool = [&](int kh, int kw, int sh, int sw) {
        int oh = 0, ow = 0;
        maxpool2d_nhwc(cur, H, W, C, kh, kw, sh, sw, nxt, oh, ow);
        H = oh;
        W = ow;
        std::swap(cur, nxt);
    };

    // Stem + Block 1 (24 ch)
    run_conv(0, false, true);  // [74, 32, 24]
    run_conv(1, true,  true);  // [74, 32, 24]
    run_conv(2, false, true);  // [72, 32, 24]
    run_pool(2, 2, 2, 2);      // [36, 16, 24]

    // Block 2 (48 ch)
    run_conv(3, true,  true);  // [36, 16, 48]
    run_conv(4, false, true);  // [34, 16, 48]
    run_conv(5, true,  true);  // [34, 16, 48]
    run_conv(6, false, true);  // [32, 16, 48]
    run_pool(1, 2, 1, 2);      // [32, 8, 48]

    // Block 3 (72 ch)
    run_conv(7,  true,  true); // [32, 8, 72]
    run_conv(8,  false, true); // [30, 8, 72]
    run_conv(9,  true,  true); // [30, 8, 72]
    run_conv(10, false, true); // [28, 8, 72]
    run_pool(2, 2, 2, 2);      // [14, 4, 72]

    // Block 4 (96 ch)
    run_conv(11, true,  true); // [14, 4, 96]
    run_conv(12, false, true); // [12, 4, 96]
    run_conv(13, true,  true); // [12, 4, 96]
    run_conv(14, false, true); // [10, 4, 96]
    run_pool(1, 2, 1, 2);      // [10, 2, 96]

    // Block 5 (96 ch)
    run_conv(15, true,  true); // [10, 2, 96]
    run_conv(16, false, true); // [8, 2, 96]
    run_conv(17, true,  true); // [8, 2, 96]
    run_conv(18, false, true); // [6, 2, 96]
    run_pool(2, 2, 2, 2);      // [3, 1, 96]

    // Head Conv19 (no activation): [3, 1, 96] -> [1, 1, 96]
    run_conv(19, false, false);
    std::memcpy(out_96, cur, 96 * sizeof(float));
}

float WakeWordEngine::classify(const std::string & model_name, const float * emb_16x96) const {
    auto it = impl_->classifiers.find(model_name);
    if (it == impl_->classifiers.end()) return 0.0f;
    const auto & ce = it->second;
    const float p1  = ce.primary.run(emb_16x96);
    if (ce.info.has_stage2 && p1 >= ce.info.stage2_thresh) {
        return ce.stage2.run(emb_16x96);
    }
    return p1;
}

float WakeWordEngine::scan_clip_peak(
    const std::string &      model_name,
    std::span<const int16_t> pcm16,
    bool                     with_room_noise_filter) const {
    WakeWordSession::Config cfg;
    cfg.threshold          = 2.0f; // observe peak without clamping
    cfg.filtered_threshold = 2.0f;
    cfg.enable_room_filter = with_room_noise_filter;
    WakeWordSession sess(*this, {model_name}, cfg);
    for (size_t off = 0; off < pcm16.size(); off += 1280) {
        const size_t n = std::min<size_t>(1280, pcm16.size() - off);
        (void) sess.process(pcm16.subspan(off, n));
    }
    return sess.peak_score(model_name);
}

float WakeWordEngine::scan_clip_peak_dpdfnet(
    const std::string &      model_name,
    std::span<const int16_t> pcm16,
    const DpdfNetModel *     dpdfnet_model,
    float                    dpdfnet_blend,
    bool                     keep_room_filter) const {
    WakeWordSession::Config cfg;
    cfg.threshold                     = 2.0f;
    cfg.filtered_threshold            = 2.0f;
    cfg.dpdfnet_threshold             = 2.0f;
    cfg.enable_room_filter            = keep_room_filter;
    cfg.dpdfnet_model                 = dpdfnet_model;
    cfg.dpdfnet_blend                 = dpdfnet_blend;
    cfg.keep_room_filter_with_dpdfnet = keep_room_filter;
    WakeWordSession sess(*this, {model_name}, cfg);
    for (size_t off = 0; off < pcm16.size(); off += 1280) {
        const size_t n = std::min<size_t>(1280, pcm16.size() - off);
        (void) sess.process(pcm16.subspan(off, n));
    }
    return sess.peak_score(model_name);
}

// ============================================================================
// WakeWordSession
// ============================================================================

WakeWordSession::FeaturePipe::FeaturePipe()
    : audio(kMaxSamples, 0.0f), mels(kMaxMels * 32, 0.0f) {}

void WakeWordSession::FeaturePipe::reset(const WakeWordEngine & eng) {
    std::fill(audio.begin(), audio.end(), 0.0f);
    // Exact mathematical equivalence to pyopen_wakeword's AUTOFILL_SECONDS = 8:
    // After 99 pure-zero windows, 72 zero-mel frames remain queued and the next real
    // 1280-sample push forms window [1280 zeros | 480 real] -> new_audio = 1280 + 1280 = 2560!
    new_audio = kChunkSamples;
    const float * zmel = eng.impl_->zero_mel_row.data();
    for (size_t f = 0; f < kMaxMels; ++f) {
        std::memcpy(mels.data() + f * 32, zmel, 32 * sizeof(float));
    }
    new_mels = 72;
}

void WakeWordSession::FeaturePipe::push(
    const WakeWordEngine &            eng,
    std::span<const int16_t>          pcm16,
    std::vector<std::vector<float>> & out_embs) {
    if (pcm16.empty()) return;
    const size_t n = std::min(pcm16.size(), kMaxSamples);
    if (n < kMaxSamples) {
        std::memmove(audio.data(), audio.data() + n, (kMaxSamples - n) * sizeof(float));
    }
    const size_t src_off = pcm16.size() - n;
    for (size_t i = 0; i < n; ++i) {
        audio[kMaxSamples - n + i] = static_cast<float>(pcm16[src_off + i]);
    }
    new_audio = std::min(kMaxSamples, new_audio + n);

    float mel_chunk[8 * 32];
    while (new_audio >= kMelSamples) {
        const size_t start = kMaxSamples - new_audio;
        eng.compute_mels_1760(audio.data() + start, mel_chunk);
        new_audio = (new_audio >= kChunkSamples) ? (new_audio - kChunkSamples) : 0;

        // Shift mels left by 8 frames and append
        std::memmove(mels.data(), mels.data() + 8 * 32, (kMaxMels - 8) * 32 * sizeof(float));
        std::memcpy(mels.data() + (kMaxMels - 8) * 32, mel_chunk, 8 * 32 * sizeof(float));
        new_mels = std::min(kMaxMels, new_mels + 8);

        while (new_mels >= kEmbFrames) {
            const size_t mstart = kMaxMels - new_mels;
            std::vector<float> emb(96);
            eng.compute_embedding(mels.data() + mstart * 32, emb.data());
            out_embs.push_back(std::move(emb));
            new_mels = (new_mels >= kEmbStep) ? (new_mels - kEmbStep) : 0;
        }
    }
}

WakeWordSession::WakeWordSession(const WakeWordEngine & engine, std::vector<std::string> model_names, Config cfg)
    : engine_(engine), cfg_(cfg) {
    constexpr size_t kMaxEmb = 10 * 8;
    if (cfg_.dpdfnet_model != nullptr &&
        cfg_.dpdfnet_model->is_loaded() &&
        cfg_.dpdfnet_model->config().sample_rate == 16000) {
        dpdf_state_ = cfg_.dpdfnet_model->make_state();
    }
    for (const auto & nm : model_names) {
        if (!engine_.has_model(nm)) continue;
        DetectorState ds;
        ds.name      = nm;
        ds.embs_raw.assign(kMaxEmb * 96, 0.0f);
        ds.embs_flt.assign(kMaxEmb * 96, 0.0f);
        ds.embs_dpdf.assign(kMaxEmb * 96, 0.0f);
        ds.trig_raw  = cfg_.trigger_level;
        ds.trig_flt  = cfg_.trigger_level;
        ds.trig_dpdf = cfg_.trigger_level;
        detectors_.push_back(std::move(ds));
    }
    reset();
}

void WakeWordSession::reset() {
    constexpr size_t kMaxEmb = 10 * 8;
    pipe_raw_.reset(engine_);
    pipe_flt_.reset(engine_);
    pipe_dpdf_.reset(engine_);
    room_filter_.reset();
    if (dpdf_state_ && cfg_.dpdfnet_model) {
        cfg_.dpdfnet_model->stream_reset(*dpdf_state_, 16000);
    }
    audio_ms_           = 0;
    total_samples_      = 0;
    total_dpdf_samples_ = 0;
    const float * zemb = engine_.impl_->zero_emb.data();
    for (auto & d : detectors_) {
        for (size_t i = 0; i < kMaxEmb; ++i) {
            std::memcpy(d.embs_raw.data() + i * 96, zemb, 96 * sizeof(float));
            std::memcpy(d.embs_flt.data() + i * 96, zemb, 96 * sizeof(float));
            std::memcpy(d.embs_dpdf.data() + i * 96, zemb, 96 * sizeof(float));
        }
        // 15 pre-warmed silence embeddings so the very first real embedding evaluates window [15 zeros + 1 real]!
        d.new_raw      = 15;
        d.new_flt      = 15;
        d.new_dpdf     = 15;
        d.trig_raw     = cfg_.trigger_level;
        d.trig_flt     = cfg_.trigger_level;
        d.trig_dpdf    = cfg_.trigger_level;
        d.last_trig_ms          = -1000000;
        d.peak                  = 0.0f;
        d.pending_hit           = false;
        d.pending_prob          = 0.0f;
        d.pending_ts_ms         = 0;
        d.pending_from_flt      = false;
        d.pending_from_dpdf     = false;
        d.pending_frames_waited = 0;
    }
}

void WakeWordSession::clear_refractory(const std::string & model_name) {
    for (auto & d : detectors_) {
        if (d.name == model_name) {
            d.last_trig_ms          = -1000000;
            d.pending_hit           = false;
            d.pending_prob          = 0.0f;
            d.pending_frames_waited = 0;
        }
    }
}

std::vector<WakeWordDetection> WakeWordSession::process(
    std::span<const int16_t> pcm16,
    float                    dynamic_threshold_floor) {
    std::vector<WakeWordDetection> hits;
    if (pcm16.empty() || detectors_.empty()) return hits;

    constexpr size_t kMaxEmb = 10 * 8;
    constexpr size_t kWin    = 16;
    const int64_t refrac_ms  = static_cast<int64_t>(cfg_.refractory_seconds * 1000.0f);

    enum class Branch { Raw, RoomFlt, DpdfNet };

    struct ChunkBest {
        bool    triggered = false;
        float   prob      = 0.0f;
        int64_t ts_ms     = 0;
        bool    from_flt  = false;
        bool    from_dpdf = false;
        int     embs_seen = 0;
    };
    std::vector<ChunkBest> best(detectors_.size());

    auto eval_embs = [&](const std::vector<std::vector<float>> & embs, Branch branch) {
        const float base_thresh = (branch == Branch::Raw)
            ? cfg_.threshold
            : ((branch == Branch::DpdfNet) ? cfg_.dpdfnet_threshold : cfg_.filtered_threshold);
        const float eff_thresh = std::max(base_thresh, dynamic_threshold_floor);
        const int64_t lag_ms   = (branch == Branch::Raw) ? 0 : ((branch == Branch::DpdfNet) ? 50 : 20);
        for (const auto & e : embs) {
            for (size_t di = 0; di < detectors_.size(); ++di) {
                auto & d      = detectors_[di];
                auto & buf    = (branch == Branch::Raw) ? d.embs_raw  : ((branch == Branch::DpdfNet) ? d.embs_dpdf : d.embs_flt);
                auto & n_new  = (branch == Branch::Raw) ? d.new_raw   : ((branch == Branch::DpdfNet) ? d.new_dpdf  : d.new_flt);
                auto & t_left = (branch == Branch::Raw) ? d.trig_raw  : ((branch == Branch::DpdfNet) ? d.trig_dpdf : d.trig_flt);

                std::memmove(buf.data(), buf.data() + 96, (kMaxEmb - 1) * 96 * sizeof(float));
                std::memcpy(buf.data() + (kMaxEmb - 1) * 96, e.data(), 96 * sizeof(float));
                n_new = std::min(kMaxEmb, n_new + 1);

                while (n_new >= kWin) {
                    const size_t start = kMaxEmb - n_new;
                    const float prob   = engine_.classify(d.name, buf.data() + start * 96);
                    n_new = (n_new > 0) ? (n_new - 1) : 0;
                    if (prob > d.peak) d.peak = prob;
                    if (branch == Branch::Raw) best[di].embs_seen += 1;

                    const bool in_refrac = (audio_ms_ - d.last_trig_ms) < refrac_ms;
                    if (!in_refrac && prob > eff_thresh) {
                        --t_left;
                        if (t_left <= 0) {
                            t_left = cfg_.trigger_level;
                            if (!best[di].triggered || prob > best[di].prob) {
                                best[di].triggered = true;
                                best[di].prob      = prob;
                                best[di].ts_ms     = std::max<int64_t>(0, audio_ms_ - lag_ms);
                                best[di].from_flt  = (branch != Branch::Raw);
                                best[di].from_dpdf = (branch == Branch::DpdfNet);
                            }
                        }
                    }
                }
            }
        }
    };

    std::vector<std::vector<float>> embs_raw;
    pipe_raw_.push(engine_, pcm16, embs_raw);
    eval_embs(embs_raw, Branch::Raw);

    if (dpdf_state_ && cfg_.dpdfnet_model) {
        auto clean_f32 = cfg_.dpdfnet_model->stream_push_and_pop_f32(pcm16, *dpdf_state_, cfg_.dpdfnet_blend);
        if (!clean_f32.empty()) {
            std::vector<int16_t> clean_pcm16(clean_f32.size());
            for (size_t i = 0; i < clean_f32.size(); ++i) {
                const float v = std::clamp(clean_f32[i] * 32767.0f, -32768.0f, 32767.0f);
                clean_pcm16[i] = static_cast<int16_t>(std::lround(v));
            }
            total_dpdf_samples_ += clean_pcm16.size();
            std::vector<std::vector<float>> embs_dpdf;
            pipe_dpdf_.push(engine_, clean_pcm16, embs_dpdf);
            eval_embs(embs_dpdf, Branch::DpdfNet);
        }
    }

    if (cfg_.enable_room_filter && (!dpdf_state_ || cfg_.keep_room_filter_with_dpdfnet)) {
        auto flt_pcm = room_filter_.process(pcm16);
        if (!flt_pcm.empty()) {
            std::vector<std::vector<float>> embs_flt;
            pipe_flt_.push(engine_, flt_pcm, embs_flt);
            eval_embs(embs_flt, Branch::RoomFlt);
        }
    }

    // Resolve rising-edge peak settling across all detectors
    const float strong_thresh = std::max(cfg_.peak_settle_strong, dynamic_threshold_floor);
    for (size_t di = 0; di < detectors_.size(); ++di) {
        auto & d = detectors_[di];
        const auto & b = best[di];
        const bool in_refrac = (audio_ms_ - d.last_trig_ms) < refrac_ms;
        if (in_refrac) {
            d.pending_hit = false;
            continue;
        }
        auto emit_det = [&](float prob, int64_t ts_ms, bool from_flt, bool from_dpdf) {
            d.last_trig_ms          = audio_ms_;
            d.pending_hit           = false;
            d.pending_prob          = 0.0f;
            d.pending_frames_waited = 0;
            WakeWordDetection det;
            det.model         = d.name;
            det.probability   = prob;
            det.timestamp_ms  = ts_ms;
            det.from_filtered = from_flt;
            det.from_dpdfnet  = from_dpdf;
            hits.push_back(std::move(det));
        };

        if (b.triggered) {
            if (cfg_.peak_settle_max_frames <= 0 || b.prob >= strong_thresh) {
                // Strong hit (or settling disabled): fire immediately with 0 ms extra latency!
                if (d.pending_hit && d.pending_prob > b.prob) {
                    emit_det(d.pending_prob, d.pending_ts_ms, d.pending_from_flt, d.pending_from_dpdf);
                } else {
                    emit_det(b.prob, b.ts_ms, b.from_flt, b.from_dpdf);
                }
            } else if (!d.pending_hit) {
                d.pending_hit           = true;
                d.pending_prob          = b.prob;
                d.pending_ts_ms         = b.ts_ms;
                d.pending_from_flt      = b.from_flt;
                d.pending_from_dpdf     = b.from_dpdf;
                d.pending_frames_waited = 0;
            } else {
                const bool falling = (b.prob < d.pending_prob * 0.85f);
                if (b.prob > d.pending_prob) {
                    d.pending_prob      = b.prob;
                    d.pending_ts_ms     = b.ts_ms;
                    d.pending_from_flt  = b.from_flt;
                    d.pending_from_dpdf = b.from_dpdf;
                }
                d.pending_frames_waited += std::max(1, b.embs_seen);
                if (falling || d.pending_frames_waited >= cfg_.peak_settle_max_frames) {
                    emit_det(d.pending_prob, d.pending_ts_ms, d.pending_from_flt, d.pending_from_dpdf);
                }
            }
        } else if (d.pending_hit && b.embs_seen > 0) {
            // Score peaked on previous frame and dropped below threshold -> emit immediately!
            emit_det(d.pending_prob, d.pending_ts_ms, d.pending_from_flt, d.pending_from_dpdf);
        }
    }

    audio_ms_      += static_cast<int64_t>((pcm16.size() * 1000) / 16000);
    total_samples_ += pcm16.size();
    return hits;
}

float WakeWordSession::peak_score(const std::string & model_name) const {
    for (const auto & d : detectors_) {
        if (d.name == model_name) return d.peak;
    }
    return 0.0f;
}

std::vector<int16_t> WakeWordSession::recent_audio_16k(size_t max_samples) const {
    const size_t avail = std::min({max_samples, total_samples_, pipe_raw_.audio.size()});
    std::vector<int16_t> out(avail);
    if (avail == 0) return out;
    const size_t start = pipe_raw_.audio.size() - avail;
    for (size_t i = 0; i < avail; ++i) {
        const float v = std::clamp(pipe_raw_.audio[start + i], -32768.0f, 32767.0f);
        out[i] = static_cast<int16_t>(std::lround(v));
    }
    return out;
}

std::vector<float> WakeWordSession::recent_dpdfnet_audio_16k(size_t max_samples) const {
    if (!dpdf_state_ || total_dpdf_samples_ == 0) return {};
    const size_t avail = std::min({max_samples, total_dpdf_samples_, pipe_dpdf_.audio.size()});
    std::vector<float> out(avail);
    if (avail == 0) return out;
    const size_t start = pipe_dpdf_.audio.size() - avail;
    constexpr float inv = 1.0f / 32768.0f;
    for (size_t i = 0; i < avail; ++i) {
        out[i] = pipe_dpdf_.audio[start + i] * inv;
    }
    return out;
}

} // namespace llama_voice
