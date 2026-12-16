#include "llama_voice/speaker_id.hpp"
#include "llama_voice/reverb_tts.hpp"
#include "llama_voice/higgs_encoder.hpp"
#include "llama_voice/silero_vad.hpp"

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
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace llama_voice {

namespace {

constexpr double kPi = 3.14159265358979323846;

ggml_tensor * req_t(ggml_context * ctx, const std::string & name, std::string * err) {
    ggml_tensor * t = ggml_get_tensor(ctx, name.c_str());
    if (!t && err) *err = "Missing SpeakerId GGUF tensor: " + name;
    return t;
}

// 512-point radix-2 Cooley-Tukey real FFT -> power spectrum [257]
void fft512_power(const float * in, float * power_out) {
    std::array<float, 512> re{};
    std::array<float, 512> im{};
    for (int i = 0; i < 512; ++i) re[static_cast<size_t>(i)] = in[i];

    // Bit-reversal permutation
    for (int i = 1, j = 0; i < 512; ++i) {
        int bit = 256;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(re[static_cast<size_t>(i)], re[static_cast<size_t>(j)]);
    }
    for (int len = 2; len <= 512; len <<= 1) {
        const double ang = -2.0 * kPi / static_cast<double>(len);
        const float wlen_re = static_cast<float>(std::cos(ang));
        const float wlen_im = static_cast<float>(std::sin(ang));
        const int half = len >> 1;
        for (int i = 0; i < 512; i += len) {
            float w_re = 1.0f, w_im = 0.0f;
            for (int j = 0; j < half; ++j) {
                const size_t u = static_cast<size_t>(i + j);
                const size_t v = static_cast<size_t>(i + j + half);
                const float vr = re[v] * w_re - im[v] * w_im;
                const float vi = re[v] * w_im + im[v] * w_re;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
                const float nw_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = nw_re;
            }
        }
    }
    for (int k = 0; k <= 256; ++k) {
        const float r = re[static_cast<size_t>(k)];
        const float m = im[static_cast<size_t>(k)];
        power_out[k] = r * r + m * m;
    }
}

struct BasicBlockW {
    ggml_tensor * c1_w = nullptr, * c1_b = nullptr;
    ggml_tensor * c2_w = nullptr, * c2_b = nullptr;
    ggml_tensor * ds_w = nullptr, * ds_b = nullptr;
};

// Conv2D helper on GGML tensor layout [W (time), H (freq), C, 1] with weight [KW, KH, IC, OC]
// On GPU/F16/F32, uses zero-transpose LC-GEMM: im2col(F16) + mul_mat(im2d, w2d) -> [OW*OH, OC] directly!
static bool use_speaker_lc_gemm() {
    static const bool en = []() {
        const char * e = std::getenv("GGML_ARIFI_SPEAKER_LC_GEMM");
        return !(e && std::strcmp(e, "0") == 0);
    }();
    return en;
}

ggml_tensor * conv2d_bias(
    ggml_context * ctx,
    ggml_tensor *  x,
    ggml_tensor *  w,
    ggml_tensor *  b,
    int            stride,
    int            pad,
    bool           allow_lc_gemm = true) {
    const bool use_lc = allow_lc_gemm && use_speaker_lc_gemm() &&
                        (w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_F32);
    const ggml_type im_type = (use_lc && w->type == GGML_TYPE_F16) ? GGML_TYPE_F16 : GGML_TYPE_F32;
    ggml_tensor * im = ggml_im2col(ctx, w, x, stride, stride, pad, pad, 1, 1, true, im_type);
    const int64_t K  = w->ne[0] * w->ne[1] * w->ne[2];
    const int64_t OC = w->ne[3];
    const int64_t OW = im->ne[1];
    const int64_t OH = im->ne[2];
    ggml_tensor * w2d  = ggml_reshape_2d(ctx, w, K, OC);
    ggml_tensor * im2d = ggml_reshape_2d(ctx, im, K, OW * OH);
    if (use_lc && im_type == w->type) {
        ggml_tensor * y_lc = ggml_mul_mat(ctx, im2d, w2d); // [OW*OH, OC] directly (0 transpose!)
        if (b) {
            y_lc = ggml_add(ctx, y_lc, ggml_reshape_2d(ctx, b, 1, OC));
        }
        return ggml_reshape_4d(ctx, y_lc, OW, OH, OC, 1);
    }
    ggml_tensor * y = ggml_mul_mat(ctx, w2d, im2d); // [OC, OW*OH]
    if (b) {
        y = ggml_add(ctx, y, ggml_reshape_2d(ctx, b, OC, 1));
    }
    // Transpose [OC, OW*OH] -> [OW*OH, OC] -> reshape [OW, OH, OC, 1]
    ggml_tensor * yt = ggml_cont(ctx, ggml_transpose(ctx, y));
    return ggml_reshape_4d(ctx, yt, OW, OH, OC, 1);
}

std::vector<float> l2_normalize(std::span<const float> v) {
    double ss = 0.0;
    for (float x : v) ss += static_cast<double>(x) * static_cast<double>(x);
    const float inv = (ss > 1e-12) ? static_cast<float>(1.0 / std::sqrt(ss)) : 0.0f;
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = v[i] * inv;
    return out;
}

} // namespace

struct SpeakerIdModel::Impl {
    uint32_t    emb_dim     = 256;
    int         cpu_threads = 8;
    std::string backend_name_str;

    ggml_backend_t        backend      = nullptr;
    bool                  owns_backend = true;
    ggml_context *        ctx_weights  = nullptr;
    ggml_backend_buffer_t buf_weights  = nullptr;
    ggml_gallocr_t        allocr       = nullptr;
    bool                  owns_allocr  = true;

    ggml_tensor * stem_w = nullptr, * stem_b = nullptr;
    std::vector<BasicBlockW> stages[4]; // (3, 4, 6, 3)
    ggml_tensor * head_w = nullptr, * head_b = nullptr;
    std::vector<float> head_w_cpu;      // Cached host copy [emb_dim * 5120] -> eliminates 2nd GPU submit!
    std::vector<float> head_b_cpu;      // [emb_dim]
    bool               is_gpu = false;

    std::vector<SpeakerProfile> gallery;
    std::vector<GuestProfile>   guests;
    uint32_t                    next_guest_seq = 1;

    ~Impl() { reset(); }

    void reset() {
        if (allocr) {
            if (owns_allocr) ggml_gallocr_free(allocr);
            allocr      = nullptr;
            owns_allocr = true;
        }
        if (buf_weights) { ggml_backend_buffer_free(buf_weights); buf_weights = nullptr; }
        if (ctx_weights) { ggml_free(ctx_weights); ctx_weights = nullptr; }
        if (backend) {
            if (owns_backend) ggml_backend_free(backend);
            backend      = nullptr;
            owns_backend = true;
        }
        for (auto & s : stages) s.clear();
        stem_w = stem_b = head_w = head_b = nullptr;
        head_w_cpu.clear();
        head_b_cpu.clear();
        is_gpu = false;
    }

    // Run full ResNet34-LM + TSTP + Head on [T, 80] Kaldi Fbank -> raw 256-dim embedding
    std::vector<float> run_network(std::span<const float> fbank, int T) {
        constexpr int64_t F = 80;
        const int64_t W = static_cast<int64_t>(T);

        // Transpose [T, 80] -> GGML [W=T, H=80, C=1, N=1]
        std::vector<float> inp(static_cast<size_t>(W * F));
        for (int64_t t = 0; t < W; ++t) {
            for (int64_t f = 0; f < F; ++f) {
                inp[static_cast<size_t>(f * W + t)] = fbank[static_cast<size_t>(t * F + f)];
            }
        }

        const size_t max_nodes = 1024;
        const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        std::vector<uint8_t> ctx_buf(ctx_size);
        ggml_context * ctx = ggml_init({ctx_size, ctx_buf.data(), true});

        ggml_tensor * t_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, W, F, 1, 1);
        ggml_set_input(t_in);

        // Stem: Conv2d(1 -> 32, k=3, s=1, p=1) + ReLU
        ggml_tensor * x = ggml_relu(ctx, conv2d_bias(ctx, t_in, stem_w, stem_b, 1, 1, is_gpu));

        // 4 ResNet stages (3, 4, 6, 3)
        for (int si = 0; si < 4; ++si) {
            for (size_t bi = 0; bi < stages[si].size(); ++bi) {
                const auto & blk = stages[si][bi];
                const int s1 = (si > 0 && bi == 0) ? 2 : 1;
                ggml_tensor * h = ggml_relu(ctx, conv2d_bias(ctx, x, blk.c1_w, blk.c1_b, s1, 1, is_gpu));
                h = conv2d_bias(ctx, h, blk.c2_w, blk.c2_b, 1, 1, is_gpu);
                ggml_tensor * sc = blk.ds_w ? conv2d_bias(ctx, x, blk.ds_w, blk.ds_b, s1, 0, is_gpu) : x;
                x = ggml_relu(ctx, ggml_add(ctx, h, sc));
            }
        }

        // Pull [W_out, H_out=10, C=256, 1] back to host for exact unbiased TSTP (mean || std) + 5120->256 head
        // (At T=300, W_out=38 -> only 38*10*256*4 = 389 KB!)
        ggml_set_output(x);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        ggml_build_forward_expand(gf, x);

        if (!ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("SpeakerIdModel: gallocr failed");
        }
        ggml_backend_tensor_set(t_in, inp.data(), 0, inp.size() * sizeof(float));
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            ggml_free(ctx);
            throw std::runtime_error("SpeakerIdModel: graph_compute failed");
        }

        const int64_t W_out = x->ne[0];
        const int64_t H_out = x->ne[1]; // 10
        const int64_t C_out = x->ne[2]; // 256
        std::vector<float> feat(static_cast<size_t>(W_out * H_out * C_out));
        ggml_backend_tensor_get(x, feat.data(), 0, feat.size() * sizeof(float));
        ggml_free(ctx);

        // Exact TSTP: mean & unbiased std (div by W_out - 1, + 1e-7) over W_out, flattened [C_out, H_out] -> [2560] each
        const size_t CH = static_cast<size_t>(C_out * H_out);
        std::vector<float> stats(CH * 2u, 0.0f);
        const double inv_w  = 1.0 / static_cast<double>(std::max<int64_t>(1, W_out));
        const double inv_w1 = 1.0 / static_cast<double>(std::max<int64_t>(1, W_out - 1));
        for (int64_t c = 0; c < C_out; ++c) {
            for (int64_t h = 0; h < H_out; ++h) {
                const float * row = feat.data() + static_cast<size_t>((c * H_out + h) * W_out);
                double sum = 0.0;
                for (int64_t t = 0; t < W_out; ++t) sum += row[t];
                const double mu = sum * inv_w;
                double var = 0.0;
                for (int64_t t = 0; t < W_out; ++t) {
                    const double d = static_cast<double>(row[t]) - mu;
                    var += d * d;
                }
                const size_t idx = static_cast<size_t>(c * H_out + h);
                stats[idx]      = static_cast<float>(mu);
                stats[CH + idx] = static_cast<float>(std::sqrt(var * inv_w1 + 1e-7));
            }
        }

        // Run final 5120 -> 256 linear projection head directly on CPU (<0.15 ms, zero 2nd GPU submit/gallocr!)
        if (head_w_cpu.size() == static_cast<size_t>(emb_dim) * stats.size() && head_b_cpu.size() == emb_dim) {
            std::vector<float> emb(emb_dim, 0.0f);
            const size_t K = stats.size();
            const float * sp = stats.data();
            for (uint32_t o = 0; o < emb_dim; ++o) {
                const float * wp = head_w_cpu.data() + static_cast<size_t>(o) * K;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                size_t k = 0;
                for (; k + 4 <= K; k += 4) {
                    s0 += wp[k + 0] * sp[k + 0];
                    s1 += wp[k + 1] * sp[k + 1];
                    s2 += wp[k + 2] * sp[k + 2];
                    s3 += wp[k + 3] * sp[k + 3];
                }
                float sum = head_b_cpu[o] + (s0 + s1) + (s2 + s3);
                for (; k < K; ++k) sum += wp[k] * sp[k];
                emb[o] = sum;
            }
            return emb;
        }

        // Fallback: Run final linear projection head on backend
        const size_t h_ctx_sz = ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(32, false);
        std::vector<uint8_t> h_buf(h_ctx_sz);
        ggml_context * hctx = ggml_init({h_ctx_sz, h_buf.data(), true});
        ggml_tensor * ts = ggml_new_tensor_1d(hctx, GGML_TYPE_F32, static_cast<int64_t>(stats.size()));
        ggml_set_input(ts);
        ggml_tensor * y = ggml_add(hctx, ggml_mul_mat(hctx, head_w, ts), head_b);
        ggml_set_output(y);
        ggml_cgraph * hgf = ggml_new_graph_custom(hctx, 32, false);
        ggml_build_forward_expand(hgf, y);
        ggml_gallocr_t halloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        ggml_gallocr_alloc_graph(halloc, hgf);
        ggml_backend_tensor_set(ts, stats.data(), 0, stats.size() * sizeof(float));
        ggml_backend_graph_compute(backend, hgf);
        std::vector<float> emb(emb_dim);
        ggml_backend_tensor_get(y, emb.data(), 0, emb.size() * sizeof(float));
        ggml_gallocr_free(halloc);
        ggml_free(hctx);
        return emb;
    }
};

SpeakerIdModel::SpeakerIdModel() : impl_(std::make_unique<Impl>()) {}
SpeakerIdModel::~SpeakerIdModel() = default;
SpeakerIdModel::SpeakerIdModel(SpeakerIdModel &&) noexcept = default;
SpeakerIdModel & SpeakerIdModel::operator=(SpeakerIdModel &&) noexcept = default;

bool SpeakerIdModel::is_speaker_id_gguf(const std::string & gguf_path) {
    gguf_init_params gp{true, nullptr};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!gctx) return false;
    bool ok = false;
    const int64_t id = gguf_find_key(gctx, "general.architecture");
    if (id >= 0) {
        const char * arch = gguf_get_val_str(gctx, id);
        if (arch && std::strcmp(arch, "wespeaker_resnet34") == 0) ok = true;
    }
    gguf_free(gctx);
    return ok;
}

bool SpeakerIdModel::is_loaded() const noexcept {
    return impl_ && impl_->backend != nullptr && impl_->buf_weights != nullptr;
}

void SpeakerIdModel::unload() {
    if (impl_) impl_->reset();
}

uint32_t SpeakerIdModel::emb_dim() const noexcept { return impl_ ? impl_->emb_dim : 256; }
const std::string & SpeakerIdModel::backend_name() const noexcept { return impl_->backend_name_str; }
void * SpeakerIdModel::raw_backend() const noexcept { return impl_ ? static_cast<void *>(impl_->backend) : nullptr; }
void SpeakerIdModel::set_shared_allocr(void * allocr) noexcept {
    if (impl_ && !impl_->owns_allocr) {
        impl_->allocr = static_cast<ggml_gallocr_t>(allocr);
    }
}

bool SpeakerIdModel::load(const std::string & gguf_path, SpeakerIdLoadOptions opts, std::string * err) {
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
        if (err) *err = "Failed to initialize backend for SpeakerIdModel";
        return false;
    }
    impl_->backend_name_str = ggml_backend_name(impl_->backend);
    impl_->is_gpu = (impl_->backend_name_str != "CPU");

    ggml_context * ctx_meta = nullptr;
    gguf_init_params gp{true, &ctx_meta};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!gctx || !ctx_meta) {
        if (err) *err = "Failed to open SpeakerId GGUF: " + gguf_path;
        if (gctx) gguf_free(gctx);
        impl_->reset();
        return false;
    }
    impl_->ctx_weights = ctx_meta;

    const int64_t ek = gguf_find_key(gctx, "speaker.emb_dim");
    impl_->emb_dim   = (ek >= 0) ? gguf_get_val_u32(gctx, ek) : 256;

    impl_->buf_weights = ggml_backend_alloc_ctx_tensors(ctx_meta, impl_->backend);
    if (!impl_->buf_weights) {
        if (err) *err = "Failed to allocate SpeakerId weights on " + impl_->backend_name_str;
        gguf_free(gctx);
        impl_->reset();
        return false;
    }
    ggml_backend_buffer_set_usage(impl_->buf_weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::ifstream fin(gguf_path, std::ios::binary);
    if (!fin) {
        if (err) *err = "Failed to open SpeakerId GGUF for streaming: " + gguf_path;
        gguf_free(gctx);
        impl_->reset();
        return false;
    }
    const size_t  data_offset = gguf_get_data_offset(gctx);
    const int64_t n_tensors   = gguf_get_n_tensors(gctx);
    std::vector<uint8_t> staging;
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * cname = gguf_get_tensor_name(gctx, i);
        ggml_tensor * t    = ggml_get_tensor(ctx_meta, cname);
        if (!t) continue;
        const size_t nbytes = ggml_nbytes(t);
        staging.resize(nbytes);
        fin.seekg(static_cast<std::streamoff>(data_offset + gguf_get_tensor_offset(gctx, i)), std::ios::beg);
        if (!fin.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(nbytes))) {
            if (err) *err = std::string("Short read on SpeakerId tensor: ") + cname;
            gguf_free(gctx);
            impl_->reset();
            return false;
        }
        if (std::strcmp(cname, "head.w") == 0) {
            const int64_t nel = ggml_nelements(t);
            impl_->head_w_cpu.resize(static_cast<size_t>(nel));
            if (t->type == GGML_TYPE_F32) {
                std::memcpy(impl_->head_w_cpu.data(), staging.data(), nbytes);
            } else {
                const auto * tr = ggml_get_type_traits(t->type);
                if (tr && tr->to_float) tr->to_float(staging.data(), impl_->head_w_cpu.data(), nel);
            }
        } else if (std::strcmp(cname, "head.b") == 0 && t->type == GGML_TYPE_F32) {
            impl_->head_b_cpu.resize(nbytes / sizeof(float));
            std::memcpy(impl_->head_b_cpu.data(), staging.data(), nbytes);
        }
        ggml_backend_tensor_set(t, staging.data(), 0, nbytes);
    }
    gguf_free(gctx);

    impl_->stem_w = req_t(ctx_meta, "stem.w", err);
    impl_->stem_b = req_t(ctx_meta, "stem.b", err);
    impl_->head_w = req_t(ctx_meta, "head.w", err);
    impl_->head_b = req_t(ctx_meta, "head.b", err);
    if (!impl_->stem_w || !impl_->stem_b || !impl_->head_w || !impl_->head_b) {
        impl_->reset();
        return false;
    }

    constexpr int kBlocks[4] = {3, 4, 6, 3};
    for (int si = 0; si < 4; ++si) {
        impl_->stages[si].resize(static_cast<size_t>(kBlocks[si]));
        for (int bi = 0; bi < kBlocks[si]; ++bi) {
            const std::string p = "s" + std::to_string(si + 1) + ".b" + std::to_string(bi);
            auto & b = impl_->stages[si][static_cast<size_t>(bi)];
            b.c1_w = req_t(ctx_meta, p + ".c1.w", err);
            b.c1_b = req_t(ctx_meta, p + ".c1.b", err);
            b.c2_w = req_t(ctx_meta, p + ".c2.w", err);
            b.c2_b = req_t(ctx_meta, p + ".c2.b", err);
            if (!b.c1_w || !b.c1_b || !b.c2_w || !b.c2_b) {
                impl_->reset();
                return false;
            }
            if (si > 0 && bi == 0) {
                b.ds_w = req_t(ctx_meta, p + ".ds.w", err);
                b.ds_b = req_t(ctx_meta, p + ".ds.b", err);
                if (!b.ds_w || !b.ds_b) {
                    impl_->reset();
                    return false;
                }
            }
        }
    }

    if (opts.shared_allocr) {
        impl_->allocr      = static_cast<ggml_gallocr_t>(opts.shared_allocr);
        impl_->owns_allocr = false;
    } else {
        impl_->allocr      = ggml_gallocr_new(ggml_backend_get_default_buffer_type(impl_->backend));
        impl_->owns_allocr = true;
    }
    return impl_->allocr != nullptr;
}

std::vector<float> SpeakerIdModel::compute_kaldi_fbank80(std::span<const float> audio_16k, int & out_frames) {
    constexpr int kSr      = 16000;
    constexpr int kFrame   = 400; // 25 ms
    constexpr int kHop     = 160; // 10 ms
    constexpr int kNfft    = 512;
    constexpr int kBins    = kNfft / 2 + 1; // 257
    constexpr int kMels    = 80;
    constexpr float kPreEmph = 0.97f;

    if (audio_16k.size() < static_cast<size_t>(kFrame)) {
        out_frames = 0;
        return {};
    }
    const int n_frames = static_cast<int>((audio_16k.size() - kFrame) / kHop) + 1;
    out_frames = n_frames;

    // Precompute Povey window & Kaldi HTK 80-mel filterbank [20 Hz .. 7600 Hz] once
    static const std::array<float, kFrame> kPovey = [] {
        std::array<float, kFrame> w{};
        for (int n = 0; n < kFrame; ++n) {
            const double h = 0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(n) / static_cast<double>(kFrame - 1));
            w[static_cast<size_t>(n)] = static_cast<float>(std::pow(std::max(0.0, h), 0.85));
        }
        return w;
    }();
    static const std::vector<float> kMelFb = [] {
        auto hz2mel = [](double f) { return 1127.0 * std::log(1.0 + f / 700.0); };
        const double low_m  = hz2mel(20.0);
        const double high_m = hz2mel(7600.0);
        const double delta  = (high_m - low_m) / static_cast<double>(kMels + 1);
        std::vector<float> fb(static_cast<size_t>(kMels * kBins), 0.0f);
        for (int m = 0; m < kMels; ++m) {
            const double left  = low_m + delta * m;
            const double mid   = low_m + delta * (m + 1);
            const double right = low_m + delta * (m + 2);
            for (int k = 0; k < kBins; ++k) {
                const double freq = static_cast<double>(k) * (static_cast<double>(kSr) / static_cast<double>(kNfft));
                const double mel  = hz2mel(freq);
                double w = 0.0;
                if (mel >= left && mel <= mid) w = (mel - left) / (mid - left);
                else if (mel > mid && mel <= right) w = (right - mel) / (right - mid);
                fb[static_cast<size_t>(m * kBins + k)] = static_cast<float>(w);
            }
        }
        return fb;
    }();

    std::vector<float> feats(static_cast<size_t>(n_frames * kMels), 0.0f);
    std::array<float, kNfft> buf{};
    std::array<float, kBins> pwr{};

    for (int t = 0; t < n_frames; ++t) {
        const float * src = audio_16k.data() + static_cast<size_t>(t) * kHop;
        // DC removal + pre-emphasis + Povey window (matching torchaudio.compliance.kaldi.fbank)
        double dc = 0.0;
        for (int n = 0; n < kFrame; ++n) dc += src[n];
        const float mean_dc = static_cast<float>(dc / kFrame);
        std::fill(buf.begin(), buf.end(), 0.0f);
        for (int n = 0; n < kFrame; ++n) {
            const float cur  = (src[n] - mean_dc) * 32768.0f;
            const float prev = (n > 0 ? (src[n - 1] - mean_dc) * 32768.0f : cur);
            buf[static_cast<size_t>(n)] = (cur - kPreEmph * prev) * kPovey[static_cast<size_t>(n)];
        }
        fft512_power(buf.data(), pwr.data());
        for (int m = 0; m < kMels; ++m) {
            const float * mf = kMelFb.data() + static_cast<size_t>(m * kBins);
            float e = 0.0f;
            for (int k = 0; k < kBins; ++k) e += mf[k] * pwr[static_cast<size_t>(k)];
            feats[static_cast<size_t>(t * kMels + m)] = std::log(std::max(e, 1.1920929e-7f));
        }
    }

    // Per-utterance Cepstral Mean Normalization (CMN — Wespeaker standard)
    for (int m = 0; m < kMels; ++m) {
        double sum = 0.0;
        for (int t = 0; t < n_frames; ++t) sum += feats[static_cast<size_t>(t * kMels + m)];
        const float mu = static_cast<float>(sum / static_cast<double>(n_frames));
        for (int t = 0; t < n_frames; ++t) feats[static_cast<size_t>(t * kMels + m)] -= mu;
    }
    return feats;
}

SpeakerEmbedResult SpeakerIdModel::embed_fbank(std::span<const float> fbank_t_by_80, int n_frames) {
    if (!is_loaded()) throw std::runtime_error("SpeakerIdModel::embed_fbank called before load()");
    const auto t0 = std::chrono::steady_clock::now();
    SpeakerEmbedResult res;
    if (n_frames < 8 || fbank_t_by_80.size() < static_cast<size_t>(n_frames * 80)) return res;
    res.raw_embedding = impl_->run_network(fbank_t_by_80, n_frames);
    res.embedding     = l2_normalize(res.raw_embedding);
    res.infer_ms      = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    res.total_ms      = res.infer_ms;
    return res;
}

SpeakerEmbedResult SpeakerIdModel::embed(std::span<const float> audio, uint32_t sample_rate) {
    if (!is_loaded()) throw std::runtime_error("SpeakerIdModel::embed called before load()");
    const auto t0 = std::chrono::steady_clock::now();
    SpeakerEmbedResult res;
    if (audio.empty()) return res;

    std::vector<float> wav16;
    std::span<const float> src = audio;
    if (sample_rate != 16000) {
        wav16 = HiggsCodecEncoder::resample_sinc(audio, static_cast<int>(sample_rate), 16000, false);
        src   = wav16;
    }
    res.audio_s = static_cast<double>(src.size()) / 16000.0;

    // Pad very short clips (< 0.3s) by reflection/repetition so ResNet34 always has >= 24 frames (W_out >= 3)
    std::vector<float> padded;
    if (src.size() < 4800) {
        padded.reserve(4800);
        while (padded.size() < 4800) {
            const size_t take = std::min(src.size(), 4800 - padded.size());
            padded.insert(padded.end(), src.begin(), src.begin() + static_cast<ptrdiff_t>(take));
        }
        src = padded;
    }

    int n_frames = 0;
    const auto tf0 = std::chrono::steady_clock::now();
    auto fbank = compute_kaldi_fbank80(src, n_frames);
    const auto tf1 = std::chrono::steady_clock::now();
    res.raw_embedding = impl_->run_network(fbank, n_frames);
    const auto ti1 = std::chrono::steady_clock::now();
    res.embedding     = l2_normalize(res.raw_embedding);

    res.fbank_ms = std::chrono::duration<double, std::milli>(tf1 - tf0).count();
    res.infer_ms = std::chrono::duration<double, std::milli>(ti1 - tf1).count();
    res.total_ms = std::chrono::duration<double, std::milli>(ti1 - t0).count();
    return res;
}

float SpeakerIdModel::cosine_similarity(std::span<const float> a, std::span<const float> b) {
    const size_t n = std::min(a.size(), b.size());
    if (n == 0) return 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 1e-12 && nb > 1e-12) ? static_cast<float>(dot / std::sqrt(na * nb)) : 0.0f;
}

namespace {

void recompute_profile_stats(SpeakerProfile & p) {
    if (p.exemplars.empty()) return;
    const size_t dim = p.exemplars[0].size();
    std::vector<float> anchor_sum(dim, 0.0f);
    for (const auto & ex : p.exemplars) {
        if (ex.size() != dim) continue;
        for (size_t i = 0; i < dim; ++i) anchor_sum[i] += ex[i];
    }
    p.anchor_centroid = l2_normalize(anchor_sum);

    // Weighted centroid: clean enrollment anchors keep >= 67% mass so adapted room takes can never drift identity.
    std::vector<float> total_sum = anchor_sum;
    if (!p.adapted_exemplars.empty()) {
        const float w_adapt = std::min(
            0.35f,
            (0.50f * static_cast<float>(p.exemplars.size())) /
                static_cast<float>(std::max<size_t>(1, p.adapted_exemplars.size())));
        for (const auto & aex : p.adapted_exemplars) {
            if (aex.size() != dim) continue;
            for (size_t i = 0; i < dim; ++i) total_sum[i] += w_adapt * aex[i];
        }
    }
    p.centroid = l2_normalize(total_sum);

    if (p.exemplars.size() == 1) {
        p.mean_intra_cos = 1.0f;
        p.min_intra_cos  = 1.0f;
        p.threshold      = 0.42f;
        return;
    }
    double acc = 0.0;
    float mn = 1.0f;
    for (const auto & ex : p.exemplars) {
        const float c = SpeakerIdModel::cosine_similarity(ex, p.anchor_centroid);
        acc += c;
        mn = std::min(mn, c);
    }
    p.mean_intra_cos = static_cast<float>(acc / static_cast<double>(p.exemplars.size()));
    p.min_intra_cos  = mn;
    p.threshold      = std::clamp(p.min_intra_cos * 0.68f, 0.38f, 0.56f);
}

void recompute_guest_centroid(GuestProfile & g) {
    if (g.exemplars.empty()) return;
    const size_t dim = g.exemplars[0].size();
    std::vector<float> sum(dim, 0.0f);
    for (const auto & ex : g.exemplars) {
        if (ex.size() != dim) continue;
        for (size_t i = 0; i < dim; ++i) sum[i] += ex[i];
    }
    g.centroid = l2_normalize(sum);
}

int64_t now_epoch_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::string clean_snippet(const std::string & in, size_t max_len = 160) {
    std::string out;
    out.reserve(std::min(in.size(), max_len));
    bool prev_sp = true;
    for (unsigned char c : in) {
        if (c == '\r' || c == '\n' || c == '\t' || c == ' ') {
            if (!prev_sp && out.size() < max_len) {
                out.push_back(' ');
                prev_sp = true;
            }
        } else if (c >= 0x20) {
            if (out.size() >= max_len) break;
            out.push_back(static_cast<char>(c));
            prev_sp = false;
        }
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

std::vector<std::vector<float>> parse_json_2d_float_array(const std::string & json, const std::string & key, size_t from_pos = 0, size_t end_pos = std::string::npos) {
    std::vector<std::vector<float>> result;
    const size_t lim = std::min(json.size(), end_pos);
    const std::string pat = "\"" + key + "\"";
    const size_t kpos = json.find(pat, from_pos);
    if (kpos == std::string::npos || kpos >= lim) return result;
    const size_t arr_open = json.find('[', kpos + pat.size());
    if (arr_open == std::string::npos || arr_open >= lim) return result;
    int depth = 0;
    size_t arr_close = std::string::npos;
    for (size_t i = arr_open; i < lim; ++i) {
        if (json[i] == '[') ++depth;
        else if (json[i] == ']') {
            --depth;
            if (depth == 0) { arr_close = i; break; }
        }
    }
    if (arr_close == std::string::npos) return result;
    size_t pos = arr_open + 1;
    while (pos < arr_close) {
        const size_t lb = json.find('[', pos);
        if (lb == std::string::npos || lb >= arr_close) break;
        const size_t rb = json.find(']', lb + 1);
        if (rb == std::string::npos || rb > arr_close) break;
        std::vector<float> vec;
        vec.reserve(256);
        std::istringstream vs(json.substr(lb + 1, rb - lb - 1));
        std::string tok;
        while (std::getline(vs, tok, ',')) {
            if (!tok.empty()) vec.push_back(std::strtof(tok.c_str(), nullptr));
        }
        if (vec.size() >= 64) result.push_back(l2_normalize(vec));
        pos = rb + 1;
    }
    return result;
}

bool extract_json_int64_field(const std::string & json, const std::string & key, int64_t & out, size_t search_from = 0, size_t search_end = std::string::npos) {
    const size_t lim = std::min(json.size(), search_end);
    const std::string pat = "\"" + key + "\"";
    const size_t kpos = json.find(pat, search_from);
    if (kpos == std::string::npos || kpos >= lim) return false;
    const size_t cpos = json.find(':', kpos + pat.size());
    if (cpos == std::string::npos || cpos >= lim) return false;
    size_t i = cpos + 1;
    while (i < lim && (json[i] == ' ' || json[i] == '\t' || json[i] == '\r' || json[i] == '\n')) ++i;
    if (i >= lim) return false;
    char * endp = nullptr;
    const long long val = std::strtoll(json.c_str() + i, &endp, 10);
    if (endp == json.c_str() + i) return false;
    out = static_cast<int64_t>(val);
    return true;
}

std::string sanitize_profile_filename(const std::string & name) {
    std::string out;
    for (unsigned char c : name) {
        if (std::isalnum(c) || c == '-' || c == '_') out.push_back(static_cast<char>(std::tolower(c)));
        else if (c == ' ') out.push_back('_');
    }
    return out.empty() ? "speaker" : out;
}

std::string json_escape_str(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) out.push_back(' ');
                else out.push_back(static_cast<char>(c));
                break;
        }
    }
    return out;
}

bool extract_json_string_field(const std::string & json, const std::string & key, std::string & out, size_t search_from = 0) {
    const std::string pat = "\"" + key + "\"";
    const size_t kpos = json.find(pat, search_from);
    if (kpos == std::string::npos) return false;
    const size_t cpos = json.find(':', kpos + pat.size());
    if (cpos == std::string::npos) return false;
    size_t i = cpos + 1;
    while (i < json.size() && (json[i] == ' ' || json[i] == '\t' || json[i] == '\r' || json[i] == '\n')) ++i;
    if (i >= json.size() || json[i] != '"') return false;
    ++i;
    std::string res;
    while (i < json.size()) {
        const char ch = json[i++];
        if (ch == '"') {
            out = std::move(res);
            return true;
        }
        if (ch == '\\' && i < json.size()) {
            const char esc = json[i++];
            switch (esc) {
                case '"':  res.push_back('"');  break;
                case '\\': res.push_back('\\'); break;
                case '/':  res.push_back('/');  break;
                case 'n':  res.push_back('\n'); break;
                case 'r':  res.push_back('\r'); break;
                case 't':  res.push_back('\t'); break;
                default:   res.push_back(esc);  break;
            }
        } else {
            res.push_back(ch);
        }
    }
    return false;
}

} // namespace

void SpeakerIdModel::enroll(const std::string & name, std::span<const float> embedding) {
    (void) enroll_sample(name, embedding, nullptr, -1.0f, false);
}

bool SpeakerIdModel::enroll_sample(
    const std::string &    name,
    std::span<const float> embedding,
    float *                out_consistency,
    float                  reject_outlier_below,
    bool                   reset_existing) {
    if (!impl_ || name.empty() || embedding.empty()) return false;
    auto norm = l2_normalize(embedding);
    SpeakerPersonCard preserved_card;
    if (reset_existing) {
        (void) get_person_card(name, preserved_card);
        remove_speaker(name);
    }
    for (auto & p : impl_->gallery) {
        if (p.name == name) {
            const float c = cosine_similarity(norm, p.centroid);
            if (out_consistency) *out_consistency = c;
            if (reject_outlier_below > 0.0f && p.exemplars.size() >= 1 && c < reject_outlier_below) {
                return false;
            }
            if (p.exemplars.size() >= 12) {
                p.exemplars.erase(p.exemplars.begin());
            }
            p.exemplars.push_back(std::move(norm));
            recompute_profile_stats(p);
            return true;
        }
    }
    SpeakerProfile prof;
    prof.name = name;
    prof.card = std::move(preserved_card);
    prof.exemplars.push_back(std::move(norm));
    recompute_profile_stats(prof);
    impl_->gallery.push_back(std::move(prof));
    if (out_consistency) *out_consistency = 1.0f;
    return true;
}

SpeakerAdaptResult SpeakerIdModel::adapt_sample(
    const std::string &    name,
    std::span<const float> embedding,
    SpeakerAdaptOptions    opts) {
    SpeakerAdaptResult res;
    if (!impl_ || name.empty() || embedding.empty()) {
        res.reason = "not_found";
        return res;
    }
    SpeakerProfile * target = nullptr;
    for (auto & p : impl_->gallery) {
        if (p.name == name) { target = &p; break; }
    }
    if (!target) {
        res.reason = "not_found";
        return res;
    }
    res.adapted_count = target->adapted_exemplars.size();
    if (opts.speech_s < 1.2) {
        res.reason = "too_short";
        return res;
    }
    if (opts.rms_dbfs < -34.0f) {
        res.reason = "too_quiet";
        return res;
    }
    if (opts.clipping_pct > 1.5f) {
        res.reason = "clipping";
        return res;
    }
    auto norm = l2_normalize(embedding);
    const auto & anchor = target->anchor_centroid.empty() ? target->centroid : target->anchor_centroid;
    res.anchor_cos = cosine_similarity(norm, anchor);
    if (res.anchor_cos < opts.anchor_min_cos) {
        res.reason = "low_anchor_cos";
        return res;
    }
    if (impl_->gallery.size() >= 2) {
        float max_other = -1.0f;
        for (const auto & q : impl_->gallery) {
            if (q.name == target->name) continue;
            max_other = std::max(max_other, cosine_similarity(norm, q.centroid));
            for (const auto & qx : q.exemplars) {
                max_other = std::max(max_other, cosine_similarity(norm, qx));
            }
        }
        res.margin = res.anchor_cos - max_other;
        if (res.margin < opts.min_margin) {
            res.reason = "low_margin";
            return res;
        }
    }
    float max_dup = -1.0f;
    for (const auto & ex : target->exemplars) max_dup = std::max(max_dup, cosine_similarity(norm, ex));
    for (const auto & aex : target->adapted_exemplars) max_dup = std::max(max_dup, cosine_similarity(norm, aex));
    if (max_dup >= opts.max_dup_cos) {
        res.reason = "duplicate";
        return res;
    }
    const size_t cap = std::max<size_t>(1, opts.max_adapted);
    while (target->adapted_exemplars.size() >= cap) {
        target->adapted_exemplars.erase(target->adapted_exemplars.begin());
    }
    target->adapted_exemplars.push_back(std::move(norm));
    recompute_profile_stats(*target);
    res.accepted      = true;
    res.reason        = "ok";
    res.adapted_count = target->adapted_exemplars.size();
    return res;
}

GuestObserveResult SpeakerIdModel::observe_unmatched_speech(
    std::span<const float> embedding,
    GuestObserveOptions    opts) {
    GuestObserveResult res;
    if (!impl_ || embedding.empty()) {
        res.reason = "too_short";
        return res;
    }
    if (opts.speech_s < opts.min_speech_s) {
        res.reason = "too_short";
        return res;
    }
    if (opts.rms_dbfs < -34.0f) {
        res.reason = "too_quiet";
        return res;
    }
    if (opts.clipping_pct > 2.0f) {
        res.reason = "clipping";
        return res;
    }
    auto norm = l2_normalize(embedding);

    // Ensure speech is clearly distant from every enrolled permanent member before treating as a guest.
    float best_known = -1.0f;
    for (const auto & p : impl_->gallery) {
        const float c_sim = cosine_similarity(norm, p.centroid);
        float max_ex = c_sim;
        for (const auto & ex : p.exemplars) max_ex = std::max(max_ex, cosine_similarity(norm, ex));
        for (const auto & aex : p.adapted_exemplars) max_ex = std::max(max_ex, cosine_similarity(norm, aex));
        const float s = p.adapted_exemplars.empty()
            ? (0.65f * c_sim + 0.35f * max_ex)
            : (0.80f * c_sim + 0.20f * max_ex);
        best_known = std::max(best_known, s);
    }
    res.best_known_score = best_known;
    if (!impl_->gallery.empty() && best_known >= opts.unknown_below) {
        res.reason = "too_close_to_enrolled";
        return res;
    }

    const int64_t ts = (opts.timestamp_ms > 0) ? opts.timestamp_ms : now_epoch_ms();
    const std::string snip = clean_snippet(opts.transcript, 160);
    const std::string room = clean_snippet(opts.room, 64);

    int best_g = -1;
    float best_g_cos = -1.0f;
    for (size_t i = 0; i < impl_->guests.size(); ++i) {
        const float c = cosine_similarity(norm, impl_->guests[i].centroid);
        if (c > best_g_cos) {
            best_g_cos = c;
            best_g     = static_cast<int>(i);
        }
    }
    if (best_g >= 0 && best_g_cos >= opts.cluster_cos) {
        auto & g = impl_->guests[static_cast<size_t>(best_g)];
        float max_dup = -1.0f;
        for (const auto & ex : g.exemplars) max_dup = std::max(max_dup, cosine_similarity(norm, ex));
        if (max_dup < 0.94f) {
            if (g.exemplars.size() >= 8) g.exemplars.erase(g.exemplars.begin());
            g.exemplars.push_back(std::move(norm));
            recompute_guest_centroid(g);
        }
        g.sample_count += 1;
        g.last_seen_ms  = ts;
        if (!room.empty()) g.last_room = room;
        if (!snip.empty()) g.last_transcript = snip;
        res.matched_or_created = true;
        res.created            = false;
        res.guest_id           = g.id;
        res.reason             = "updated";
        res.score              = best_g_cos;
        res.sample_count       = g.sample_count;
        return res;
    }

    // Cap temporary guest table at 24 entries (LRU eviction by last_seen_ms)
    if (impl_->guests.size() >= 24) {
        auto oldest = std::min_element(impl_->guests.begin(), impl_->guests.end(),
                                       [](const GuestProfile & a, const GuestProfile & b) {
                                           return a.last_seen_ms < b.last_seen_ms;
                                       });
        if (oldest != impl_->guests.end()) impl_->guests.erase(oldest);
    }

    char id_buf[32];
    std::snprintf(id_buf, sizeof(id_buf), "guest_%03u", impl_->next_guest_seq++);
    GuestProfile ng;
    ng.id              = id_buf;
    ng.centroid        = norm;
    ng.exemplars.push_back(std::move(norm));
    ng.sample_count    = 1;
    ng.first_seen_ms   = ts;
    ng.last_seen_ms    = ts;
    ng.last_room       = room;
    ng.last_transcript = snip;
    impl_->guests.push_back(ng);

    res.matched_or_created = true;
    res.created            = true;
    res.guest_id           = ng.id;
    res.reason             = "created";
    res.score              = 1.0f;
    res.sample_count       = 1;
    return res;
}

bool SpeakerIdModel::bind_guest(
    const std::string &       guest_id,
    const std::string &       target_name,
    const SpeakerPersonCard * optional_card,
    bool                      merge_if_exists,
    std::string *             err) {
    if (!impl_ || guest_id.empty() || target_name.empty()) {
        if (err) *err = "guest_id and target_name are required";
        return false;
    }
    auto git = std::find_if(impl_->guests.begin(), impl_->guests.end(),
                            [&](const GuestProfile & g) { return g.id == guest_id; });
    if (git == impl_->guests.end()) {
        if (err) *err = "guest not found: " + guest_id;
        return false;
    }
    const GuestProfile guest_copy = *git;

    SpeakerProfile * existing = nullptr;
    for (auto & p : impl_->gallery) {
        if (p.name == target_name) { existing = &p; break; }
    }
    if (existing) {
        if (!merge_if_exists) {
            if (err) *err = "target speaker already exists: " + target_name;
            return false;
        }
        for (const auto & ex : guest_copy.exemplars) {
            float max_dup = -1.0f;
            for (const auto & px : existing->exemplars) max_dup = std::max(max_dup, cosine_similarity(ex, px));
            for (const auto & pax : existing->adapted_exemplars) max_dup = std::max(max_dup, cosine_similarity(ex, pax));
            if (max_dup >= 0.95f) continue;
            if (existing->exemplars.size() < 5) {
                existing->exemplars.push_back(ex);
            } else {
                if (existing->adapted_exemplars.size() >= 12) {
                    existing->adapted_exemplars.erase(existing->adapted_exemplars.begin());
                }
                existing->adapted_exemplars.push_back(ex);
            }
        }
        if (optional_card) {
            if (!optional_card->display_name.empty()) existing->card.display_name = optional_card->display_name;
            if (!optional_card->relationship.empty()) existing->card.relationship = optional_card->relationship;
            if (!optional_card->notes.empty()) existing->card.notes = optional_card->notes;
            if (!optional_card->preferred_voice.empty()) existing->card.preferred_voice = optional_card->preferred_voice;
            if (!optional_card->preferred_language.empty()) existing->card.preferred_language = optional_card->preferred_language;
        }
        recompute_profile_stats(*existing);
    } else {
        SpeakerProfile prof;
        prof.name      = target_name;
        prof.exemplars = guest_copy.exemplars;
        if (optional_card) prof.card = *optional_card;
        recompute_profile_stats(prof);
        impl_->gallery.push_back(std::move(prof));
    }

    impl_->guests.erase(git);
    return true;
}

bool SpeakerIdModel::remove_guest(const std::string & guest_id) {
    if (!impl_) return false;
    const size_t before = impl_->guests.size();
    impl_->guests.erase(
        std::remove_if(impl_->guests.begin(), impl_->guests.end(),
                       [&](const GuestProfile & g) { return g.id == guest_id; }),
        impl_->guests.end());
    return impl_->guests.size() != before;
}

void SpeakerIdModel::clear_guests() {
    if (impl_) impl_->guests.clear();
}

const std::vector<GuestProfile> & SpeakerIdModel::guests() const noexcept {
    static const std::vector<GuestProfile> kEmpty;
    return impl_ ? impl_->guests : kEmpty;
}

bool SpeakerIdModel::remove_speaker(const std::string & name) {
    if (!impl_) return false;
    const size_t before = impl_->gallery.size();
    impl_->gallery.erase(
        std::remove_if(impl_->gallery.begin(), impl_->gallery.end(),
                       [&](const SpeakerProfile & p) { return p.name == name; }),
        impl_->gallery.end());
    return impl_->gallery.size() != before;
}

bool SpeakerIdModel::set_person_card(const std::string & name, const SpeakerPersonCard & card) {
    if (!impl_ || name.empty()) return false;
    for (auto & p : impl_->gallery) {
        if (p.name == name) {
            p.card = card;
            return true;
        }
    }
    return false;
}

bool SpeakerIdModel::get_person_card(const std::string & name, SpeakerPersonCard & out) const {
    if (!impl_ || name.empty()) return false;
    for (const auto & p : impl_->gallery) {
        if (p.name == name) {
            out = p.card;
            return true;
        }
    }
    return false;
}

void SpeakerIdModel::clear_gallery() {
    if (impl_) impl_->gallery.clear();
}

size_t SpeakerIdModel::gallery_size() const noexcept {
    return impl_ ? impl_->gallery.size() : 0;
}

const std::vector<SpeakerProfile> & SpeakerIdModel::profiles() const noexcept {
    static const std::vector<SpeakerProfile> kEmpty;
    return impl_ ? impl_->gallery : kEmpty;
}

SpeakerMatch SpeakerIdModel::identify(std::span<const float> embedding, float min_score, float min_margin) const {
    SpeakerMatch best;
    if (!impl_ || embedding.empty() || impl_->gallery.empty()) return best;

    float best_thresh = min_score;
    for (const auto & p : impl_->gallery) {
        const float c_sim = cosine_similarity(embedding, p.centroid);
        float max_ex = c_sim;
        for (const auto & ex : p.exemplars) {
            max_ex = std::max(max_ex, cosine_similarity(embedding, ex));
        }
        for (const auto & aex : p.adapted_exemplars) {
            max_ex = std::max(max_ex, cosine_similarity(embedding, aex));
        }
        const float s = p.adapted_exemplars.empty()
            ? (0.65f * c_sim + 0.35f * max_ex)
            : (0.80f * c_sim + 0.20f * max_ex);
        if (s > best.score) {
            best.runner_up       = best.name;
            best.runner_up_score = best.score;
            best.score           = s;
            best.name            = p.name;
            best_thresh          = std::max(min_score, (p.exemplars.size() >= 3) ? p.threshold : min_score);
        } else if (s > best.runner_up_score) {
            best.runner_up       = p.name;
            best.runner_up_score = s;
        }
    }
    best.margin = (best.runner_up_score > -0.5f) ? (best.score - best.runner_up_score) : 1.0f;
    if (best.score < best_thresh || (impl_->gallery.size() >= 2 && best.margin < min_margin)) {
        best.name = "unknown";
    }
    return best;
}

bool SpeakerIdModel::save_gallery_dir(const std::string & dir_path, std::string * err) const {
    if (!impl_ || dir_path.empty()) return false;
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(dir_path, ec);
    if (ec) {
        if (err) *err = "Failed to create speaker dir: " + ec.message();
        return false;
    }
    for (const auto & p : impl_->gallery) {
        const fs::path fpath = fs::path(dir_path) / (sanitize_profile_filename(p.name) + ".speaker");
        const fs::path tmp   = fs::path(fpath.string() + ".tmp");
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            if (err) *err = "Failed to write speaker profile: " + fpath.string();
            return false;
        }
        ofs << std::setprecision(7);
        ofs << "{\n  \"format\": \"llama-voice-speaker-v1\",\n";
        ofs << "  \"name\": \"" << json_escape_str(p.name) << "\",\n";
        ofs << "  \"mean_intra_cos\": " << p.mean_intra_cos << ",\n";
        ofs << "  \"min_intra_cos\": " << p.min_intra_cos << ",\n";
        ofs << "  \"threshold\": " << p.threshold << ",\n";
        if (!p.card.empty()) {
            ofs << "  \"card\": {\n";
            ofs << "    \"display_name\": \"" << json_escape_str(p.card.display_name) << "\",\n";
            ofs << "    \"relationship\": \"" << json_escape_str(p.card.relationship) << "\",\n";
            ofs << "    \"notes\": \"" << json_escape_str(p.card.notes) << "\",\n";
            ofs << "    \"preferred_voice\": \"" << json_escape_str(p.card.preferred_voice) << "\",\n";
            ofs << "    \"preferred_language\": \"" << json_escape_str(p.card.preferred_language) << "\"\n";
            ofs << "  },\n";
        }
        ofs << "  \"exemplars\": [\n";
        for (size_t e = 0; e < p.exemplars.size(); ++e) {
            ofs << "    [";
            for (size_t i = 0; i < p.exemplars[e].size(); ++i) {
                if (i) ofs << ",";
                ofs << p.exemplars[e][i];
            }
            ofs << "]" << (e + 1 < p.exemplars.size() ? "," : "") << "\n";
        }
        if (!p.adapted_exemplars.empty()) {
            ofs << "  ],\n  \"adapted_exemplars\": [\n";
            for (size_t e = 0; e < p.adapted_exemplars.size(); ++e) {
                ofs << "    [";
                for (size_t i = 0; i < p.adapted_exemplars[e].size(); ++i) {
                    if (i) ofs << ",";
                    ofs << p.adapted_exemplars[e][i];
                }
                ofs << "]" << (e + 1 < p.adapted_exemplars.size() ? "," : "") << "\n";
            }
            ofs << "  ]\n}\n";
        } else {
            ofs << "  ]\n}\n";
        }
        ofs.close();
        if (!ofs) {
            if (err) *err = "Failed to flush speaker profile: " + fpath.string();
            return false;
        }
        fs::rename(tmp, fpath, ec);
        if (ec) {
            // Fallback copy+remove if rename across mount/platform fails
            fs::remove(fpath, ec);
            ec.clear();
            fs::rename(tmp, fpath, ec);
            if (ec) {
                if (err) *err = "Failed to commit speaker profile: " + ec.message();
                return false;
            }
        }
    }
    // Persist temporary discovered guests in guests.json (atomic replace; remove if empty)
    const fs::path gpath = fs::path(dir_path) / "guests.json";
    if (impl_->guests.empty()) {
        fs::remove(gpath, ec);
    } else {
        const fs::path gtmp = fs::path(gpath.string() + ".tmp");
        std::ofstream gofs(gtmp, std::ios::binary | std::ios::trunc);
        if (gofs) {
            gofs << std::setprecision(7);
            gofs << "{\n  \"format\": \"llama-voice-guests-v1\",\n";
            gofs << "  \"next_seq\": " << impl_->next_guest_seq << ",\n";
            gofs << "  \"guests\": [\n";
            for (size_t gi = 0; gi < impl_->guests.size(); ++gi) {
                const auto & g = impl_->guests[gi];
                gofs << "    {\n";
                gofs << "      \"id\": \"" << json_escape_str(g.id) << "\",\n";
                gofs << "      \"sample_count\": " << g.sample_count << ",\n";
                gofs << "      \"first_seen_ms\": " << g.first_seen_ms << ",\n";
                gofs << "      \"last_seen_ms\": " << g.last_seen_ms << ",\n";
                gofs << "      \"last_room\": \"" << json_escape_str(g.last_room) << "\",\n";
                gofs << "      \"last_transcript\": \"" << json_escape_str(g.last_transcript) << "\",\n";
                gofs << "      \"exemplars\": [\n";
                for (size_t e = 0; e < g.exemplars.size(); ++e) {
                    gofs << "        [";
                    for (size_t i = 0; i < g.exemplars[e].size(); ++i) {
                        if (i) gofs << ",";
                        gofs << g.exemplars[e][i];
                    }
                    gofs << "]" << (e + 1 < g.exemplars.size() ? "," : "") << "\n";
                }
                gofs << "      ]\n    }" << (gi + 1 < impl_->guests.size() ? "," : "") << "\n";
            }
            gofs << "  ]\n}\n";
            gofs.close();
            if (gofs) {
                fs::rename(gtmp, gpath, ec);
                if (ec) {
                    fs::remove(gpath, ec);
                    ec.clear();
                    fs::rename(gtmp, gpath, ec);
                }
            }
        }
    }
    return true;
}

int SpeakerIdModel::load_gallery_dir(const std::string & dir_path, std::string * err) {
    if (!impl_ || dir_path.empty()) return 0;
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(dir_path, ec) || !fs::is_directory(dir_path, ec)) return 0;
    int loaded_count = 0;
    for (const auto & entry : fs::directory_iterator(dir_path, ec)) {
        if (!entry.is_regular_file() || entry.path().extension() != ".speaker") continue;
        std::ifstream ifs(entry.path());
        if (!ifs) continue;
        std::ostringstream ss;
        ss << ifs.rdbuf();
        const std::string txt = ss.str();

        std::string name;
        (void) extract_json_string_field(txt, "name", name, 0);
        const size_t epos = txt.find("\"exemplars\"");
        if (name.empty() || epos == std::string::npos) continue;

        SpeakerProfile prof;
        prof.name = name;
        const size_t cpos = txt.find("\"card\"");
        if (cpos != std::string::npos && cpos < epos) {
            const size_t cb = txt.find('{', cpos);
            const size_t ce = (cb != std::string::npos) ? txt.find('}', cb + 1) : std::string::npos;
            if (cb != std::string::npos && ce != std::string::npos && ce < epos) {
                const std::string card_obj = txt.substr(cb, ce - cb + 1);
                (void) extract_json_string_field(card_obj, "display_name", prof.card.display_name);
                (void) extract_json_string_field(card_obj, "relationship", prof.card.relationship);
                (void) extract_json_string_field(card_obj, "notes", prof.card.notes);
                (void) extract_json_string_field(card_obj, "preferred_voice", prof.card.preferred_voice);
                (void) extract_json_string_field(card_obj, "preferred_language", prof.card.preferred_language);
            }
        }
        prof.exemplars         = parse_json_2d_float_array(txt, "exemplars");
        prof.adapted_exemplars = parse_json_2d_float_array(txt, "adapted_exemplars");
        if (!prof.exemplars.empty()) {
            recompute_profile_stats(prof);
            remove_speaker(prof.name);
            impl_->gallery.push_back(std::move(prof));
            ++loaded_count;
        }
    }
    // Load optional guests.json if present
    const fs::path gpath = fs::path(dir_path) / "guests.json";
    if (fs::exists(gpath, ec) && fs::is_regular_file(gpath, ec)) {
        std::ifstream gifs(gpath);
        if (gifs) {
            std::ostringstream gss;
            gss << gifs.rdbuf();
            const std::string gtxt = gss.str();
            int64_t seq_v = 0;
            if (extract_json_int64_field(gtxt, "next_seq", seq_v) && seq_v >= 1) {
                impl_->next_guest_seq = std::max(impl_->next_guest_seq, static_cast<uint32_t>(seq_v));
            }
            const size_t garr = gtxt.find("\"guests\"");
            if (garr != std::string::npos) {
                size_t p = gtxt.find('[', garr);
                while (p != std::string::npos && p < gtxt.size()) {
                    const size_t ob = gtxt.find('{', p + 1);
                    if (ob == std::string::npos) break;
                    int d = 0;
                    bool in_str = false, esc = false;
                    size_t oe = std::string::npos;
                    for (size_t i = ob; i < gtxt.size(); ++i) {
                        const char ch = gtxt[i];
                        if (in_str) {
                            if (esc) esc = false;
                            else if (ch == '\\') esc = true;
                            else if (ch == '"') in_str = false;
                        } else {
                            if (ch == '"') in_str = true;
                            else if (ch == '{') ++d;
                            else if (ch == '}') {
                                --d;
                                if (d == 0) { oe = i; break; }
                            }
                        }
                    }
                    if (oe == std::string::npos) break;
                    const std::string obj = gtxt.substr(ob, oe - ob + 1);
                    GuestProfile g;
                    (void) extract_json_string_field(obj, "id", g.id);
                    int64_t sc = 1;
                    (void) extract_json_int64_field(obj, "sample_count", sc);
                    g.sample_count = static_cast<int>(std::max<int64_t>(1, sc));
                    (void) extract_json_int64_field(obj, "first_seen_ms", g.first_seen_ms);
                    (void) extract_json_int64_field(obj, "last_seen_ms", g.last_seen_ms);
                    (void) extract_json_string_field(obj, "last_room", g.last_room);
                    (void) extract_json_string_field(obj, "last_transcript", g.last_transcript);
                    g.exemplars = parse_json_2d_float_array(obj, "exemplars");
                    if (!g.id.empty() && !g.exemplars.empty()) {
                        recompute_guest_centroid(g);
                        remove_guest(g.id);
                        impl_->guests.push_back(std::move(g));
                        if (g.id.rfind("guest_", 0) == 0) {
                            const unsigned long n = std::strtoul(g.id.c_str() + 6, nullptr, 10);
                            if (n >= impl_->next_guest_seq) impl_->next_guest_seq = static_cast<uint32_t>(n + 1);
                        }
                    }
                    p = oe;
                }
            }
        }
    }
    (void) err;
    return loaded_count;
}

SpeakerSampleQuality SpeakerIdModel::prepare_speech_clip(
    std::span<const float> audio,
    uint32_t               sample_rate,
    const SileroVadModel * vad,
    float                  vad_thresh,
    double                 min_speech_s) {
    SpeakerSampleQuality q;
    if (audio.empty() || sample_rate == 0) {
        q.tip = "No audio received — please check your microphone.";
        return q;
    }

    std::vector<float> wav16;
    std::span<const float> src = audio;
    if (sample_rate != 16000) {
        wav16 = HiggsCodecEncoder::resample_sinc(audio, static_cast<int>(sample_rate), 16000, false);
        src   = wav16;
    }
    q.raw_s = static_cast<double>(src.size()) / 16000.0;

    double e_sum = 0.0;
    size_t clipped = 0;
    for (float v : src) {
        e_sum += static_cast<double>(v) * v;
        if (std::fabs(v) >= 0.985f) ++clipped;
    }
    const double rms = std::sqrt(e_sum / std::max<size_t>(1, src.size()));
    q.rms_dbfs     = (rms > 1e-6) ? static_cast<float>(20.0 * std::log10(rms)) : -96.0f;
    q.clipping_pct = 100.0f * static_cast<float>(clipped) / static_cast<float>(std::max<size_t>(1, src.size()));

    constexpr size_t kChunk = 512;
    const size_t n_chunks = src.size() / kChunk;
    std::vector<bool> keep(n_chunks, false);
    if (vad && vad->is_loaded() && n_chunks > 0) {
        auto vst = vad->make_state();
        for (size_t i = 0; i < n_chunks; ++i) {
            const float p = vad->process_chunk(src.subspan(i * kChunk, kChunk), vst);
            if (p >= vad_thresh) keep[i] = true;
        }
    } else {
        const float energy_thr = std::max(0.008f, static_cast<float>(rms) * 0.35f);
        for (size_t i = 0; i < n_chunks; ++i) {
            double ce = 0.0;
            for (size_t j = 0; j < kChunk; ++j) {
                const float v = src[i * kChunk + j];
                ce += static_cast<double>(v) * v;
            }
            if (std::sqrt(ce / kChunk) >= energy_thr) keep[i] = true;
        }
    }
    std::vector<bool> dilated = keep;
    for (size_t i = 0; i < n_chunks; ++i) {
        if (!keep[i]) continue;
        for (int d = -2; d <= 2; ++d) {
            const int64_t j = static_cast<int64_t>(i) + d;
            if (j >= 0 && j < static_cast<int64_t>(n_chunks)) dilated[static_cast<size_t>(j)] = true;
        }
    }
    size_t kept_chunks = 0;
    q.active_16k.reserve(src.size());
    for (size_t i = 0; i < n_chunks; ++i) {
        if (dilated[i]) {
            ++kept_chunks;
            const auto sp = src.subspan(i * kChunk, kChunk);
            q.active_16k.insert(q.active_16k.end(), sp.begin(), sp.end());
        }
    }
    q.vad_ratio = (n_chunks > 0) ? static_cast<float>(kept_chunks) / static_cast<float>(n_chunks) : 0.0f;
    q.speech_s  = static_cast<double>(q.active_16k.size()) / 16000.0;

    if (q.clipping_pct > 2.5f) {
        q.accepted = false;
        q.tip      = "Audio is clipping — step back slightly or lower mic gain and try again.";
        return q;
    }
    if (q.rms_dbfs < -44.0f || q.speech_s < min_speech_s) {
        q.accepted = false;
        q.tip      = (q.rms_dbfs < -44.0f)
            ? "Voice too quiet — move closer to the microphone and speak clearly."
            : "Too short or mostly silence — please read the full phrase clearly.";
        return q;
    }
    q.accepted = true;
    q.tip      = "Clear capture!";
    return q;
}

std::vector<EnrollmentPrompt> SpeakerIdModel::guided_enrollment_prompts() {
    return {
        {1, "Wake & Command Tone",     "Normal everyday voice",
         "Hey Jarvis, turn on the living room lights and check the weather."},
        {2, "Phonetically Rich",       "Clear conversational pace",
         "The quick brown fox jumps over the lazy dog near the quiet river."},
        {3, "Question & Intonation",   "Natural rising question tone",
         "What time is my first meeting tomorrow, and did I leave the kitchen light on?"},
        {4, "Calm / Soft Voice",       "Slightly quieter, relaxed evening voice",
         "Set a timer for fifteen minutes and remind me at eight thirty tonight."},
        {5, "Room-Distance Natural",   "Slightly louder, as if speaking across the room",
         "Local voice recognition should work fast, stay completely private, and know who is talking."},
    };
}

std::vector<DiarizedSegment> SpeakerIdModel::diarize(
    std::span<const float>                                       audio,
    uint32_t                                                     sample_rate,
    const std::vector<std::tuple<double, double, std::string>> & segments,
    float                                                        cluster_threshold) {
    std::vector<DiarizedSegment> out;
    if (!is_loaded() || audio.empty() || segments.empty()) return out;

    // Resample once to 16 kHz for fast slicing across segments
    std::vector<float> wav16;
    std::span<const float> src = audio;
    if (sample_rate != 16000) {
        wav16 = HiggsCodecEncoder::resample_sinc(audio, static_cast<int>(sample_rate), 16000, false);
        src   = wav16;
    }

    // Online centroid clustering when no enrolled gallery matches
    struct Cluster {
        std::string        label;
        std::vector<float> centroid;
        int                count = 0;
    };
    std::vector<Cluster> clusters;

    out.reserve(segments.size());
    for (const auto & [s0, s1, txt] : segments) {
        const size_t i0 = std::min(src.size(), static_cast<size_t>(std::max(0.0, s0) * 16000.0));
        const size_t i1 = std::min(src.size(), static_cast<size_t>(std::max(s0, s1) * 16000.0));
        DiarizedSegment ds;
        ds.start_s = s0;
        ds.end_s   = s1;
        ds.text    = txt;
        if (i1 <= i0 + 800) {
            ds.speaker = out.empty() ? "Speaker 1" : out.back().speaker;
            ds.score   = 0.0f;
            out.push_back(std::move(ds));
            continue;
        }
        auto er = embed(src.subspan(i0, i1 - i0), 16000);
        if (gallery_size() > 0) {
            auto m = identify(er.embedding, cluster_threshold);
            if (m.name != "unknown") {
                ds.speaker = m.name;
                ds.score   = m.score;
                out.push_back(std::move(ds));
                continue;
            }
        }
        int best_c = -1;
        float best_s = -1.0f;
        for (size_t ci = 0; ci < clusters.size(); ++ci) {
            const float s = cosine_similarity(er.embedding, clusters[ci].centroid);
            if (s > best_s) {
                best_s = s;
                best_c = static_cast<int>(ci);
            }
        }
        if (best_c >= 0 && best_s >= cluster_threshold) {
            auto & cl = clusters[static_cast<size_t>(best_c)];
            for (size_t j = 0; j < cl.centroid.size(); ++j) {
                cl.centroid[j] = cl.centroid[j] * static_cast<float>(cl.count) + er.embedding[j];
            }
            cl.count += 1;
            cl.centroid = l2_normalize(cl.centroid);
            ds.speaker = cl.label;
            ds.score   = best_s;
        } else {
            Cluster nc;
            nc.label    = "Speaker " + std::to_string(clusters.size() + 1);
            nc.centroid = er.embedding;
            nc.count    = 1;
            ds.speaker  = nc.label;
            ds.score    = 1.0f;
            clusters.push_back(std::move(nc));
        }
        out.push_back(std::move(ds));
    }
    return out;
}

} // namespace llama_voice
