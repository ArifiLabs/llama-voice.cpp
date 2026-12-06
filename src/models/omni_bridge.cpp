#include "llama_voice/omni_bridge.hpp"
#include "llama_voice/vad.hpp"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <ggml.h>
#include <gguf.h>
#ifdef LLAMA_VOICE_USE_VULKAN
#include <ggml-vulkan.h>
#endif
#ifdef LLAMA_VOICE_USE_METAL
#include <ggml-metal.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace llama_voice {
namespace {

constexpr double kPi = 3.14159265358979323846;

bool is_lfm3_audio_tensor(const char * name) {
    if (!name) return false;
    const std::string_view sv(name);
    if (sv.rfind("a.gen.", 0) == 0) return false; // skip audio decoder/codec weights
    return sv.rfind("a.", 0) == 0 || sv.rfind("mm.a.", 0) == 0;
}

struct Lfm3MelFrontend {
    int n_fft  = 400;
    int hop    = 160;
    int n_mel  = 128;
    int n_bins = 201;
    int sr     = 16000;

    // Factored 400 = 25 * 16 real FFT (N2=16 is 1 full AVX-512 register!)
    static constexpr int kN1 = 25;
    static constexpr int kN2 = 16;

    std::vector<float> hann;        // [400] periodic Hann
    std::vector<float> c1, s1;      // [25 * 25]
    std::vector<float> c2, s2;      // [16 * 16]
    std::vector<float> twc, tws;    // [25 * 16]
    std::vector<float> mel_fb;      // [128 * 201] Slaney mel filterbank

    void init(int n_fft_, int hop_, int n_mel_, int sr_) {
        n_fft  = n_fft_;
        hop    = hop_;
        n_mel  = n_mel_;
        n_bins = n_fft / 2 + 1;
        sr     = sr_;

        hann.resize(n_fft);
        for (int i = 0; i < n_fft; ++i) {
            hann[i] = static_cast<float>(0.5 * (1.0 - std::cos(2.0 * kPi * i / n_fft)));
        }

        c1.resize(kN1 * kN1); s1.resize(kN1 * kN1);
        for (int k = 0; k < kN1; ++k) {
            for (int n = 0; n < kN1; ++n) {
                const double a = -2.0 * kPi * k * n / kN1;
                c1[k * kN1 + n] = static_cast<float>(std::cos(a));
                s1[k * kN1 + n] = static_cast<float>(std::sin(a));
            }
        }
        c2.resize(kN2 * kN2); s2.resize(kN2 * kN2);
        for (int k = 0; k < kN2; ++k) {
            for (int n = 0; n < kN2; ++n) {
                const double a = -2.0 * kPi * k * n / kN2;
                c2[k * kN2 + n] = static_cast<float>(std::cos(a));
                s2[k * kN2 + n] = static_cast<float>(std::sin(a));
            }
        }
        twc.resize(kN1 * kN2); tws.resize(kN1 * kN2);
        for (int k1 = 0; k1 < kN1; ++k1) {
            for (int n2 = 0; n2 < kN2; ++n2) {
                const double a = -2.0 * kPi * k1 * n2 / (kN1 * kN2);
                twc[k1 * kN2 + n2] = static_cast<float>(std::cos(a));
                tws[k1 * kN2 + n2] = static_cast<float>(std::sin(a));
            }
        }

        // Slaney mel filterbank (matches librosa & llama.cpp mtmd_audio_preprocessor_lfm3a)
        const double min_log_hz  = 1000.0;
        const double lin_slope   = 3.0 / 200.0;
        const double min_log_mel = min_log_hz * lin_slope;
        const double log_step    = std::log(6.4) / 27.0;
        auto hz_to_mel = [&](double f) {
            return (f < min_log_hz) ? (f * lin_slope) : (min_log_mel + std::log(f / min_log_hz) / log_step);
        };
        auto mel_to_hz = [&](double m) {
            return (m < min_log_mel) ? (m / lin_slope) : (min_log_hz * std::exp((m - min_log_mel) * log_step));
        };

        const double m_lo = hz_to_mel(0.0);
        const double m_hi = hz_to_mel(0.5 * sr);
        std::vector<double> hz_pts(n_mel + 2);
        for (int i = 0; i < n_mel + 2; ++i) {
            hz_pts[i] = mel_to_hz(m_lo + (m_hi - m_lo) * (static_cast<double>(i) / (n_mel + 1)));
        }

        const double bin_hz = static_cast<double>(sr) / static_cast<double>(n_fft);
        mel_fb.assign(static_cast<size_t>(n_mel) * n_bins, 0.0f);
        for (int m = 0; m < n_mel; ++m) {
            const double fl = hz_pts[m], fc = hz_pts[m + 1], fr = hz_pts[m + 2];
            const double dl = std::max(1e-30, fc - fl);
            const double dr = std::max(1e-30, fr - fc);
            const double enorm = 2.0 / std::max(1e-30, fr - fl);
            for (int k = 0; k < n_bins; ++k) {
                const double f = k * bin_hz;
                double w = 0.0;
                if (f >= fl && f <= fc)      w = (f - fl) / dl;
                else if (f > fc && f <= fr)  w = (fr - f) / dr;
                mel_fb[static_cast<size_t>(m) * n_bins + k] = static_cast<float>(w * enorm);
            }
        }
    }

    // Returns mel spectrogram laid out as [n_frames, n_mel] in GGML (ne0 = n_frames, ne1 = n_mel)
    int compute(const float * samples, size_t n_samples, std::vector<float> & out_mel) const {
        if (n_samples == 0) return 0;
        size_t n_padded = static_cast<size_t>(n_fft);
        if (n_samples > static_cast<size_t>(n_fft)) {
            n_padded = n_samples + (hop - (n_samples - n_fft) % hop) % hop;
        }
        std::vector<float> padded(n_padded, 0.0f);
        std::memcpy(padded.data(), samples, n_samples * sizeof(float));

        const int n_frames = static_cast<int>((n_padded - n_fft) / hop + 1);
        out_mel.resize(static_cast<size_t>(n_mel) * n_frames);

        float win_frame[400];
        float tmp_r[400], tmp_i[400];
        float ar[kN2], ai[kN2];
        float power[201];

        for (int t = 0; t < n_frames; ++t) {
            const float * src = padded.data() + static_cast<size_t>(t) * hop;
            for (int n = 0; n < 400; ++n) win_frame[n] = src[n] * hann[n];

            // Factored 25 x 16 real FFT (unit stride over 16 floats -> 1 AVX-512 vector!)
            for (int n2 = 0; n2 < kN2; ++n2) { tmp_r[n2] = win_frame[n2]; tmp_i[n2] = 0.0f; }
            for (int n1 = 1; n1 < kN1; ++n1) {
                const float * row = win_frame + n1 * kN2;
                for (int n2 = 0; n2 < kN2; ++n2) tmp_r[n2] += row[n2];
            }
            for (int k1 = 1; k1 <= kN1 / 2; ++k1) {
                for (int n2 = 0; n2 < kN2; ++n2) { ar[n2] = 0.0f; ai[n2] = 0.0f; }
                const float * c1k = &c1[k1 * kN1];
                const float * s1k = &s1[k1 * kN1];
                for (int n1 = 0; n1 < kN1; ++n1) {
                    const float cv = c1k[n1], sv = s1k[n1];
                    const float * row = win_frame + n1 * kN2;
                    for (int n2 = 0; n2 < kN2; ++n2) {
                        ar[n2] += row[n2] * cv;
                        ai[n2] += row[n2] * sv;
                    }
                }
                const float * tc = &twc[k1 * kN2], * ts = &tws[k1 * kN2];
                float * tr = &tmp_r[k1 * kN2], * ti = &tmp_i[k1 * kN2];
                for (int n2 = 0; n2 < kN2; ++n2) {
                    tr[n2] = ar[n2] * tc[n2] - ai[n2] * ts[n2];
                    ti[n2] = ar[n2] * ts[n2] + ai[n2] * tc[n2];
                }
                const int mk1 = kN1 - k1;
                const float * mtc = &twc[mk1 * kN2], * mts = &tws[mk1 * kN2];
                float * mtr = &tmp_r[mk1 * kN2], * mti = &tmp_i[mk1 * kN2];
                for (int n2 = 0; n2 < kN2; ++n2) {
                    mtr[n2] = ar[n2] * mtc[n2] + ai[n2] * mts[n2];
                    mti[n2] = ar[n2] * mts[n2] - ai[n2] * mtc[n2];
                }
            }
            for (int k2 = 0; k2 < kN2; ++k2) {
                const int k_base = kN1 * k2;
                const int k1_max = std::min(kN1, n_bins - k_base);
                if (k1_max <= 0) break;
                const float * c2k = &c2[k2 * kN2];
                const float * s2k = &s2[k2 * kN2];
                for (int k1 = 0; k1 < k1_max; ++k1) {
                    const float * tr = &tmp_r[k1 * kN2];
                    const float * ti = &tmp_i[k1 * kN2];
                    float zr = 0.0f, zi = 0.0f;
                    for (int n2 = 0; n2 < kN2; ++n2) {
                        zr += tr[n2] * c2k[n2] - ti[n2] * s2k[n2];
                        zi += tr[n2] * s2k[n2] + ti[n2] * c2k[n2];
                    }
                    power[k_base + k1] = zr * zr + zi * zi;
                }
            }

            for (int m = 0; m < n_mel; ++m) {
                const float * fb = &mel_fb[static_cast<size_t>(m) * n_bins];
                float e = 0.0f;
                for (int k = 0; k < n_bins; ++k) e += fb[k] * power[k];
                const float log10_e = std::log10(std::max(e, 1e-12f));
                out_mel[static_cast<size_t>(m) * n_frames + t] = (log10_e + 4.0f) * 0.25f;
            }
        }
        return n_frames;
    }
};

struct Lfm3Layer {
    ggml_tensor * ln1_w      = nullptr;
    ggml_tensor * ln2_w      = nullptr;
    // Short-conv layer weights (mutually exclusive with attention)
    ggml_tensor * conv_dw_w  = nullptr;
    ggml_tensor * conv_pw1_w = nullptr;
    ggml_tensor * conv_pw2_w = nullptr;
    // Attention layer weights
    ggml_tensor * q_w        = nullptr;
    ggml_tensor * k_w        = nullptr;
    ggml_tensor * v_w        = nullptr;
    ggml_tensor * o_w        = nullptr;
    ggml_tensor * q_norm     = nullptr;
    ggml_tensor * k_norm     = nullptr;
    // SwiGLU FFN weights
    ggml_tensor * ffn_gate_w = nullptr;
    ggml_tensor * ffn_up_w   = nullptr;
    ggml_tensor * ffn_down_w = nullptr;
};

} // namespace

struct OmniAudioEncoder::Impl {
    bool            loaded = false;
    OmniAudioConfig cfg;
    std::string     backend_name_str;
    Lfm3MelFrontend mel;

    ggml_backend_t        backend      = nullptr;
    bool                  owns_backend = false;
    ggml_context        * ctx_weights  = nullptr;
    ggml_backend_buffer_t buf_weights  = nullptr;

    // Downsampler conv weights
    ggml_tensor * ds0_w = nullptr, * ds0_b = nullptr; // a.conv1d.0 (stored F16 for ggml_conv_2d)
    ggml_tensor * ds1_dw_w = nullptr, * ds1_dw_b = nullptr; // a.conv1d.2
    ggml_tensor * ds1_pw_w = nullptr, * ds1_pw_b = nullptr; // a.conv1d.3
    ggml_tensor * ds2_dw_w = nullptr, * ds2_dw_b = nullptr; // a.conv1d.5
    ggml_tensor * ds2_pw_w = nullptr, * ds2_pw_b = nullptr; // a.conv1d.6
    ggml_tensor * pre_out_w = nullptr, * pre_out_b = nullptr;

    std::vector<Lfm3Layer> layers;
    ggml_tensor * post_ln_w = nullptr;

    // Multimodal projector mm.a.mlp.{0,1,3}
    ggml_tensor * mm0_w = nullptr, * mm0_b = nullptr;
    ggml_tensor * mm1_w = nullptr, * mm1_b = nullptr;
    ggml_tensor * mm3_w = nullptr, * mm3_b = nullptr;

    ~Impl() { reset(); }

    void reset() {
        if (buf_weights) { ggml_backend_buffer_free(buf_weights); buf_weights = nullptr; }
        if (ctx_weights) { ggml_free(ctx_weights); ctx_weights = nullptr; }
        if (backend && owns_backend) { ggml_backend_free(backend); }
        backend      = nullptr;
        owns_backend = false;
        layers.clear();
        loaded = false;
    }

    ggml_tensor * req(const std::string & name) const {
        ggml_tensor * t = ggml_get_tensor(ctx_weights, name.c_str());
        if (!t) throw std::runtime_error("Missing LFM3 audio tensor: " + name);
        return t;
    }
};

OmniAudioEncoder::OmniAudioEncoder() : impl_(std::make_unique<Impl>()) {}
OmniAudioEncoder::~OmniAudioEncoder() = default;
OmniAudioEncoder::OmniAudioEncoder(OmniAudioEncoder &&) noexcept = default;
OmniAudioEncoder & OmniAudioEncoder::operator=(OmniAudioEncoder &&) noexcept = default;

bool OmniAudioEncoder::is_loaded() const noexcept { return impl_ && impl_->loaded; }
const OmniAudioConfig & OmniAudioEncoder::config() const noexcept { return impl_->cfg; }
const std::string & OmniAudioEncoder::backend_name() const noexcept { return impl_->backend_name_str; }

void OmniAudioEncoder::unload() {
    if (impl_) impl_->reset();
}

bool OmniAudioEncoder::load(const std::string & mmproj_gguf_path, OmniLoadOptions opts, std::string * err) {
    impl_->reset();

    ggml_context * meta_ctx = nullptr;
    gguf_init_params gparams{ /*no_alloc=*/true, &meta_ctx };
    gguf_context * gctx = gguf_init_from_file(mmproj_gguf_path.c_str(), gparams);
    if (!gctx || !meta_ctx) {
        if (err) *err = "Failed to open mmproj GGUF: " + mmproj_gguf_path;
        if (gctx) gguf_free(gctx);
        return false;
    }

    auto get_u32 = [&](const char * k, uint32_t def) -> uint32_t {
        const int64_t id = gguf_find_key(gctx, k);
        return (id >= 0) ? gguf_get_val_u32(gctx, id) : def;
    };
    auto get_f32 = [&](const char * k, float def) -> float {
        const int64_t id = gguf_find_key(gctx, k);
        return (id >= 0) ? gguf_get_val_f32(gctx, id) : def;
    };

    try {
        impl_->cfg.sample_rate      = 16000;
        impl_->cfg.n_fft            = 400;
        impl_->cfg.win_len          = 400;
        impl_->cfg.hop_len          = 160;
        impl_->cfg.n_mel_bins       = get_u32("clip.audio.num_mel_bins", 128);
        impl_->cfg.n_layers         = get_u32("clip.audio.block_count", 17);
        impl_->cfg.d_model          = get_u32("clip.audio.embedding_length", 768);
        impl_->cfg.d_ffn            = get_u32("clip.audio.feed_forward_length", 1792);
        impl_->cfg.n_heads          = get_u32("clip.audio.attention.head_count", 8);
        impl_->cfg.n_heads_kv       = get_u32("clip.audio.attention.head_count_kv", 4);
        impl_->cfg.proj_dim         = get_u32("clip.audio.projection_dim", 2048);
        impl_->cfg.attn_window_size = get_u32("clip.audio.window_size", 32);
        impl_->cfg.norm_eps         = get_f32("clip.audio.attention.layer_norm_epsilon", 1e-5f);
        impl_->cfg.rope_theta       = 1000000.0f;

        // Init or share backend
        if (opts.shared_backend) {
            impl_->backend      = static_cast<ggml_backend_t>(opts.shared_backend);
            impl_->owns_backend = false;
        } else {
#ifdef LLAMA_VOICE_USE_VULKAN
            if (opts.use_vulkan) {
                try {
                    if (ggml_backend_vk_reg() && ggml_backend_vk_get_device_count() > opts.gpu_device) {
                        impl_->backend      = ggml_backend_vk_init(static_cast<size_t>(opts.gpu_device));
                        impl_->owns_backend = true;
                    }
                } catch (...) {
                    impl_->backend = nullptr;
                }
            }
#endif
#ifdef LLAMA_VOICE_USE_METAL
            if (!impl_->backend && opts.use_vulkan) {
                ggml_backend_t mtl = ggml_backend_metal_init();
                if (mtl && ggml_backend_metal_supports_family(mtl, 7)) {
                    impl_->backend      = mtl;
                    impl_->owns_backend = true;
                } else if (mtl) {
                    ggml_backend_free(mtl);
                }
            }
#endif
            if (!impl_->backend) {
                impl_->backend = ggml_backend_cpu_init();
                ggml_backend_cpu_set_n_threads(impl_->backend, std::max(1, opts.cpu_threads));
                impl_->owns_backend = true;
            }
        }
        impl_->backend_name_str = ggml_backend_name(impl_->backend);

        // Selectively allocate ONLY audio-encoder + mm.a tensors (skips ~366 MiB vision & gen weights!)
        const int64_t n_all = gguf_get_n_tensors(gctx);
        int64_t n_audio = 0;
        for (int64_t i = 0; i < n_all; ++i) {
            if (is_lfm3_audio_tensor(gguf_get_tensor_name(gctx, i))) ++n_audio;
        }
        if (n_audio == 0) throw std::runtime_error("No LFM3 audio encoder tensors found in GGUF");

        ggml_init_params wparams{ ggml_tensor_overhead() * static_cast<size_t>(n_audio + 16), nullptr, true };
        impl_->ctx_weights = ggml_init(wparams);

        struct LoadEntry {
            ggml_tensor * dst;
            size_t        file_offset;
            size_t        src_nbytes;
            ggml_type     src_type;
            bool          cast_f32_to_f16;
        };
        std::vector<LoadEntry> to_load;
        to_load.reserve(static_cast<size_t>(n_audio));
        const size_t data_off = gguf_get_data_offset(gctx);

        for (int64_t i = 0; i < n_all; ++i) {
            const char * tname = gguf_get_tensor_name(gctx, i);
            if (!is_lfm3_audio_tensor(tname)) continue;
            ggml_tensor * src = ggml_get_tensor(meta_ctx, tname);
            if (!src) continue;
            // ggml_conv_2d requires F16 kernel for a.conv1d.0.weight
            const bool need_f16 = (std::strcmp(tname, "a.conv1d.0.weight") == 0 && src->type == GGML_TYPE_F32);
            const ggml_type dst_type = need_f16 ? GGML_TYPE_F16 : src->type;
            ggml_tensor * dst = ggml_new_tensor_4d(impl_->ctx_weights, dst_type,
                                                   src->ne[0], src->ne[1], src->ne[2], src->ne[3]);
            ggml_set_name(dst, tname);
            to_load.push_back({ dst, data_off + gguf_get_tensor_offset(gctx, i), ggml_nbytes(src), src->type, need_f16 });
        }

        ggml_free(meta_ctx);
        meta_ctx = nullptr;

        impl_->buf_weights = ggml_backend_alloc_ctx_tensors(impl_->ctx_weights, impl_->backend);
        if (!impl_->buf_weights) throw std::runtime_error("Failed to allocate OmniAudioEncoder weights buffer");

        std::ifstream fin(mmproj_gguf_path, std::ios::binary);
        if (!fin) throw std::runtime_error("Failed to open mmproj stream: " + mmproj_gguf_path);
        std::vector<uint8_t> staging;
        std::vector<ggml_fp16_t> f16_tmp;
        for (const auto & e : to_load) {
            staging.resize(e.src_nbytes);
            fin.seekg(static_cast<std::streamoff>(e.file_offset));
            fin.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(e.src_nbytes));
            if (!fin) throw std::runtime_error(std::string("Short read on tensor: ") + e.dst->name);
            if (e.cast_f32_to_f16) {
                const size_t n = e.src_nbytes / sizeof(float);
                f16_tmp.resize(n);
                const float * fp = reinterpret_cast<const float *>(staging.data());
                for (size_t k = 0; k < n; ++k) f16_tmp[k] = ggml_fp32_to_fp16(fp[k]);
                ggml_backend_tensor_set(e.dst, f16_tmp.data(), 0, n * sizeof(ggml_fp16_t));
            } else {
                ggml_backend_tensor_set(e.dst, staging.data(), 0, e.src_nbytes);
            }
        }

        // Bind tensors
        impl_->ds0_w     = impl_->req("a.conv1d.0.weight");
        impl_->ds0_b     = impl_->req("a.conv1d.0.bias");
        impl_->ds1_dw_w  = impl_->req("a.conv1d.2.weight");
        impl_->ds1_dw_b  = impl_->req("a.conv1d.2.bias");
        impl_->ds1_pw_w  = impl_->req("a.conv1d.3.weight");
        impl_->ds1_pw_b  = impl_->req("a.conv1d.3.bias");
        impl_->ds2_dw_w  = impl_->req("a.conv1d.5.weight");
        impl_->ds2_dw_b  = impl_->req("a.conv1d.5.bias");
        impl_->ds2_pw_w  = impl_->req("a.conv1d.6.weight");
        impl_->ds2_pw_b  = impl_->req("a.conv1d.6.bias");
        impl_->pre_out_w = impl_->req("a.pre_encode.out.weight");
        impl_->pre_out_b = impl_->req("a.pre_encode.out.bias");

        impl_->layers.resize(impl_->cfg.n_layers);
        for (uint32_t il = 0; il < impl_->cfg.n_layers; ++il) {
            const std::string p = "a.blk." + std::to_string(il) + ".";
            auto & L = impl_->layers[il];
            L.ln1_w      = impl_->req(p + "ln1.weight");
            L.ln2_w      = impl_->req(p + "ln2.weight");
            L.conv_dw_w  = ggml_get_tensor(impl_->ctx_weights, (p + "conv_dw.weight").c_str());
            if (L.conv_dw_w) {
                L.conv_pw1_w = impl_->req(p + "conv_pw1.weight");
                L.conv_pw2_w = impl_->req(p + "conv_pw2.weight");
            } else {
                L.q_w    = impl_->req(p + "attn_q.weight");
                L.k_w    = impl_->req(p + "attn_k.weight");
                L.v_w    = impl_->req(p + "attn_v.weight");
                L.o_w    = impl_->req(p + "attn_out.weight");
                L.q_norm = impl_->req(p + "attn_q_norm.weight");
                L.k_norm = impl_->req(p + "attn_k_norm.weight");
            }
            L.ffn_gate_w = impl_->req(p + "ffn_gate.weight");
            L.ffn_up_w   = impl_->req(p + "ffn_up.weight");
            L.ffn_down_w = impl_->req(p + "ffn_down.weight");
        }

        impl_->post_ln_w = impl_->req("a.post_ln.weight");
        impl_->mm0_w     = impl_->req("mm.a.mlp.0.weight");
        impl_->mm0_b     = impl_->req("mm.a.mlp.0.bias");
        impl_->mm1_w     = impl_->req("mm.a.mlp.1.weight");
        impl_->mm1_b     = impl_->req("mm.a.mlp.1.bias");
        impl_->mm3_w     = impl_->req("mm.a.mlp.3.weight");
        impl_->mm3_b     = impl_->req("mm.a.mlp.3.bias");

        impl_->mel.init(static_cast<int>(impl_->cfg.n_fft),
                        static_cast<int>(impl_->cfg.hop_len),
                        static_cast<int>(impl_->cfg.n_mel_bins),
                        static_cast<int>(impl_->cfg.sample_rate));

        gguf_free(gctx);
        impl_->loaded = true;
        return true;
    } catch (const std::exception & ex) {
        if (err) *err = ex.what();
        gguf_free(gctx);
        if (meta_ctx) ggml_free(meta_ctx);
        impl_->reset();
        return false;
    }
}

OmniEncodeResult OmniAudioEncoder::encode(std::span<const float> audio, uint32_t sample_rate) const {
    OmniEncodeResult res;
    if (!impl_ || !impl_->loaded || audio.empty()) return res;

    const auto t0 = std::chrono::steady_clock::now();
    res.audio_s = static_cast<double>(audio.size()) / static_cast<double>(sample_rate);

    std::vector<float> audio_16k;
    const float * pcm = audio.data();
    size_t pcm_len    = audio.size();
    if (sample_rate != impl_->cfg.sample_rate) {
        audio_16k = dsp::resample_sinc(audio, sample_rate, impl_->cfg.sample_rate);
        pcm       = audio_16k.data();
        pcm_len   = audio_16k.size();
    }

    std::vector<float> mel_buf;
    const int n_frames = impl_->mel.compute(pcm, pcm_len, mel_buf);
    const auto t_mel = std::chrono::steady_clock::now();
    res.mel_ms       = std::chrono::duration<double, std::milli>(t_mel - t0).count();
    res.n_mel_frames = n_frames;
    if (n_frames <= 0) return res;

    // Build LFM3A encoder graph (exact parity with ArifiLabs/llama.cpp mtmd/models/lfm3a.cpp, zero initial state)
    const int n_mel    = static_cast<int>(impl_->cfg.n_mel_bins);
    const int n_embd   = static_cast<int>(impl_->cfg.d_model);
    const int n_head   = static_cast<int>(impl_->cfg.n_heads);
    const int n_kv     = static_cast<int>(impl_->cfg.n_heads_kv);
    const int d_head   = n_embd / n_head;
    const int win_sz   = static_cast<int>(impl_->cfg.attn_window_size);
    const float eps    = impl_->cfg.norm_eps;
    const float kq_scl = 1.0f / std::sqrt(static_cast<float>(d_head));

    // Downsampled sequence length after 3 stride-2 convs with left-pad 1 and right-pad 1:
    // each stage maps L -> (L + 1) / 2
    const int n_pos = ((((n_frames + 1) / 2) + 1) / 2 + 1) / 2;
    res.n_tokens = n_pos;
    res.proj_dim = static_cast<int>(impl_->cfg.proj_dim);

    ggml_init_params p_in{ ggml_tensor_overhead() * 16, nullptr, true };
    ggml_context * ctx_in = ggml_init(p_in);
    ggml_tensor * t_mel_in = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, n_frames, n_mel, 1);
    ggml_tensor * t_pos    = ggml_new_tensor_1d(ctx_in, GGML_TYPE_I32, n_pos);
    // Mask for flash_attn_ext: [n_kv_pad, n_q] (F16; causal sliding window W=32)
    // Pad kv dim to multiple of 8 for Vulkan flash_attn_ext compatibility
    ggml_tensor * t_mask   = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F16, n_pos, n_pos);

    ggml_init_params p_g{ ggml_tensor_overhead() * 1024 + ggml_graph_overhead_custom(4096, false), nullptr, true };
    ggml_context * ctx_g = ggml_init(p_g);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx_g, 4096, false);

    auto rms_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        return ggml_mul(ctx_g, ggml_rms_norm(ctx_g, x, eps), w);
    };

    // 3-stage 8x stride-2 causal downsampler (pad left=1, right=1 along time, pad=1 along freq)
    auto conv_down = [&](ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, bool dw) {
        // left zero-pad 1, right zero-pad 1 along ne[0] (time)
        x = ggml_pad_ext(ctx_g, x, 1, 1, 0, 0, 0, 0, 0, 0);
        x = dw ? ggml_conv_2d_dw_direct(ctx_g, w, x, 2, 2, 0, 1, 1, 1)
               : ggml_conv_2d(ctx_g, w, x, 2, 2, 0, 1, 1, 1);
        return ggml_add(ctx_g, x, b);
    };

    ggml_tensor * cur = conv_down(t_mel_in, impl_->ds0_w, impl_->ds0_b, false);
    cur = ggml_silu(ctx_g, cur);

    cur = conv_down(cur, impl_->ds1_dw_w, impl_->ds1_dw_b, true);
    cur = ggml_conv_2d_direct(ctx_g, impl_->ds1_pw_w, cur, 1, 1, 0, 0, 1, 1);
    cur = ggml_add(ctx_g, cur, impl_->ds1_pw_b);
    cur = ggml_silu(ctx_g, cur);

    cur = conv_down(cur, impl_->ds2_dw_w, impl_->ds2_dw_b, true);
    cur = ggml_conv_2d_direct(ctx_g, impl_->ds2_pw_w, cur, 1, 1, 0, 0, 1, 1);
    cur = ggml_add(ctx_g, cur, impl_->ds2_pw_b);
    cur = ggml_silu(ctx_g, cur);

    // [n_pos, n_mel/8, n_ch] -> [n_ch * n_mel/8, n_pos] -> pre_encode.out -> [768, n_pos]
    cur = ggml_reshape_2d(ctx_g, cur, cur->ne[0], cur->ne[1] * cur->ne[2]);
    cur = ggml_cont(ctx_g, ggml_transpose(ctx_g, cur));
    cur = ggml_add(ctx_g, ggml_mul_mat(ctx_g, impl_->pre_out_w, cur), impl_->pre_out_b);

    ggml_tensor * inpL = cur;
    for (uint32_t il = 0; il < impl_->cfg.n_layers; ++il) {
        const auto & L = impl_->layers[il];
        cur = rms_norm(inpL, L.ln1_w);

        if (L.conv_dw_w) {
            // Short gated causal conv: pw1 -> split (b, c, x) -> ssm_conv(b*x) -> c*conv -> pw2
            ggml_tensor * bcx = ggml_mul_mat(ctx_g, L.conv_pw1_w, cur); // [2304, n_pos]
            ggml_tensor * b   = ggml_view_2d(ctx_g, bcx, n_embd, n_pos, bcx->nb[1], 0);
            ggml_tensor * c   = ggml_view_2d(ctx_g, bcx, n_embd, n_pos, bcx->nb[1], ggml_row_size(bcx->type, n_embd));
            ggml_tensor * x   = ggml_view_2d(ctx_g, bcx, n_embd, n_pos, bcx->nb[1], ggml_row_size(bcx->type, 2 * n_embd));

            ggml_tensor * bx = ggml_cont(ctx_g, ggml_transpose(ctx_g, ggml_mul(ctx_g, b, x))); // [n_pos, 768]
            const int d_conv = static_cast<int>(L.conv_dw_w->ne[0]) - 1;
            bx = ggml_pad_ext(ctx_g, bx, d_conv, 0, 0, 0, 0, 0, 0, 0); // causal zero left-pad
            bx = ggml_reshape_3d(ctx_g, bx, bx->ne[0], n_embd, 1);

            cur = ggml_ssm_conv(ctx_g, bx, L.conv_dw_w);
            cur = ggml_reshape_2d(ctx_g, cur, n_embd, n_pos);
            cur = ggml_mul(ctx_g, c, cur);
            cur = ggml_mul_mat(ctx_g, L.conv_pw2_w, cur);
        } else {
            ggml_tensor * Q = ggml_reshape_3d(ctx_g, ggml_mul_mat(ctx_g, L.q_w, cur), d_head, n_head, n_pos);
            ggml_tensor * K = ggml_reshape_3d(ctx_g, ggml_mul_mat(ctx_g, L.k_w, cur), d_head, n_kv,   n_pos);
            ggml_tensor * V = ggml_reshape_3d(ctx_g, ggml_mul_mat(ctx_g, L.v_w, cur), d_head, n_kv,   n_pos);

            Q = rms_norm(Q, L.q_norm);
            K = rms_norm(K, L.k_norm);

            Q = ggml_rope_ext(ctx_g, Q, t_pos, nullptr, d_head, GGML_ROPE_TYPE_NEOX, 0,
                              impl_->cfg.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            K = ggml_rope_ext(ctx_g, K, t_pos, nullptr, d_head, GGML_ROPE_TYPE_NEOX, 0,
                              impl_->cfg.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            Q = ggml_permute(ctx_g, Q, 0, 2, 1, 3); // [d_head, n_pos, n_head]
            K = ggml_permute(ctx_g, K, 0, 2, 1, 3); // [d_head, n_pos, n_kv]
            V = ggml_permute(ctx_g, V, 0, 2, 1, 3); // [d_head, n_pos, n_kv]

            cur = ggml_flash_attn_ext(ctx_g, Q, K, V, t_mask, kq_scl, 0.0f, 0.0f);
            ggml_prec_set_acc(cur, GGML_PREC_F32);
            cur = ggml_reshape_2d(ctx_g, cur, n_embd, n_pos);
            cur = ggml_mul_mat(ctx_g, L.o_w, cur);
        }

        inpL = ggml_add(ctx_g, inpL, cur);
        cur  = rms_norm(inpL, L.ln2_w);

        ggml_tensor * gate = ggml_mul_mat(ctx_g, L.ffn_gate_w, cur);
        ggml_tensor * up   = ggml_mul_mat(ctx_g, L.ffn_up_w, cur);
        cur = ggml_swiglu_split(ctx_g, gate, up);
        cur = ggml_mul_mat(ctx_g, L.ffn_down_w, cur);
        inpL = ggml_add(ctx_g, inpL, cur);
    }

    cur = rms_norm(inpL, impl_->post_ln_w);

    // Multimodal projector: LayerNorm(1e-5) -> Linear(768->2048) -> GELU_ERF -> Linear(2048->2048)
    cur = ggml_norm(ctx_g, cur, 1e-5f);
    cur = ggml_add(ctx_g, ggml_mul(ctx_g, cur, impl_->mm0_w), impl_->mm0_b);
    cur = ggml_add(ctx_g, ggml_mul_mat(ctx_g, impl_->mm1_w, cur), impl_->mm1_b);
    cur = ggml_gelu_erf(ctx_g, cur);
    cur = ggml_add(ctx_g, ggml_mul_mat(ctx_g, impl_->mm3_w, cur), impl_->mm3_b);
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);

    // Upload inputs
    ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, impl_->backend);
    ggml_backend_tensor_set(t_mel_in, mel_buf.data(), 0, mel_buf.size() * sizeof(float));

    std::vector<int32_t> pos_v(n_pos);
    for (int i = 0; i < n_pos; ++i) pos_v[i] = i;
    ggml_backend_tensor_set(t_pos, pos_v.data(), 0, pos_v.size() * sizeof(int32_t));

    std::vector<ggml_fp16_t> mask_v(static_cast<size_t>(n_pos) * n_pos);
    const ggml_fp16_t h_zero = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t h_ninf = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
    for (int q = 0; q < n_pos; ++q) {
        for (int k = 0; k < n_pos; ++k) {
            const bool allow = (k <= q) && ((q - k) < win_sz);
            mask_v[static_cast<size_t>(q) * n_pos + k] = allow ? h_zero : h_ninf;
        }
    }
    ggml_backend_tensor_set(t_mask, mask_v.data(), 0, mask_v.size() * sizeof(ggml_fp16_t));

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(impl_->backend));
    if (!ggml_gallocr_alloc_graph(allocr, gf)) {
        ggml_gallocr_free(allocr);
        ggml_backend_buffer_free(buf_in);
        ggml_free(ctx_g);
        ggml_free(ctx_in);
        throw std::runtime_error("OmniAudioEncoder: ggml_gallocr_alloc_graph failed");
    }
    const auto status = ggml_backend_graph_compute(impl_->backend, gf);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_gallocr_free(allocr);
        ggml_backend_buffer_free(buf_in);
        ggml_free(ctx_g);
        ggml_free(ctx_in);
        throw std::runtime_error("OmniAudioEncoder: ggml_backend_graph_compute failed");
    }

    res.embeddings.resize(static_cast<size_t>(n_pos) * res.proj_dim);
    ggml_backend_tensor_get(cur, res.embeddings.data(), 0, res.embeddings.size() * sizeof(float));

    ggml_gallocr_free(allocr);
    ggml_backend_buffer_free(buf_in);
    ggml_free(ctx_g);
    ggml_free(ctx_in);

    const auto t1 = std::chrono::steady_clock::now();
    res.encode_ms = std::chrono::duration<double, std::milli>(t1 - t_mel).count();
    res.total_ms  = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

} // namespace llama_voice
