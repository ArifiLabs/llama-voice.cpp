#include "llama_voice/qwen3_tts.hpp"

#include "llama_voice/bpe_tokenizer.hpp"
#include "llama_voice/cpu_vocoder_ops.hpp"
#include "llama_voice/pronunciation.hpp"
#include "llama_voice/studio_fx.hpp"
#include "llama_voice/voice_directives.hpp"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#ifdef LLAMA_VOICE_USE_CUDA
#include "ggml-cuda.h"
#endif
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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>

namespace llama_voice {

namespace {

uint32_t get_u32_kv(const gguf_context * ctx, const char * key, uint32_t def_val) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) return def_val;
    switch (gguf_get_kv_type(ctx, id)) {
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(ctx, id);
        case GGUF_TYPE_INT32:  return static_cast<uint32_t>(gguf_get_val_i32(ctx, id));
        case GGUF_TYPE_UINT64: return static_cast<uint32_t>(gguf_get_val_u64(ctx, id));
        default:               return def_val;
    }
}

float get_f32_kv(const gguf_context * ctx, const char * key, float def_val) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) return def_val;
    if (gguf_get_kv_type(ctx, id) == GGUF_TYPE_FLOAT32) return gguf_get_val_f32(ctx, id);
    return def_val;
}

std::string get_str_kv(const gguf_context * ctx, const char * key, const std::string & def_val) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) return def_val;
    if (gguf_get_kv_type(ctx, id) == GGUF_TYPE_STRING) {
        const char * s = gguf_get_val_str(ctx, id);
        return s ? std::string(s) : def_val;
    }
    return def_val;
}

std::string to_lower_ascii(std::string s) {
    for (char & c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// Parse flat JSON object {"key": int, ...}
std::unordered_map<std::string, int32_t> parse_json_int_map(const std::string & js) {
    std::unordered_map<std::string, int32_t> out;
    size_t p = 0;
    while (p < js.size()) {
        size_t q1 = js.find('"', p);
        if (q1 == std::string::npos) break;
        size_t q2 = js.find('"', q1 + 1);
        if (q2 == std::string::npos) break;
        std::string key = js.substr(q1 + 1, q2 - q1 - 1);
        size_t col = js.find(':', q2 + 1);
        if (col == std::string::npos) break;
        size_t v0 = col + 1;
        while (v0 < js.size() && (js[v0] == ' ' || js[v0] == '\t')) ++v0;
        char * endp = nullptr;
        long val = std::strtol(js.c_str() + v0, &endp, 10);
        if (endp && endp != js.c_str() + v0) {
            out[to_lower_ascii(key)] = static_cast<int32_t>(val);
            p = static_cast<size_t>(endp - js.c_str());
        } else {
            p = v0 + 1;
        }
    }
    return out;
}

// Parse flat JSON object {"key": "str" | false, ...}
std::unordered_map<std::string, std::string> parse_json_str_map(const std::string & js) {
    std::unordered_map<std::string, std::string> out;
    size_t p = 0;
    while (p < js.size()) {
        size_t q1 = js.find('"', p);
        if (q1 == std::string::npos) break;
        size_t q2 = js.find('"', q1 + 1);
        if (q2 == std::string::npos) break;
        std::string key = to_lower_ascii(js.substr(q1 + 1, q2 - q1 - 1));
        size_t col = js.find(':', q2 + 1);
        if (col == std::string::npos) break;
        size_t v0 = col + 1;
        while (v0 < js.size() && (js[v0] == ' ' || js[v0] == '\t')) ++v0;
        if (v0 < js.size() && js[v0] == '"') {
            size_t v1 = js.find('"', v0 + 1);
            if (v1 == std::string::npos) break;
            out[key] = to_lower_ascii(js.substr(v0 + 1, v1 - v0 - 1));
            p = v1 + 1;
        } else {
            size_t comma = js.find_first_of(",}", v0);
            p = (comma == std::string::npos) ? js.size() : (comma + 1);
        }
    }
    return out;
}

ggml_backend_t init_backend(const Qwen3TtsLoadOptions & opts, bool & owns_backend, std::string & bname) {
    if (opts.shared_backend) {
        owns_backend = false;
        ggml_backend_t b = static_cast<ggml_backend_t>(opts.shared_backend);
        bname = b ? ggml_backend_name(b) : "none";
        return b;
    }
    ggml_backend_t b = nullptr;
    if (opts.use_vulkan) {
#ifdef LLAMA_VOICE_USE_CUDA
        if (!b) b = ggml_backend_cuda_init(opts.gpu_device);
#endif
#ifdef LLAMA_VOICE_USE_VULKAN
        if (!b) b = ggml_backend_vk_init(static_cast<size_t>(opts.gpu_device));
#endif
#ifdef LLAMA_VOICE_USE_METAL
        if (!b) b = ggml_backend_metal_init();
#endif
    }
    if (!b) {
        b = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(b, std::max(1, opts.cpu_threads));
    }
    owns_backend = true;
    bname = b ? ggml_backend_name(b) : "none";
    return b;
}

bool backend_is_gpu(ggml_backend_t b) noexcept {
    if (!b) return false;
    const char * nm = ggml_backend_name(b);
    return nm && std::strncmp(nm, "CPU", 3) != 0;
}

// Read any GGUF tensor (F32, F16, Q8_0) into host float32 vector
std::vector<float> read_gguf_tensor_f32(std::ifstream & ifs, size_t data_off,
                                        const gguf_context * gctx, ggml_context * meta_ctx,
                                        const std::string & name) {
    const int64_t tid = gguf_find_tensor(gctx, name.c_str());
    if (tid < 0) throw std::runtime_error("Qwen3TTS: missing tensor " + name);
    ggml_tensor * t = ggml_get_tensor(meta_ctx, name.c_str());
    const size_t n_el = static_cast<size_t>(ggml_nelements(t));
    const size_t off  = data_off + gguf_get_tensor_offset(gctx, tid);
    const size_t sz   = gguf_get_tensor_size(gctx, tid);
    std::vector<uint8_t> raw(sz);
    ifs.seekg(static_cast<std::streamoff>(off));
    ifs.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(sz));
    std::vector<float> out(n_el);
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(out.data(), raw.data(), n_el * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        const ggml_fp16_t * src = reinterpret_cast<const ggml_fp16_t *>(raw.data());
        for (size_t i = 0; i < n_el; ++i) out[i] = ggml_fp16_to_fp32(src[i]);
    } else if (t->type == GGML_TYPE_Q8_0) {
        const size_t nb = n_el / 32u;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t * blk = raw.data() + b * 34u;
            ggml_fp16_t d16;
            std::memcpy(&d16, blk, 2);
            const float d = ggml_fp16_to_fp32(d16);
            const int8_t * qs = reinterpret_cast<const int8_t *>(blk + 2);
            for (size_t i = 0; i < 32u; ++i) out[b * 32u + i] = static_cast<float>(qs[i]) * d;
        }
    } else {
        throw std::runtime_error("Qwen3TTS: unsupported host tensor type for " + name);
    }
    return out;
}

// Host-side F16 table (saves 50% host RAM vs F32, 0 MiB GPU VRAM)
struct HostEmbTable {
    int                      vocab = 0;
    int                      dim   = 0;
    std::vector<ggml_fp16_t> data; // [vocab * dim]

    void add_row_to(int32_t id, float * dst) const noexcept {
        if (id < 0 || id >= vocab) return;
        const ggml_fp16_t * row = data.data() + static_cast<size_t>(id) * static_cast<size_t>(dim);
        for (int i = 0; i < dim; ++i) dst[i] += ggml_fp16_to_fp32(row[i]);
    }
    void copy_row_to(int32_t id, float * dst) const noexcept {
        if (id < 0 || id >= vocab) {
            std::fill_n(dst, dim, 0.0f);
            return;
        }
        const ggml_fp16_t * row = data.data() + static_cast<size_t>(id) * static_cast<size_t>(dim);
        for (int i = 0; i < dim; ++i) dst[i] = ggml_fp16_to_fp32(row[i]);
    }
};

HostEmbTable read_host_emb_f16(std::ifstream & ifs, size_t data_off,
                               const gguf_context * gctx, ggml_context * meta_ctx,
                               const std::string & name) {
    const int64_t tid = gguf_find_tensor(gctx, name.c_str());
    if (tid < 0) throw std::runtime_error("Qwen3TTS: missing embedding " + name);
    ggml_tensor * t = ggml_get_tensor(meta_ctx, name.c_str());
    HostEmbTable tbl;
    tbl.dim   = static_cast<int>(t->ne[0]);
    tbl.vocab = static_cast<int>(t->ne[1]);
    const size_t n_el = static_cast<size_t>(tbl.vocab) * static_cast<size_t>(tbl.dim);
    tbl.data.resize(n_el);
    if (t->type == GGML_TYPE_F16) {
        const size_t off = data_off + gguf_get_tensor_offset(gctx, tid);
        ifs.seekg(static_cast<std::streamoff>(off));
        ifs.read(reinterpret_cast<char *>(tbl.data.data()), static_cast<std::streamsize>(n_el * sizeof(ggml_fp16_t)));
    } else {
        auto f32 = read_gguf_tensor_f32(ifs, data_off, gctx, meta_ctx, name);
        ggml_fp32_to_fp16_row(f32.data(), tbl.data.data(), static_cast<int64_t>(n_el));
    }
    return tbl;
}

ggml_tensor * rms_norm_w(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, float eps) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), w);
}

ggml_tensor * linear_opt_b(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b = nullptr) {
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    if (b) y = ggml_add(ctx, y, b);
    return y;
}

int32_t sample_token(std::vector<float> & logits,
                     float temperature,
                     int top_k,
                     float top_p,
                     std::mt19937 & rng) {
    const int V = static_cast<int>(logits.size());
    if (temperature <= 1e-4f) {
        return static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    const float inv_t = 1.0f / temperature;
    for (float & v : logits) {
        if (std::isfinite(v)) v *= inv_t;
    }

    std::vector<int32_t> idx(static_cast<size_t>(V));
    std::iota(idx.begin(), idx.end(), 0);
    int k = (top_k > 0 && top_k < V) ? top_k : V;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int32_t a, int32_t b) {
        return logits[static_cast<size_t>(a)] > logits[static_cast<size_t>(b)];
    });
    idx.resize(static_cast<size_t>(k));

    const float max_l = logits[static_cast<size_t>(idx[0])];
    if (!std::isfinite(max_l)) return 0;

    std::vector<float> probs(static_cast<size_t>(k));
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
        const float lv = logits[static_cast<size_t>(idx[static_cast<size_t>(i)])];
        const float p  = std::isfinite(lv) ? std::exp(lv - max_l) : 0.0f;
        probs[static_cast<size_t>(i)] = p;
        sum += p;
    }
    if (sum <= 0.0) return idx[0];
    for (float & p : probs) p = static_cast<float>(p / sum);

    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        int keep = 0;
        for (int i = 0; i < k; ++i) {
            cum += probs[static_cast<size_t>(i)];
            keep = i + 1;
            if (cum >= top_p) break;
        }
        probs.resize(static_cast<size_t>(keep));
        idx.resize(static_cast<size_t>(keep));
        double s2 = 0.0;
        for (float p : probs) s2 += p;
        for (float & p : probs) p = static_cast<float>(p / s2);
    }

    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng);
    float acc = 0.0f;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (r <= acc) return idx[i];
    }
    return idx.back();
}

} // namespace

// =============================================================================
// Part 1: Qwen3TtsDecoder12Hz (Shared 12.5 Hz -> 24 kHz RVQ Speech Decoder)
// =============================================================================

struct Qwen3TtsDecoder12Hz::Impl {
    ggml_backend_t        backend       = nullptr;
    bool                  owns_backend  = false;
    bool                  is_gpu        = false;
    std::string           bname         = "none";
    ggml_context *        wctx          = nullptr;
    ggml_backend_buffer_t wbuf          = nullptr;
    size_t                wbytes        = 0;
    mutable ggml_gallocr_t own_allocr    = nullptr;
    ggml_gallocr_t         shared_allocr = nullptr;

    // Static zero tensor on backend for causal left-padding [64, 1536] F32
    ggml_context *        zctx          = nullptr;
    ggml_backend_buffer_t zbuf          = nullptr;
    ggml_tensor *         zero_pad_pool = nullptr;

    int   sample_rate    = 24000;
    int   upsample_total = 1920;
    int   num_quantizers = 16;
    int   codebook_dim   = 512;
    int   latent_dim     = 1024;
    int   decoder_dim    = 1536;
    int   n_layers       = 8;
    int   hidden_size    = 512;
    int   n_heads        = 16;
    int   n_kv_heads     = 16;
    int   head_dim       = 64;
    int   sliding_window = 72;
    float rms_eps        = 1e-5f;
    float rope_theta     = 10000.0f;

    std::array<HostEmbTable, 16> rvq_tables; // [2048, 512] F16 on host CPU (0 VRAM)

    ggml_tensor * pre_conv_w = nullptr;
    ggml_tensor * pre_conv_b = nullptr;

    ggml_tensor * pt_in_w = nullptr, * pt_in_b = nullptr;
    ggml_tensor * pt_out_w = nullptr, * pt_out_b = nullptr;
    ggml_tensor * pt_norm_w = nullptr;
    struct PtLayer {
        ggml_tensor * ln1_w = nullptr, * ln2_w = nullptr;
        ggml_tensor * attn_ls = nullptr, * mlp_ls = nullptr;
        ggml_tensor * q_w = nullptr, * k_w = nullptr, * v_w = nullptr, * o_w = nullptr;
        ggml_tensor * gate_w = nullptr, * up_w = nullptr, * down_w = nullptr;
    };
    std::vector<PtLayer> pt_layers;

    struct UpBlock {
        ggml_tensor * tc_w_gemm = nullptr, * tc_b = nullptr;
        ggml_tensor * dw_w = nullptr, * dw_w_t = nullptr, * dw_b = nullptr; // [7, 1024] & pre-transposed [1024, 7]
        ggml_tensor * ln_w = nullptr, * ln_b = nullptr;
        ggml_tensor * pw1_w = nullptr, * pw1_b = nullptr;
        ggml_tensor * pw2_w = nullptr, * pw2_b = nullptr;
        ggml_tensor * gamma = nullptr;
    };
    std::array<UpBlock, 2> ups;

    struct SnakeW {
        ggml_tensor * a     = nullptr;
        ggml_tensor * inv_b = nullptr;
    };
    struct ResUnitW {
        SnakeW        act1, act2;
        ggml_tensor * c1_w = nullptr, * c1_b = nullptr;
        ggml_tensor * c2_w = nullptr, * c2_b = nullptr; // [OC, OC]
    };
    struct DecBlockW {
        SnakeW                  snake0;
        ggml_tensor *           tc_w_gemm = nullptr;
        ggml_tensor *           tc_b      = nullptr;
        std::array<ResUnitW, 3> res;
    };

    ggml_tensor *             conv_in_w  = nullptr, * conv_in_b  = nullptr;
    std::array<DecBlockW, 4>  blocks;
    SnakeW                    snake_out;
    ggml_tensor *             conv_out_w = nullptr, * conv_out_w_t = nullptr, * conv_out_b = nullptr;
    bool                      use_dec_opt      = true; // GGML_ARIFI_QWEN3_DEC_OPT=0|1 (L-071 zero-loss BigVGAN opt)
    bool                      use_dec_opt2     = true; // GGML_ARIFI_QWEN3_DEC_OPT2=0|1 (L-079 zero-concat im2col + algebraic conv_out)
    bool                      use_dec_cone     = true; // GGML_ARIFI_QWEN3_DEC_CONE=0|1 (L-083 exact causal-cone BigVGAN halo trim)
    bool                      use_dec_stateful = true; // GGML_ARIFI_QWEN3_DEC_STATEFUL=0|1 (zero-recompute stateful causal streaming)
    uint64_t                  generation       = 0;

    mutable std::mutex mu;

    ~Impl() { reset(); }

    void reset() {
        ++generation;
        if (own_allocr) { ggml_gallocr_free(own_allocr); own_allocr = nullptr; }
        if (zbuf) { ggml_backend_buffer_free(zbuf); zbuf = nullptr; }
        if (zctx) { ggml_free(zctx); zctx = nullptr; zero_pad_pool = nullptr; }
        if (wbuf) { ggml_backend_buffer_free(wbuf); wbuf = nullptr; }
        if (wctx) { ggml_free(wctx); wctx = nullptr; }
        if (backend && owns_backend) ggml_backend_free(backend);
        backend = nullptr;
        owns_backend = false;
        is_gpu = false;
        bname = "none";
        wbytes = 0;
        pt_layers.clear();
    }

    ggml_tensor * apply_snake_lc(ggml_context * ctx, ggml_tensor * x_lc, const SnakeW & s) const {
        // GPU: s.a and s.inv_b are pre-shaped [1, C] leaf tensors so ggml-vulkan fuses all 5 ops into SNAKE.
        // CPU: single-pass multi-threaded AVX-512/AVX2/NEON Snake1D custom op (kill-switch GGML_ARIFI_CPU_SNAKE_FUSED=0).
        return cpu_vocoder::apply_snake_lc_maybe_cpu_fused(ctx, x_lc, s.a, s.inv_b, is_gpu);
    }

    // Causal Conv1d on x_lc [L, IC] -> [L, OC] with exact left-only zero padding (K-1)*dilation!
    ggml_tensor * causal_conv1d_lc(ggml_context * ctx, ggml_tensor * x_lc,
                                   ggml_tensor * w, ggml_tensor * b, int dilation) const {
        const int64_t L  = x_lc->ne[0];
        const int64_t K  = w->ne[0];
        const int64_t IC = w->ne[1];
        const int64_t OC = w->ne[2];
        const int64_t lpad = (K - 1) * dilation;

        ggml_tensor * x_in = x_lc;
        int im_p0 = 0;
        if (lpad > 0) {
            if (use_dec_opt2 && is_gpu) {
                // Zero-CONCAT causal im2col: symmetric p0=lpad yields exact left-zero-padded columns in [0..L-1],
                // which is a 0-copy contiguous view (eliminates 15 full-tensor CONCAT copies!).
                im_p0 = static_cast<int>(lpad);
            } else {
                ggml_tensor * zpad = ggml_view_2d(ctx, zero_pad_pool, lpad, IC, zero_pad_pool->nb[1], 0);
                x_in = ggml_concat(ctx, zpad, x_lc, 0); // [L + lpad, IC]
            }
        }
        const ggml_type im_type = (is_gpu && w->type == GGML_TYPE_F16) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        ggml_tensor * x_3d   = ggml_reshape_3d(ctx, x_in, x_in->ne[0], IC, 1);
        ggml_tensor * im2col = ggml_im2col(ctx, w, x_3d, 1, 0, im_p0, 0, dilation, 0, false, im_type); // [K*IC, L(+lpad), 1]
        ggml_tensor * w_2d   = ggml_reshape_2d(ctx, w, K * IC, OC);
        ggml_tensor * im_2d  = (im_p0 > 0)
            ? ggml_view_2d(ctx, im2col, K * IC, L, im2col->nb[1], 0)
            : ggml_reshape_2d(ctx, im2col, K * IC, L);

        const int64_t lc_max_oc = use_dec_opt ? 1536 : 256;
        if (is_gpu && (w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_F32) && OC <= lc_max_oc) {
            ggml_tensor * y_lc = ggml_mul_mat(ctx, im_2d, w_2d); // [L, OC] directly!
            return ggml_add(ctx, y_lc, ggml_reshape_2d(ctx, b, 1, OC));
        }
        ggml_tensor * y_cl = ggml_mul_mat(ctx, w_2d, im_2d); // [OC, L]
        y_cl = ggml_add(ctx, y_cl, ggml_reshape_2d(ctx, b, OC, 1));
        return ggml_cont(ctx, ggml_transpose(ctx, y_cl)); // [L, OC]
    }

    // Causal ConvTranspose1d via GEMM + ggml_col2im_1d: x_lc [L, IC] -> [L*stride, OC]
    ggml_tensor * causal_trans_conv_lc(ggml_context * ctx, ggml_tensor * x_lc,
                                       ggml_tensor * w_gemm, ggml_tensor * b,
                                       int stride, int right_pad) const {
        const int64_t L  = x_lc->ne[0];
        const int64_t OC = b->ne[0];
        ggml_tensor * xt  = ggml_cont(ctx, ggml_transpose(ctx, x_lc)); // [IC, L]
        ggml_tensor * col = ggml_mul_mat(ctx, w_gemm, xt);             // [OC*K, L]
        ggml_tensor * up  = ggml_col2im_1d(ctx, col, stride, static_cast<int>(OC), 0); // [(L-1)*s + K, OC]
        const int64_t out_L = L * stride;
        if (right_pad > 0 && up->ne[0] > out_L) {
            ggml_tensor * v = ggml_view_2d(ctx, up, out_L, OC, up->nb[1], 0);
            // ggml_add accepts strided 2D src0 and writes a contiguous [out_L, OC] output directly,
            // eliminating 4 full-resolution CONT copies (up to 54 MB each on block 3, bit-exact!).
            up = (use_dec_opt2 && is_gpu) ? v : ggml_cont(ctx, v);
        }
        return ggml_add(ctx, up, ggml_reshape_2d(ctx, b, 1, OC));
    }

    // Stateful causal Conv1d on x_lc [L, IC] -> [L, OC]: prepends tail_in [lpad, IC],
    // saves exact last lpad rows into tail_out [lpad, IC], and runs zero-pad im2col.
    ggml_tensor * causal_conv1d_lc_stateful(ggml_context * ctx, ggml_cgraph * gf,
                                            ggml_tensor * x_lc,
                                            ggml_tensor * w, ggml_tensor * b, int dilation,
                                            ggml_tensor * tail_in, ggml_tensor * tail_out) const {
        const int64_t L    = x_lc->ne[0];
        const int64_t K    = w->ne[0];
        const int64_t IC   = w->ne[1];
        const int64_t OC   = w->ne[2];
        const int64_t lpad = (K - 1) * dilation;

        ggml_tensor * x_in = x_lc;
        if (lpad > 0 && tail_in && tail_out) {
            x_in = ggml_concat(ctx, tail_in, x_lc, 0); // [L + lpad, IC]
            ggml_tensor * next_tail = ggml_view_2d(ctx, x_in, lpad, IC, x_in->nb[1],
                                                   static_cast<size_t>(L) * sizeof(float));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, next_tail, tail_out));
        }
        const ggml_type im_type = (is_gpu && w->type == GGML_TYPE_F16) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        ggml_tensor * x_3d   = ggml_reshape_3d(ctx, x_in, x_in->ne[0], IC, 1);
        ggml_tensor * im2col = ggml_im2col(ctx, w, x_3d, 1, 0, 0, 0, dilation, 0, false, im_type); // [K*IC, L, 1]
        ggml_tensor * w_2d   = ggml_reshape_2d(ctx, w, K * IC, OC);
        ggml_tensor * im_2d  = ggml_reshape_2d(ctx, im2col, K * IC, L);

        const int64_t lc_max_oc = use_dec_opt ? 1536 : 256;
        if (is_gpu && (w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_F32) && OC <= lc_max_oc) {
            ggml_tensor * y_lc = ggml_mul_mat(ctx, im_2d, w_2d); // [L, OC]
            return ggml_add(ctx, y_lc, ggml_reshape_2d(ctx, b, 1, OC));
        }
        ggml_tensor * y_cl = ggml_mul_mat(ctx, w_2d, im_2d); // [OC, L]
        y_cl = ggml_add(ctx, y_cl, ggml_reshape_2d(ctx, b, OC, 1));
        return ggml_cont(ctx, ggml_transpose(ctx, y_cl)); // [L, OC]
    }

    // Stateful causal ConvTranspose1d: overlap-adds tail_in [stride, OC] onto the first
    // `stride` samples of col2im output and persists the trailing `stride` samples into tail_out.
    ggml_tensor * causal_trans_conv_lc_stateful(ggml_context * ctx, ggml_cgraph * gf,
                                                ggml_tensor * x_lc,
                                                ggml_tensor * w_gemm, ggml_tensor * b,
                                                int stride,
                                                ggml_tensor * tail_in, ggml_tensor * tail_out) const {
        const int64_t L     = x_lc->ne[0];
        const int64_t OC    = b->ne[0];
        ggml_tensor * xt    = ggml_cont(ctx, ggml_transpose(ctx, x_lc)); // [IC, L]
        ggml_tensor * col   = ggml_mul_mat(ctx, w_gemm, xt);             // [OC*K, L]
        ggml_tensor * up    = ggml_col2im_1d(ctx, col, stride, static_cast<int>(OC), 0); // [L*stride + trim, OC]
        const int64_t out_L = L * stride;
        const int64_t trim  = up->ne[0] - out_L;
        ggml_tensor * out   = up;
        if (trim > 0 && tail_in && tail_out) {
            ggml_tensor * head_v = ggml_view_2d(ctx, up, trim, OC, up->nb[1], 0);
            ggml_tensor * head   = ggml_add(ctx, head_v, tail_in); // [trim, OC]
            if (out_L > trim) {
                ggml_tensor * body = ggml_view_2d(ctx, up, out_L - trim, OC, up->nb[1],
                                                  static_cast<size_t>(trim) * sizeof(float));
                out = ggml_concat(ctx, head, body, 0); // [out_L, OC]
            } else {
                out = head;
            }
            ggml_tensor * next_tail = ggml_view_2d(ctx, up, trim, OC, up->nb[1],
                                                   static_cast<size_t>(out_L) * sizeof(float));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, next_tail, tail_out));
        }
        return ggml_add(ctx, out, ggml_reshape_2d(ctx, b, 1, OC));
    }

    struct StreamSlot {
        ggml_tensor * pre_conv_tail = nullptr; // [2, codebook_dim] F32
        std::vector<ggml_tensor *> tfm_k;      // n_layers x [head_dim, sliding_window-1, n_kv_heads] F16
        std::vector<ggml_tensor *> tfm_v;      // n_layers x [head_dim, sliding_window-1, n_kv_heads] F16
        std::array<ggml_tensor *, 2> ups_dw_tail{}; // [6, latent_dim] F32
        ggml_tensor * conv_in_tail = nullptr;       // [6, latent_dim] F32
        std::array<ggml_tensor *, 4> tc_tail{};     // [rate, OC] F32
        std::array<std::array<ggml_tensor *, 3>, 4> res_tail{}; // [6*dil, OC] F32
        ggml_tensor * conv_out_tail = nullptr;      // [6, out_IC] F32
    };

    struct StreamStateData {
        const Impl *          owner      = nullptr;
        uint64_t              owner_gen  = 0;
        ggml_context *        sctx       = nullptr;
        ggml_backend_buffer_t sbuf       = nullptr;
        std::array<StreamSlot, 2> slots;
        int                   cur_slot   = 0;
        int                   pos        = 0;

        ~StreamStateData() { free_buf(); }

        void free_buf() {
            if (sbuf) { ggml_backend_buffer_free(sbuf); sbuf = nullptr; }
            if (sctx) { ggml_free(sctx); sctx = nullptr; }
            slots = {};
            cur_slot = 0;
            pos = 0;
        }

        void reset() {
            if (sbuf) ggml_backend_buffer_clear(sbuf, 0);
            cur_slot = 0;
            pos = 0;
        }
    };

    bool init_stream_state_locked(StreamStateData & st) const {
        st.free_buf();
        if (!wbuf || !backend) return false;
        const int P = std::max(1, sliding_window - 1);
        constexpr int kRates[4] = {8, 5, 4, 3};
        constexpr int kDils[3]  = {1, 3, 9};
        const size_t n_per_slot = 1u + static_cast<size_t>(n_layers) * 2u + 2u + 1u + 4u + 12u + 1u;
        st.sctx = ggml_init({ggml_tensor_overhead() * (n_per_slot * 2u + 16u), nullptr, true});
        if (!st.sctx) return false;

        const int64_t out_IC = conv_out_w ? conv_out_w->ne[1] : (decoder_dim / 16);
        const int64_t pre_K  = pre_conv_w ? pre_conv_w->ne[0] : 3;
        const int64_t cin_K  = conv_in_w ? conv_in_w->ne[0] : 7;
        const int64_t cout_K = conv_out_w ? conv_out_w->ne[0] : 7;

        for (int s = 0; s < 2; ++s) {
            auto & sl = st.slots[static_cast<size_t>(s)];
            sl.pre_conv_tail = ggml_new_tensor_2d(st.sctx, GGML_TYPE_F32, std::max<int64_t>(1, pre_K - 1), codebook_dim);
            sl.tfm_k.resize(static_cast<size_t>(n_layers), nullptr);
            sl.tfm_v.resize(static_cast<size_t>(n_layers), nullptr);
            for (int l = 0; l < n_layers; ++l) {
                sl.tfm_k[static_cast<size_t>(l)] = ggml_new_tensor_3d(st.sctx, GGML_TYPE_F16, head_dim, P, n_kv_heads);
                sl.tfm_v[static_cast<size_t>(l)] = ggml_new_tensor_3d(st.sctx, GGML_TYPE_F16, head_dim, P, n_kv_heads);
            }
            for (int u = 0; u < 2; ++u) {
                sl.ups_dw_tail[static_cast<size_t>(u)] = ggml_new_tensor_2d(st.sctx, GGML_TYPE_F32, 6, latent_dim);
            }
            sl.conv_in_tail = ggml_new_tensor_2d(st.sctx, GGML_TYPE_F32, std::max<int64_t>(1, cin_K - 1), latent_dim);
            for (int b = 0; b < 4; ++b) {
                const int64_t oc = blocks[static_cast<size_t>(b)].tc_b->ne[0];
                sl.tc_tail[static_cast<size_t>(b)] = ggml_new_tensor_2d(st.sctx, GGML_TYPE_F32, kRates[b], oc);
                for (int r = 0; r < 3; ++r) {
                    const int64_t rk = blocks[static_cast<size_t>(b)].res[static_cast<size_t>(r)].c1_w->ne[0];
                    const int64_t rp = (rk - 1) * kDils[r];
                    sl.res_tail[static_cast<size_t>(b)][static_cast<size_t>(r)] =
                        ggml_new_tensor_2d(st.sctx, GGML_TYPE_F32, rp, oc);
                }
            }
            sl.conv_out_tail = ggml_new_tensor_2d(st.sctx, GGML_TYPE_F32, std::max<int64_t>(1, cout_K - 1), out_IC);
        }

        st.sbuf = ggml_backend_alloc_ctx_tensors(st.sctx, backend);
        if (!st.sbuf) {
            st.free_buf();
            return false;
        }
        st.owner     = this;
        st.owner_gen = generation;
        st.reset();
        return true;
    }

    std::vector<float> decode_stream_locked(StreamStateData & st, const int32_t * codes, int T) const {
        if (!wbuf || !backend || !st.sbuf || st.owner != this || st.owner_gen != generation || T <= 0) return {};

        const int P      = std::max(1, sliding_window - 1);
        const int kv_len = P + T;
        const auto & s_in  = st.slots[static_cast<size_t>(st.cur_slot)];
        const auto & s_out = st.slots[static_cast<size_t>(1 - st.cur_slot)];

        // 1. Host RVQ lookup & sum -> [T, codebook_dim]
        std::vector<float> rvq_cl(static_cast<size_t>(T) * static_cast<size_t>(codebook_dim), 0.0f);
        for (int t = 0; t < T; ++t) {
            float * dst = rvq_cl.data() + static_cast<size_t>(t) * static_cast<size_t>(codebook_dim);
            const int32_t * fr = codes + static_cast<size_t>(t) * static_cast<size_t>(num_quantizers);
            for (int q = 0; q < num_quantizers; ++q) {
                rvq_tables[static_cast<size_t>(q)].add_row_to(fr[q], dst);
            }
        }
        std::vector<float> rvq_lc(static_cast<size_t>(T) * static_cast<size_t>(codebook_dim));
        for (int c = 0; c < codebook_dim; ++c) {
            for (int t = 0; t < T; ++t) {
                rvq_lc[static_cast<size_t>(c) * static_cast<size_t>(T) + static_cast<size_t>(t)] =
                    rvq_cl[static_cast<size_t>(t) * static_cast<size_t>(codebook_dim) + static_cast<size_t>(c)];
            }
        }

        const size_t max_nodes = 4096u;
        const size_t gmem_sz   = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        ggml_context * gctx = ggml_init({gmem_sz, nullptr, true});
        if (!gctx) return {};

        ggml_cgraph * gf = ggml_new_graph_custom(gctx, max_nodes, false);

        ggml_tensor * t_in   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, T, codebook_dim); // [T, 512]
        ggml_tensor * t_pos  = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, T);
        ggml_tensor * t_mask = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, kv_len, T);
        ggml_set_input(t_in);
        ggml_set_input(t_pos);
        ggml_set_input(t_mask);

        // 2. pre_conv: stateful CausalConv1d(512 -> 1024, k=3)
        ggml_tensor * h_lc = causal_conv1d_lc_stateful(gctx, gf, t_in, pre_conv_w, pre_conv_b, 1,
                                                       s_in.pre_conv_tail, s_out.pre_conv_tail);
        ggml_tensor * h    = ggml_cont(gctx, ggml_transpose(gctx, h_lc)); // [1024, T]

        // 3. pre_transformer: 8-layer sliding-window (72) causal Transformer with persisted (W-1)-frame KV cache
        h = linear_opt_b(gctx, h, pt_in_w, pt_in_b); // [512, T]
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        for (int l = 0; l < n_layers; ++l) {
            const auto & lw = pt_layers[static_cast<size_t>(l)];
            ggml_tensor * xn = rms_norm_w(gctx, h, lw.ln1_w, rms_eps);
            ggml_tensor * q  = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, lw.q_w, xn), head_dim, n_heads, T);
            ggml_tensor * k  = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, lw.k_w, xn), head_dim, n_kv_heads, T);
            ggml_tensor * v  = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, lw.v_w, xn), head_dim, n_kv_heads, T);

            q = ggml_rope_ext(gctx, q, t_pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX,
                              8000, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(gctx, k, t_pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX,
                              8000, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            ggml_tensor * qp = ggml_permute(gctx, q, 0, 2, 1, 3); // [head_dim, T, n_heads]
            ggml_tensor * k_new = ggml_cpy(gctx, ggml_permute(gctx, k, 0, 2, 1, 3),
                                           ggml_new_tensor_3d(gctx, GGML_TYPE_F16, head_dim, T, n_kv_heads));
            ggml_tensor * v_new = ggml_cpy(gctx, ggml_permute(gctx, v, 0, 2, 1, 3),
                                           ggml_new_tensor_3d(gctx, GGML_TYPE_F16, head_dim, T, n_kv_heads));

            ggml_tensor * kp = ggml_concat(gctx, s_in.tfm_k[static_cast<size_t>(l)], k_new, 1); // [head_dim, P+T, n_kv_heads]
            ggml_tensor * vp = ggml_concat(gctx, s_in.tfm_v[static_cast<size_t>(l)], v_new, 1);

            ggml_tensor * k_next = ggml_view_3d(gctx, kp, head_dim, P, n_kv_heads, kp->nb[1], kp->nb[2],
                                                static_cast<size_t>(T) * kp->nb[1]);
            ggml_tensor * v_next = ggml_view_3d(gctx, vp, head_dim, P, n_kv_heads, vp->nb[1], vp->nb[2],
                                                static_cast<size_t>(T) * vp->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(gctx, k_next, s_out.tfm_k[static_cast<size_t>(l)]));
            ggml_build_forward_expand(gf, ggml_cpy(gctx, v_next, s_out.tfm_v[static_cast<size_t>(l)]));

            ggml_tensor * ao = ggml_flash_attn_ext(gctx, qp, kp, vp, t_mask, attn_scale, 0.0f, 0.0f);
            ao = ggml_reshape_2d(gctx, (use_dec_opt && ggml_is_contiguous(ao)) ? ao : ggml_cont(gctx, ao), n_heads * head_dim, T);
            ggml_tensor * attn_o = ggml_mul(gctx, ggml_mul_mat(gctx, lw.o_w, ao), lw.attn_ls);
            h = ggml_add(gctx, h, attn_o);

            ggml_tensor * rn = rms_norm_w(gctx, h, lw.ln2_w, rms_eps);
            ggml_tensor * gu = use_dec_opt
                ? ggml_swiglu_split(gctx, ggml_mul_mat(gctx, lw.gate_w, rn), ggml_mul_mat(gctx, lw.up_w, rn))
                : ggml_mul(gctx, ggml_silu(gctx, ggml_mul_mat(gctx, lw.gate_w, rn)), ggml_mul_mat(gctx, lw.up_w, rn));
            ggml_tensor * ff = ggml_mul(gctx, ggml_mul_mat(gctx, lw.down_w, gu), lw.mlp_ls);
            h = ggml_add(gctx, h, ff);
        }
        h = rms_norm_w(gctx, h, pt_norm_w, rms_eps);
        h = linear_opt_b(gctx, h, pt_out_w, pt_out_b); // [1024, T]
        h_lc = ggml_cont(gctx, ggml_transpose(gctx, h)); // [T, 1024]

        // 4. 2x Upsample blocks (exact stride-2 non-overlapping TransConv + stateful k=7 depthwise ConvNeXt)
        for (int u = 0; u < 2; ++u) {
            const auto & ub = ups[static_cast<size_t>(u)];
            h_lc = causal_trans_conv_lc(gctx, h_lc, ub.tc_w_gemm, ub.tc_b, 2, 0); // [L*2, 1024]
            const int64_t Lu = h_lc->ne[0];

            ggml_tensor * xpad = ggml_concat(gctx, s_in.ups_dw_tail[static_cast<size_t>(u)], h_lc, 0); // [Lu + 6, 1024]
            ggml_tensor * next_dw = ggml_view_2d(gctx, xpad, 6, latent_dim, xpad->nb[1],
                                                 static_cast<size_t>(Lu) * sizeof(float));
            ggml_build_forward_expand(gf, ggml_cpy(gctx, next_dw, s_out.ups_dw_tail[static_cast<size_t>(u)]));

            ggml_tensor * dw_acc = nullptr;
            if (use_dec_opt2 && ub.dw_w->type == GGML_TYPE_F32) {
                // Single native CONV_2D_DW dispatch (replaces 7 MUL + 6 ADD = 13 dispatches per upsample block!)
                ggml_tensor * x_4d  = ggml_reshape_4d(gctx, xpad, Lu + 6, 1, latent_dim, 1);
                ggml_tensor * dw_k  = ggml_reshape_4d(gctx, ub.dw_w, 7, 1, 1, latent_dim);
                ggml_tensor * dw_4d = ggml_conv_2d_dw_direct(gctx, dw_k, x_4d, 1, 1, 0, 0, 1, 1);
                dw_acc = ggml_reshape_2d(gctx, dw_4d, Lu, latent_dim);
            } else {
                for (int k = 0; k < 7; ++k) {
                    ggml_tensor * sl = ggml_view_2d(gctx, xpad, Lu, latent_dim, xpad->nb[1],
                                                    static_cast<size_t>(k) * sizeof(float));
                    ggml_tensor * wk = (use_dec_opt2 && ub.dw_w_t)
                        ? ggml_view_2d(gctx, ub.dw_w_t, 1, latent_dim, sizeof(float),
                                       static_cast<size_t>(k) * static_cast<size_t>(latent_dim) * sizeof(float))
                        : ggml_cont(gctx, ggml_view_2d(gctx, ub.dw_w, 1, latent_dim, ub.dw_w->nb[1],
                                                       static_cast<size_t>(k) * sizeof(float)));
                    ggml_tensor * term = ggml_mul(gctx, sl, wk);
                    dw_acc = dw_acc ? ggml_add(gctx, dw_acc, term) : term;
                }
            }
            dw_acc = ggml_add(gctx, dw_acc, ggml_reshape_2d(gctx, ub.dw_b, 1, latent_dim));

            ggml_tensor * cnx = ggml_cont(gctx, ggml_transpose(gctx, dw_acc)); // [1024, Lu]
            cnx = ggml_add(gctx, ggml_mul(gctx, ggml_norm(gctx, cnx, 1e-6f), ub.ln_w), ub.ln_b);
            cnx = ggml_gelu_erf(gctx, linear_opt_b(gctx, cnx, ub.pw1_w, ub.pw1_b));
            cnx = ggml_mul(gctx, linear_opt_b(gctx, cnx, ub.pw2_w, ub.pw2_b), ub.gamma);
            h_lc = ggml_add(gctx, h_lc, ggml_cont(gctx, ggml_transpose(gctx, cnx)));
        }

        // 5. BigVGAN Stateful Causal SnakeBeta Decoder ([8, 5, 4, 3])
        h_lc = causal_conv1d_lc_stateful(gctx, gf, h_lc, conv_in_w, conv_in_b, 1,
                                         s_in.conv_in_tail, s_out.conv_in_tail); // [4*T, 1536]

        constexpr int kRates[4] = {8, 5, 4, 3};
        constexpr int kDils[3]  = {1, 3, 9};
        for (int b = 0; b < 4; ++b) {
            const auto & blk = blocks[static_cast<size_t>(b)];
            const int rate = kRates[b];
            h_lc = apply_snake_lc(gctx, h_lc, blk.snake0);
            h_lc = causal_trans_conv_lc_stateful(gctx, gf, h_lc, blk.tc_w_gemm, blk.tc_b, rate,
                                                 s_in.tc_tail[static_cast<size_t>(b)],
                                                 s_out.tc_tail[static_cast<size_t>(b)]);

            const int64_t cur_L = h_lc->ne[0];
            const int64_t OC    = h_lc->ne[1];
            for (int r = 0; r < 3; ++r) {
                const auto & ru = blk.res[static_cast<size_t>(r)];
                ggml_tensor * x = apply_snake_lc(gctx, h_lc, ru.act1);
                x = causal_conv1d_lc_stateful(gctx, gf, x, ru.c1_w, ru.c1_b, kDils[r],
                                              s_in.res_tail[static_cast<size_t>(b)][static_cast<size_t>(r)],
                                              s_out.res_tail[static_cast<size_t>(b)][static_cast<size_t>(r)]);
                x = apply_snake_lc(gctx, x, ru.act2);
                const int64_t c2_max_oc = use_dec_opt2 ? 768 : 256;
                if (is_gpu && ru.c2_w->type == GGML_TYPE_F16 && OC <= c2_max_oc) {
                    ggml_tensor * xt_dst = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, OC, cur_L);
                    ggml_tensor * xt = ggml_cpy(gctx, ggml_transpose(gctx, x), xt_dst);
                    x = ggml_mul_mat(gctx, xt, ru.c2_w); // [cur_L, OC]
                    x = ggml_add(gctx, x, ggml_reshape_2d(gctx, ru.c2_b, 1, OC));
                } else {
                    ggml_tensor * xt = ggml_cont(gctx, ggml_transpose(gctx, x)); // [OC, cur_L]
                    ggml_tensor * y  = linear_opt_b(gctx, xt, ru.c2_w, ru.c2_b); // [OC, cur_L]
                    x = ggml_cont(gctx, ggml_transpose(gctx, y));                // [cur_L, OC]
                }
                h_lc = ggml_add(gctx, h_lc, x);
            }
        }

        h_lc = apply_snake_lc(gctx, h_lc, snake_out);
        ggml_tensor * wav = nullptr;
        const int64_t out_L  = h_lc->ne[0];
        const int64_t out_IC = h_lc->ne[1];
        const int64_t out_K  = conv_out_w->ne[0];
        const int64_t out_lp = out_K - 1;
        if (use_dec_opt2 && is_gpu && conv_out_w_t && conv_out_w->ne[2] == 1 && out_lp > 0) {
            // Zero-IM2COL stateful algebraic conv_out: prepends conv_out_tail once, then 7 zero-copy views!
            ggml_tensor * x_cat   = ggml_concat(gctx, s_in.conv_out_tail, h_lc, 0); // [out_L + 6, 96]
            ggml_tensor * next_co = ggml_view_2d(gctx, x_cat, out_lp, out_IC, x_cat->nb[1],
                                                 static_cast<size_t>(out_L) * sizeof(float));
            ggml_build_forward_expand(gf, ggml_cpy(gctx, next_co, s_out.conv_out_tail));

            ggml_tensor * xt_dst = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, out_IC, out_L + out_lp);
            ggml_tensor * xt     = ggml_cpy(gctx, ggml_transpose(gctx, x_cat), xt_dst);
            ggml_tensor * taps   = ggml_mul_mat(gctx, xt, conv_out_w_t); // [out_L + 6, 7] F32
            ggml_tensor * acc    = ggml_view_2d(gctx, taps, out_L, 1, taps->nb[1], 0);
            for (int64_t k = 1; k < out_K; ++k) {
                ggml_tensor * sh = ggml_view_2d(gctx, taps, out_L, 1, taps->nb[1],
                                                static_cast<size_t>(k) * sizeof(float) +
                                                static_cast<size_t>(k) * taps->nb[1]);
                acc = ggml_add(gctx, acc, sh);
            }
            wav = ggml_add(gctx, acc, ggml_reshape_2d(gctx, conv_out_b, 1, 1));
        } else {
            wav = causal_conv1d_lc_stateful(gctx, gf, h_lc, conv_out_w, conv_out_b, 1,
                                            s_in.conv_out_tail, s_out.conv_out_tail);
        }
        wav = ggml_clamp(gctx, wav, -1.0f, 1.0f);
        ggml_set_output(wav);
        ggml_build_forward_expand(gf, wav);

        ggml_gallocr_t allocr = shared_allocr;
        if (!allocr) {
            if (!own_allocr) {
                own_allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            }
            allocr = own_allocr;
        }
        if (!allocr || !ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_free(gctx);
            return {};
        }

        ggml_backend_tensor_set(t_in, rvq_lc.data(), 0, rvq_lc.size() * sizeof(float));
        std::vector<int32_t> pos_vec(static_cast<size_t>(T));
        for (int i = 0; i < T; ++i) pos_vec[static_cast<size_t>(i)] = st.pos + i;
        ggml_backend_tensor_set(t_pos, pos_vec.data(), 0, pos_vec.size() * sizeof(int32_t));

        std::vector<ggml_fp16_t> mask(static_cast<size_t>(T) * static_cast<size_t>(kv_len));
        const ggml_fp16_t f16_zero   = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t f16_neginf = ggml_fp32_to_fp16(-INFINITY);
        for (int i = 0; i < T; ++i) {
            const int q_pos = st.pos + i;
            for (int j = 0; j < kv_len; ++j) {
                const int k_pos = st.pos - P + j;
                const int dist  = q_pos - k_pos;
                const bool ok   = (k_pos >= 0) && (dist >= 0) && (dist < sliding_window);
                mask[static_cast<size_t>(i) * static_cast<size_t>(kv_len) + static_cast<size_t>(j)] =
                    ok ? f16_zero : f16_neginf;
            }
        }
        ggml_backend_tensor_set(t_mask, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));

        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            ggml_free(gctx);
            return {};
        }

        st.cur_slot = 1 - st.cur_slot;
        st.pos     += T;

        const size_t n_samp = static_cast<size_t>(T) * static_cast<size_t>(upsample_total);
        std::vector<float> out(n_samp);
        ggml_backend_tensor_get(wav, out.data(), 0, n_samp * sizeof(float));
        ggml_free(gctx);
        return out;
    }

    std::vector<float> decode_chunk_locked(const int32_t * codes, int T,
                                           int trim_leading_frames = 0,
                                           int * dropped_frames_out = nullptr) const {
        if (dropped_frames_out) *dropped_frames_out = 0;
        if (!wbuf || !backend || T <= 0) return {};

        // 1. Host RVQ lookup & sum -> [512, T] F32 (column-major: each frame's 512 dims contiguous)
        std::vector<float> rvq_cl(static_cast<size_t>(T) * static_cast<size_t>(codebook_dim), 0.0f);
        for (int t = 0; t < T; ++t) {
            float * dst = rvq_cl.data() + static_cast<size_t>(t) * static_cast<size_t>(codebook_dim);
            const int32_t * fr = codes + static_cast<size_t>(t) * static_cast<size_t>(num_quantizers);
            for (int q = 0; q < num_quantizers; ++q) {
                rvq_tables[static_cast<size_t>(q)].add_row_to(fr[q], dst);
            }
        }
        // Transpose host [512, T] -> [T, 512] so pre_conv starts directly in [L, IC]
        std::vector<float> rvq_lc(static_cast<size_t>(T) * static_cast<size_t>(codebook_dim));
        for (int c = 0; c < codebook_dim; ++c) {
            for (int t = 0; t < T; ++t) {
                rvq_lc[static_cast<size_t>(c) * static_cast<size_t>(T) + static_cast<size_t>(t)] =
                    rvq_cl[static_cast<size_t>(t) * static_cast<size_t>(codebook_dim) + static_cast<size_t>(c)];
            }
        }

        const size_t max_nodes = 4096u;
        const size_t gmem_sz   = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        ggml_context * gctx = ggml_init({gmem_sz, nullptr, true});
        if (!gctx) return {};

        ggml_cgraph * gf = ggml_new_graph_custom(gctx, max_nodes, false);

        ggml_tensor * t_in   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, T, codebook_dim); // [T, 512]
        ggml_tensor * t_pos  = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, T);
        ggml_tensor * t_mask = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, T, T);
        ggml_set_input(t_in);
        ggml_set_input(t_pos);
        ggml_set_input(t_mask);

        // 2. pre_conv: CausalConv1d(512 -> 1024, k=3) -> [T, 1024] -> transpose -> [1024, T]
        ggml_tensor * h_lc = causal_conv1d_lc(gctx, t_in, pre_conv_w, pre_conv_b, 1);
        ggml_tensor * h    = ggml_cont(gctx, ggml_transpose(gctx, h_lc)); // [1024, T]

        // 3. pre_transformer: 8-layer sliding-window (72) causal Transformer
        h = linear_opt_b(gctx, h, pt_in_w, pt_in_b); // [512, T]
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        for (int l = 0; l < n_layers; ++l) {
            const auto & lw = pt_layers[static_cast<size_t>(l)];
            ggml_tensor * xn = rms_norm_w(gctx, h, lw.ln1_w, rms_eps);
            ggml_tensor * q  = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, lw.q_w, xn), head_dim, n_heads, T);
            ggml_tensor * k  = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, lw.k_w, xn), head_dim, n_kv_heads, T);
            ggml_tensor * v  = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, lw.v_w, xn), head_dim, n_kv_heads, T);

            q = ggml_rope_ext(gctx, q, t_pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX,
                              8000, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(gctx, k, t_pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX,
                              8000, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            ggml_tensor * qp = ggml_permute(gctx, q, 0, 2, 1, 3);
            ggml_tensor * kp = ggml_cpy(gctx, ggml_permute(gctx, k, 0, 2, 1, 3),
                                        ggml_new_tensor_3d(gctx, GGML_TYPE_F16, head_dim, T, n_kv_heads));
            ggml_tensor * vp = ggml_cpy(gctx, ggml_permute(gctx, v, 0, 2, 1, 3),
                                        ggml_new_tensor_3d(gctx, GGML_TYPE_F16, head_dim, T, n_kv_heads));

            ggml_tensor * ao = ggml_flash_attn_ext(gctx, qp, kp, vp, t_mask, attn_scale, 0.0f, 0.0f);
            ao = ggml_reshape_2d(gctx, (use_dec_opt && ggml_is_contiguous(ao)) ? ao : ggml_cont(gctx, ao), n_heads * head_dim, T);
            ggml_tensor * attn_o = ggml_mul(gctx, ggml_mul_mat(gctx, lw.o_w, ao), lw.attn_ls);
            h = ggml_add(gctx, h, attn_o);

            ggml_tensor * rn = rms_norm_w(gctx, h, lw.ln2_w, rms_eps);
            ggml_tensor * gu = use_dec_opt
                ? ggml_swiglu_split(gctx, ggml_mul_mat(gctx, lw.gate_w, rn), ggml_mul_mat(gctx, lw.up_w, rn))
                : ggml_mul(gctx, ggml_silu(gctx, ggml_mul_mat(gctx, lw.gate_w, rn)), ggml_mul_mat(gctx, lw.up_w, rn));
            ggml_tensor * ff = ggml_mul(gctx, ggml_mul_mat(gctx, lw.down_w, gu), lw.mlp_ls);
            h = ggml_add(gctx, h, ff);
        }
        h = rms_norm_w(gctx, h, pt_norm_w, rms_eps);
        h = linear_opt_b(gctx, h, pt_out_w, pt_out_b); // [1024, T]
        // Exact causal-cone halo trimming (L-083, mathematically identical to full-halo decode!):
        // - pre_transformer (8L sliding-window=72, ~2% of vocoder cost) already received ALL `trim_leading_frames`.
        // - Stage 2 (ups[0..1], 2x+2x with k=7) + Stage 3 (BigVGAN) exact combined left cone <= 11 frames (keep 12).
        // - Stage 3 (BigVGAN conv_in + blocks[0..3] + conv_out, 95.3% of vocoder cost) exact left cone = 5.0 frames (keep 6).
        // Slicing strictly outside the causal cone cuts streaming BigVGAN frames by 2.4x-2.7x with 0.0000 quality loss!
        constexpr int kUpsKeepHalo = 12;
        constexpr int kBvKeepHalo  = 6;
        int drop_pt = 0;
        if (use_dec_cone && trim_leading_frames > kUpsKeepHalo && trim_leading_frames < T) {
            drop_pt = trim_leading_frames - kUpsKeepHalo;
            h = ggml_view_2d(gctx, h, latent_dim, T - drop_pt, h->nb[1],
                             static_cast<size_t>(drop_pt) * h->nb[1]); // [1024, T - drop_pt] 0-copy!
        }
        h_lc = ggml_cont(gctx, ggml_transpose(gctx, h)); // [T - drop_pt, 1024]

        // 4. 2x Upsample blocks (CausalTransConvNet factor=2 + ConvNeXtBlock)
        for (int u = 0; u < 2; ++u) {
            const auto & ub = ups[static_cast<size_t>(u)];
            h_lc = causal_trans_conv_lc(gctx, h_lc, ub.tc_w_gemm, ub.tc_b, 2, 0); // [L*2, 1024]
            const int64_t Lu = h_lc->ne[0];

            // Causal depthwise Conv1d(1024, k=7, left_pad=6) via 7 shifted slices
            ggml_tensor * zpad = ggml_view_2d(gctx, zero_pad_pool, 6, latent_dim, zero_pad_pool->nb[1], 0);
            ggml_tensor * xpad = ggml_concat(gctx, zpad, h_lc, 0); // [Lu + 6, 1024]
            ggml_tensor * dw_acc = nullptr;
            if (use_dec_opt2 && ub.dw_w->type == GGML_TYPE_F32) {
                // Single native CONV_2D_DW dispatch (replaces 7 MUL + 6 ADD = 13 dispatches per upsample block!)
                ggml_tensor * x_4d  = ggml_reshape_4d(gctx, xpad, Lu + 6, 1, latent_dim, 1);
                ggml_tensor * dw_k  = ggml_reshape_4d(gctx, ub.dw_w, 7, 1, 1, latent_dim);
                ggml_tensor * dw_4d = ggml_conv_2d_dw_direct(gctx, dw_k, x_4d, 1, 1, 0, 0, 1, 1);
                dw_acc = ggml_reshape_2d(gctx, dw_4d, Lu, latent_dim);
            } else {
                for (int k = 0; k < 7; ++k) {
                    ggml_tensor * sl = ggml_view_2d(gctx, xpad, Lu, latent_dim, xpad->nb[1],
                                                    static_cast<size_t>(k) * sizeof(float));
                    ggml_tensor * wk = (use_dec_opt2 && ub.dw_w_t)
                        ? ggml_view_2d(gctx, ub.dw_w_t, 1, latent_dim, sizeof(float),
                                       static_cast<size_t>(k) * static_cast<size_t>(latent_dim) * sizeof(float))
                        : ggml_cont(gctx, ggml_view_2d(gctx, ub.dw_w, 1, latent_dim, ub.dw_w->nb[1],
                                                       static_cast<size_t>(k) * sizeof(float)));
                    ggml_tensor * term = ggml_mul(gctx, sl, wk);
                    dw_acc = dw_acc ? ggml_add(gctx, dw_acc, term) : term;
                }
            }
            dw_acc = ggml_add(gctx, dw_acc, ggml_reshape_2d(gctx, ub.dw_b, 1, latent_dim));

            // ConvNeXt: transpose -> [1024, Lu] -> LayerNorm(1e-6) -> pw1(4096) -> GELU -> pw2(1024) -> *gamma -> transpose -> residual
            ggml_tensor * cnx = ggml_cont(gctx, ggml_transpose(gctx, dw_acc)); // [1024, Lu]
            cnx = ggml_add(gctx, ggml_mul(gctx, ggml_norm(gctx, cnx, 1e-6f), ub.ln_w), ub.ln_b);
            cnx = ggml_gelu_erf(gctx, linear_opt_b(gctx, cnx, ub.pw1_w, ub.pw1_b));
            cnx = ggml_mul(gctx, linear_opt_b(gctx, cnx, ub.pw2_w, ub.pw2_b), ub.gamma);
            h_lc = ggml_add(gctx, h_lc, ggml_cont(gctx, ggml_transpose(gctx, cnx)));
        }

        // 5. BigVGAN Causal SnakeBeta Decoder ([8, 5, 4, 3])
        int drop_ups = 0;
        const int rem_halo = trim_leading_frames - drop_pt;
        if (use_dec_cone && rem_halo > kBvKeepHalo && (drop_pt + rem_halo) < T) {
            drop_ups = rem_halo - kBvKeepHalo;
            const int64_t new_L = h_lc->ne[0] - static_cast<int64_t>(drop_ups) * 4;
            h_lc = ggml_cont(gctx, ggml_view_2d(
                gctx, h_lc, new_L, latent_dim, h_lc->nb[1],
                static_cast<size_t>(drop_ups) * 4u * sizeof(float))); // [4 * (T - drop_pt - drop_ups), 1024]
        }
        h_lc = causal_conv1d_lc(gctx, h_lc, conv_in_w, conv_in_b, 1); // [4*T_bv, 1536]

        constexpr int kRates[4] = {8, 5, 4, 3};
        constexpr int kDils[3]  = {1, 3, 9};
        for (int b = 0; b < 4; ++b) {
            const auto & blk = blocks[static_cast<size_t>(b)];
            const int rate = kRates[b];
            h_lc = apply_snake_lc(gctx, h_lc, blk.snake0);
            h_lc = causal_trans_conv_lc(gctx, h_lc, blk.tc_w_gemm, blk.tc_b, rate, rate);

            const int64_t cur_L = h_lc->ne[0];
            const int64_t OC    = h_lc->ne[1];
            for (int r = 0; r < 3; ++r) {
                const auto & ru = blk.res[static_cast<size_t>(r)];
                ggml_tensor * x = apply_snake_lc(gctx, h_lc, ru.act1);
                x = causal_conv1d_lc(gctx, x, ru.c1_w, ru.c1_b, kDils[r]);
                x = apply_snake_lc(gctx, x, ru.act2);
                // Pointwise Conv1d(OC -> OC, k=1)
                const int64_t c2_max_oc = use_dec_opt2 ? 768 : 256;
                if (is_gpu && ru.c2_w->type == GGML_TYPE_F16 && OC <= c2_max_oc) {
                    ggml_tensor * xt_dst = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, OC, cur_L);
                    ggml_tensor * xt = ggml_cpy(gctx, ggml_transpose(gctx, x), xt_dst);
                    x = ggml_mul_mat(gctx, xt, ru.c2_w); // [cur_L, OC]
                    x = ggml_add(gctx, x, ggml_reshape_2d(gctx, ru.c2_b, 1, OC));
                } else {
                    ggml_tensor * xt = ggml_cont(gctx, ggml_transpose(gctx, x)); // [OC, cur_L]
                    ggml_tensor * y  = linear_opt_b(gctx, xt, ru.c2_w, ru.c2_b); // [OC, cur_L]
                    x = ggml_cont(gctx, ggml_transpose(gctx, y));                // [cur_L, OC]
                }
                h_lc = ggml_add(gctx, h_lc, x);
            }
        }

        h_lc = apply_snake_lc(gctx, h_lc, snake_out);
        ggml_tensor * wav = nullptr;
        const int64_t out_L  = h_lc->ne[0];
        const int64_t out_IC = h_lc->ne[1];
        const int64_t out_K  = conv_out_w->ne[0];
        if (use_dec_opt2 && is_gpu && conv_out_w_t && out_L > out_K && conv_out_w->ne[2] == 1) {
            // Zero-IM2COL algebraic causal conv_out: avoids 212 MB F32 im2col + 37 GFLOPS/s F32 MUL_MAT_VEC!
            // taps[l, k] = sum_c h_lc[l, c] * conv_out_w[k, c] -> [L, K] F32, then shift-add K contiguous 1D rows (MULTI_ADD).
            ggml_tensor * xt_dst = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, out_IC, out_L);
            ggml_tensor * xt     = ggml_cpy(gctx, ggml_transpose(gctx, h_lc), xt_dst);
            ggml_tensor * taps   = ggml_mul_mat(gctx, xt, conv_out_w_t); // [L, K] F32
            ggml_tensor * acc    = ggml_view_2d(gctx, taps, out_L, 1, taps->nb[1],
                                                static_cast<size_t>(out_K - 1) * taps->nb[1]);
            std::vector<ggml_tensor *> sh_rows;
            sh_rows.reserve(static_cast<size_t>(out_K - 1));
            for (int64_t k = out_K - 2; k >= 0; --k) {
                const int64_t shift = (out_K - 1) - k;
                ggml_tensor * z_sh  = ggml_view_2d(gctx, zero_pad_pool, shift, 1, zero_pad_pool->nb[1], 0);
                ggml_tensor * sl    = ggml_view_2d(gctx, taps, out_L - shift, 1, taps->nb[1],
                                                   static_cast<size_t>(k) * taps->nb[1]);
                ggml_tensor * sh_row = ggml_concat(gctx, z_sh, sl, 0); // [L, 1]
                ggml_build_forward_expand(gf, sh_row);
                sh_rows.push_back(sh_row);
            }
            for (ggml_tensor * sh_row : sh_rows) {
                acc = ggml_add(gctx, acc, sh_row); // consecutive same-shape [L,1] ADDs fuse into 1 MULTI_ADD!
            }
            wav = ggml_add(gctx, acc, ggml_reshape_2d(gctx, conv_out_b, 1, 1));
        } else {
            wav = causal_conv1d_lc(gctx, h_lc, conv_out_w, conv_out_b, 1); // [T*1920, 1]
        }
        wav = ggml_clamp(gctx, wav, -1.0f, 1.0f);
        ggml_set_output(wav);
        ggml_build_forward_expand(gf, wav);

        ggml_gallocr_t allocr = shared_allocr;
        if (!allocr) {
            if (!own_allocr) {
                own_allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            }
            allocr = own_allocr;
        }
        if (!allocr || !ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_free(gctx);
            return {};
        }

        ggml_backend_tensor_set(t_in, rvq_lc.data(), 0, rvq_lc.size() * sizeof(float));
        std::vector<int32_t> pos(static_cast<size_t>(T));
        std::iota(pos.begin(), pos.end(), 0);
        ggml_backend_tensor_set(t_pos, pos.data(), 0, pos.size() * sizeof(int32_t));

        std::vector<ggml_fp16_t> mask(static_cast<size_t>(T) * static_cast<size_t>(T));
        const ggml_fp16_t f16_zero   = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t f16_neginf = ggml_fp32_to_fp16(-INFINITY);
        for (int i = 0; i < T; ++i) {
            for (int j = 0; j < T; ++j) {
                const bool ok = (j <= i) && ((i - j) < sliding_window);
                mask[static_cast<size_t>(i) * static_cast<size_t>(T) + static_cast<size_t>(j)] =
                    ok ? f16_zero : f16_neginf;
            }
        }
        ggml_backend_tensor_set(t_mask, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));

        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            ggml_free(gctx);
            return {};
        }

        const int T_out = T - drop_pt - drop_ups;
        if (dropped_frames_out) *dropped_frames_out = drop_pt + drop_ups;
        const size_t n_samp = static_cast<size_t>(T_out) * static_cast<size_t>(upsample_total);
        std::vector<float> out(n_samp);
        ggml_backend_tensor_get(wav, out.data(), 0, n_samp * sizeof(float));
        ggml_free(gctx);
        return out;
    }
};

struct Qwen3TtsDecoder12Hz::StreamState::StateImpl {
    Qwen3TtsDecoder12Hz::Impl::StreamStateData data;
};

Qwen3TtsDecoder12Hz::StreamState::StreamState() : state_(std::make_unique<StateImpl>()) {}
Qwen3TtsDecoder12Hz::StreamState::~StreamState() = default;
Qwen3TtsDecoder12Hz::StreamState::StreamState(StreamState &&) noexcept = default;
Qwen3TtsDecoder12Hz::StreamState & Qwen3TtsDecoder12Hz::StreamState::operator=(StreamState &&) noexcept = default;
void Qwen3TtsDecoder12Hz::StreamState::reset() { if (state_) state_->data.reset(); }
int  Qwen3TtsDecoder12Hz::StreamState::frames_decoded() const noexcept { return state_ ? state_->data.pos : 0; }
bool Qwen3TtsDecoder12Hz::StreamState::is_valid() const noexcept { return state_ && state_->data.sbuf != nullptr; }

Qwen3TtsDecoder12Hz::Qwen3TtsDecoder12Hz() : impl_(std::make_unique<Impl>()) {}
Qwen3TtsDecoder12Hz::~Qwen3TtsDecoder12Hz() = default;
bool Qwen3TtsDecoder12Hz::is_loaded() const noexcept { return impl_ && impl_->wbuf != nullptr; }
bool Qwen3TtsDecoder12Hz::stateful_streaming_enabled() const noexcept { return impl_ && impl_->use_dec_stateful; }
const std::string & Qwen3TtsDecoder12Hz::backend_name() const noexcept { return impl_->bname; }
void * Qwen3TtsDecoder12Hz::raw_backend() const noexcept { return impl_ ? impl_->backend : nullptr; }
size_t Qwen3TtsDecoder12Hz::weight_bytes() const noexcept { return impl_ ? impl_->wbytes : 0; }
void Qwen3TtsDecoder12Hz::set_shared_allocr(void * shared) noexcept {
    if (impl_) impl_->shared_allocr = static_cast<ggml_gallocr_t>(shared);
}
void Qwen3TtsDecoder12Hz::unload() { if (impl_) impl_->reset(); }

bool Qwen3TtsDecoder12Hz::load(const std::string & gguf_path, Qwen3TtsLoadOptions opts, std::string * err) {
    impl_->reset();
    impl_->backend = init_backend(opts, impl_->owns_backend, impl_->bname);
    impl_->is_gpu  = backend_is_gpu(impl_->backend);
    impl_->use_dec_opt = true;
    if (const char * ev = std::getenv("GGML_ARIFI_QWEN3_DEC_OPT")) {
        if (ev[0] == '0') impl_->use_dec_opt = false;
    }
    impl_->use_dec_opt2 = true;
    if (const char * ev = std::getenv("GGML_ARIFI_QWEN3_DEC_OPT2")) {
        if (ev[0] == '0') impl_->use_dec_opt2 = false;
    }
    impl_->use_dec_cone = true;
    if (const char * ev = std::getenv("GGML_ARIFI_QWEN3_DEC_CONE")) {
        if (ev[0] == '0') impl_->use_dec_cone = false;
    }
    impl_->use_dec_stateful = true;
    if (const char * ev = std::getenv("GGML_ARIFI_QWEN3_DEC_STATEFUL")) {
        if (ev[0] == '0') impl_->use_dec_stateful = false;
    }
    if (opts.shared_allocr) impl_->shared_allocr = static_cast<ggml_gallocr_t>(opts.shared_allocr);
    if (!impl_->backend) {
        if (err) *err = "Qwen3TtsDecoder12Hz: failed to initialize backend";
        return false;
    }

    ggml_context * meta_ctx = nullptr;
    gguf_init_params gp{/*no_alloc=*/true, &meta_ctx};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!gctx || !meta_ctx) {
        if (err) *err = "Qwen3TtsDecoder12Hz: failed to open GGUF: " + gguf_path;
        if (gctx) gguf_free(gctx);
        if (meta_ctx) ggml_free(meta_ctx);
        impl_->reset();
        return false;
    }

    impl_->sample_rate    = static_cast<int>(get_u32_kv(gctx, "qwen3_dec.sample_rate", 24000));
    impl_->upsample_total = static_cast<int>(get_u32_kv(gctx, "qwen3_dec.upsample_total", 1920));
    impl_->num_quantizers = static_cast<int>(get_u32_kv(gctx, "qwen3_dec.num_quantizers", 16));
    impl_->codebook_dim   = static_cast<int>(get_u32_kv(gctx, "qwen3_dec.codebook_dim", 512));
    impl_->latent_dim     = static_cast<int>(get_u32_kv(gctx, "qwen3_dec.latent_dim", 1024));
    impl_->decoder_dim    = static_cast<int>(get_u32_kv(gctx, "qwen3_dec.decoder_dim", 1536));
    impl_->n_layers       = static_cast<int>(get_u32_kv(gctx, "qwen3_dec.n_layers", 8));
    impl_->hidden_size    = static_cast<int>(get_u32_kv(gctx, "qwen3_dec.hidden_size", 512));
    impl_->n_heads        = static_cast<int>(get_u32_kv(gctx, "qwen3_dec.n_heads", 16));
    impl_->n_kv_heads     = static_cast<int>(get_u32_kv(gctx, "qwen3_dec.n_kv_heads", 16));
    impl_->head_dim       = static_cast<int>(get_u32_kv(gctx, "qwen3_dec.head_dim", 64));
    impl_->sliding_window = static_cast<int>(get_u32_kv(gctx, "qwen3_dec.sliding_window", 72));
    impl_->rms_eps        = get_f32_kv(gctx, "qwen3_dec.rms_norm_eps", 1e-5f);
    impl_->rope_theta     = get_f32_kv(gctx, "qwen3_dec.rope_theta", 10000.0f);

    const int64_t n_tensors = gguf_get_n_tensors(gctx);
    impl_->wctx = ggml_init({ggml_tensor_overhead() * (static_cast<size_t>(n_tensors) + 16u), nullptr, true});
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        if (std::strncmp(name, "dec.rvq.", 8) == 0) continue; // Keep RVQ codebooks on host CPU (0 VRAM)
        ggml_tensor * src = ggml_get_tensor(meta_ctx, name);
        if (!src) continue;
        ggml_tensor * dst = ggml_dup_tensor(impl_->wctx, src);
        ggml_set_name(dst, name);
    }
    // Pre-transposed tiny helpers (~60 KB total) for zero-CONT ups depthwise conv & zero-IM2COL algebraic conv_out
    ggml_tensor * meta_conv_out = ggml_get_tensor(meta_ctx, "dec.conv_out.w");
    if (meta_conv_out && meta_conv_out->ne[2] == 1) {
        impl_->conv_out_w_t = ggml_new_tensor_2d(impl_->wctx, GGML_TYPE_F32, meta_conv_out->ne[1], meta_conv_out->ne[0]);
        ggml_set_name(impl_->conv_out_w_t, "dec.conv_out.w_t");
    }
    for (int u = 0; u < 2; ++u) {
        const std::string dw_nm = "dec.up." + std::to_string(u) + ".dw.w";
        ggml_tensor * meta_dw = ggml_get_tensor(meta_ctx, dw_nm.c_str());
        if (meta_dw && meta_dw->ne[0] == 7) {
            impl_->ups[static_cast<size_t>(u)].dw_w_t =
                ggml_new_tensor_2d(impl_->wctx, GGML_TYPE_F32, meta_dw->ne[1], meta_dw->ne[0]);
            ggml_set_name(impl_->ups[static_cast<size_t>(u)].dw_w_t, (dw_nm + "_t").c_str());
        }
    }
    impl_->wbuf = ggml_backend_alloc_ctx_tensors(impl_->wctx, impl_->backend);
    if (!impl_->wbuf) {
        if (err) *err = "Qwen3TtsDecoder12Hz: backend weight allocation failed";
        gguf_free(gctx); ggml_free(meta_ctx); impl_->reset(); return false;
    }
    impl_->wbytes = ggml_backend_buffer_get_size(impl_->wbuf);

    // Static zero pad pool [64, 1536] F32 on backend (0.37 MiB)
    impl_->zctx = ggml_init({ggml_tensor_overhead() * 4u, nullptr, true});
    impl_->zero_pad_pool = ggml_new_tensor_2d(impl_->zctx, GGML_TYPE_F32, 64, impl_->decoder_dim);
    impl_->zbuf = ggml_backend_alloc_ctx_tensors(impl_->zctx, impl_->backend);
    if (!impl_->zbuf) {
        if (err) *err = "Qwen3TtsDecoder12Hz: zero pad pool allocation failed";
        gguf_free(gctx); ggml_free(meta_ctx); impl_->reset(); return false;
    }
    {
        std::vector<float> z(static_cast<size_t>(64) * static_cast<size_t>(impl_->decoder_dim), 0.0f);
        ggml_backend_tensor_set(impl_->zero_pad_pool, z.data(), 0, z.size() * sizeof(float));
    }

    try {
        std::ifstream ifs(gguf_path, std::ios::binary);
        if (!ifs) throw std::runtime_error("cannot reopen decoder GGUF");
        const size_t data_off = gguf_get_data_offset(gctx);

        for (int q = 0; q < 16; ++q) {
            impl_->rvq_tables[static_cast<size_t>(q)] =
                read_host_emb_f16(ifs, data_off, gctx, meta_ctx, "dec.rvq." + std::to_string(q));
        }

        std::vector<uint8_t> staging;
        for (int64_t i = 0; i < n_tensors; ++i) {
            const char * name = gguf_get_tensor_name(gctx, i);
            ggml_tensor * dst = ggml_get_tensor(impl_->wctx, name);
            if (!dst) continue;
            const size_t off = data_off + gguf_get_tensor_offset(gctx, i);
            const size_t sz  = gguf_get_tensor_size(gctx, i);
            staging.resize(sz);
            ifs.seekg(static_cast<std::streamoff>(off));
            ifs.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(sz));
            ggml_backend_tensor_set(dst, staging.data(), 0, sz);

            // Populate pre-transposed helper tensors (2.6 KB conv_out_w_t + 2x 28 KB dw_w_t)
            auto upload_transposed_2d = [&](ggml_tensor * dst_t, int64_t K, int64_t C) {
                std::vector<float> tmp_t(static_cast<size_t>(K) * static_cast<size_t>(C), 0.0f);
                if (dst->type == GGML_TYPE_F32) {
                    const float * src_f = reinterpret_cast<const float *>(staging.data());
                    for (int64_t c = 0; c < C; ++c) {
                        for (int64_t k = 0; k < K; ++k) {
                            tmp_t[static_cast<size_t>(k) * static_cast<size_t>(C) + static_cast<size_t>(c)] =
                                src_f[static_cast<size_t>(c) * static_cast<size_t>(K) + static_cast<size_t>(k)];
                        }
                    }
                } else if (dst->type == GGML_TYPE_F16) {
                    const ggml_fp16_t * src_h = reinterpret_cast<const ggml_fp16_t *>(staging.data());
                    for (int64_t c = 0; c < C; ++c) {
                        for (int64_t k = 0; k < K; ++k) {
                            tmp_t[static_cast<size_t>(k) * static_cast<size_t>(C) + static_cast<size_t>(c)] =
                                ggml_fp16_to_fp32(src_h[static_cast<size_t>(c) * static_cast<size_t>(K) + static_cast<size_t>(k)]);
                        }
                    }
                }
                ggml_backend_tensor_set(dst_t, tmp_t.data(), 0, tmp_t.size() * sizeof(float));
            };
            if (impl_->conv_out_w_t && std::strcmp(name, "dec.conv_out.w") == 0) {
                upload_transposed_2d(impl_->conv_out_w_t, dst->ne[0], dst->ne[1]);
            } else if (impl_->ups[0].dw_w_t && std::strcmp(name, "dec.up.0.dw.w") == 0) {
                upload_transposed_2d(impl_->ups[0].dw_w_t, dst->ne[0], dst->ne[1]);
            } else if (impl_->ups[1].dw_w_t && std::strcmp(name, "dec.up.1.dw.w") == 0) {
                upload_transposed_2d(impl_->ups[1].dw_w_t, dst->ne[0], dst->ne[1]);
            }
        }

        auto req = [&](const std::string & nm) -> ggml_tensor * {
            ggml_tensor * t = ggml_get_tensor(impl_->wctx, nm.c_str());
            if (!t) throw std::runtime_error("missing decoder tensor " + nm);
            return t;
        };
        auto make_1xC_leaf = [](ggml_tensor * t) {
            if (t && t->ne[1] == 1 && t->ne[0] > 1) {
                const int64_t C = t->ne[0];
                t->ne[0] = 1;
                t->ne[1] = C;
                t->nb[0] = ggml_type_size(t->type);
                t->nb[1] = t->nb[0];
                t->nb[2] = t->nb[1] * C;
                t->nb[3] = t->nb[2];
            }
        };
        auto bind_snake = [&](Impl::SnakeW & s, const std::string & p) {
            s.a     = req(p + ".a");
            s.inv_b = req(p + ".inv_b");
            make_1xC_leaf(s.a);
            make_1xC_leaf(s.inv_b);
        };

        impl_->pre_conv_w = req("dec.pre_conv.w");
        impl_->pre_conv_b = req("dec.pre_conv.b");
        impl_->pt_in_w    = req("dec.pt.in_proj.w");
        impl_->pt_in_b    = req("dec.pt.in_proj.b");
        impl_->pt_out_w   = req("dec.pt.out_proj.w");
        impl_->pt_out_b   = req("dec.pt.out_proj.b");
        impl_->pt_norm_w  = req("dec.pt.norm.w");

        impl_->pt_layers.resize(static_cast<size_t>(impl_->n_layers));
        for (int l = 0; l < impl_->n_layers; ++l) {
            const std::string p = "dec.pt.l" + std::to_string(l) + ".";
            auto & lw = impl_->pt_layers[static_cast<size_t>(l)];
            lw.ln1_w   = req(p + "ln1.w");   lw.ln2_w  = req(p + "ln2.w");
            lw.attn_ls = req(p + "attn_ls"); lw.mlp_ls = req(p + "mlp_ls");
            lw.q_w     = req(p + "q.w");     lw.k_w    = req(p + "k.w");
            lw.v_w     = req(p + "v.w");     lw.o_w    = req(p + "o.w");
            lw.gate_w  = req(p + "gate.w");  lw.up_w   = req(p + "up.w");
            lw.down_w  = req(p + "down.w");
        }

        for (int u = 0; u < 2; ++u) {
            const std::string p = "dec.up." + std::to_string(u) + ".";
            auto & ub = impl_->ups[static_cast<size_t>(u)];
            ub.tc_w_gemm = req(p + "tc.w_gemm"); ub.tc_b = req(p + "tc.b");
            ub.dw_w      = req(p + "dw.w");      ub.dw_b = req(p + "dw.b");
            ub.ln_w      = req(p + "ln.w");      ub.ln_b = req(p + "ln.b");
            ub.pw1_w     = req(p + "pw1.w");     ub.pw1_b = req(p + "pw1.b");
            ub.pw2_w     = req(p + "pw2.w");     ub.pw2_b = req(p + "pw2.b");
            ub.gamma     = req(p + "gamma");
        }

        impl_->conv_in_w = req("dec.conv_in.w");
        impl_->conv_in_b = req("dec.conv_in.b");
        for (int b = 0; b < 4; ++b) {
            const std::string p = "dec.b" + std::to_string(b) + ".";
            auto & blk = impl_->blocks[static_cast<size_t>(b)];
            bind_snake(blk.snake0, p + "snake0");
            blk.tc_w_gemm = req(p + "tc.w_gemm");
            blk.tc_b      = req(p + "tc.b");
            for (int r = 0; r < 3; ++r) {
                const std::string rp = p + "r" + std::to_string(r) + ".";
                auto & ru = blk.res[static_cast<size_t>(r)];
                bind_snake(ru.act1, rp + "act1");
                ru.c1_w = req(rp + "c1.w"); ru.c1_b = req(rp + "c1.b");
                bind_snake(ru.act2, rp + "act2");
                ru.c2_w = req(rp + "c2.w"); ru.c2_b = req(rp + "c2.b");
            }
        }
        bind_snake(impl_->snake_out, "dec.snake_out");
        impl_->conv_out_w = req("dec.conv_out.w");
        impl_->conv_out_b = req("dec.conv_out.b");
    } catch (const std::exception & ex) {
        if (err) *err = ex.what();
        gguf_free(gctx); ggml_free(meta_ctx); impl_->reset(); return false;
    }

    gguf_free(gctx);
    ggml_free(meta_ctx);
    return true;
}

std::vector<float> Qwen3TtsDecoder12Hz::decode(const int32_t * codes_frame_major, int n_frames,
                                               double * decode_ms_out) const {
    if (!is_loaded() || !codes_frame_major || n_frames <= 0) return {};
    std::lock_guard<std::mutex> lk(impl_->mu);
    const auto t0 = std::chrono::steady_clock::now();

    // Chunked causal decode for long audio (> 150 frames = 12 s) with 25-frame left context
    constexpr int kChunk = 150;
    constexpr int kCtx   = 25;
    std::vector<float> wav;
    if (n_frames <= kChunk) {
        wav = impl_->decode_chunk_locked(codes_frame_major, n_frames);
    } else if (impl_->use_dec_stateful) {
        Impl::StreamStateData st;
        if (impl_->init_stream_state_locked(st)) {
            wav.reserve(static_cast<size_t>(n_frames) * static_cast<size_t>(impl_->upsample_total));
            int pos = 0;
            while (pos < n_frames) {
                const int len = std::min(kChunk, n_frames - pos);
                auto piece = impl_->decode_stream_locked(
                    st,
                    codes_frame_major + static_cast<size_t>(pos) * static_cast<size_t>(impl_->num_quantizers),
                    len);
                wav.insert(wav.end(), piece.begin(), piece.end());
                pos += len;
            }
        }
    }
    if (wav.empty() && n_frames > kChunk) {
        wav.reserve(static_cast<size_t>(n_frames) * static_cast<size_t>(impl_->upsample_total));
        int pos = 0;
        while (pos < n_frames) {
            const int end  = std::min(pos + kChunk, n_frames);
            const int lctx = std::min(pos, kCtx);
            const int len  = end - (pos - lctx);
            int dropped = 0;
            auto piece = impl_->decode_chunk_locked(
                codes_frame_major + static_cast<size_t>(pos - lctx) * static_cast<size_t>(impl_->num_quantizers),
                len, lctx, &dropped);
            const size_t skip = static_cast<size_t>(std::max(0, lctx - dropped)) * static_cast<size_t>(impl_->upsample_total);
            if (piece.size() > skip) {
                wav.insert(wav.end(), piece.begin() + static_cast<ptrdiff_t>(skip), piece.end());
            }
            pos = end;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (decode_ms_out) *decode_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return wav;
}

std::unique_ptr<Qwen3TtsDecoder12Hz::StreamState> Qwen3TtsDecoder12Hz::create_stream() const {
    if (!is_loaded()) return nullptr;
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto st = std::make_unique<StreamState>();
    if (!impl_->init_stream_state_locked(st->state_->data)) return nullptr;
    return st;
}

std::vector<float> Qwen3TtsDecoder12Hz::decode_stream(StreamState &   state,
                                                      const int32_t * codes_frame_major,
                                                      int             n_frames,
                                                      double *        decode_ms_out) const {
    if (!is_loaded() || !state.state_ || !codes_frame_major || n_frames <= 0) return {};
    std::lock_guard<std::mutex> lk(impl_->mu);
    const auto t0 = std::chrono::steady_clock::now();
    auto out = impl_->decode_stream_locked(state.state_->data, codes_frame_major, n_frames);
    const auto t1 = std::chrono::steady_clock::now();
    if (decode_ms_out) *decode_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
}

std::vector<float> Qwen3TtsDecoder12Hz::decode_window(const int32_t * codes_frame_major,
                                                      int             total_frames,
                                                      int             emit_start,
                                                      int             emit_frames,
                                                      int             left_halo_frames,
                                                      double *        decode_ms_out) const {
    if (!is_loaded() || !codes_frame_major || total_frames <= 0 || emit_frames <= 0 || emit_start < 0) return {};
    const int emit_end = std::min(total_frames, emit_start + emit_frames);
    if (emit_end <= emit_start) return {};
    std::lock_guard<std::mutex> lk(impl_->mu);
    const auto t0 = std::chrono::steady_clock::now();
    const int lctx = std::min(emit_start, std::max(0, left_halo_frames));
    const int win_start = emit_start - lctx;
    const int win_len   = emit_end - win_start;
    int dropped = 0;
    auto piece = impl_->decode_chunk_locked(
        codes_frame_major + static_cast<size_t>(win_start) * static_cast<size_t>(impl_->num_quantizers),
        win_len, lctx, &dropped);
    const size_t skip = static_cast<size_t>(std::max(0, lctx - dropped)) * static_cast<size_t>(impl_->upsample_total);
    std::vector<float> out;
    if (piece.size() > skip) {
        out.assign(piece.begin() + static_cast<ptrdiff_t>(skip), piece.end());
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (decode_ms_out) *decode_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
}

// =============================================================================
// Part 2: Qwen3TtsModel (Engine #20 Talker + CodePredictor + Shared 12Hz Decoder)
// =============================================================================

struct Qwen3TtsModel::Impl {
    Qwen3TtsConfig      cfg;
    BpeTokenizer        tokenizer;
    Qwen3TtsDecoder12Hz                               decoder;
    std::unique_ptr<Qwen3TtsDecoder12Hz::StreamState> dec_stream;

    std::string         talker_gguf_path;
    size_t              text_emb_file_off = 0;
    ggml_type           text_emb_type     = GGML_TYPE_Q8_0;
    size_t              text_emb_row_bytes = 0;

    // Host-side text_projection MLP + codec embeddings (saves ~460 MiB GPU VRAM!)
    std::vector<float>        tp_fc1_w, tp_fc1_b, tp_fc2_w, tp_fc2_b;
    HostEmbTable              talker_codec_emb;        // [3072, H]
    std::vector<HostEmbTable> cp_codec_embs;           // 15 x [2048, H]
    std::vector<float>        cp_mtp_w, cp_mtp_b;      // Optional [cp_H, H] when cp_H != H

    ggml_backend_t        backend       = nullptr;
    bool                  owns_backend  = false;
    std::string           bname         = "none";
    ggml_context *        wctx          = nullptr;
    ggml_backend_buffer_t wbuf          = nullptr;
    size_t                wbytes        = 0;
    mutable ggml_gallocr_t own_allocr    = nullptr;
    ggml_gallocr_t         shared_allocr = nullptr;

    // Persistent GPU F16 KV caches for Talker (max_seq=1024) and CodePredictor (max_seq=20)
    static constexpr int  kMaxTalkerSeq = 1024;
    static constexpr int  kMaxCpSeq     = 20;
    bool                  use_fused     = true; // GGML_ARIFI_QWEN3_FUSED=0|1 (QKV + GateUp + flat SET_ROWS KV)
    bool                  use_cp_chain  = true; // GGML_ARIFI_QWEN3_CP_CHAIN=0|1 (15-step single-submit CP graph)
    ggml_context *        kv_ctx        = nullptr;
    ggml_backend_buffer_t kv_buf        = nullptr;
    std::vector<ggml_tensor *> tk_k_cache, tk_v_cache;
    std::vector<ggml_tensor *> cp_k_cache, cp_v_cache;
    // Pre-projected CP codec embeddings on GPU ([cp_H, cp_vocab] F16 x 14) for single-graph 15-step CP chain
    ggml_context *             cp_emb_ctx = nullptr;
    ggml_backend_buffer_t      cp_emb_buf = nullptr;
    std::vector<ggml_tensor *> cp_emb_gpu; // 14 x [cp_H, cp_vocab] F16

    struct QwenLayerW {
        ggml_tensor * ln1_w = nullptr, * ln2_w = nullptr;
        ggml_tensor * q_w = nullptr, * k_w = nullptr, * v_w = nullptr, * o_w = nullptr;
        ggml_tensor * qkv_w = nullptr; // optional load-time zero-VRAM fused [in, q+k+v]
        ggml_tensor * q_norm_w = nullptr, * k_norm_w = nullptr;
        ggml_tensor * gate_w = nullptr, * up_w = nullptr, * down_w = nullptr;
        ggml_tensor * gate_up_w = nullptr; // optional load-time zero-VRAM fused [in, gate+up]
    };
    std::vector<QwenLayerW>    tk_layers;
    ggml_tensor *              tk_norm_w     = nullptr;
    ggml_tensor *              tk_codec_head = nullptr;

    std::vector<QwenLayerW>    cp_layers;
    ggml_tensor *              cp_norm_w     = nullptr;
    std::vector<ggml_tensor *> cp_lm_heads; // 15 x [2048, cp_H]

    // Pre-built, statically allocated CodePredictor step graphs (15 fixed shapes, zero per-step graph alloc!)
    ggml_context *        cp_const_ctx  = nullptr;
    ggml_backend_buffer_t cp_const_buf  = nullptr;
    std::vector<ggml_tensor *> cp_c_pos;
    ggml_tensor *              cp_c_mask0 = nullptr;
    struct CpStepGraph {
        ggml_context * ctx    = nullptr;
        ggml_cgraph  * gf     = nullptr;
        ggml_gallocr_t allocr = nullptr;
        ggml_tensor  * t_emb  = nullptr;
        ggml_tensor  * logits = nullptr;
        int            n_tok  = 0;
    };
    std::vector<CpStepGraph>   cp_graphs;

    // Single-submit 15-step chained CodePredictor graph (1 Vulkan submit per frame instead of 15!)
    struct CpChainGraph {
        ggml_context * ctx      = nullptr;
        ggml_cgraph  * gf       = nullptr;
        ggml_gallocr_t allocr   = nullptr;
        ggml_tensor  * t_emb0   = nullptr; // [cp_H, 2] F32
        ggml_tensor  * t_gumbel = nullptr; // [cp_vocab, 15] F32 (T * Gumbel(0,1), or 0 for greedy)
        ggml_tensor  * out_toks = nullptr; // [15] I32
        int            top_k    = -1;
    };
    CpChainGraph cp_chain;
    std::vector<float> cp_gumbel_buf; // Reused host Gumbel staging buffer (0 per-frame heap alloc)

    std::mutex mu;

    ~Impl() { reset(); }

    void free_cp_chain() {
        if (cp_chain.allocr) { ggml_gallocr_free(cp_chain.allocr); cp_chain.allocr = nullptr; }
        if (cp_chain.ctx) { ggml_free(cp_chain.ctx); cp_chain.ctx = nullptr; }
        cp_chain.gf       = nullptr;
        cp_chain.t_emb0   = nullptr;
        cp_chain.t_gumbel = nullptr;
        cp_chain.out_toks = nullptr;
        cp_chain.top_k    = -1;
    }

    void free_cp_graphs() {
        free_cp_chain();
        for (auto & g : cp_graphs) {
            if (g.allocr) { ggml_gallocr_free(g.allocr); g.allocr = nullptr; }
            if (g.ctx) { ggml_free(g.ctx); g.ctx = nullptr; }
        }
        cp_graphs.clear();
        cp_c_pos.clear();
        cp_c_mask0 = nullptr;
        if (cp_const_buf) { ggml_backend_buffer_free(cp_const_buf); cp_const_buf = nullptr; }
        if (cp_const_ctx) { ggml_free(cp_const_ctx); cp_const_ctx = nullptr; }
    }

    void reset() {
        free_cp_graphs();
        if (cp_emb_buf) { ggml_backend_buffer_free(cp_emb_buf); cp_emb_buf = nullptr; }
        if (cp_emb_ctx) { ggml_free(cp_emb_ctx); cp_emb_ctx = nullptr; }
        cp_emb_gpu.clear();
        dec_stream.reset();
        decoder.unload();
        if (own_allocr) { ggml_gallocr_free(own_allocr); own_allocr = nullptr; }
        if (kv_buf) { ggml_backend_buffer_free(kv_buf); kv_buf = nullptr; }
        if (kv_ctx) { ggml_free(kv_ctx); kv_ctx = nullptr; }
        if (wbuf) { ggml_backend_buffer_free(wbuf); wbuf = nullptr; }
        if (wctx) { ggml_free(wctx); wctx = nullptr; }
        if (backend && owns_backend) ggml_backend_free(backend);
        backend = nullptr;
        owns_backend = false;
        bname = "none";
        wbytes = 0;
        tk_layers.clear();
        cp_layers.clear();
        cp_lm_heads.clear();
        tk_k_cache.clear(); tk_v_cache.clear();
        cp_k_cache.clear(); cp_v_cache.clear();
        cp_codec_embs.clear();
        tp_fc1_w.clear(); tp_fc1_b.clear(); tp_fc2_w.clear(); tp_fc2_b.clear();
        cp_mtp_w.clear(); cp_mtp_b.clear();
    }

    // Lazily seek-read ONE text_embedding row from the GGUF file (0 MiB RAM/VRAM!) and apply text_projection!
    void lookup_and_project_text(std::ifstream & ifs, int32_t token_id, float * out_h) const {
        const int th = cfg.hidden_size; // text_hidden_size == 2048 on 1.7B, or 2048 on 0.6B!
        const int text_h = static_cast<int>(tp_fc1_b.size());
        std::vector<float> raw(static_cast<size_t>(text_h), 0.0f);
        if (token_id >= 0 && token_id < cfg.text_vocab) {
            const size_t pos = text_emb_file_off + static_cast<size_t>(token_id) * text_emb_row_bytes;
            std::vector<uint8_t> buf(text_emb_row_bytes);
            ifs.seekg(static_cast<std::streamoff>(pos));
            ifs.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(text_emb_row_bytes));
            if (text_emb_type == GGML_TYPE_Q8_0) {
                const size_t nb = static_cast<size_t>(text_h) / 32u;
                for (size_t b = 0; b < nb; ++b) {
                    const uint8_t * blk = buf.data() + b * 34u;
                    ggml_fp16_t d16;
                    std::memcpy(&d16, blk, 2);
                    const float d = ggml_fp16_to_fp32(d16);
                    const int8_t * qs = reinterpret_cast<const int8_t *>(blk + 2);
                    for (size_t i = 0; i < 32u; ++i) raw[b * 32u + i] = static_cast<float>(qs[i]) * d;
                }
            } else if (text_emb_type == GGML_TYPE_F16) {
                const ggml_fp16_t * src = reinterpret_cast<const ggml_fp16_t *>(buf.data());
                for (int i = 0; i < text_h; ++i) raw[static_cast<size_t>(i)] = ggml_fp16_to_fp32(src[i]);
            } else {
                std::memcpy(raw.data(), buf.data(), static_cast<size_t>(text_h) * sizeof(float));
            }
        }
        // text_projection: fc2(silu(fc1(raw)))
        std::vector<float> mid(static_cast<size_t>(text_h));
        for (int r = 0; r < text_h; ++r) {
            const float * wr = tp_fc1_w.data() + static_cast<size_t>(r) * static_cast<size_t>(text_h);
            float acc = tp_fc1_b[static_cast<size_t>(r)];
            for (int c = 0; c < text_h; ++c) acc += wr[c] * raw[static_cast<size_t>(c)];
            mid[static_cast<size_t>(r)] = acc / (1.0f + std::exp(-acc)); // SiLU
        }
        for (int r = 0; r < th; ++r) {
            const float * wr = tp_fc2_w.data() + static_cast<size_t>(r) * static_cast<size_t>(text_h);
            float acc = tp_fc2_b[static_cast<size_t>(r)];
            for (int c = 0; c < text_h; ++c) acc += wr[c] * mid[static_cast<size_t>(c)];
            out_h[r] = acc;
        }
    }

    void project_to_cp(const float * in_h, float * out_cp) const {
        if (cp_mtp_w.empty()) {
            std::memcpy(out_cp, in_h, static_cast<size_t>(cfg.cp_hidden) * sizeof(float));
            return;
        }
        const int H  = cfg.hidden_size;
        const int CH = cfg.cp_hidden;
        for (int r = 0; r < CH; ++r) {
            const float * wr = cp_mtp_w.data() + static_cast<size_t>(r) * static_cast<size_t>(H);
            float acc = cp_mtp_b[static_cast<size_t>(r)];
            for (int c = 0; c < H; ++c) acc += wr[c] * in_h[c];
            out_cp[r] = acc;
        }
    }

    // Run Talker step (n_tok >= 1 at KV position pos_start) -> last hidden [H] & logits [vocab_size]
    bool run_talker_step(const float * embeds_h_x_ntok, int n_tok, int pos_start,
                         std::vector<float> & out_last_hidden,
                         std::vector<float> & out_logits) {
        const int n_past = pos_start + n_tok;
        if (n_past > kMaxTalkerSeq) return false;

        const size_t max_nodes = 1024u + static_cast<size_t>(cfg.n_layers) * 48u;
        const size_t gmem_sz   = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        ggml_context * gctx = ggml_init({gmem_sz, nullptr, true});
        if (!gctx) return false;

        ggml_cgraph * gf = ggml_new_graph_custom(gctx, max_nodes, false);
        ggml_tensor * t_emb  = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, cfg.hidden_size, n_tok);
        ggml_tensor * t_pos  = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, n_tok);
        ggml_tensor * t_mask = (n_tok > 1) ? ggml_new_tensor_2d(gctx, GGML_TYPE_F16, n_past, n_tok) : nullptr;
        ggml_set_input(t_emb);
        ggml_set_input(t_pos);
        if (t_mask) ggml_set_input(t_mask);

        ggml_tensor * x = t_emb;
        const int hd = cfg.head_dim;
        const int nh = cfg.n_heads;
        const int nk = cfg.n_kv_heads;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto & lw = tk_layers[static_cast<size_t>(l)];
            ggml_tensor * xn = rms_norm_w(gctx, x, lw.ln1_w, cfg.rms_eps);

            ggml_tensor * q = nullptr;
            ggml_tensor * k = nullptr;
            ggml_tensor * v = nullptr;
            ggml_tensor * v_flat = nullptr;
            if (lw.qkv_w) {
                ggml_tensor * qkv = ggml_mul_mat(gctx, lw.qkv_w, xn); // [(nh+2*nk)*hd, n_tok]
                q = ggml_view_3d(gctx, qkv, hd, nh, n_tok,
                                 static_cast<size_t>(hd) * sizeof(float), qkv->nb[1], 0);
                k = ggml_view_3d(gctx, qkv, hd, nk, n_tok,
                                 static_cast<size_t>(hd) * sizeof(float), qkv->nb[1],
                                 static_cast<size_t>(nh * hd) * sizeof(float));
                v_flat = ggml_view_2d(gctx, qkv, nk * hd, n_tok, qkv->nb[1],
                                      static_cast<size_t>((nh + nk) * hd) * sizeof(float));
                if (!use_fused) {
                    v = ggml_view_3d(gctx, qkv, hd, nk, n_tok,
                                     static_cast<size_t>(hd) * sizeof(float), qkv->nb[1],
                                     static_cast<size_t>((nh + nk) * hd) * sizeof(float));
                }
            } else {
                q = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, lw.q_w, xn), hd, nh, n_tok);
                k = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, lw.k_w, xn), hd, nk, n_tok);
                ggml_tensor * v_raw = ggml_mul_mat(gctx, lw.v_w, xn);
                v_flat = v_raw;
                v = ggml_reshape_3d(gctx, v_raw, hd, nk, n_tok);
            }

            q = rms_norm_w(gctx, q, lw.q_norm_w, cfg.rms_eps);
            k = rms_norm_w(gctx, k, lw.k_norm_w, cfg.rms_eps);

            q = ggml_rope_ext(gctx, q, t_pos, nullptr, hd, GGML_ROPE_TYPE_NEOX,
                              32768, cfg.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(gctx, k, t_pos, nullptr, hd, GGML_ROPE_TYPE_NEOX,
                              32768, cfg.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            ggml_tensor * kc = tk_k_cache[static_cast<size_t>(l)];
            ggml_tensor * vc = tk_v_cache[static_cast<size_t>(l)];
            ggml_tensor * k_all = nullptr;
            ggml_tensor * v_all = nullptr;
            if (use_fused) {
                // Flat [nk*hd, max_seq] F16 layout unlocks 5-op fused RMS_NORM_MUL_ROPE_VIEW_SET_ROWS (0 CPY!)
                ggml_build_forward_expand(gf, ggml_set_rows(gctx, kc, ggml_reshape_2d(gctx, k, nk * hd, n_tok), t_pos));
                ggml_build_forward_expand(gf, ggml_set_rows(gctx, vc, v_flat, t_pos));
                k_all = ggml_permute(gctx, ggml_view_3d(gctx, kc, hd, nk, n_past,
                                                        static_cast<size_t>(hd) * sizeof(ggml_fp16_t), kc->nb[1], 0),
                                     0, 2, 1, 3);
                v_all = ggml_permute(gctx, ggml_view_3d(gctx, vc, hd, nk, n_past,
                                                        static_cast<size_t>(hd) * sizeof(ggml_fp16_t), vc->nb[1], 0),
                                     0, 2, 1, 3);
            } else {
                ggml_tensor * k_slot = ggml_view_3d(gctx, kc, hd, n_tok, nk, kc->nb[1], kc->nb[2],
                                                    static_cast<size_t>(pos_start) * kc->nb[1]);
                ggml_tensor * v_slot = ggml_view_3d(gctx, vc, hd, n_tok, nk, vc->nb[1], vc->nb[2],
                                                    static_cast<size_t>(pos_start) * vc->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(gctx, ggml_permute(gctx, k, 0, 2, 1, 3), k_slot));
                ggml_build_forward_expand(gf, ggml_cpy(gctx, ggml_permute(gctx, v, 0, 2, 1, 3), v_slot));
                k_all = ggml_view_3d(gctx, kc, hd, n_past, nk, kc->nb[1], kc->nb[2], 0);
                v_all = ggml_view_3d(gctx, vc, hd, n_past, nk, vc->nb[1], vc->nb[2], 0);
            }

            ggml_tensor * qp = ggml_permute(gctx, q, 0, 2, 1, 3);
            ggml_tensor * ao = ggml_flash_attn_ext(gctx, qp, k_all, v_all, t_mask, scale, 0.0f, 0.0f);
            ao = ggml_reshape_2d(gctx, (use_fused && ggml_is_contiguous(ao)) ? ao : ggml_cont(gctx, ao), nh * hd, n_tok);
            x  = ggml_add(gctx, x, ggml_mul_mat(gctx, lw.o_w, ao));

            ggml_tensor * rn = rms_norm_w(gctx, x, lw.ln2_w, cfg.rms_eps);
            ggml_tensor * ff = nullptr;
            if (lw.gate_up_w) {
                ggml_tensor * gu = ggml_mul_mat(gctx, lw.gate_up_w, rn);
                ff = ggml_swiglu(gctx, gu);
            } else {
                ggml_tensor * g = ggml_mul_mat(gctx, lw.gate_w, rn);
                ggml_tensor * u = ggml_mul_mat(gctx, lw.up_w, rn);
                ff = ggml_swiglu_split(gctx, g, u);
            }
            x = ggml_add(gctx, x, ggml_mul_mat(gctx, lw.down_w, ff));
        }

        // Only need final norm + codec_head on the LAST token!
        ggml_tensor * last_x = (n_tok > 1)
            ? ggml_view_1d(gctx, x, cfg.hidden_size, static_cast<size_t>(n_tok - 1) * x->nb[1])
            : ggml_reshape_1d(gctx, x, cfg.hidden_size);
        ggml_tensor * last_h = rms_norm_w(gctx, last_x, tk_norm_w, cfg.rms_eps);
        ggml_tensor * logits = ggml_mul_mat(gctx, tk_codec_head, last_h);
        ggml_set_output(last_h);
        ggml_set_output(logits);
        ggml_build_forward_expand(gf, last_h);
        ggml_build_forward_expand(gf, logits);

        ggml_gallocr_t allocr = shared_allocr ? shared_allocr : own_allocr;
        if (!allocr || !ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_free(gctx);
            return false;
        }

        ggml_backend_tensor_set(t_emb, embeds_h_x_ntok, 0,
                                static_cast<size_t>(cfg.hidden_size) * static_cast<size_t>(n_tok) * sizeof(float));
        std::vector<int32_t> pos(static_cast<size_t>(n_tok));
        for (int i = 0; i < n_tok; ++i) pos[static_cast<size_t>(i)] = pos_start + i;
        ggml_backend_tensor_set(t_pos, pos.data(), 0, pos.size() * sizeof(int32_t));

        if (t_mask) {
            std::vector<ggml_fp16_t> mask(static_cast<size_t>(n_tok) * static_cast<size_t>(n_past));
            const ggml_fp16_t f16_z = ggml_fp32_to_fp16(0.0f);
            const ggml_fp16_t f16_n = ggml_fp32_to_fp16(-INFINITY);
            for (int i = 0; i < n_tok; ++i) {
                for (int j = 0; j < n_past; ++j) {
                    mask[static_cast<size_t>(i) * static_cast<size_t>(n_past) + static_cast<size_t>(j)] =
                        (j <= pos_start + i) ? f16_z : f16_n;
                }
            }
            ggml_backend_tensor_set(t_mask, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
        }

        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            ggml_free(gctx);
            return false;
        }

        out_last_hidden.resize(static_cast<size_t>(cfg.hidden_size));
        out_logits.resize(static_cast<size_t>(cfg.vocab_size));
        ggml_backend_tensor_get(last_h, out_last_hidden.data(), 0, out_last_hidden.size() * sizeof(float));
        ggml_backend_tensor_get(logits, out_logits.data(), 0, out_logits.size() * sizeof(float));
        ggml_free(gctx);
        return true;
    }

    // Shared helper: append one CodePredictor transformer step (head_idx 0..14) onto graph gf
    ggml_tensor * append_cp_step_ops(ggml_context * ctx, ggml_cgraph * gf,
                                     ggml_tensor * x_in, int head_idx) const {
        const int n_tok     = (head_idx == 0) ? 2 : 1;
        const int pos_start = (head_idx == 0) ? 0 : (head_idx + 1);
        const int n_past    = pos_start + n_tok;
        const int hd        = cfg.cp_head_dim;
        const int nh        = cfg.cp_heads;
        const int nk        = cfg.cp_kv_heads;
        const float scale   = 1.0f / std::sqrt(static_cast<float>(hd));
        ggml_tensor * t_pos  = cp_c_pos[static_cast<size_t>(head_idx)];
        ggml_tensor * t_mask = (n_tok > 1) ? cp_c_mask0 : nullptr;

        ggml_tensor * x = x_in;
        for (int l = 0; l < cfg.cp_layers; ++l) {
            const auto & lw = cp_layers[static_cast<size_t>(l)];
            ggml_tensor * xn = rms_norm_w(ctx, x, lw.ln1_w, cfg.cp_rms_eps);

            ggml_tensor * q = nullptr;
            ggml_tensor * k = nullptr;
            ggml_tensor * v = nullptr;
            ggml_tensor * v_flat = nullptr;
            if (lw.qkv_w) {
                ggml_tensor * qkv = ggml_mul_mat(ctx, lw.qkv_w, xn);
                q = ggml_view_3d(ctx, qkv, hd, nh, n_tok,
                                 static_cast<size_t>(hd) * sizeof(float), qkv->nb[1], 0);
                k = ggml_view_3d(ctx, qkv, hd, nk, n_tok,
                                 static_cast<size_t>(hd) * sizeof(float), qkv->nb[1],
                                 static_cast<size_t>(nh * hd) * sizeof(float));
                v_flat = ggml_view_2d(ctx, qkv, nk * hd, n_tok, qkv->nb[1],
                                      static_cast<size_t>((nh + nk) * hd) * sizeof(float));
                if (!use_fused) {
                    v = ggml_view_3d(ctx, qkv, hd, nk, n_tok,
                                     static_cast<size_t>(hd) * sizeof(float), qkv->nb[1],
                                     static_cast<size_t>((nh + nk) * hd) * sizeof(float));
                }
            } else {
                q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.q_w, xn), hd, nh, n_tok);
                k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.k_w, xn), hd, nk, n_tok);
                ggml_tensor * v_raw = ggml_mul_mat(ctx, lw.v_w, xn);
                v_flat = v_raw;
                v = ggml_reshape_3d(ctx, v_raw, hd, nk, n_tok);
            }

            q = rms_norm_w(ctx, q, lw.q_norm_w, cfg.cp_rms_eps);
            k = rms_norm_w(ctx, k, lw.k_norm_w, cfg.cp_rms_eps);

            q = ggml_rope_ext(ctx, q, t_pos, nullptr, hd, GGML_ROPE_TYPE_NEOX,
                              65536, cfg.cp_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(ctx, k, t_pos, nullptr, hd, GGML_ROPE_TYPE_NEOX,
                              65536, cfg.cp_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            ggml_tensor * kc = cp_k_cache[static_cast<size_t>(l)];
            ggml_tensor * vc = cp_v_cache[static_cast<size_t>(l)];
            ggml_tensor * k_all = nullptr;
            ggml_tensor * v_all = nullptr;
            if (use_fused) {
                ggml_build_forward_expand(gf, ggml_set_rows(ctx, kc, ggml_reshape_2d(ctx, k, nk * hd, n_tok), t_pos));
                ggml_build_forward_expand(gf, ggml_set_rows(ctx, vc, v_flat, t_pos));
                k_all = ggml_permute(ctx, ggml_view_3d(ctx, kc, hd, nk, n_past,
                                                       static_cast<size_t>(hd) * sizeof(ggml_fp16_t), kc->nb[1], 0),
                                     0, 2, 1, 3);
                v_all = ggml_permute(ctx, ggml_view_3d(ctx, vc, hd, nk, n_past,
                                                       static_cast<size_t>(hd) * sizeof(ggml_fp16_t), vc->nb[1], 0),
                                     0, 2, 1, 3);
            } else {
                ggml_tensor * k_slot = ggml_view_3d(ctx, kc, hd, n_tok, nk, kc->nb[1], kc->nb[2],
                                                    static_cast<size_t>(pos_start) * kc->nb[1]);
                ggml_tensor * v_slot = ggml_view_3d(ctx, vc, hd, n_tok, nk, vc->nb[1], vc->nb[2],
                                                    static_cast<size_t>(pos_start) * vc->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_permute(ctx, k, 0, 2, 1, 3), k_slot));
                ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_permute(ctx, v, 0, 2, 1, 3), v_slot));
                k_all = ggml_view_3d(ctx, kc, hd, n_past, nk, kc->nb[1], kc->nb[2], 0);
                v_all = ggml_view_3d(ctx, vc, hd, n_past, nk, vc->nb[1], vc->nb[2], 0);
            }

            ggml_tensor * qp = ggml_permute(ctx, q, 0, 2, 1, 3);
            ggml_tensor * ao = ggml_flash_attn_ext(ctx, qp, k_all, v_all, t_mask, scale, 0.0f, 0.0f);
            ao = ggml_reshape_2d(ctx, (use_fused && ggml_is_contiguous(ao)) ? ao : ggml_cont(ctx, ao), nh * hd, n_tok);
            x  = ggml_add(ctx, x, ggml_mul_mat(ctx, lw.o_w, ao));

            ggml_tensor * rn = rms_norm_w(ctx, x, lw.ln2_w, cfg.cp_rms_eps);
            ggml_tensor * ff = nullptr;
            if (lw.gate_up_w) {
                ggml_tensor * gu = ggml_mul_mat(ctx, lw.gate_up_w, rn);
                ff = ggml_swiglu(ctx, gu);
            } else {
                ggml_tensor * g = ggml_mul_mat(ctx, lw.gate_w, rn);
                ggml_tensor * u = ggml_mul_mat(ctx, lw.up_w, rn);
                ff = ggml_swiglu_split(ctx, g, u);
            }
            x = ggml_add(ctx, x, ggml_mul_mat(ctx, lw.down_w, ff));
        }

        ggml_tensor * last_x = (n_tok > 1)
            ? ggml_view_1d(ctx, x, cfg.cp_hidden, static_cast<size_t>(n_tok - 1) * x->nb[1])
            : ggml_reshape_1d(ctx, x, cfg.cp_hidden);
        ggml_tensor * last_h = rms_norm_w(ctx, last_x, cp_norm_w, cfg.cp_rms_eps);
        return ggml_mul_mat(ctx, cp_lm_heads[static_cast<size_t>(head_idx)], last_h);
    }

    // Build / cache the single-submit 15-step chained CodePredictor graph for top_k!
    bool init_cp_chain_graph(int top_k) {
        if (!use_cp_chain || cp_emb_gpu.size() < static_cast<size_t>(cfg.num_code_groups - 2)) return false;
        const int eff_k = (top_k > 0 && top_k < cfg.cp_vocab) ? top_k : 0;
        if (cp_chain.gf && cp_chain.top_k == eff_k) return true;
        free_cp_chain();

        const int n_heads_cp = cfg.num_code_groups - 1;
        const size_t max_nodes = 1024u + static_cast<size_t>(n_heads_cp) * (64u + static_cast<size_t>(cfg.cp_layers) * 48u);
        const size_t gmem_sz   = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        cp_chain.ctx = ggml_init({gmem_sz, nullptr, true});
        if (!cp_chain.ctx) return false;

        cp_chain.gf       = ggml_new_graph_custom(cp_chain.ctx, max_nodes, false);
        cp_chain.t_emb0   = ggml_new_tensor_2d(cp_chain.ctx, GGML_TYPE_F32, cfg.cp_hidden, 2);
        cp_chain.t_gumbel = ggml_new_tensor_2d(cp_chain.ctx, GGML_TYPE_F32, cfg.cp_vocab, n_heads_cp);
        ggml_set_input(cp_chain.t_emb0);
        ggml_set_input(cp_chain.t_gumbel);

        std::vector<ggml_tensor *> toks(static_cast<size_t>(n_heads_cp), nullptr);
        ggml_tensor * cur_x = cp_chain.t_emb0;
        for (int head_idx = 0; head_idx < n_heads_cp; ++head_idx) {
            ggml_tensor * logits = append_cp_step_ops(cp_chain.ctx, cp_chain.gf, cur_x, head_idx);
            ggml_tensor * l2d    = ggml_reshape_2d(cp_chain.ctx, logits, cfg.cp_vocab, 1);
            if (eff_k > 0) {
                ggml_tensor * tidx = ggml_top_k(cp_chain.ctx, l2d, eff_k);
                l2d = ggml_top_k_mask(cp_chain.ctx, l2d, tidx, nullptr, nullptr, nullptr);
            }
            ggml_tensor * gn = ggml_view_2d(cp_chain.ctx, cp_chain.t_gumbel, cfg.cp_vocab, 1,
                                            cp_chain.t_gumbel->nb[1],
                                            static_cast<size_t>(head_idx) * cp_chain.t_gumbel->nb[1]);
            ggml_tensor * tok = ggml_argmax(cp_chain.ctx, ggml_add(cp_chain.ctx, l2d, gn)); // [1] I32
            ggml_build_forward_expand(cp_chain.gf, tok);
            toks[static_cast<size_t>(head_idx)] = tok;
            if (head_idx < n_heads_cp - 1) {
                cur_x = ggml_get_rows(cp_chain.ctx, cp_emb_gpu[static_cast<size_t>(head_idx)], tok); // [cp_H, 1] F32
            }
        }
        // Balanced concat of all 15 sampled I32 tokens into one contiguous [15] output (60 bytes readback!)
        std::vector<ggml_tensor *> cur = toks;
        while (cur.size() > 1) {
            std::vector<ggml_tensor *> nxt;
            nxt.reserve((cur.size() + 1) / 2);
            for (size_t i = 0; i < cur.size(); i += 2) {
                if (i + 1 < cur.size()) {
                    nxt.push_back(ggml_concat(cp_chain.ctx, cur[i], cur[i + 1], 0));
                } else {
                    nxt.push_back(cur[i]);
                }
            }
            cur = std::move(nxt);
        }
        cp_chain.out_toks = cur[0];
        ggml_set_output(cp_chain.out_toks);
        ggml_build_forward_expand(cp_chain.gf, cp_chain.out_toks);

        cp_chain.allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!cp_chain.allocr || !ggml_gallocr_alloc_graph(cp_chain.allocr, cp_chain.gf)) {
            free_cp_chain();
            return false;
        }
        cp_chain.top_k = eff_k;
        return true;
    }

    // Run ALL 15 CodePredictor steps in ONE single Vulkan graph submission (14 fewer fence stalls/frame!)
    bool run_cp_chain(const float * emb0_2x_ch, float sub_temp, int sub_top_k, std::mt19937 & rng,
                      int32_t * out_15_codes) {
        if (!init_cp_chain_graph(sub_top_k)) return false;
        const int n_heads_cp = cfg.num_code_groups - 1;
        const size_t gn = static_cast<size_t>(cfg.cp_vocab) * static_cast<size_t>(n_heads_cp);
        cp_gumbel_buf.resize(gn);
        if (sub_temp > 1e-6f) {
            std::uniform_real_distribution<float> dist(1e-6f, 1.0f - 1e-6f);
            for (size_t i = 0; i < gn; ++i) {
                cp_gumbel_buf[i] = -sub_temp * std::log(-std::log(dist(rng)));
            }
        } else {
            std::fill(cp_gumbel_buf.begin(), cp_gumbel_buf.end(), 0.0f);
        }
        ggml_backend_tensor_set(cp_chain.t_emb0, emb0_2x_ch, 0,
                                static_cast<size_t>(cfg.cp_hidden) * 2u * sizeof(float));
        ggml_backend_tensor_set(cp_chain.t_gumbel, cp_gumbel_buf.data(), 0, gn * sizeof(float));
        if (ggml_backend_graph_compute(backend, cp_chain.gf) != GGML_STATUS_SUCCESS) {
            return false;
        }
        ggml_backend_tensor_get(cp_chain.out_toks, out_15_codes, 0,
                                static_cast<size_t>(n_heads_cp) * sizeof(int32_t));
        return true;
    }

    // Pre-build and statically allocate all 15 CodePredictor step graphs once at load time.
    // Constant t_pos / t_mask live in persistent cp_const_buf so ggml_gallocr never aliases them!
    bool init_cp_graphs() {
        free_cp_graphs();
        const int n_heads_cp = cfg.num_code_groups - 1;
        cp_graphs.resize(static_cast<size_t>(n_heads_cp));

        // Persistent buffer for constant pos + causal mask tensors across all 15 CP steps
        cp_const_ctx = ggml_init({ggml_tensor_overhead() * static_cast<size_t>(n_heads_cp + 4), nullptr, true});
        if (!cp_const_ctx) return false;
        cp_c_pos.assign(static_cast<size_t>(n_heads_cp), nullptr);
        cp_c_mask0 = ggml_new_tensor_2d(cp_const_ctx, GGML_TYPE_F16, 2, 2);
        for (int head_idx = 0; head_idx < n_heads_cp; ++head_idx) {
            const int n_tok = (head_idx == 0) ? 2 : 1;
            cp_c_pos[static_cast<size_t>(head_idx)] = ggml_new_tensor_1d(cp_const_ctx, GGML_TYPE_I32, n_tok);
        }
        cp_const_buf = ggml_backend_alloc_ctx_tensors(cp_const_ctx, backend);
        if (!cp_const_buf) { free_cp_graphs(); return false; }

        // Upload constant pos & mask once into persistent GPU buffer
        for (int head_idx = 0; head_idx < n_heads_cp; ++head_idx) {
            const int n_tok     = (head_idx == 0) ? 2 : 1;
            const int pos_start = (head_idx == 0) ? 0 : (head_idx + 1);
            int32_t pos[2] = {pos_start, pos_start + 1};
            ggml_backend_tensor_set(cp_c_pos[static_cast<size_t>(head_idx)], pos, 0,
                                    static_cast<size_t>(n_tok) * sizeof(int32_t));
        }
        {
            const ggml_fp16_t f16_z = ggml_fp32_to_fp16(0.0f);
            const ggml_fp16_t f16_n = ggml_fp32_to_fp16(-INFINITY);
            const ggml_fp16_t mask0[4] = {f16_z, f16_n, f16_z, f16_z};
            ggml_backend_tensor_set(cp_c_mask0, mask0, 0, sizeof(mask0));
        }

        for (int head_idx = 0; head_idx < n_heads_cp; ++head_idx) {
            auto & cg = cp_graphs[static_cast<size_t>(head_idx)];
            const int n_tok = (head_idx == 0) ? 2 : 1;
            cg.n_tok = n_tok;

            const size_t max_nodes = 512u + static_cast<size_t>(cfg.cp_layers) * 48u;
            const size_t gmem_sz   = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
            cg.ctx = ggml_init({gmem_sz, nullptr, true});
            if (!cg.ctx) { free_cp_graphs(); return false; }

            cg.gf     = ggml_new_graph_custom(cg.ctx, max_nodes, false);
            cg.t_emb  = ggml_new_tensor_2d(cg.ctx, GGML_TYPE_F32, cfg.cp_hidden, n_tok);
            ggml_set_input(cg.t_emb);
            cg.logits = append_cp_step_ops(cg.ctx, cg.gf, cg.t_emb, head_idx);
            ggml_set_output(cg.logits);
            ggml_build_forward_expand(cg.gf, cg.logits);

            cg.allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            if (!cg.allocr || !ggml_gallocr_alloc_graph(cg.allocr, cg.gf)) {
                free_cp_graphs();
                return false;
            }
        }
        // Pre-build default 15-step chained CP graph (top_k=50) on GPU so Turn #1 has 0 build stall!
        if (use_cp_chain && !cp_emb_gpu.empty()) {
            (void) init_cp_chain_graph(50);
        }
        return true;
    }

    // Run CodePredictor step using statically pre-built & pre-allocated graph (zero per-step alloc!)
    bool run_cp_step(const float * embeds_ch_x_ntok, int n_tok, int /*pos_start*/, int head_idx,
                     std::vector<float> & out_logits) {
        if (head_idx < 0 || static_cast<size_t>(head_idx) >= cp_graphs.size()) return false;
        auto & cg = cp_graphs[static_cast<size_t>(head_idx)];
        if (cg.n_tok != n_tok) return false;

        ggml_backend_tensor_set(cg.t_emb, embeds_ch_x_ntok, 0,
                                static_cast<size_t>(cfg.cp_hidden) * static_cast<size_t>(n_tok) * sizeof(float));
        if (ggml_backend_graph_compute(backend, cg.gf) != GGML_STATUS_SUCCESS) {
            return false;
        }
        out_logits.resize(static_cast<size_t>(cfg.cp_vocab));
        ggml_backend_tensor_get(cg.logits, out_logits.data(), 0, out_logits.size() * sizeof(float));
        return true;
    }
};

// -----------------------------------------------------------------------------
// Qwen3TtsModel public methods
// -----------------------------------------------------------------------------

Qwen3TtsModel::Qwen3TtsModel() : impl_(std::make_unique<Impl>()) {}
Qwen3TtsModel::~Qwen3TtsModel() = default;
bool Qwen3TtsModel::is_loaded() const noexcept { return impl_ && impl_->wbuf != nullptr && impl_->decoder.is_loaded(); }
const Qwen3TtsConfig & Qwen3TtsModel::config() const noexcept { return impl_->cfg; }
const std::string & Qwen3TtsModel::backend_name() const noexcept { return impl_->bname; }
const std::string & Qwen3TtsModel::decoder_backend_name() const noexcept {
    static const std::string kNone = "none";
    return (impl_ && impl_->decoder.is_loaded()) ? impl_->decoder.backend_name() : kNone;
}
void * Qwen3TtsModel::raw_backend() const noexcept { return impl_ ? impl_->backend : nullptr; }
size_t Qwen3TtsModel::weight_bytes() const noexcept {
    return impl_ ? (impl_->wbytes + impl_->decoder.weight_bytes()) : 0;
}
void Qwen3TtsModel::set_shared_allocr(void * shared) noexcept {
    if (impl_) {
        impl_->shared_allocr = static_cast<ggml_gallocr_t>(shared);
        if (impl_->decoder.is_loaded() && impl_->decoder.raw_backend() == impl_->backend) {
            impl_->decoder.set_shared_allocr(shared);
        }
    }
}
void Qwen3TtsModel::unload() { if (impl_) impl_->reset(); }

bool Qwen3TtsModel::is_qwen3_tts_gguf(const std::string & gguf_path) {
    gguf_init_params gp{/*no_alloc=*/true, nullptr};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!gctx) return false;
    const std::string arch = get_str_kv(gctx, "general.architecture", "");
    gguf_free(gctx);
    return arch == "qwen3_tts";
}

std::vector<std::string> Qwen3TtsModel::peek_speakers(const std::string & gguf_path) {
    gguf_init_params gp{/*no_alloc=*/true, nullptr};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!gctx) return {};
    const auto map = parse_json_int_map(get_str_kv(gctx, "qwen3_tts.speakers_json", "{}"));
    gguf_free(gctx);
    std::vector<std::string> out;
    out.reserve(map.size());
    for (const auto & kv : map) out.push_back(kv.first);
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<std::string> Qwen3TtsModel::list_speakers() const {
    std::vector<std::string> out;
    if (!impl_) return out;
    for (const auto & kv : impl_->cfg.speakers) out.push_back(kv.first);
    std::sort(out.begin(), out.end());
    return out;
}

std::string Qwen3TtsModel::normalize_language(const std::string & lang) {
    const std::string l = to_lower_ascii(lang);
    if (l.empty() || l == "auto") return "auto";
    if (l == "en" || l == "en-us" || l == "en-gb" || l == "english") return "english";
    if (l == "fr" || l == "fr-fr" || l == "french")                  return "french";
    if (l == "de" || l == "de-de" || l == "german")                  return "german";
    if (l == "es" || l == "es-es" || l == "spanish")                 return "spanish";
    if (l == "it" || l == "it-it" || l == "italian")                 return "italian";
    if (l == "pt" || l == "pt-br" || l == "pt-pt" || l == "portuguese") return "portuguese";
    if (l == "zh" || l == "zh-cn" || l == "chinese" || l == "mandarin") return "chinese";
    if (l == "ja" || l == "jp" || l == "japanese")                   return "japanese";
    if (l == "ko" || l == "kr" || l == "korean")                     return "korean";
    if (l == "ru" || l == "russian")                                 return "russian";
    return l;
}

bool Qwen3TtsModel::load(const std::string & talker_gguf,
                         const std::string & decoder_gguf,
                         Qwen3TtsLoadOptions opts,
                         std::string * err) {
    impl_->reset();
    impl_->talker_gguf_path = talker_gguf;
    impl_->backend = init_backend(opts, impl_->owns_backend, impl_->bname);
    if (!impl_->backend) {
        if (err) *err = "Qwen3TtsModel: failed to initialize backend";
        return false;
    }
    if (opts.shared_allocr) {
        impl_->shared_allocr = static_cast<ggml_gallocr_t>(opts.shared_allocr);
    } else {
        impl_->own_allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(impl_->backend));
    }

    ggml_context * meta_ctx = nullptr;
    gguf_init_params gp{/*no_alloc=*/true, &meta_ctx};
    gguf_context * gctx = gguf_init_from_file(talker_gguf.c_str(), gp);
    if (!gctx || !meta_ctx) {
        if (err) *err = "Qwen3TtsModel: failed to open talker GGUF: " + talker_gguf;
        if (gctx) gguf_free(gctx);
        if (meta_ctx) ggml_free(meta_ctx);
        impl_->reset();
        return false;
    }

    if (!impl_->tokenizer.load_from_gguf(gctx, err)) {
        gguf_free(gctx); ggml_free(meta_ctx); impl_->reset(); return false;
    }

    auto & c = impl_->cfg;
    c.model_size      = get_str_kv(gctx, "qwen3_tts.model_size", "1b7");
    c.model_type      = get_str_kv(gctx, "qwen3_tts.model_type", "custom_voice");
    c.quant           = get_str_kv(gctx, "qwen3_tts.quant", "q8_0");
    c.im_start_id     = static_cast<int32_t>(get_u32_kv(gctx, "qwen3_tts.im_start_id", 151644));
    c.im_end_id       = static_cast<int32_t>(get_u32_kv(gctx, "qwen3_tts.im_end_id", 151645));
    c.assistant_id    = static_cast<int32_t>(get_u32_kv(gctx, "qwen3_tts.assistant_id", 77091));
    c.tts_pad_id      = static_cast<int32_t>(get_u32_kv(gctx, "qwen3_tts.tts_pad_id", 151671));
    c.tts_bos_id      = static_cast<int32_t>(get_u32_kv(gctx, "qwen3_tts.tts_bos_id", 151672));
    c.tts_eos_id      = static_cast<int32_t>(get_u32_kv(gctx, "qwen3_tts.tts_eos_id", 151673));
    c.n_layers        = static_cast<int>(get_u32_kv(gctx, "qwen3_tts.talker.n_layers", 28));
    c.hidden_size     = static_cast<int>(get_u32_kv(gctx, "qwen3_tts.talker.hidden_size", 2048));
    c.inter_size      = static_cast<int>(get_u32_kv(gctx, "qwen3_tts.talker.intermediate_size", 6144));
    c.n_heads         = static_cast<int>(get_u32_kv(gctx, "qwen3_tts.talker.n_heads", 16));
    c.n_kv_heads      = static_cast<int>(get_u32_kv(gctx, "qwen3_tts.talker.n_kv_heads", 8));
    c.head_dim        = static_cast<int>(get_u32_kv(gctx, "qwen3_tts.talker.head_dim", 128));
    c.vocab_size      = static_cast<int>(get_u32_kv(gctx, "qwen3_tts.talker.vocab_size", 3072));
    c.text_vocab      = static_cast<int>(get_u32_kv(gctx, "qwen3_tts.talker.text_vocab_size", 151936));
    c.num_code_groups = static_cast<int>(get_u32_kv(gctx, "qwen3_tts.talker.num_code_groups", 16));
    c.rms_eps         = get_f32_kv(gctx, "qwen3_tts.talker.rms_norm_eps", 1e-6f);
    c.rope_theta      = get_f32_kv(gctx, "qwen3_tts.talker.rope_theta", 1000000.0f);
    c.codec_pad_id    = static_cast<int32_t>(get_u32_kv(gctx, "qwen3_tts.talker.codec_pad_id", 2148));
    c.codec_bos_id    = static_cast<int32_t>(get_u32_kv(gctx, "qwen3_tts.talker.codec_bos_id", 2149));
    c.codec_eos_id    = static_cast<int32_t>(get_u32_kv(gctx, "qwen3_tts.talker.codec_eos_id", 2150));
    c.codec_think_id  = static_cast<int32_t>(get_u32_kv(gctx, "qwen3_tts.talker.codec_think_id", 2154));
    c.codec_nothink_id   = static_cast<int32_t>(get_u32_kv(gctx, "qwen3_tts.talker.codec_nothink_id", 2155));
    c.codec_think_bos_id = static_cast<int32_t>(get_u32_kv(gctx, "qwen3_tts.talker.codec_think_bos_id", 2156));
    c.codec_think_eos_id = static_cast<int32_t>(get_u32_kv(gctx, "qwen3_tts.talker.codec_think_eos_id", 2157));

    c.cp_layers     = static_cast<int>(get_u32_kv(gctx, "qwen3_tts.cp.n_layers", 5));
    c.cp_hidden     = static_cast<int>(get_u32_kv(gctx, "qwen3_tts.cp.hidden_size", 1024));
    c.cp_inter      = static_cast<int>(get_u32_kv(gctx, "qwen3_tts.cp.intermediate_size", 3072));
    c.cp_heads      = static_cast<int>(get_u32_kv(gctx, "qwen3_tts.cp.n_heads", 16));
    c.cp_kv_heads   = static_cast<int>(get_u32_kv(gctx, "qwen3_tts.cp.n_kv_heads", 8));
    c.cp_head_dim   = static_cast<int>(get_u32_kv(gctx, "qwen3_tts.cp.head_dim", 128));
    c.cp_vocab      = static_cast<int>(get_u32_kv(gctx, "qwen3_tts.cp.vocab_size", 2048));
    c.cp_rms_eps    = get_f32_kv(gctx, "qwen3_tts.cp.rms_norm_eps", 1e-6f);
    c.cp_rope_theta = get_f32_kv(gctx, "qwen3_tts.cp.rope_theta", 1000000.0f);

    c.speakers         = parse_json_int_map(get_str_kv(gctx, "qwen3_tts.speakers_json", "{}"));
    c.speaker_dialects = parse_json_str_map(get_str_kv(gctx, "qwen3_tts.speaker_dialects_json", "{}"));
    c.languages        = parse_json_int_map(get_str_kv(gctx, "qwen3_tts.languages_json", "{}"));

    auto is_host_only = [](const std::string & nm) -> bool {
        if (nm == "tk.text_embedding.weight") return true;
        if (nm == "tk.codec_embedding.weight") return true;
        if (nm.rfind("tk.text_proj.", 0) == 0) return true;
        if (nm.rfind("cp.codec_embedding.", 0) == 0) return true;
        if (nm.rfind("cp.mtp_proj.", 0) == 0) return true;
        return false;
    };

    impl_->use_fused = true;
    if (const char * ev = std::getenv("GGML_ARIFI_QWEN3_FUSED")) {
        if (ev[0] == '0') impl_->use_fused = false;
    }
    impl_->use_cp_chain = !ggml_backend_is_cpu(impl_->backend);
    if (const char * ev = std::getenv("GGML_ARIFI_QWEN3_CP_CHAIN")) {
        if (ev[0] == '0') impl_->use_cp_chain = false;
        else if (ev[0] == '1') impl_->use_cp_chain = true;
    }

    // Identify zero-VRAM load-time fused weight groups (QKV & Gate+Up)
    struct FusedGroup {
        std::string              fused_name;
        std::vector<std::string> src_names;
        ggml_type                type = GGML_TYPE_F32;
        int64_t                  ne0  = 0;
        int64_t                  ne1  = 0;
    };
    std::vector<FusedGroup> fused_groups;
    std::unordered_map<std::string, bool> fused_skip;
    auto try_register_fused = [&](const std::string & fname, const std::vector<std::string> & srcs) {
        if (!impl_->use_fused) return;
        ggml_type t0 = GGML_TYPE_COUNT;
        int64_t ne0 = 0, ne1_sum = 0;
        for (const auto & s : srcs) {
            ggml_tensor * t = ggml_get_tensor(meta_ctx, s.c_str());
            if (!t) return;
            if (t0 == GGML_TYPE_COUNT) { t0 = t->type; ne0 = t->ne[0]; }
            else if (t->type != t0 || t->ne[0] != ne0) return;
            ne1_sum += t->ne[1];
        }
        for (const auto & s : srcs) fused_skip[s] = true;
        fused_groups.push_back({fname, srcs, t0, ne0, ne1_sum});
    };
    for (int l = 0; l < c.n_layers; ++l) {
        const std::string p = "tk.layers." + std::to_string(l) + ".";
        try_register_fused(p + "attn.qkv_proj.weight",
                           {p + "attn.q_proj.weight", p + "attn.k_proj.weight", p + "attn.v_proj.weight"});
        try_register_fused(p + "mlp.gate_up_proj.weight",
                           {p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"});
    }
    for (int l = 0; l < c.cp_layers; ++l) {
        const std::string p = "cp.layers." + std::to_string(l) + ".";
        try_register_fused(p + "attn.qkv_proj.weight",
                           {p + "attn.q_proj.weight", p + "attn.k_proj.weight", p + "attn.v_proj.weight"});
        try_register_fused(p + "mlp.gate_up_proj.weight",
                           {p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"});
    }

    const int64_t n_tensors = gguf_get_n_tensors(gctx);
    impl_->wctx = ggml_init({ggml_tensor_overhead() * (static_cast<size_t>(n_tensors) + fused_groups.size() + 16u), nullptr, true});
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        if (is_host_only(name) || fused_skip.count(name)) continue;
        ggml_tensor * src = ggml_get_tensor(meta_ctx, name);
        if (!src) continue;
        ggml_tensor * dst = ggml_dup_tensor(impl_->wctx, src);
        ggml_set_name(dst, name);
    }
    for (const auto & fg : fused_groups) {
        ggml_tensor * dst = ggml_new_tensor_2d(impl_->wctx, fg.type, fg.ne0, fg.ne1);
        ggml_set_name(dst, fg.fused_name.c_str());
    }

    impl_->wbuf = ggml_backend_alloc_ctx_tensors(impl_->wctx, impl_->backend);
    if (!impl_->wbuf) {
        if (err) *err = "Qwen3TtsModel: backend weight allocation failed";
        gguf_free(gctx); ggml_free(meta_ctx); impl_->reset(); return false;
    }
    impl_->wbytes = ggml_backend_buffer_get_size(impl_->wbuf);

    // Allocate persistent F16 KV caches on backend (flat [kv_dim, max_seq] when fused for SET_ROWS!)
    const size_t n_kv_tensors = static_cast<size_t>(c.n_layers + c.cp_layers) * 2u;
    impl_->kv_ctx = ggml_init({ggml_tensor_overhead() * (n_kv_tensors + 8u), nullptr, true});
    impl_->tk_k_cache.resize(static_cast<size_t>(c.n_layers));
    impl_->tk_v_cache.resize(static_cast<size_t>(c.n_layers));
    for (int l = 0; l < c.n_layers; ++l) {
        if (impl_->use_fused) {
            impl_->tk_k_cache[static_cast<size_t>(l)] = ggml_new_tensor_2d(impl_->kv_ctx, GGML_TYPE_F16, c.n_kv_heads * c.head_dim, Impl::kMaxTalkerSeq);
            impl_->tk_v_cache[static_cast<size_t>(l)] = ggml_new_tensor_2d(impl_->kv_ctx, GGML_TYPE_F16, c.n_kv_heads * c.head_dim, Impl::kMaxTalkerSeq);
        } else {
            impl_->tk_k_cache[static_cast<size_t>(l)] = ggml_new_tensor_3d(impl_->kv_ctx, GGML_TYPE_F16, c.head_dim, Impl::kMaxTalkerSeq, c.n_kv_heads);
            impl_->tk_v_cache[static_cast<size_t>(l)] = ggml_new_tensor_3d(impl_->kv_ctx, GGML_TYPE_F16, c.head_dim, Impl::kMaxTalkerSeq, c.n_kv_heads);
        }
    }
    impl_->cp_k_cache.resize(static_cast<size_t>(c.cp_layers));
    impl_->cp_v_cache.resize(static_cast<size_t>(c.cp_layers));
    for (int l = 0; l < c.cp_layers; ++l) {
        if (impl_->use_fused) {
            impl_->cp_k_cache[static_cast<size_t>(l)] = ggml_new_tensor_2d(impl_->kv_ctx, GGML_TYPE_F16, c.cp_kv_heads * c.cp_head_dim, Impl::kMaxCpSeq);
            impl_->cp_v_cache[static_cast<size_t>(l)] = ggml_new_tensor_2d(impl_->kv_ctx, GGML_TYPE_F16, c.cp_kv_heads * c.cp_head_dim, Impl::kMaxCpSeq);
        } else {
            impl_->cp_k_cache[static_cast<size_t>(l)] = ggml_new_tensor_3d(impl_->kv_ctx, GGML_TYPE_F16, c.cp_head_dim, Impl::kMaxCpSeq, c.cp_kv_heads);
            impl_->cp_v_cache[static_cast<size_t>(l)] = ggml_new_tensor_3d(impl_->kv_ctx, GGML_TYPE_F16, c.cp_head_dim, Impl::kMaxCpSeq, c.cp_kv_heads);
        }
    }
    impl_->kv_buf = ggml_backend_alloc_ctx_tensors(impl_->kv_ctx, impl_->backend);
    if (!impl_->kv_buf) {
        if (err) *err = "Qwen3TtsModel: KV cache allocation failed";
        gguf_free(gctx); ggml_free(meta_ctx); impl_->reset(); return false;
    }

    try {
        std::ifstream ifs(talker_gguf, std::ios::binary);
        if (!ifs) throw std::runtime_error("cannot reopen talker GGUF");
        const size_t data_off = gguf_get_data_offset(gctx);

        // Record file offset for lazy seek-read of text_embedding (0 MiB RAM/VRAM!)
        const int64_t te_id = gguf_find_tensor(gctx, "tk.text_embedding.weight");
        if (te_id < 0) throw std::runtime_error("missing tk.text_embedding.weight");
        ggml_tensor * te_t = ggml_get_tensor(meta_ctx, "tk.text_embedding.weight");
        impl_->text_emb_file_off  = data_off + gguf_get_tensor_offset(gctx, te_id);
        impl_->text_emb_type      = te_t->type;
        impl_->text_emb_row_bytes = ggml_row_size(te_t->type, te_t->ne[0]);

        impl_->tp_fc1_w = read_gguf_tensor_f32(ifs, data_off, gctx, meta_ctx, "tk.text_proj.fc1.weight");
        impl_->tp_fc1_b = read_gguf_tensor_f32(ifs, data_off, gctx, meta_ctx, "tk.text_proj.fc1.bias");
        impl_->tp_fc2_w = read_gguf_tensor_f32(ifs, data_off, gctx, meta_ctx, "tk.text_proj.fc2.weight");
        impl_->tp_fc2_b = read_gguf_tensor_f32(ifs, data_off, gctx, meta_ctx, "tk.text_proj.fc2.bias");

        impl_->talker_codec_emb = read_host_emb_f16(ifs, data_off, gctx, meta_ctx, "tk.codec_embedding.weight");
        impl_->cp_codec_embs.resize(static_cast<size_t>(c.num_code_groups - 1));
        for (int g = 0; g < c.num_code_groups - 1; ++g) {
            impl_->cp_codec_embs[static_cast<size_t>(g)] = read_host_emb_f16(
                ifs, data_off, gctx, meta_ctx,
                "cp.codec_embedding." + std::to_string(g) + ".weight");
        }
        if (gguf_find_tensor(gctx, "cp.mtp_proj.weight") >= 0) {
            impl_->cp_mtp_w = read_gguf_tensor_f32(ifs, data_off, gctx, meta_ctx, "cp.mtp_proj.weight");
            impl_->cp_mtp_b = read_gguf_tensor_f32(ifs, data_off, gctx, meta_ctx, "cp.mtp_proj.bias");
        }

        // Upload GPU tensors (unfused + zero-VRAM raw-byte concatenated fused groups)
        std::vector<uint8_t> staging;
        for (int64_t i = 0; i < n_tensors; ++i) {
            const char * name = gguf_get_tensor_name(gctx, i);
            ggml_tensor * dst = ggml_get_tensor(impl_->wctx, name);
            if (!dst) continue;
            const size_t off = data_off + gguf_get_tensor_offset(gctx, i);
            const size_t sz  = gguf_get_tensor_size(gctx, i);
            staging.resize(sz);
            ifs.seekg(static_cast<std::streamoff>(off));
            ifs.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(sz));
            ggml_backend_tensor_set(dst, staging.data(), 0, sz);
        }
        for (const auto & fg : fused_groups) {
            ggml_tensor * dst = ggml_get_tensor(impl_->wctx, fg.fused_name.c_str());
            if (!dst) continue;
            size_t dst_off = 0;
            for (const auto & sname : fg.src_names) {
                const int64_t tid = gguf_find_tensor(gctx, sname.c_str());
                if (tid < 0) throw std::runtime_error("Qwen3TtsModel: missing fused src " + sname);
                const size_t off = data_off + gguf_get_tensor_offset(gctx, tid);
                const size_t sz  = gguf_get_tensor_size(gctx, tid);
                staging.resize(sz);
                ifs.seekg(static_cast<std::streamoff>(off));
                ifs.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(sz));
                ggml_backend_tensor_set(dst, staging.data(), dst_off, sz);
                dst_off += sz;
            }
        }

        // Pre-project cp.codec_embedding[0..13] through cp_mtp_proj onto GPU (F16) for single-submit CP chain!
        // Runs the 14 x [2048 x 2048 -> 1024] projections right on impl_->backend (~15 ms vs 35 s scalar CPU!).
        if (impl_->use_cp_chain && c.num_code_groups >= 2) {
            const int n_emb_gpu = c.num_code_groups - 2; // 14 tables (feeds steps g=1..14)
            impl_->cp_emb_ctx = ggml_init({ggml_tensor_overhead() * static_cast<size_t>(n_emb_gpu + 4), nullptr, true});
            impl_->cp_emb_gpu.resize(static_cast<size_t>(n_emb_gpu), nullptr);
            for (int g = 0; g < n_emb_gpu; ++g) {
                impl_->cp_emb_gpu[static_cast<size_t>(g)] = ggml_new_tensor_2d(
                    impl_->cp_emb_ctx, GGML_TYPE_F16, c.cp_hidden, c.cp_vocab);
            }
            impl_->cp_emb_buf = ggml_backend_alloc_ctx_tensors(impl_->cp_emb_ctx, impl_->backend);
            if (impl_->cp_emb_buf) {
                if (impl_->cp_mtp_w.empty()) {
                    for (int g = 0; g < n_emb_gpu; ++g) {
                        const auto & src_emb = impl_->cp_codec_embs[static_cast<size_t>(g)];
                        ggml_backend_tensor_set(impl_->cp_emb_gpu[static_cast<size_t>(g)],
                                                src_emb.data.data(), 0,
                                                src_emb.data.size() * sizeof(ggml_fp16_t));
                    }
                } else {
                    const size_t pnodes = 16u + static_cast<size_t>(n_emb_gpu) * 6u;
                    ggml_context * pctx = ggml_init({ggml_tensor_overhead() * pnodes + ggml_graph_overhead_custom(pnodes, false), nullptr, true});
                    ggml_tensor * t_mw = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, c.hidden_size, c.cp_hidden);
                    ggml_tensor * t_mb = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, c.cp_hidden, 1);
                    ggml_tensor * t_in = ggml_new_tensor_2d(pctx, GGML_TYPE_F16, c.hidden_size, c.cp_vocab);
                    ggml_context * wtmp_ctx = ggml_init({ggml_tensor_overhead() * 8u, nullptr, true});
                    ggml_tensor * dev_mw = ggml_dup_tensor(wtmp_ctx, t_mw);
                    ggml_tensor * dev_mb = ggml_dup_tensor(wtmp_ctx, t_mb);
                    ggml_tensor * dev_in = ggml_dup_tensor(wtmp_ctx, t_in);
                    ggml_backend_buffer_t wtmp_buf = ggml_backend_alloc_ctx_tensors(wtmp_ctx, impl_->backend);
                    if (wtmp_buf) {
                        ggml_backend_tensor_set(dev_mw, impl_->cp_mtp_w.data(), 0, impl_->cp_mtp_w.size() * sizeof(float));
                        ggml_backend_tensor_set(dev_mb, impl_->cp_mtp_b.data(), 0, impl_->cp_mtp_b.size() * sizeof(float));
                        ggml_gallocr_t pallocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(impl_->backend));
                        bool proj_ok = (pallocr != nullptr);
                        for (int g = 0; g < n_emb_gpu && proj_ok; ++g) {
                            const auto & src_emb = impl_->cp_codec_embs[static_cast<size_t>(g)];
                            ggml_backend_tensor_set(dev_in, src_emb.data.data(), 0, src_emb.data.size() * sizeof(ggml_fp16_t));
                            ggml_context * sctx = ggml_init({ggml_tensor_overhead() * 16u + ggml_graph_overhead_custom(16, false), nullptr, true});
                            ggml_cgraph * sgf = ggml_new_graph_custom(sctx, 16, false);
                            ggml_tensor * out_f32 = ggml_add(sctx, ggml_mul_mat(sctx, dev_mw, dev_in), dev_mb);
                            ggml_build_forward_expand(sgf, ggml_cpy(sctx, out_f32, impl_->cp_emb_gpu[static_cast<size_t>(g)]));
                            if (!ggml_gallocr_alloc_graph(pallocr, sgf) ||
                                ggml_backend_graph_compute(impl_->backend, sgf) != GGML_STATUS_SUCCESS) {
                                proj_ok = false;
                            }
                            ggml_free(sctx);
                        }
                        if (pallocr) ggml_gallocr_free(pallocr);
                        ggml_backend_buffer_free(wtmp_buf);
                        if (!proj_ok) impl_->use_cp_chain = false;
                    } else {
                        impl_->use_cp_chain = false;
                    }
                    ggml_free(wtmp_ctx);
                    ggml_free(pctx);
                }
            } else {
                ggml_free(impl_->cp_emb_ctx);
                impl_->cp_emb_ctx = nullptr;
                impl_->cp_emb_gpu.clear();
                impl_->use_cp_chain = false;
            }
        }

        auto req = [&](const std::string & nm) -> ggml_tensor * {
            ggml_tensor * t = ggml_get_tensor(impl_->wctx, nm.c_str());
            if (!t) throw std::runtime_error("Qwen3TtsModel: missing tensor " + nm);
            return t;
        };
        auto opt = [&](const std::string & nm) -> ggml_tensor * {
            return ggml_get_tensor(impl_->wctx, nm.c_str());
        };

        impl_->tk_layers.resize(static_cast<size_t>(c.n_layers));
        for (int l = 0; l < c.n_layers; ++l) {
            const std::string p = "tk.layers." + std::to_string(l) + ".";
            auto & lw = impl_->tk_layers[static_cast<size_t>(l)];
            lw.ln1_w     = req(p + "in_ln.weight");
            lw.ln2_w     = req(p + "post_ln.weight");
            lw.qkv_w     = opt(p + "attn.qkv_proj.weight");
            if (!lw.qkv_w) {
                lw.q_w = req(p + "attn.q_proj.weight");
                lw.k_w = req(p + "attn.k_proj.weight");
                lw.v_w = req(p + "attn.v_proj.weight");
            }
            lw.o_w       = req(p + "attn.o_proj.weight");
            lw.q_norm_w  = req(p + "attn.q_norm.weight");
            lw.k_norm_w  = req(p + "attn.k_norm.weight");
            lw.gate_up_w = opt(p + "mlp.gate_up_proj.weight");
            if (!lw.gate_up_w) {
                lw.gate_w = req(p + "mlp.gate_proj.weight");
                lw.up_w   = req(p + "mlp.up_proj.weight");
            }
            lw.down_w    = req(p + "mlp.down_proj.weight");
        }
        impl_->tk_norm_w     = req("tk.norm.weight");
        impl_->tk_codec_head = req("tk.codec_head.weight");

        if (!impl_->tk_layers.empty()) {
            ggml_tensor * qt = impl_->tk_layers[0].qkv_w ? impl_->tk_layers[0].qkv_w : impl_->tk_layers[0].q_w;
            if (qt) c.quant = to_lower_ascii(ggml_type_name(qt->type));
        }
        impl_->cp_layers.resize(static_cast<size_t>(c.cp_layers));
        for (int l = 0; l < c.cp_layers; ++l) {
            const std::string p = "cp.layers." + std::to_string(l) + ".";
            auto & lw = impl_->cp_layers[static_cast<size_t>(l)];
            lw.ln1_w     = req(p + "in_ln.weight");
            lw.ln2_w     = req(p + "post_ln.weight");
            lw.qkv_w     = opt(p + "attn.qkv_proj.weight");
            if (!lw.qkv_w) {
                lw.q_w = req(p + "attn.q_proj.weight");
                lw.k_w = req(p + "attn.k_proj.weight");
                lw.v_w = req(p + "attn.v_proj.weight");
            }
            lw.o_w       = req(p + "attn.o_proj.weight");
            lw.q_norm_w  = req(p + "attn.q_norm.weight");
            lw.k_norm_w  = req(p + "attn.k_norm.weight");
            lw.gate_up_w = opt(p + "mlp.gate_up_proj.weight");
            if (!lw.gate_up_w) {
                lw.gate_w = req(p + "mlp.gate_proj.weight");
                lw.up_w   = req(p + "mlp.up_proj.weight");
            }
            lw.down_w    = req(p + "mlp.down_proj.weight");
        }
        impl_->cp_norm_w = req("cp.norm.weight");
        impl_->cp_lm_heads.resize(static_cast<size_t>(c.num_code_groups - 1));
        for (int g = 0; g < c.num_code_groups - 1; ++g) {
            impl_->cp_lm_heads[static_cast<size_t>(g)] =
                req("cp.lm_head." + std::to_string(g) + ".weight");
        }
    } catch (const std::exception & ex) {
        if (err) *err = ex.what();
        gguf_free(gctx); ggml_free(meta_ctx); impl_->reset(); return false;
    }

    gguf_free(gctx);
    ggml_free(meta_ctx);

    if (!impl_->init_cp_graphs()) {
        if (err) *err = "Qwen3TtsModel: failed to pre-allocate CodePredictor graphs";
        impl_->reset();
        return false;
    }

    // Load shared 12 Hz speech decoder (reusing backend & allocator unless decoder_force_cpu is set).
    Qwen3TtsLoadOptions dopts = opts;
    if (opts.decoder_force_cpu) {
        dopts.use_vulkan     = false;
        dopts.shared_backend = nullptr;
        dopts.shared_allocr  = nullptr;
    } else {
        dopts.shared_backend = impl_->backend;
        dopts.shared_allocr  = impl_->shared_allocr ? static_cast<void *>(impl_->shared_allocr)
                                                    : static_cast<void *>(impl_->own_allocr);
    }
    if (!impl_->decoder.load(decoder_gguf, dopts, err)) {
        impl_->reset();
        return false;
    }
    return true;
}

Qwen3TtsResult Qwen3TtsModel::synthesize(const std::string & text, const Qwen3TtsSynthOptions & opts) {
    return synthesize_stream(text, opts, StreamCallback{}, 0, 0, 25);
}

Qwen3TtsResult Qwen3TtsModel::synthesize_stream(const std::string &          text,
                                                const Qwen3TtsSynthOptions & opts,
                                                const StreamCallback &       on_chunk,
                                                int                          first_chunk_frames,
                                                int                          chunk_frames,
                                                int                          left_halo_frames) {
    Qwen3TtsResult res;
    if (!is_loaded() || text.empty()) return res;

    std::lock_guard<std::mutex> lk(impl_->mu);
    const auto t_start = std::chrono::steady_clock::now();
    const auto & c = impl_->cfg;
    const int H = c.hidden_size;

    // Resolve speaker & language
    std::string spk = to_lower_ascii(opts.speaker);
    int32_t spk_id = -1;
    if (!spk.empty()) {
        auto it = c.speakers.find(spk);
        if (it != c.speakers.end()) {
            spk_id = it->second;
        } else if (!c.speakers.empty()) {
            spk    = c.speakers.begin()->first;
            spk_id = c.speakers.begin()->second;
        }
    }
    std::string lang = normalize_language(opts.language);
    int32_t lang_id = -1;
    if (lang != "auto") {
        auto it = c.languages.find(lang);
        if (it != c.languages.end()) lang_id = it->second;
    }
    if ((lang == "chinese" || lang == "auto") && !spk.empty()) {
        auto dit = c.speaker_dialects.find(spk);
        if (dit != c.speaker_dialects.end() && !dit->second.empty()) {
            auto lit = c.languages.find(dit->second);
            if (lit != c.languages.end()) lang_id = lit->second;
        }
    }
    res.speaker  = spk;
    res.language = lang;

    // Build prefill input embeddings on host CPU via lazy seek-read of text_embedding!
    std::ifstream ifs(impl_->talker_gguf_path, std::ios::binary);
    if (!ifs) return res;

    std::vector<float> tts_pad_e(static_cast<size_t>(H));
    std::vector<float> tts_bos_e(static_cast<size_t>(H));
    std::vector<float> tts_eos_e(static_cast<size_t>(H));
    impl_->lookup_and_project_text(ifs, c.tts_pad_id, tts_pad_e.data());
    impl_->lookup_and_project_text(ifs, c.tts_bos_id, tts_bos_e.data());
    impl_->lookup_and_project_text(ifs, c.tts_eos_id, tts_eos_e.data());

    std::vector<float> codec_pad_e(static_cast<size_t>(H));
    std::vector<float> codec_bos_e(static_cast<size_t>(H));
    impl_->talker_codec_emb.copy_row_to(c.codec_pad_id, codec_pad_e.data());
    impl_->talker_codec_emb.copy_row_to(c.codec_bos_id, codec_bos_e.data());

    std::vector<float> prefill_embeds;
    auto push_vec = [&](const float * v) {
        prefill_embeds.insert(prefill_embeds.end(), v, v + H);
    };
    auto push_sum = [&](const float * a, const float * b) {
        const size_t base = prefill_embeds.size();
        prefill_embeds.resize(base + static_cast<size_t>(H));
        for (int i = 0; i < H; ++i) prefill_embeds[base + static_cast<size_t>(i)] = a[i] + b[i];
    };

    // 1. Optional natural-language instruct prefix (1.7B models)
    if (!opts.instruct.empty() && c.model_size != "0b6") {
        const std::string ins_str = "<|im_start|>user\n" + opts.instruct + "<|im_end|>\n";
        const auto ins_ids = impl_->tokenizer.encode(ins_str);
        std::vector<float> tmp(static_cast<size_t>(H));
        for (int32_t id : ins_ids) {
            impl_->lookup_and_project_text(ifs, id, tmp.data());
            push_vec(tmp.data());
        }
    }

    // 2. Assistant prompt tokenization (apply live PronunciationLexicon inline + whole-word respellings, strip Breeze stage cues)
    const auto pre_lex = PronunciationLexicon::preprocess_inline(text, /*for_phoneme_engine=*/false);
    const std::string no_breeze_cues = VoiceDirectives::strip_breeze_parenthetical_cues(pre_lex.text);
    const std::string spoken_text = PronunciationLexicon::global().apply_text_respellings(no_breeze_cues);
    const std::string asst_str = "<|im_start|>assistant\n" + spoken_text + "<|im_end|>\n<|im_start|>assistant\n";
    const auto input_ids = impl_->tokenizer.encode(asst_str);
    if (input_ids.size() < 9) return res;

    // 2a. Role prefix (first 3 tokens: <|im_start|>, assistant, \n)
    {
        std::vector<float> tmp(static_cast<size_t>(H));
        for (size_t i = 0; i < 3; ++i) {
            impl_->lookup_and_project_text(ifs, input_ids[i], tmp.data());
            push_vec(tmp.data());
        }
    }

    // 2b. Codec tag + speaker + pad prefill (aligned with tts_pad... + tts_bos)
    std::vector<int32_t> codec_pre;
    if (lang_id < 0) {
        codec_pre = {c.codec_nothink_id, c.codec_think_bos_id, c.codec_think_eos_id};
    } else {
        codec_pre = {c.codec_think_id, c.codec_think_bos_id, lang_id, c.codec_think_eos_id};
    }
    if (spk_id >= 0) codec_pre.push_back(spk_id);
    codec_pre.push_back(c.codec_pad_id);
    // Note: last element (codec_bos_id) is added next!
    {
        std::vector<float> ce(static_cast<size_t>(H));
        for (size_t i = 0; i < codec_pre.size(); ++i) {
            impl_->talker_codec_emb.copy_row_to(codec_pre[i], ce.data());
            const float * te = (i + 1 == codec_pre.size()) ? tts_bos_e.data() : tts_pad_e.data();
            push_sum(te, ce.data());
        }
    }

    // 2c. Text content tokens: input_ids[3 .. len - 5)
    const size_t text_end = input_ids.size() - 5u;
    std::vector<std::vector<float>> trailing_hiddens;
    if (opts.non_streaming_mode) {
        std::vector<float> te(static_cast<size_t>(H));
        for (size_t i = 3; i < text_end; ++i) {
            impl_->lookup_and_project_text(ifs, input_ids[i], te.data());
            push_sum(te.data(), codec_pad_e.data());
        }
        push_sum(tts_eos_e.data(), codec_pad_e.data());
        push_sum(tts_pad_e.data(), codec_bos_e.data());
    } else {
        std::vector<float> te(static_cast<size_t>(H));
        impl_->lookup_and_project_text(ifs, input_ids[3], te.data());
        push_sum(te.data(), codec_bos_e.data());
        for (size_t i = 4; i < text_end; ++i) {
            std::vector<float> tvec(static_cast<size_t>(H));
            impl_->lookup_and_project_text(ifs, input_ids[i], tvec.data());
            trailing_hiddens.push_back(std::move(tvec));
        }
        trailing_hiddens.push_back(tts_eos_e);
    }
    ifs.close();

    const int n_prefill = static_cast<int>(prefill_embeds.size()) / H;
    const int max_steps = std::min(opts.max_new_tokens, Impl::kMaxTalkerSeq - n_prefill - 2);
    if (max_steps <= 0) return res;

    // 3. Talker Prefill
    const auto tp0 = std::chrono::steady_clock::now();
    std::vector<float> past_hidden, logits;
    if (!impl_->run_talker_step(prefill_embeds.data(), n_prefill, 0, past_hidden, logits)) {
        return res;
    }
    const auto tp1 = std::chrono::steady_clock::now();
    res.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

    std::mt19937 rng(opts.seed);
    std::vector<int32_t> generated_codes; // frame-major [n_frames * 16]
    std::vector<int32_t> c0_history;
    generated_codes.reserve(static_cast<size_t>(max_steps) * static_cast<size_t>(c.num_code_groups));
    int  emitted_frames = 0;
    bool aborted        = false;
    const bool use_stateful_dec = static_cast<bool>(on_chunk) && first_chunk_frames > 0 &&
                                  impl_->decoder.stateful_streaming_enabled();
    if (use_stateful_dec) {
        if (!impl_->dec_stream || !impl_->dec_stream->is_valid()) {
            impl_->dec_stream = impl_->decoder.create_stream();
        }
        if (impl_->dec_stream) impl_->dec_stream->reset();
    }

    int cur_pos = n_prefill;
    std::vector<float> cp_in_2(static_cast<size_t>(c.cp_hidden) * 2u);
    std::vector<float> cp_in_1(static_cast<size_t>(c.cp_hidden));
    std::vector<float> c0_emb(static_cast<size_t>(H));
    std::vector<float> next_emb(static_cast<size_t>(H));
    std::vector<float> sub_logits;

    for (int step = 0; step < max_steps; ++step) {
        // Suppress special codec tokens [vocab_size - 1024 .. vocab_size) except codec_eos_id
        for (int v = c.vocab_size - 1024; v < c.vocab_size; ++v) {
            if (v != c.codec_eos_id) logits[static_cast<size_t>(v)] = -INFINITY;
        }
        const int min_eos_step = std::max(
            opts.min_new_tokens,
            opts.non_streaming_mode ? 0 : static_cast<int>(trailing_hiddens.size()));
        if (step < min_eos_step) {
            logits[static_cast<size_t>(c.codec_eos_id)] = -INFINITY;
        }
        // Repetition penalty on codebook-0 history
        if (opts.repetition_penalty > 1.0f) {
            for (int32_t prev : c0_history) {
                float & lv = logits[static_cast<size_t>(prev)];
                if (std::isfinite(lv)) {
                    lv = (lv > 0.0f) ? (lv / opts.repetition_penalty) : (lv * opts.repetition_penalty);
                }
            }
        }

        const int32_t c0 = sample_token(logits, opts.temperature, opts.top_k, opts.top_p, rng);
        if (c0 == c.codec_eos_id) break;
        c0_history.push_back(c0);

        // CodePredictor: predict residual codebooks 1..15
        const auto tcp0 = std::chrono::steady_clock::now();
        impl_->talker_codec_emb.copy_row_to(c0, c0_emb.data());
        impl_->project_to_cp(past_hidden.data(), cp_in_2.data());
        impl_->project_to_cp(c0_emb.data(), cp_in_2.data() + c.cp_hidden);

        std::array<int32_t, 16> frame_codes{};
        frame_codes[0] = c0;
        std::memcpy(next_emb.data(), c0_emb.data(), static_cast<size_t>(H) * sizeof(float));

        const bool can_chain_cp = impl_->use_cp_chain && !impl_->cp_emb_gpu.empty() &&
            (opts.sub_temperature <= 1e-6f || opts.sub_top_p >= 0.999f);
        if (can_chain_cp && impl_->run_cp_chain(cp_in_2.data(), opts.sub_temperature, opts.sub_top_k, rng, frame_codes.data() + 1)) {
            for (int g = 0; g < c.num_code_groups - 1; ++g) {
                impl_->cp_codec_embs[static_cast<size_t>(g)].add_row_to(
                    frame_codes[static_cast<size_t>(g + 1)], next_emb.data());
            }
        } else {
            if (!impl_->run_cp_step(cp_in_2.data(), 2, 0, 0, sub_logits)) break;
            int32_t cg = sample_token(sub_logits, opts.sub_temperature, opts.sub_top_k, opts.sub_top_p, rng);
            frame_codes[1] = cg;

            std::vector<float> tmp_g(static_cast<size_t>(H));
            for (int g = 1; g < c.num_code_groups - 1; ++g) {
                impl_->cp_codec_embs[static_cast<size_t>(g - 1)].copy_row_to(cg, tmp_g.data());
                for (int i = 0; i < H; ++i) next_emb[static_cast<size_t>(i)] += tmp_g[static_cast<size_t>(i)];

                impl_->project_to_cp(tmp_g.data(), cp_in_1.data());
                if (!impl_->run_cp_step(cp_in_1.data(), 1, g + 1, g, sub_logits)) break;
                cg = sample_token(sub_logits, opts.sub_temperature, opts.sub_top_k, opts.sub_top_p, rng);
                frame_codes[static_cast<size_t>(g + 1)] = cg;
            }
            // Add final codebook 15 embedding into next_emb!
            impl_->cp_codec_embs[static_cast<size_t>(c.num_code_groups - 2)].add_row_to(
                frame_codes[static_cast<size_t>(c.num_code_groups - 1)], next_emb.data());
        }
        const auto tcp1 = std::chrono::steady_clock::now();
        res.cp_ms += std::chrono::duration<double, std::milli>(tcp1 - tcp0).count();

        generated_codes.insert(generated_codes.end(), frame_codes.begin(), frame_codes.end());

        // Causal streaming chunk emit (sub-second TTFA!)
        const bool streaming_mode = static_cast<bool>(on_chunk) && first_chunk_frames > 0;
        if (streaming_mode) {
            const int cur_total = static_cast<int>(generated_codes.size()) / c.num_code_groups;
            const int pending   = cur_total - emitted_frames;
            const int target    = (emitted_frames == 0) ? first_chunk_frames : std::max(1, chunk_frames);
            if (pending >= target) {
                double dms = 0.0;
                std::vector<float> pcm_chunk = (use_stateful_dec && impl_->dec_stream && impl_->dec_stream->is_valid())
                    ? impl_->decoder.decode_stream(
                          *impl_->dec_stream,
                          generated_codes.data() + static_cast<size_t>(emitted_frames) * static_cast<size_t>(c.num_code_groups),
                          pending, &dms)
                    : impl_->decoder.decode_window(
                          generated_codes.data(), cur_total, emitted_frames, pending, left_halo_frames, &dms);
                res.decode_ms += dms;
                emitted_frames = cur_total;
                if (!pcm_chunk.empty()) {
                    if (res.ttfa_ms <= 0.0) {
                        res.ttfa_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_start).count();
                    }
                    res.audio.insert(res.audio.end(), pcm_chunk.begin(), pcm_chunk.end());
                    if (!on_chunk(pcm_chunk, false)) {
                        aborted = true;
                        break;
                    }
                }
            }
        }

        // Add trailing text embedding (or tts_pad_embed) for next Talker step
        const float * trail = (static_cast<size_t>(step) < trailing_hiddens.size())
            ? trailing_hiddens[static_cast<size_t>(step)].data()
            : tts_pad_e.data();
        for (int i = 0; i < H; ++i) next_emb[static_cast<size_t>(i)] += trail[i];

        const auto ttk0 = std::chrono::steady_clock::now();
        if (!impl_->run_talker_step(next_emb.data(), 1, cur_pos, past_hidden, logits)) break;
        const auto ttk1 = std::chrono::steady_clock::now();
        res.talker_ms += std::chrono::duration<double, std::milli>(ttk1 - ttk0).count();
        ++cur_pos;
    }

    res.n_frames = static_cast<int>(generated_codes.size()) / c.num_code_groups;
    const bool streaming_mode = static_cast<bool>(on_chunk) && first_chunk_frames > 0;
    if (streaming_mode) {
        if (!aborted) {
            const int rem = res.n_frames - emitted_frames;
            std::vector<float> tail;
            if (rem > 0) {
                double dms = 0.0;
                tail = (use_stateful_dec && impl_->dec_stream && impl_->dec_stream->is_valid())
                    ? impl_->decoder.decode_stream(
                          *impl_->dec_stream,
                          generated_codes.data() + static_cast<size_t>(emitted_frames) * static_cast<size_t>(c.num_code_groups),
                          rem, &dms)
                    : impl_->decoder.decode_window(
                          generated_codes.data(), res.n_frames, emitted_frames, rem, left_halo_frames, &dms);
                res.decode_ms += dms;
                if (!tail.empty()) {
                    if (res.ttfa_ms <= 0.0) {
                        res.ttfa_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_start).count();
                    }
                    res.audio.insert(res.audio.end(), tail.begin(), tail.end());
                }
            }
            (void) on_chunk(tail, true);
        }
    } else if (res.n_frames > 0) {
        res.audio = impl_->decoder.decode(generated_codes.data(), res.n_frames, &res.decode_ms);
        if (opts.studio_fx && !res.audio.empty()) {
            dsp::StudioFxChain fx;
            fx.process_inplace(res.audio);
        }
        res.ttfa_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_start).count();
    }

    const auto t_end = std::chrono::steady_clock::now();
    res.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return res;
}

Qwen3TtsResult Qwen3TtsModel::synthesize_text_stream(Qwen3TtsTextFeed &           feed,
                                                     const Qwen3TtsSynthOptions & opts,
                                                     const StreamCallback &       on_chunk,
                                                     int                          first_chunk_frames,
                                                     int                          chunk_frames,
                                                     int                          left_halo_frames,
                                                     int                          min_start_tokens,
                                                     int                          wait_token_ms) {
    Qwen3TtsResult res;
    if (!is_loaded()) return res;

    std::lock_guard<std::mutex> lk(impl_->mu);
    const auto t_start = std::chrono::steady_clock::now();
    const auto & c = impl_->cfg;
    const int H = c.hidden_size;

    // Resolve speaker & language
    std::string spk = to_lower_ascii(opts.speaker);
    int32_t spk_id = -1;
    if (!spk.empty()) {
        auto it = c.speakers.find(spk);
        if (it != c.speakers.end()) {
            spk_id = it->second;
        } else if (!c.speakers.empty()) {
            spk    = c.speakers.begin()->first;
            spk_id = c.speakers.begin()->second;
        }
    }
    std::string lang = normalize_language(opts.language);
    int32_t lang_id = -1;
    if (lang != "auto") {
        auto it = c.languages.find(lang);
        if (it != c.languages.end()) lang_id = it->second;
    }
    if ((lang == "chinese" || lang == "auto") && !spk.empty()) {
        auto dit = c.speaker_dialects.find(spk);
        if (dit != c.speaker_dialects.end() && !dit->second.empty()) {
            auto lit = c.languages.find(dit->second);
            if (lit != c.languages.end()) lang_id = lit->second;
        }
    }
    res.speaker  = spk;
    res.language = lang;

    std::ifstream ifs(impl_->talker_gguf_path, std::ios::binary);
    if (!ifs) return res;

    // Precompute constant prompt embeddings while waiting for initial text tokens!
    std::vector<float> tts_pad_e(static_cast<size_t>(H));
    std::vector<float> tts_bos_e(static_cast<size_t>(H));
    std::vector<float> tts_eos_e(static_cast<size_t>(H));
    impl_->lookup_and_project_text(ifs, c.tts_pad_id, tts_pad_e.data());
    impl_->lookup_and_project_text(ifs, c.tts_bos_id, tts_bos_e.data());
    impl_->lookup_and_project_text(ifs, c.tts_eos_id, tts_eos_e.data());

    std::vector<float> codec_pad_e(static_cast<size_t>(H));
    std::vector<float> codec_bos_e(static_cast<size_t>(H));
    impl_->talker_codec_emb.copy_row_to(c.codec_pad_id, codec_pad_e.data());
    impl_->talker_codec_emb.copy_row_to(c.codec_bos_id, codec_bos_e.data());

    std::vector<float> prefill_embeds;
    auto push_vec = [&](const float * v) {
        prefill_embeds.insert(prefill_embeds.end(), v, v + H);
    };
    auto push_sum = [&](const float * a, const float * b) {
        const size_t base = prefill_embeds.size();
        prefill_embeds.resize(base + static_cast<size_t>(H));
        for (int i = 0; i < H; ++i) prefill_embeds[base + static_cast<size_t>(i)] = a[i] + b[i];
    };

    // 1. Optional natural-language instruct prefix (1.7B models)
    if (!opts.instruct.empty() && c.model_size != "0b6") {
        const std::string ins_str = "<|im_start|>user\n" + opts.instruct + "<|im_end|>\n";
        const auto ins_ids = impl_->tokenizer.encode(ins_str);
        std::vector<float> tmp(static_cast<size_t>(H));
        for (int32_t id : ins_ids) {
            impl_->lookup_and_project_text(ifs, id, tmp.data());
            push_vec(tmp.data());
        }
    }

    // 2a. Role prefix (<|im_start|>, assistant, \n)
    {
        const auto role_ids = impl_->tokenizer.encode("<|im_start|>assistant\n");
        std::vector<float> tmp(static_cast<size_t>(H));
        for (size_t i = 0; i < std::min<size_t>(3, role_ids.size()); ++i) {
            impl_->lookup_and_project_text(ifs, role_ids[i], tmp.data());
            push_vec(tmp.data());
        }
    }

    // 2b. Codec tag + speaker + pad prefill (aligned with tts_pad... + tts_bos)
    std::vector<int32_t> codec_pre;
    if (lang_id < 0) {
        codec_pre = {c.codec_nothink_id, c.codec_think_bos_id, c.codec_think_eos_id};
    } else {
        codec_pre = {c.codec_think_id, c.codec_think_bos_id, lang_id, c.codec_think_eos_id};
    }
    if (spk_id >= 0) codec_pre.push_back(spk_id);
    codec_pre.push_back(c.codec_pad_id);
    {
        std::vector<float> ce(static_cast<size_t>(H));
        for (size_t i = 0; i < codec_pre.size(); ++i) {
            impl_->talker_codec_emb.copy_row_to(codec_pre[i], ce.data());
            const float * te = (i + 1 == codec_pre.size()) ? tts_bos_e.data() : tts_pad_e.data();
            push_sum(te, ce.data());
        }
    }

    // Helper: drain BPE-safe text segments from `feed` into `tok_q`, stripping leading whitespace before token 0.
    std::deque<int32_t> tok_q;
    bool first_seg_seen = false;
    auto drain_feed = [&](int timeout_ms) {
        std::vector<std::string> segs;
        (void) feed.pop_ready(segs, timeout_ms);
        for (auto & seg : segs) {
            if (!first_seg_seen) {
                size_t p = 0;
                while (p < seg.size() && (seg[p] == ' ' || seg[p] == '\t' || seg[p] == '\n' || seg[p] == '\r')) ++p;
                if (p >= seg.size()) continue;
                if (p > 0) seg.erase(0, p);
                first_seg_seen = true;
            }
            const auto ids = impl_->tokenizer.encode(seg);
            for (int32_t id : ids) tok_q.push_back(id);
        }
    };

    // Wait for initial min_start_tokens (or finish/cancel) before Talker prefill.
    const int need_init = std::max(1, min_start_tokens);
    while (static_cast<int>(tok_q.size()) < need_init && !feed.is_finished() && !feed.is_cancelled()) {
        drain_feed(50);
    }
    drain_feed(0);
    if (feed.is_cancelled() || tok_q.empty()) {
        ifs.close();
        return res;
    }

    // 2c. First text token + codec_bos (non_streaming_mode=false streaming layout!)
    {
        const int32_t tok0 = tok_q.front();
        tok_q.pop_front();
        std::vector<float> te(static_cast<size_t>(H));
        impl_->lookup_and_project_text(ifs, tok0, te.data());
        push_sum(te.data(), codec_bos_e.data());
    }

    const int n_prefill = static_cast<int>(prefill_embeds.size()) / H;
    const int max_steps = std::min(opts.max_new_tokens, Impl::kMaxTalkerSeq - n_prefill - 2);
    if (max_steps <= 0) {
        ifs.close();
        return res;
    }

    // 3. Talker Prefill
    const auto tp0 = std::chrono::steady_clock::now();
    std::vector<float> past_hidden, logits;
    if (!impl_->run_talker_step(prefill_embeds.data(), n_prefill, 0, past_hidden, logits)) {
        ifs.close();
        return res;
    }
    const auto tp1 = std::chrono::steady_clock::now();
    res.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

    std::mt19937 rng(opts.seed);
    std::vector<int32_t> generated_codes;
    std::vector<int32_t> c0_history;
    generated_codes.reserve(static_cast<size_t>(max_steps) * static_cast<size_t>(c.num_code_groups));
    int  emitted_frames = 0;
    bool aborted        = false;
    const bool use_stateful_dec = static_cast<bool>(on_chunk) && first_chunk_frames > 0 &&
                                  impl_->decoder.stateful_streaming_enabled();
    if (use_stateful_dec) {
        if (!impl_->dec_stream || !impl_->dec_stream->is_valid()) {
            impl_->dec_stream = impl_->decoder.create_stream();
        }
        if (impl_->dec_stream) impl_->dec_stream->reset();
    }
    bool tts_eos_fed    = false;

    int cur_pos = n_prefill;
    std::vector<float> cp_in_2(static_cast<size_t>(c.cp_hidden) * 2u);
    std::vector<float> cp_in_1(static_cast<size_t>(c.cp_hidden));
    std::vector<float> c0_emb(static_cast<size_t>(H));
    std::vector<float> next_emb(static_cast<size_t>(H));
    std::vector<float> tok_emb(static_cast<size_t>(H));
    std::vector<float> sub_logits;

    for (int step = 0; step < max_steps; ++step) {
        if (feed.is_cancelled()) {
            aborted = true;
            break;
        }
        for (int v = c.vocab_size - 1024; v < c.vocab_size; ++v) {
            if (v != c.codec_eos_id) logits[static_cast<size_t>(v)] = -INFINITY;
        }
        // Never allow codec_eos before the text feed finishes AND tts_eos has been consumed!
        if (step < opts.min_new_tokens || !tts_eos_fed) {
            logits[static_cast<size_t>(c.codec_eos_id)] = -INFINITY;
        }
        if (opts.repetition_penalty > 1.0f) {
            for (int32_t prev : c0_history) {
                float & lv = logits[static_cast<size_t>(prev)];
                if (std::isfinite(lv)) {
                    lv = (lv > 0.0f) ? (lv / opts.repetition_penalty) : (lv * opts.repetition_penalty);
                }
            }
        }

        const int32_t c0 = sample_token(logits, opts.temperature, opts.top_k, opts.top_p, rng);
        if (c0 == c.codec_eos_id) break;
        c0_history.push_back(c0);

        // CodePredictor: predict residual codebooks 1..15
        const auto tcp0 = std::chrono::steady_clock::now();
        impl_->talker_codec_emb.copy_row_to(c0, c0_emb.data());
        impl_->project_to_cp(past_hidden.data(), cp_in_2.data());
        impl_->project_to_cp(c0_emb.data(), cp_in_2.data() + c.cp_hidden);

        std::array<int32_t, 16> frame_codes{};
        frame_codes[0] = c0;
        std::memcpy(next_emb.data(), c0_emb.data(), static_cast<size_t>(H) * sizeof(float));

        const bool can_chain_cp = impl_->use_cp_chain && !impl_->cp_emb_gpu.empty() &&
            (opts.sub_temperature <= 1e-6f || opts.sub_top_p >= 0.999f);
        if (can_chain_cp && impl_->run_cp_chain(cp_in_2.data(), opts.sub_temperature, opts.sub_top_k, rng, frame_codes.data() + 1)) {
            for (int g = 0; g < c.num_code_groups - 1; ++g) {
                impl_->cp_codec_embs[static_cast<size_t>(g)].add_row_to(
                    frame_codes[static_cast<size_t>(g + 1)], next_emb.data());
            }
        } else {
            if (!impl_->run_cp_step(cp_in_2.data(), 2, 0, 0, sub_logits)) break;
            int32_t cg = sample_token(sub_logits, opts.sub_temperature, opts.sub_top_k, opts.sub_top_p, rng);
            frame_codes[1] = cg;

            std::vector<float> tmp_g(static_cast<size_t>(H));
            for (int g = 1; g < c.num_code_groups - 1; ++g) {
                impl_->cp_codec_embs[static_cast<size_t>(g - 1)].copy_row_to(cg, tmp_g.data());
                for (int i = 0; i < H; ++i) next_emb[static_cast<size_t>(i)] += tmp_g[static_cast<size_t>(i)];

                impl_->project_to_cp(tmp_g.data(), cp_in_1.data());
                if (!impl_->run_cp_step(cp_in_1.data(), 1, g + 1, g, sub_logits)) break;
                cg = sample_token(sub_logits, opts.sub_temperature, opts.sub_top_k, opts.sub_top_p, rng);
                frame_codes[static_cast<size_t>(g + 1)] = cg;
            }
            impl_->cp_codec_embs[static_cast<size_t>(c.num_code_groups - 2)].add_row_to(
                frame_codes[static_cast<size_t>(c.num_code_groups - 1)], next_emb.data());
        }
        const auto tcp1 = std::chrono::steady_clock::now();
        res.cp_ms += std::chrono::duration<double, std::milli>(tcp1 - tcp0).count();

        generated_codes.insert(generated_codes.end(), frame_codes.begin(), frame_codes.end());

        // Causal streaming chunk emit
        const bool streaming_mode = static_cast<bool>(on_chunk) && first_chunk_frames > 0;
        if (streaming_mode) {
            const int cur_total = static_cast<int>(generated_codes.size()) / c.num_code_groups;
            const int pending   = cur_total - emitted_frames;
            const int target    = (emitted_frames == 0) ? first_chunk_frames : std::max(1, chunk_frames);
            if (pending >= target) {
                double dms = 0.0;
                std::vector<float> pcm_chunk = (use_stateful_dec && impl_->dec_stream && impl_->dec_stream->is_valid())
                    ? impl_->decoder.decode_stream(
                          *impl_->dec_stream,
                          generated_codes.data() + static_cast<size_t>(emitted_frames) * static_cast<size_t>(c.num_code_groups),
                          pending, &dms)
                    : impl_->decoder.decode_window(
                          generated_codes.data(), cur_total, emitted_frames, pending, left_halo_frames, &dms);
                res.decode_ms += dms;
                emitted_frames = cur_total;
                if (!pcm_chunk.empty()) {
                    if (res.ttfa_ms <= 0.0) {
                        res.ttfa_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_start).count();
                    }
                    res.audio.insert(res.audio.end(), pcm_chunk.begin(), pcm_chunk.end());
                    if (!on_chunk(pcm_chunk, false)) {
                        aborted = true;
                        break;
                    }
                }
            }
        }

        // Pull next live text token (brief bounded wait if LLM is mid-word, else feed tts_pad / tts_eos)
        if (tok_q.empty() && !tts_eos_fed) {
            drain_feed(feed.is_finished() ? 0 : std::max(0, wait_token_ms));
        }
        const float * trail = tts_pad_e.data();
        if (!tok_q.empty()) {
            const int32_t next_tok = tok_q.front();
            tok_q.pop_front();
            impl_->lookup_and_project_text(ifs, next_tok, tok_emb.data());
            trail = tok_emb.data();
        } else if (!tts_eos_fed && feed.is_finished()) {
            trail       = tts_eos_e.data();
            tts_eos_fed = true;
        }
        for (int i = 0; i < H; ++i) next_emb[static_cast<size_t>(i)] += trail[i];

        const auto ttk0 = std::chrono::steady_clock::now();
        if (!impl_->run_talker_step(next_emb.data(), 1, cur_pos, past_hidden, logits)) break;
        const auto ttk1 = std::chrono::steady_clock::now();
        res.talker_ms += std::chrono::duration<double, std::milli>(ttk1 - ttk0).count();
        ++cur_pos;
    }

    ifs.close();
    res.n_frames = static_cast<int>(generated_codes.size()) / c.num_code_groups;
    const bool streaming_mode = static_cast<bool>(on_chunk) && first_chunk_frames > 0;
    if (streaming_mode) {
        if (!aborted) {
            const int rem = res.n_frames - emitted_frames;
            std::vector<float> tail;
            if (rem > 0) {
                double dms = 0.0;
                tail = (use_stateful_dec && impl_->dec_stream && impl_->dec_stream->is_valid())
                    ? impl_->decoder.decode_stream(
                          *impl_->dec_stream,
                          generated_codes.data() + static_cast<size_t>(emitted_frames) * static_cast<size_t>(c.num_code_groups),
                          rem, &dms)
                    : impl_->decoder.decode_window(
                          generated_codes.data(), res.n_frames, emitted_frames, rem, left_halo_frames, &dms);
                res.decode_ms += dms;
                if (!tail.empty()) {
                    if (res.ttfa_ms <= 0.0) {
                        res.ttfa_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_start).count();
                    }
                    res.audio.insert(res.audio.end(), tail.begin(), tail.end());
                }
            }
            (void) on_chunk(tail, true);
        }
    } else if (res.n_frames > 0) {
        res.audio = impl_->decoder.decode(generated_codes.data(), res.n_frames, &res.decode_ms);
        if (opts.studio_fx && !res.audio.empty()) {
            dsp::StudioFxChain fx;
            fx.process_inplace(res.audio);
        }
        res.ttfa_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_start).count();
    }

    const auto t_end = std::chrono::steady_clock::now();
    res.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return res;
}

} // namespace llama_voice
