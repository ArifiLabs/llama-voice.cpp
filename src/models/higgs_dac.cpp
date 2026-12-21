#include "llama_voice/cpu_vocoder_ops.hpp"
#include "llama_voice/higgs_dac.hpp"
#include "llama_voice/reverb_tts.hpp"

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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace llama_voice {

namespace {

struct SnakeWeights {
    ggml_tensor * alpha     = nullptr; // [C]
    ggml_tensor * inv_alpha = nullptr; // [C]
};

struct ResUnitWeights {
    SnakeWeights  snake1;
    ggml_tensor * conv1_w = nullptr; // [7, C, C]
    ggml_tensor * conv1_b = nullptr; // [C]
    SnakeWeights  snake2;
    ggml_tensor * conv2_w = nullptr; // [C, C]
    ggml_tensor * conv2_b = nullptr; // [C]
};

struct DecoderBlockWeights {
    SnakeWeights                  snake1;
    ggml_tensor *                 conv_t1_w_gemm = nullptr; // [IC, OC*K]
    ggml_tensor *                 conv_t1_b      = nullptr; // [OC]
    std::array<ResUnitWeights, 3> res;
};

ggml_tensor * require_tensor(ggml_context * ctx, const std::string & name, std::string * err) {
    ggml_tensor * t = ggml_get_tensor(ctx, name.c_str());
    if (!t && err) {
        *err = "Missing GGUF tensor: " + name;
    }
    return t;
}

// Snake1D on [L, C] tensor: y = x + inv_alpha * sin(alpha * x)^2
// On GPU: s.alpha and s.inv_alpha are pre-shaped [1, C] leaf tensors so ggml-vulkan fuses all 5 ops into SNAKE MUL.
// On CPU: single-pass multi-threaded AVX-512/AVX2/NEON Snake1D custom op (kill-switch GGML_ARIFI_CPU_SNAKE_FUSED=0).
ggml_tensor * apply_snake_lc(ggml_context * ctx, ggml_tensor * x, const SnakeWeights & s, bool is_gpu) {
    return llama_voice::cpu_vocoder::apply_snake_lc_maybe_cpu_fused(ctx, x, s.alpha, s.inv_alpha, is_gpu);
}

// 1D Convolution on x [L, IC] with w [K, IC, OC], bias [OC], returning [OC, L].
ggml_tensor * conv1d_lc_to_cl(
    ggml_context * ctx,
    ggml_tensor *  x_lc,
    ggml_tensor *  w,
    ggml_tensor *  b,
    int            pad,
    int            dilation) {
    const int64_t L  = x_lc->ne[0];
    const int64_t K  = w->ne[0];
    const int64_t IC = w->ne[1];
    const int64_t OC = w->ne[2];
    const ggml_type im_type = (w->type == GGML_TYPE_F16) ? GGML_TYPE_F16 : GGML_TYPE_F32;

    ggml_tensor * x_3d   = ggml_reshape_3d(ctx, x_lc, L, IC, 1);
    ggml_tensor * im2col = ggml_im2col(ctx, w, x_3d, 1, 0, pad, 0, dilation, 0, false, im_type); // [K*IC, L, 1]
    ggml_tensor * w_2d   = ggml_reshape_2d(ctx, w, K * IC, OC);
    ggml_tensor * im_2d  = ggml_reshape_2d(ctx, im2col, K * IC, L);
    ggml_tensor * y_cl   = ggml_mul_mat(ctx, w_2d, im_2d); // [OC, L]
    return ggml_add(ctx, y_cl, ggml_reshape_2d(ctx, b, OC, 1));
}

// 1D Convolution on x [L, IC] returning [L, OC] directly (zero post-GEMM transpose!).
// Uses ggml_mul_mat(im_2d [K*IC, L], w_2d [K*IC, OC]) -> [L, OC] + bias [1, OC].
ggml_tensor * conv1d_lc_to_lc(
    ggml_context * ctx,
    ggml_tensor *  x_lc,
    ggml_tensor *  w,
    ggml_tensor *  b,
    int            pad,
    int            dilation) {
    const int64_t L  = x_lc->ne[0];
    const int64_t K  = w->ne[0];
    const int64_t IC = w->ne[1];
    const int64_t OC = w->ne[2];
    const ggml_type im_type = (w->type == GGML_TYPE_F16) ? GGML_TYPE_F16 : GGML_TYPE_F32;

    ggml_tensor * x_3d   = ggml_reshape_3d(ctx, x_lc, L, IC, 1);
    ggml_tensor * im2col = ggml_im2col(ctx, w, x_3d, 1, 0, pad, 0, dilation, 0, false, im_type); // [K*IC, L, 1]
    ggml_tensor * w_2d   = ggml_reshape_2d(ctx, w, K * IC, OC);
    ggml_tensor * im_2d  = ggml_reshape_2d(ctx, im2col, K * IC, L);
    ggml_tensor * y_lc   = ggml_mul_mat(ctx, im_2d, w_2d); // [L, OC] directly!
    return ggml_add(ctx, y_lc, ggml_reshape_2d(ctx, b, 1, OC));
}

uint32_t get_u32_kv(gguf_context * gctx, const char * key, uint32_t def) {
    const int64_t id = gguf_find_key(gctx, key);
    if (id < 0) return def;
    return gguf_get_val_u32(gctx, id);
}

} // namespace

struct HiggsDacDecoder::Impl {
    HiggsDacConfig cfg;
    std::string    backend_name_str;
    bool           is_gpu = false;

    ggml_backend_t        backend      = nullptr;
    bool                  owns_backend = true;
    ggml_context *        ctx_weights  = nullptr;
    ggml_backend_buffer_t buf_weights = nullptr;
    ggml_gallocr_t        allocr      = nullptr;
    bool                  owns_allocr = true;

    ggml_tensor * code_table = nullptr; // [latent_dim, n_codebooks * codebook_size]
    ggml_tensor * code_bias  = nullptr; // [latent_dim]
    ggml_tensor * conv1_w    = nullptr; // [7, 256, 1024]
    ggml_tensor * conv1_b    = nullptr; // [1024]

    std::vector<DecoderBlockWeights> blocks;

    SnakeWeights  snake_out;
    ggml_tensor * conv2_w     = nullptr; // [7, 32, 1]
    ggml_tensor * conv2_w_f16 = nullptr; // optional load-time F16 copy of conv2_w for half-bandwidth IM2COL + MV
    ggml_tensor * conv2_b     = nullptr; // [1]
    ggml_context *        ctx_extra = nullptr;
    ggml_backend_buffer_t buf_extra = nullptr;

    ~Impl() { reset(); }

    void reset() {
        if (allocr) {
            if (owns_allocr) ggml_gallocr_free(allocr);
            allocr      = nullptr;
            owns_allocr = true;
        }
        if (buf_extra) {
            ggml_backend_buffer_free(buf_extra);
            buf_extra = nullptr;
        }
        if (ctx_extra) {
            ggml_free(ctx_extra);
            ctx_extra = nullptr;
        }
        conv2_w_f16 = nullptr;
        if (buf_weights) {
            ggml_backend_buffer_free(buf_weights);
            buf_weights = nullptr;
        }
        if (ctx_weights) {
            ggml_free(ctx_weights);
            ctx_weights = nullptr;
        }
        if (backend) {
            if (owns_backend) {
                ggml_backend_free(backend);
            }
            backend      = nullptr;
            owns_backend = true;
        }
        blocks.clear();
    }
};

HiggsDacDecoder::HiggsDacDecoder() : impl_(std::make_unique<Impl>()) {}
HiggsDacDecoder::~HiggsDacDecoder() = default;
HiggsDacDecoder::HiggsDacDecoder(HiggsDacDecoder &&) noexcept = default;
HiggsDacDecoder & HiggsDacDecoder::operator=(HiggsDacDecoder &&) noexcept = default;

bool HiggsDacDecoder::is_loaded() const noexcept {
    return impl_ && impl_->backend != nullptr && impl_->buf_weights != nullptr;
}

void HiggsDacDecoder::unload() {
    if (impl_) impl_->reset();
}

const HiggsDacConfig & HiggsDacDecoder::config() const noexcept {
    return impl_->cfg;
}

const std::string & HiggsDacDecoder::backend_name() const noexcept {
    return impl_->backend_name_str;
}

void HiggsDacDecoder::set_shared_allocr(void * allocr) noexcept {
    if (impl_ && !impl_->owns_allocr) {
        impl_->allocr = static_cast<ggml_gallocr_t>(allocr);
    }
}

bool HiggsDacDecoder::load(const std::string & gguf_path, HiggsDacLoadOptions opts, std::string * err) {
    impl_->reset();

    // 1. Initialize or borrow shared backend (Vulkan0 by default, CPU fallback)
    if (opts.shared_backend) {
        impl_->backend      = static_cast<ggml_backend_t>(opts.shared_backend);
        impl_->owns_backend = false;
    } else {
        impl_->backend      = static_cast<ggml_backend_t>(create_shared_gpu_backend(opts.use_vulkan, opts.gpu_device, opts.cpu_threads));
        impl_->owns_backend = true;
    }
    if (!impl_->backend) {
        if (err) *err = "Failed to initialize ggml backend";
        return false;
    }
    impl_->backend_name_str = ggml_backend_name(impl_->backend);
    impl_->is_gpu = (impl_->backend_name_str != "CPU");

    // 2. Open GGUF metadata + create weight tensor descriptors (no_alloc = true)
    ggml_context * ctx_meta = nullptr;
    gguf_init_params gparams{
        /*.no_alloc =*/ true,
        /*.ctx      =*/ &ctx_meta,
    };
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gparams);
    if (!gctx || !ctx_meta) {
        if (err) *err = "Failed to open GGUF file: " + gguf_path;
        if (gctx) gguf_free(gctx);
        impl_->reset();
        return false;
    }
    impl_->ctx_weights = ctx_meta;

    // Parse config metadata
    impl_->cfg.sample_rate         = get_u32_kv(gctx, "higgs_dac.sample_rate", 24000);
    impl_->cfg.hop_length          = get_u32_kv(gctx, "higgs_dac.hop_length", 960);
    impl_->cfg.n_codebooks         = get_u32_kv(gctx, "higgs_dac.n_codebooks", 8);
    impl_->cfg.codebook_size       = get_u32_kv(gctx, "higgs_dac.codebook_size", 1024);
    impl_->cfg.latent_dim          = get_u32_kv(gctx, "higgs_dac.latent_dim", 256);
    impl_->cfg.decoder_hidden_size = get_u32_kv(gctx, "higgs_dac.decoder_hidden_size", 1024);

    const int64_t up_id = gguf_find_key(gctx, "higgs_dac.upsampling_ratios");
    if (up_id >= 0) {
        const size_t n = gguf_get_arr_n(gctx, up_id);
        impl_->cfg.upsampling_ratios.clear();
        impl_->cfg.upsampling_ratios.reserve(n);
        const gguf_type arr_t = gguf_get_arr_type(gctx, up_id);
        const void * ptr      = gguf_get_arr_data(gctx, up_id);
        for (size_t i = 0; i < n; ++i) {
            if (arr_t == GGUF_TYPE_UINT32) {
                impl_->cfg.upsampling_ratios.push_back(static_cast<const uint32_t *>(ptr)[i]);
            } else if (arr_t == GGUF_TYPE_INT32) {
                impl_->cfg.upsampling_ratios.push_back(static_cast<uint32_t>(static_cast<const int32_t *>(ptr)[i]));
            } else if (arr_t == GGUF_TYPE_INT64) {
                impl_->cfg.upsampling_ratios.push_back(static_cast<uint32_t>(static_cast<const int64_t *>(ptr)[i]));
            } else if (arr_t == GGUF_TYPE_UINT64) {
                impl_->cfg.upsampling_ratios.push_back(static_cast<uint32_t>(static_cast<const uint64_t *>(ptr)[i]));
            }
        }
    }

    // 3. Allocate weights directly on backend and stream from GGUF file
    impl_->buf_weights = ggml_backend_alloc_ctx_tensors(ctx_meta, impl_->backend);
    if (!impl_->buf_weights) {
        if (err) *err = "Failed to allocate HiggsDAC weight buffer on " + impl_->backend_name_str;
        gguf_free(gctx);
        impl_->reset();
        return false;
    }
    ggml_backend_buffer_set_usage(impl_->buf_weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::ifstream fin(gguf_path, std::ios::binary);
    if (!fin) {
        if (err) *err = "Failed to open GGUF for tensor upload: " + gguf_path;
        gguf_free(gctx);
        impl_->reset();
        return false;
    }

    const size_t data_offset = gguf_get_data_offset(gctx);
    const int64_t n_tensors  = gguf_get_n_tensors(gctx);
    std::vector<uint8_t> staging;
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        ggml_tensor * t   = ggml_get_tensor(ctx_meta, name);
        if (!t) continue;
        const size_t nbytes = ggml_nbytes(t);
        const size_t offset = data_offset + gguf_get_tensor_offset(gctx, i);
        staging.resize(nbytes);
        fin.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        if (!fin.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(nbytes))) {
            if (err) *err = std::string("Short read on tensor: ") + name;
            gguf_free(gctx);
            impl_->reset();
            return false;
        }
        ggml_backend_tensor_set(t, staging.data(), 0, nbytes);
    }
    gguf_free(gctx);

    // 4. Bind tensor pointers (re-describe 1D [C] Snake params as 2D [1, C] leaves so ggml-vulkan fuses SNAKE!)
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
    auto bind_snake = [&](SnakeWeights & sw, const std::string & pfx) -> bool {
        sw.alpha     = require_tensor(ctx_meta, pfx + ".alpha", err);
        sw.inv_alpha = require_tensor(ctx_meta, pfx + ".inv_alpha", err);
        make_1xC_leaf(sw.alpha);
        make_1xC_leaf(sw.inv_alpha);
        return sw.alpha && sw.inv_alpha;
    };

    impl_->code_table = require_tensor(ctx_meta, "code_table", err);
    impl_->code_bias  = require_tensor(ctx_meta, "code_bias", err);
    impl_->conv1_w    = require_tensor(ctx_meta, "conv1.weight", err);
    impl_->conv1_b    = require_tensor(ctx_meta, "conv1.bias", err);
    if (!impl_->code_table || !impl_->code_bias || !impl_->conv1_w || !impl_->conv1_b) {
        impl_->reset();
        return false;
    }

    const size_t n_blocks = impl_->cfg.upsampling_ratios.size();
    impl_->blocks.resize(n_blocks);
    for (size_t b = 0; b < n_blocks; ++b) {
        const std::string bp = "blk." + std::to_string(b);
        auto & blk = impl_->blocks[b];
        if (!bind_snake(blk.snake1, bp + ".snake1")) { impl_->reset(); return false; }
        blk.conv_t1_w_gemm = require_tensor(ctx_meta, bp + ".conv_t1.weight_gemm", err);
        blk.conv_t1_b      = require_tensor(ctx_meta, bp + ".conv_t1.bias", err);
        if (!blk.conv_t1_w_gemm || !blk.conv_t1_b) { impl_->reset(); return false; }

        for (size_t r = 0; r < 3; ++r) {
            const std::string rp = bp + ".res." + std::to_string(r);
            auto & ru = blk.res[r];
            if (!bind_snake(ru.snake1, rp + ".snake1")) { impl_->reset(); return false; }
            ru.conv1_w = require_tensor(ctx_meta, rp + ".conv1.weight", err);
            ru.conv1_b = require_tensor(ctx_meta, rp + ".conv1.bias", err);
            if (!bind_snake(ru.snake2, rp + ".snake2")) { impl_->reset(); return false; }
            ru.conv2_w = require_tensor(ctx_meta, rp + ".conv2.weight", err);
            ru.conv2_b = require_tensor(ctx_meta, rp + ".conv2.bias", err);
            if (!ru.conv1_w || !ru.conv1_b || !ru.conv2_w || !ru.conv2_b) { impl_->reset(); return false; }
        }
    }

    if (!bind_snake(impl_->snake_out, "snake_out")) { impl_->reset(); return false; }
    impl_->conv2_w = require_tensor(ctx_meta, "conv2.weight", err);
    impl_->conv2_b = require_tensor(ctx_meta, "conv2.bias", err);
    if (!impl_->conv2_w || !impl_->conv2_b) { impl_->reset(); return false; }

    // Create a tiny F16 mirror of conv2.weight (224 elements = 448 bytes) on F16 models so the
    // full-rate 24 kHz final Conv1d(32->1, K=7) uses half-bandwidth F16 IM2COL + F16 MUL_MAT_VEC.
    if (impl_->conv1_w->type == GGML_TYPE_F16 && impl_->conv2_w->type == GGML_TYPE_F32) {
        const size_t n_el = static_cast<size_t>(ggml_nelements(impl_->conv2_w));
        std::vector<float> f32_w(n_el);
        ggml_backend_tensor_get(impl_->conv2_w, f32_w.data(), 0, n_el * sizeof(float));
        std::vector<ggml_fp16_t> f16_w(n_el);
        ggml_fp32_to_fp16_row(f32_w.data(), f16_w.data(), static_cast<int64_t>(n_el));
        const size_t xsz = ggml_tensor_overhead() * 4u;
        impl_->ctx_extra = ggml_init({xsz, nullptr, true});
        if (impl_->ctx_extra) {
            impl_->conv2_w_f16 = ggml_new_tensor(impl_->ctx_extra, GGML_TYPE_F16,
                                                 ggml_n_dims(impl_->conv2_w), impl_->conv2_w->ne);
            impl_->buf_extra = ggml_backend_alloc_ctx_tensors(impl_->ctx_extra, impl_->backend);
            if (impl_->buf_extra && impl_->conv2_w_f16) {
                ggml_backend_tensor_set(impl_->conv2_w_f16, f16_w.data(), 0, n_el * sizeof(ggml_fp16_t));
            } else {
                impl_->conv2_w_f16 = nullptr;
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

std::vector<float> HiggsDacDecoder::decode(std::span<const int32_t> codes, size_t n_frames, HiggsDacDecodeStats * stats) {
    const auto t_total0 = std::chrono::steady_clock::now();
    if (!is_loaded()) {
        throw std::runtime_error("HiggsDacDecoder::decode called before load()");
    }
    const size_t n_cb = impl_->cfg.n_codebooks;
    if (n_frames == 0 || codes.size() < n_cb * n_frames) {
        return {};
    }

    // Prepare flat row indices [n_cb * n_frames] into folded code_table [256, 8192]
    std::vector<int32_t> row_idx(n_cb * n_frames);
    const int32_t cb_size = static_cast<int32_t>(impl_->cfg.codebook_size);
    for (size_t c = 0; c < n_cb; ++c) {
        const int32_t off = static_cast<int32_t>(c) * cb_size;
        for (size_t f = 0; f < n_frames; ++f) {
            int32_t v = codes[c * n_frames + f];
            if (v < 0) v = 0;
            if (v >= cb_size) v = cb_size - 1;
            row_idx[c * n_frames + f] = off + v;
        }
    }

    const size_t max_nodes = 2048;
    const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
    std::vector<uint8_t> ctx_buf(ctx_size);
    ggml_context * ctx = ggml_init({ctx_size, ctx_buf.data(), true});

    // Input indices
    ggml_tensor * t_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, static_cast<int64_t>(n_cb * n_frames));
    ggml_set_input(t_idx);

    // 1. Folded RVQ lookup + sum over 8 codebooks + bias -> [F, 256]
    ggml_tensor * emb_all = ggml_get_rows(ctx, impl_->code_table, t_idx); // [256, n_cb * F]
    const int64_t D = static_cast<int64_t>(impl_->cfg.latent_dim);
    const int64_t F = static_cast<int64_t>(n_frames);
    ggml_tensor * emb_3d = ggml_reshape_3d(ctx, emb_all, D, F, static_cast<int64_t>(n_cb));
    ggml_tensor * latent = ggml_view_2d(ctx, emb_3d, D, F, emb_3d->nb[1], 0);
    for (size_t c = 1; c < n_cb; ++c) {
        ggml_tensor * slice = ggml_view_2d(ctx, emb_3d, D, F, emb_3d->nb[1], c * emb_3d->nb[2]);
        latent = ggml_add(ctx, latent, slice);
    }
    latent = ggml_add(ctx, latent, ggml_reshape_2d(ctx, impl_->code_bias, D, 1));
    ggml_tensor * x = ggml_cont(ctx, ggml_transpose(ctx, latent)); // [F, 256]

    // ABBA-proven zero-transpose LC GEMM on high-L blocks & final conv2 (kill-switch: =0)
    // On F16 models, OC <= 256 eliminates Block-1 CONT transposes cleanly; F32 keeps OC <= 128.
    const char * env_lc = std::getenv("GGML_ARIFI_DAC_LC_GEMM");
    const bool use_lc_gemm = !(env_lc && std::strcmp(env_lc, "0") == 0);
    int64_t lc_max_oc = (impl_->conv1_w->type == GGML_TYPE_F16) ? 256 : 128;
    if (const char * env_oc = std::getenv("GGML_ARIFI_DAC_LC_MAX_OC")) {
        lc_max_oc = std::atoi(env_oc);
    }

    const char * env_f16_col2im = std::getenv("GGML_ARIFI_DAC_F16_COL2IM");
    const bool use_f16_col2im = (env_f16_col2im && std::strcmp(env_f16_col2im, "1") == 0);
    const char * env_f16_out = std::getenv("GGML_ARIFI_DAC_F16_OUT");
    const bool use_f16_out = (env_f16_out && std::strcmp(env_f16_out, "1") == 0);
    const char * env_f16_xt = std::getenv("GGML_ARIFI_DAC_F16_XT");
    const bool use_f16_xt = (env_f16_xt && std::strcmp(env_f16_xt, "1") == 0);

    // 2. Input Conv1d(256 -> 1024, K=7, p=3) -> [F, 1024]
    x = conv1d_lc_to_cl(ctx, x, impl_->conv1_w, impl_->conv1_b, 3, 1); // [1024, F]
    x = ggml_cont(ctx, ggml_transpose(ctx, x));                         // [F, 1024]

    // 3. 5 Upsampling + Dilated Residual Blocks
    int64_t cur_L = F;
    constexpr int kDilations[3] = {1, 3, 9};
    for (size_t b = 0; b < impl_->blocks.size(); ++b) {
        const auto & blk    = impl_->blocks[b];
        const int    stride = static_cast<int>(impl_->cfg.upsampling_ratios[b]);
        const int    pad    = (stride + 1) / 2;
        const int    op     = stride % 2;
        const int64_t OC    = blk.conv_t1_b->ne[0];

        // Snake1d + ConvTranspose1d via GEMM + COL2IM_1D
        x = apply_snake_lc(ctx, x, blk.snake1, impl_->is_gpu);
        ggml_tensor * xt = nullptr;
        if (use_f16_xt && blk.conv_t1_w_gemm->type == GGML_TYPE_F16) {
            ggml_tensor * xt_dst = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, x->ne[1], cur_L);
            xt = ggml_cpy(ctx, ggml_transpose(ctx, x), xt_dst);        // [IC, cur_L] F16
        } else {
            xt = ggml_cont(ctx, ggml_transpose(ctx, x));               // [IC, cur_L] F32
        }
        ggml_tensor * col = ggml_mul_mat(ctx, blk.conv_t1_w_gemm, xt); // [OC*K, cur_L]
        ggml_tensor * up  = nullptr;
        if (use_f16_col2im && blk.conv_t1_w_gemm->type == GGML_TYPE_F16) {
            ggml_tensor * col16 = ggml_cast(ctx, col, GGML_TYPE_F16);
            ggml_tensor * up16  = ggml_col2im_1d(ctx, col16, stride, static_cast<int>(OC), pad - op);
            up = ggml_cast(ctx, up16, GGML_TYPE_F32);
        } else {
            up = ggml_col2im_1d(ctx, col, stride, static_cast<int>(OC), pad - op); // [cur_L*stride + op, OC]
        }
        cur_L *= stride;
        if (op == 1) {
            // PyTorch crops `pad` left and `pad - 1` right; col2im cropped `pad - 1` on both sides -> drop 1 left sample
            ggml_tensor * up_v = ggml_view_2d(ctx, up, cur_L, OC, up->nb[1], sizeof(float));
            up = use_lc_gemm ? up_v : ggml_cont(ctx, up_v);
        }
        x = ggml_add(ctx, up, ggml_reshape_2d(ctx, blk.conv_t1_b, 1, OC)); // [cur_L, OC]

        // 3 Dilated Residual Units: keep [cur_L, OC] for every Snake1D so all 36 Snake ops fuse into SNAKE MUL!
        // On high-L blocks (OC <= lc_max_oc), mul_mat(im2col, w) outputs [cur_L, OC] directly, eliminating large CONT copies!
        const bool block_lc = use_lc_gemm && (OC <= lc_max_oc);
        for (size_t r = 0; r < 3; ++r) {
            const auto & ru = blk.res[r];
            const int d     = kDilations[r];
            const int rpad  = 3 * d;

            ggml_tensor * h = apply_snake_lc(ctx, x, ru.snake1, impl_->is_gpu);   // [cur_L, OC] (fused SNAKE)
            if (block_lc && (ru.conv1_w->type == GGML_TYPE_F32 || ru.conv1_w->type == GGML_TYPE_F16)) {
                h = conv1d_lc_to_lc(ctx, h, ru.conv1_w, ru.conv1_b, rpad, d);     // [cur_L, OC]
                h = apply_snake_lc(ctx, h, ru.snake2, impl_->is_gpu);             // [cur_L, OC]
                if (ru.conv2_w->type == GGML_TYPE_F16) {
                    // Fuse transpose + F32->F16 cast into one half-size copy so F16xF16 outputs [cur_L, OC] directly!
                    ggml_tensor * ht_dst = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, OC, cur_L);
                    ggml_tensor * ht = ggml_cpy(ctx, ggml_transpose(ctx, h), ht_dst); // [OC, cur_L] F16
                    h = ggml_mul_mat(ctx, ht, ru.conv2_w);                        // [cur_L, OC] directly!
                } else {
                    ggml_tensor * ht = ggml_cont(ctx, ggml_transpose(ctx, h));    // [OC, cur_L] F32
                    h = ggml_mul_mat(ctx, ht, ru.conv2_w);                        // [cur_L, OC] directly!
                }
                h = ggml_add(ctx, h, ggml_reshape_2d(ctx, ru.conv2_b, 1, OC));    // [cur_L, OC]
                x = ggml_add(ctx, x, h);                                          // [cur_L, OC]
            } else {
                h = conv1d_lc_to_cl(ctx, h, ru.conv1_w, ru.conv1_b, rpad, d);     // [OC, cur_L]
                h = ggml_cont(ctx, ggml_transpose(ctx, h));                       // [cur_L, OC]
                h = apply_snake_lc(ctx, h, ru.snake2, impl_->is_gpu);             // [cur_L, OC] (fused SNAKE)
                h = ggml_mul_mat(ctx, ru.conv2_w, ggml_cont(ctx, ggml_transpose(ctx, h))); // [OC, cur_L] (K=1 direct GEMM)
                h = ggml_add(ctx, h, ggml_reshape_2d(ctx, ru.conv2_b, OC, 1));    // [OC, cur_L]
                x = ggml_add(ctx, x, ggml_cont(ctx, ggml_transpose(ctx, h)));     // [cur_L, OC]
            }
        }
    }

    // 4. Final Snake1d + Conv1d(32 -> 1, K=7, p=3), no tanh.
    // On F16 models, using conv2_w_f16 halves both IM2COL (49K..104K x 224) and final MUL_MAT_VEC DRAM traffic!
    x = apply_snake_lc(ctx, x, impl_->snake_out, impl_->is_gpu);                  // [cur_L, 32]
    ggml_tensor * w_out = (use_f16_out && impl_->conv2_w_f16) ? impl_->conv2_w_f16 : impl_->conv2_w;
    ggml_tensor * wav = (use_lc_gemm && (w_out->type == GGML_TYPE_F32 || w_out->type == GGML_TYPE_F16))
        ? conv1d_lc_to_lc(ctx, x, w_out, impl_->conv2_b, 3, 1)                    // [cur_L, 1]
        : conv1d_lc_to_cl(ctx, x, w_out, impl_->conv2_b, 3, 1);                   // [1, cur_L]
    ggml_set_output(wav);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
    ggml_build_forward_expand(gf, wav);

    if (!ggml_gallocr_alloc_graph(impl_->allocr, gf)) {
        ggml_free(ctx);
        throw std::runtime_error("HiggsDacDecoder: ggml_gallocr_alloc_graph failed");
    }

    const auto t_build1 = std::chrono::steady_clock::now();

    ggml_backend_tensor_set(t_idx, row_idx.data(), 0, row_idx.size() * sizeof(int32_t));
    const ggml_status st = ggml_backend_graph_compute(impl_->backend, gf);
    ggml_backend_synchronize(impl_->backend);
    if (st != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        throw std::runtime_error("HiggsDacDecoder: ggml_backend_graph_compute failed");
    }

    const auto t_comp1 = std::chrono::steady_clock::now();

    std::vector<float> out(static_cast<size_t>(ggml_nelements(wav)));
    ggml_backend_tensor_get(wav, out.data(), 0, out.size() * sizeof(float));

    ggml_free(ctx);

    const auto t_total1 = std::chrono::steady_clock::now();
    if (stats) {
        stats->graph_build_ms = std::chrono::duration<double, std::milli>(t_build1 - t_total0).count();
        stats->compute_ms     = std::chrono::duration<double, std::milli>(t_comp1 - t_build1).count();
        stats->total_ms       = std::chrono::duration<double, std::milli>(t_total1 - t_total0).count();
        stats->n_frames       = n_frames;
        stats->n_samples      = out.size();
    }
    return out;
}

bool HiggsDacDecoder::decode_chunked(
    std::span<const int32_t>                            codes,
    size_t                                              n_frames,
    const std::function<bool(std::span<const float>)> & on_chunk,
    size_t                                              chunk_frames,
    size_t                                              halo_frames,
    HiggsDacDecodeStats *                               stats) {
    if (!is_loaded()) {
        throw std::runtime_error("HiggsDacDecoder::decode_chunked called before load()");
    }
    const size_t n_cb = impl_->cfg.n_codebooks;
    if (codes.size() < n_cb * n_frames) {
        throw std::runtime_error("HiggsDacDecoder::decode_chunked: codes buffer smaller than n_codebooks * n_frames");
    }
    if (stats) *stats = HiggsDacDecodeStats{};
    if (n_frames == 0) return true;

    // Short utterances decode in a single pass with zero halo overhead.
    if (chunk_frames == 0 || n_frames <= chunk_frames + halo_frames) {
        auto wav = decode(codes, n_frames, stats);
        return on_chunk ? on_chunk(wav) : true;
    }

    const size_t hop = impl_->cfg.hop_length;
    std::vector<int32_t> sub_codes;
    for (size_t pos = 0; pos < n_frames; pos += chunk_frames) {
        const size_t emit_end = std::min(n_frames, pos + chunk_frames);
        const size_t win_beg  = (pos > halo_frames) ? (pos - halo_frames) : 0;
        const size_t win_end  = std::min(n_frames, emit_end + halo_frames);
        const size_t win_len  = win_end - win_beg;

        sub_codes.resize(n_cb * win_len);
        for (size_t c = 0; c < n_cb; ++c) {
            std::memcpy(
                sub_codes.data() + c * win_len,
                codes.data() + c * n_frames + win_beg,
                win_len * sizeof(int32_t));
        }

        HiggsDacDecodeStats cst{};
        auto sub_wav = decode(sub_codes, win_len, &cst);

        const size_t s_beg = (pos - win_beg) * hop;
        const size_t s_cnt = (emit_end - pos) * hop;
        if (stats) {
            stats->graph_build_ms += cst.graph_build_ms;
            stats->compute_ms     += cst.compute_ms;
            stats->total_ms       += cst.total_ms;
            stats->n_frames       += (emit_end - pos);
            stats->n_samples      += s_cnt;
        }
        if (on_chunk && s_beg + s_cnt <= sub_wav.size()) {
            if (!on_chunk(std::span<const float>(sub_wav.data() + s_beg, s_cnt))) {
                return false;
            }
        }
    }
    return true;
}

} // namespace llama_voice
