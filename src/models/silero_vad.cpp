#include "llama_voice/silero_vad.hpp"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace llama_voice {

namespace {

inline float dot_f32(const float * a, const float * b, int n) noexcept {
    int i = 0;
    float sum = 0.0f;
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
    }
    sum += _mm512_reduce_add_ps(acc);
#elif defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc);
    sum += (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
#elif defined(__ARM_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (; i + 4 <= n; i += 4) {
        acc = vmlaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    sum += vaddvq_f32(acc);
#endif
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

inline float sigmoid_f(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

// Conv1d over [C_in, L_in] -> [C_out, L_out] with kernel=3, pad=1, stride=stride + ReLU.
void conv1d_k3_relu(
    const float * in,  int cin,  int lin,
    const float * w,   const float * b,
    int cout, int stride,
    float * out, int lout) noexcept {
    for (int oc = 0; oc < cout; ++oc) {
        const float bias = b[oc];
        const float * w_oc = w + static_cast<size_t>(oc) * cin * 3;
        float * out_oc = out + static_cast<size_t>(oc) * lout;
        for (int t = 0; t < lout; ++t) {
            const int t_in0 = t * stride - 1;
            float acc = bias;
            for (int ic = 0; ic < cin; ++ic) {
                const float * in_ic = in + static_cast<size_t>(ic) * lin;
                const float * wk = w_oc + static_cast<size_t>(ic) * 3;
                if (t_in0 >= 0 && t_in0 < lin)             acc += wk[0] * in_ic[t_in0];
                if (t_in0 + 1 >= 0 && t_in0 + 1 < lin)     acc += wk[1] * in_ic[t_in0 + 1];
                if (t_in0 + 2 >= 0 && t_in0 + 2 < lin)     acc += wk[2] * in_ic[t_in0 + 2];
            }
            out_oc[t] = acc > 0.0f ? acc : 0.0f;
        }
    }
}

} // namespace

struct SileroVadModel::Impl {
    bool loaded = false;

    std::vector<float> stft_basis; // [258, 256]
    std::vector<float> enc0_w, enc0_b; // [128, 129, 3], [128]
    std::vector<float> enc1_w, enc1_b; // [64, 128, 3],  [64]
    std::vector<float> enc2_w, enc2_b; // [64, 64, 3],   [64]
    std::vector<float> enc3_w, enc3_b; // [128, 64, 3],  [128]
    std::vector<float> rnn_w_ih;       // [512, 128]
    std::vector<float> rnn_w_hh;       // [512, 128]
    std::vector<float> rnn_b;          // [512] = bias_ih + bias_hh pre-summed
    std::vector<float> dec_w;          // [128]
    float              dec_b = 0.0f;

    void clear() {
        loaded = false;
        stft_basis.clear();
        enc0_w.clear(); enc0_b.clear();
        enc1_w.clear(); enc1_b.clear();
        enc2_w.clear(); enc2_b.clear();
        enc3_w.clear(); enc3_b.clear();
        rnn_w_ih.clear(); rnn_w_hh.clear(); rnn_b.clear();
        dec_w.clear();
        dec_b = 0.0f;
    }
};

SileroVadModel::SileroVadModel() : impl_(std::make_unique<Impl>()) {}
SileroVadModel::~SileroVadModel() = default;
SileroVadModel::SileroVadModel(SileroVadModel &&) noexcept = default;
SileroVadModel & SileroVadModel::operator=(SileroVadModel &&) noexcept = default;

bool SileroVadModel::is_loaded() const noexcept {
    return impl_ && impl_->loaded;
}

void SileroVadModel::unload() {
    if (impl_) impl_->clear();
}

bool SileroVadModel::load(const std::string & gguf_path, std::string * err) {
    impl_->clear();

    ggml_context * meta_ctx = nullptr;
    gguf_init_params gparams{true, &meta_ctx};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gparams);
    if (!gctx || !meta_ctx) {
        if (err) *err = "Failed to open Silero VAD GGUF: " + gguf_path;
        if (gctx) gguf_free(gctx);
        return false;
    }

    std::ifstream f(gguf_path, std::ios::binary);
    if (!f) {
        if (err) *err = "Failed to open Silero VAD file stream: " + gguf_path;
        gguf_free(gctx);
        ggml_free(meta_ctx);
        return false;
    }
    const size_t data_off = gguf_get_data_offset(gctx);

    auto read_vec = [&](const char * name, std::vector<float> & dst, size_t expected) -> bool {
        const int64_t tid = gguf_find_tensor(gctx, name);
        if (tid < 0) {
            if (err) *err = std::string("Missing Silero VAD tensor: ") + name;
            return false;
        }
        ggml_tensor * t = ggml_get_tensor(meta_ctx, name);
        if (!t || t->type != GGML_TYPE_F32) {
            if (err) *err = std::string("Invalid dtype for Silero VAD tensor: ") + name;
            return false;
        }
        const size_t n = static_cast<size_t>(ggml_nelements(t));
        if (expected > 0 && n != expected) {
            if (err) *err = std::string("Shape mismatch for Silero VAD tensor: ") + name;
            return false;
        }
        dst.resize(n);
        const size_t off = data_off + gguf_get_tensor_offset(gctx, tid);
        f.seekg(static_cast<std::streamoff>(off));
        if (!f.read(reinterpret_cast<char *>(dst.data()), static_cast<std::streamsize>(n * sizeof(float)))) {
            if (err) *err = std::string("Short read for Silero VAD tensor: ") + name;
            return false;
        }
        return true;
    };

    std::vector<float> b_ih, b_hh, dec_b_vec;
    const bool ok =
        read_vec("stft.basis", impl_->stft_basis, 258 * 256) &&
        read_vec("enc.0.w",    impl_->enc0_w,     128 * 129 * 3) &&
        read_vec("enc.0.b",    impl_->enc0_b,     128) &&
        read_vec("enc.1.w",    impl_->enc1_w,     64 * 128 * 3) &&
        read_vec("enc.1.b",    impl_->enc1_b,     64) &&
        read_vec("enc.2.w",    impl_->enc2_w,     64 * 64 * 3) &&
        read_vec("enc.2.b",    impl_->enc2_b,     64) &&
        read_vec("enc.3.w",    impl_->enc3_w,     128 * 64 * 3) &&
        read_vec("enc.3.b",    impl_->enc3_b,     128) &&
        read_vec("rnn.w_ih",   impl_->rnn_w_ih,   512 * 128) &&
        read_vec("rnn.w_hh",   impl_->rnn_w_hh,   512 * 128) &&
        read_vec("rnn.b_ih",   b_ih,              512) &&
        read_vec("rnn.b_hh",   b_hh,              512) &&
        read_vec("dec.w",      impl_->dec_w,      128) &&
        read_vec("dec.b",      dec_b_vec,         1);

    gguf_free(gctx);
    ggml_free(meta_ctx);
    if (!ok) {
        impl_->clear();
        return false;
    }

    impl_->rnn_b.resize(512);
    for (int i = 0; i < 512; ++i) impl_->rnn_b[static_cast<size_t>(i)] = b_ih[static_cast<size_t>(i)] + b_hh[static_cast<size_t>(i)];
    impl_->dec_b = dec_b_vec[0];
    impl_->loaded = true;
    return true;
}

float SileroVadModel::process_chunk(std::span<const float> chunk_512, State & state) const {
    if (!is_loaded() || chunk_512.empty()) return 0.0f;

    // 1. Prepend 64-sample context + 512 samples = 576 samples, then right-reflect pad 64 -> 640 samples
    alignas(64) float x[640];
    std::memcpy(x, state.context.data(), kContextSamples * sizeof(float));
    const size_t n_copy = std::min<size_t>(kWindowSamples, chunk_512.size());
    std::memcpy(x + kContextSamples, chunk_512.data(), n_copy * sizeof(float));
    if (n_copy < kWindowSamples) {
        std::memset(x + kContextSamples + n_copy, 0, (kWindowSamples - n_copy) * sizeof(float));
    }
    // Update context for next step = last 64 samples of [0..575]
    std::memcpy(state.context.data(), x + kWindowSamples, kContextSamples * sizeof(float));

    // ONNX reflect pad [0, 64] on 576-sample sequence: x[576 + i] = x[574 - i]
    for (int i = 0; i < 64; ++i) {
        x[576 + i] = x[574 - i];
    }

    // 2. STFT Conv1d: [1, 640] * [258, 256] (stride=128) -> 4 frames -> mag [129, 4]
    alignas(64) float stft_mag[129 * 4];
    const float * basis = impl_->stft_basis.data();
    for (int f = 0; f < 4; ++f) {
        const float * xf = x + f * 128;
        for (int k = 0; k < 129; ++k) {
            const float re = dot_f32(basis + static_cast<size_t>(k) * 256, xf, 256);
            const float im = dot_f32(basis + static_cast<size_t>(129 + k) * 256, xf, 256);
            stft_mag[k * 4 + f] = std::sqrt(re * re + im * im);
        }
    }

    // 3. 4-layer Reparam Conv1d + ReLU Encoder: [129, 4] -> [128, 4] -> [64, 2] -> [64, 1] -> [128, 1]
    alignas(64) float e0[128 * 4];
    alignas(64) float e1[64 * 2];
    alignas(64) float e2[64 * 1];
    alignas(64) float e3[128 * 1];
    conv1d_k3_relu(stft_mag, 129, 4, impl_->enc0_w.data(), impl_->enc0_b.data(), 128, 1, e0, 4);
    conv1d_k3_relu(e0,       128, 4, impl_->enc1_w.data(), impl_->enc1_b.data(),  64, 2, e1, 2);
    conv1d_k3_relu(e1,        64, 2, impl_->enc2_w.data(), impl_->enc2_b.data(),  64, 2, e2, 1);
    conv1d_k3_relu(e2,        64, 1, impl_->enc3_w.data(), impl_->enc3_b.data(), 128, 1, e3, 1);

    // 4. Single-step LSTMCell (hidden=128): gates = W_ih @ e3 + W_hh @ h + b
    alignas(64) float gates[512];
    const float * w_ih = impl_->rnn_w_ih.data();
    const float * w_hh = impl_->rnn_w_hh.data();
    const float * rb   = impl_->rnn_b.data();
    const float * h_in = state.h.data();
    for (int g = 0; g < 512; ++g) {
        const size_t off = static_cast<size_t>(g) * 128;
        gates[g] = rb[g] + dot_f32(w_ih + off, e3, 128) + dot_f32(w_hh + off, h_in, 128);
    }

    alignas(64) float h_relu[128];
    for (int i = 0; i < 128; ++i) {
        const float gi = sigmoid_f(gates[i]);
        const float gf = sigmoid_f(gates[128 + i]);
        const float gg = std::tanh(gates[256 + i]);
        const float go = sigmoid_f(gates[384 + i]);
        const float cn = gf * state.c[static_cast<size_t>(i)] + gi * gg;
        const float hn = go * std::tanh(cn);
        state.c[static_cast<size_t>(i)] = cn;
        state.h[static_cast<size_t>(i)] = hn;
        h_relu[i] = hn > 0.0f ? hn : 0.0f;
    }

    // 5. Decoder 1x1 Conv + Sigmoid -> speech probability
    const float logit = impl_->dec_b + dot_f32(impl_->dec_w.data(), h_relu, 128);
    return sigmoid_f(logit);
}

std::vector<float> SileroVadModel::process_stream(std::span<const float> audio_16k, State & state) const {
    std::vector<float> probs;
    if (!is_loaded()) return probs;
    const size_t n_chunks = audio_16k.size() / kWindowSamples;
    probs.reserve(n_chunks);
    for (size_t i = 0; i < n_chunks; ++i) {
        probs.push_back(process_chunk(audio_16k.subspan(i * kWindowSamples, kWindowSamples), state));
    }
    return probs;
}

} // namespace llama_voice
