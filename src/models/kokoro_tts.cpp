#include "llama_voice/cpu_vocoder_ops.hpp"
#include "llama_voice/homographs.hpp"
#include "llama_voice/kokoro_tts.hpp"
#include "llama_voice/pronunciation.hpp"
#include "llama_voice/reverb_tts.hpp"
#include "llama_voice/romance_g2p.hpp"
#include "llama_voice/stream_chunker.hpp"
#include "llama_voice/studio_fx.hpp"
#include "llama_voice/text_normalizer.hpp"
#include "llama_voice/voice_directives.hpp"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#ifdef LLAMA_VOICE_USE_VULKAN
#include <ggml-vulkan.h>
#endif
#ifdef LLAMA_VOICE_USE_METAL
#include <ggml-metal.h>
#endif
#include <ggml.h>
#include <gguf.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace llama_voice {
namespace {

constexpr float kPi       = 3.14159265358979323846f;
constexpr float kTwoPi    = 6.28318530717958647692f;
constexpr float kInvSqrt2 = 0.70710678118654752440f;

// ============================================================================
// UTF-8 & Pure C++20 English US/GB Frontend (CMUdict + neural KG2P)
// ============================================================================

std::vector<uint32_t> utf8_decode(const std::string & s) {
    std::vector<uint32_t> out;
    out.reserve(s.size());
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const uint8_t c = static_cast<uint8_t>(s[i]);
        if (c < 0x80) {
            out.push_back(c);
            i += 1;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < n) {
            out.push_back(((c & 0x1F) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3F));
            i += 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < n) {
            out.push_back(((c & 0x0F) << 12) | ((static_cast<uint8_t>(s[i + 1]) & 0x3F) << 6) |
                          (static_cast<uint8_t>(s[i + 2]) & 0x3F));
            i += 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < n) {
            out.push_back(((c & 0x07) << 18) | ((static_cast<uint8_t>(s[i + 1]) & 0x3F) << 12) |
                          ((static_cast<uint8_t>(s[i + 2]) & 0x3F) << 6) |
                          (static_cast<uint8_t>(s[i + 3]) & 0x3F));
            i += 4;
        } else {
            i += 1;
        }
    }
    return out;
}

std::string utf8_encode_cp(uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

std::string to_lower_ascii(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

static inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static inline float dot_f(const float * a, const float * b, int n) {
    int i = 0;
#if defined(__AVX512F__)
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),      _mm512_loadu_ps(b + i),      acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
    }
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    }
    float s = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#elif defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    __m256 sum8 = _mm256_add_ps(acc0, acc1);
    __m128 lo = _mm256_castps256_ps128(sum8);
    __m128 hi = _mm256_extractf128_ps(sum8, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    s4 = _mm_hadd_ps(s4, s4);
    s4 = _mm_hadd_ps(s4, s4);
    float s = _mm_cvtss_f32(s4);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i),     vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float s = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i]; s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2]; s3 += a[i + 3] * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#endif
}

struct GruWeights {
    int size = 0;
    int cols = 0;
    std::vector<float> w_ih, w_hh, b_ih, b_hh;
};

static void gru_cell(const GruWeights & g, const float * x, const float * h_prev, float * out) {
    const int H = g.size;
    const int C = g.cols;
    for (int k = 0; k < H; ++k) {
        const float r = sigmoid_f(g.b_ih[k] + dot_f(&g.w_ih[k * C], x, C) +
                                  g.b_hh[k] + dot_f(&g.w_hh[k * H], h_prev, H));
        const float z = sigmoid_f(g.b_ih[H + k] + dot_f(&g.w_ih[(H + k) * C], x, C) +
                                  g.b_hh[H + k] + dot_f(&g.w_hh[(H + k) * H], h_prev, H));
        const float c = std::tanh(g.b_ih[2 * H + k] + dot_f(&g.w_ih[(2 * H + k) * C], x, C) +
                                  r * (g.b_hh[2 * H + k] + dot_f(&g.w_hh[(2 * H + k) * H], h_prev, H)));
        out[k] = (1.0f - z) * c + z * h_prev[k];
    }
}

struct KG2pModel {
    bool loaded = false;
    int e = 0, h = 0, d = 0, n_in = 0, n_out = 0, max_out = 0;
    std::unordered_map<uint32_t, int> in_index;
    std::vector<uint32_t> outputs;
    std::vector<float> emb_in, init_w, init_b, emb_out, att_w, comb_w, comb_b, out_w, out_b;
    GruWeights enc_fwd, enc_bwd, dec;

    bool load_from_bytes(const uint8_t * buf, size_t len) {
        if (!buf || len < 32 || std::memcmp(buf, "KG2P", 4) != 0) return false;
        size_t o = 4;
        auto read_i32 = [&]() -> int32_t {
            int32_t v = 0;
            std::memcpy(&v, buf + o, 4);
            o += 4;
            return v;
        };
        if (read_i32() != 1) return false;
        e = read_i32(); h = read_i32(); d = read_i32();
        n_in = read_i32(); n_out = read_i32(); max_out = read_i32();

        std::vector<int32_t> inputs(n_in);
        for (int i = 0; i < n_in; ++i) inputs[i] = read_i32();
        outputs.resize(n_out);
        for (int i = 0; i < n_out; ++i) outputs[i] = static_cast<uint32_t>(read_i32());

        auto take_f16 = [&](size_t n) -> std::vector<float> {
            std::vector<float> out(n);
            for (size_t k = 0; k < n; ++k) {
                ggml_fp16_t hv = 0;
                std::memcpy(&hv, buf + o, 2);
                o += 2;
                out[k] = ggml_fp16_to_fp32(hv);
            }
            return out;
        };
        auto take_gru = [&](int cols, int size) -> GruWeights {
            GruWeights g;
            g.cols = cols; g.size = size;
            g.w_ih = take_f16(static_cast<size_t>(3) * size * cols);
            g.w_hh = take_f16(static_cast<size_t>(3) * size * size);
            g.b_ih = take_f16(static_cast<size_t>(3) * size);
            g.b_hh = take_f16(static_cast<size_t>(3) * size);
            return g;
        };

        emb_in  = take_f16(static_cast<size_t>(n_in) * e);
        enc_fwd = take_gru(e, h);
        enc_bwd = take_gru(e, h);
        init_w  = take_f16(static_cast<size_t>(d) * 2 * h);
        init_b  = take_f16(static_cast<size_t>(d));
        emb_out = take_f16(static_cast<size_t>(n_out) * e);
        dec     = take_gru(e + 2 * h, d);
        att_w   = take_f16(static_cast<size_t>(2 * h) * d);
        comb_w  = take_f16(static_cast<size_t>(d) * (d + 2 * h));
        comb_b  = take_f16(static_cast<size_t>(d));
        out_w   = take_f16(static_cast<size_t>(n_out) * d);
        out_b   = take_f16(static_cast<size_t>(n_out));
        if (o != len) return false;
        in_index.clear();
        for (int i = 1; i < n_in; ++i) in_index[static_cast<uint32_t>(inputs[i])] = i;
        loaded = true;
        return true;
    }

    std::string phonemes(const std::string & word) const {
        if (!loaded || word.empty() || word.size() > 24) return {};
        const auto cps = utf8_decode(word);
        std::vector<int> ids;
        ids.reserve(cps.size());
        for (uint32_t cp : cps) {
            auto it = in_index.find(cp);
            if (it == in_index.end()) return {};
            ids.push_back(it->second);
        }
        const int n = static_cast<int>(ids.size());
        std::vector<std::vector<float>> fwd(n, std::vector<float>(h, 0.0f));
        std::vector<std::vector<float>> bwd(n, std::vector<float>(h, 0.0f));
        std::vector<float> hf(h, 0.0f), hb(h, 0.0f), hnext(h, 0.0f);
        for (int t = 0; t < n; ++t) {
            gru_cell(enc_fwd, &emb_in[ids[t] * e], hf.data(), hnext.data());
            hf = hnext; fwd[t] = hf;
        }
        for (int t = n - 1; t >= 0; --t) {
            gru_cell(enc_bwd, &emb_in[ids[t] * e], hb.data(), hnext.data());
            hb = hnext; bwd[t] = hb;
        }
        std::vector<std::vector<float>> enc(n, std::vector<float>(2 * h));
        for (int t = 0; t < n; ++t) {
            std::copy(fwd[t].begin(), fwd[t].end(), enc[t].begin());
            std::copy(bwd[t].begin(), bwd[t].end(), enc[t].begin() + h);
        }
        std::vector<float> hfb(2 * h);
        std::copy(hf.begin(), hf.end(), hfb.begin());
        std::copy(hb.begin(), hb.end(), hfb.begin() + h);
        std::vector<float> state(d, 0.0f);
        for (int k = 0; k < d; ++k) state[k] = std::tanh(init_b[k] + dot_f(&init_w[k * 2 * h], hfb.data(), 2 * h));

        std::vector<float> ctx(2 * h, 0.0f), dec_in(e + 2 * h), next_state(d), q(2 * h), scores(n), sc(d + 2 * h), hid(d);
        int prev = 1;
        std::string out;
        const int limit = std::min(max_out, 3 * n + 6);
        bool ended = false;
        for (int step = 0; step < limit; ++step) {
            std::copy(&emb_out[prev * e], &emb_out[(prev + 1) * e], dec_in.begin());
            std::copy(ctx.begin(), ctx.end(), dec_in.begin() + e);
            gru_cell(dec, dec_in.data(), state.data(), next_state.data());
            state.swap(next_state);
            for (int k = 0; k < 2 * h; ++k) q[k] = dot_f(&att_w[k * d], state.data(), d);
            float top = -1e30f;
            for (int t = 0; t < n; ++t) {
                scores[t] = dot_f(enc[t].data(), q.data(), 2 * h);
                if (scores[t] > top) top = scores[t];
            }
            float total = 0.0f;
            for (int t = 0; t < n; ++t) { scores[t] = std::exp(scores[t] - top); total += scores[t]; }
            std::fill(ctx.begin(), ctx.end(), 0.0f);
            const float inv_tot = 1.0f / total;
            for (int t = 0; t < n; ++t) {
                const float wa = scores[t] * inv_tot;
                for (int k = 0; k < 2 * h; ++k) ctx[k] += wa * enc[t][k];
            }
            std::copy(state.begin(), state.end(), sc.begin());
            std::copy(ctx.begin(), ctx.end(), sc.begin() + d);
            for (int k = 0; k < d; ++k) hid[k] = std::tanh(comb_b[k] + dot_f(&comb_w[k * (d + 2 * h)], sc.data(), d + 2 * h));
            int best = 0;
            float best_v = -1e30f;
            for (int i = 0; i < n_out; ++i) {
                const float v = out_b[i] + dot_f(&out_w[i * d], hid.data(), d);
                if (v > best_v) { best_v = v; best = i; }
            }
            if (best == 2) { ended = true; break; }
            if (best < 3) return {};
            out += utf8_encode_cp(outputs[best]);
            prev = best;
        }
        return ended ? out : std::string{};
    }
};

struct AccentFrontend {
    std::vector<uint8_t>  raw_storage;
    std::vector<uint32_t> line_offsets;
    KG2pModel             g2p;

    bool empty() const noexcept { return line_offsets.empty(); }

    void load_lexicon(const uint8_t * data, size_t len) {
        raw_storage.assign(data, data + len);
        line_offsets.clear();
        if (raw_storage.empty()) return;
        const char * raw_data = reinterpret_cast<const char *>(raw_storage.data());
        line_offsets.reserve(130000);
        size_t pos = 0;
        while (pos < len) {
            line_offsets.push_back(static_cast<uint32_t>(pos));
            const char * nl = static_cast<const char *>(std::memchr(raw_data + pos, '\n', len - pos));
            if (!nl) break;
            pos = static_cast<size_t>(nl - raw_data) + 1;
        }
    }

    bool find_lex(std::string_view key, std::string & val) const {
        if (line_offsets.empty()) return false;
        const char * raw_data = reinterpret_cast<const char *>(raw_storage.data());
        const size_t raw_len  = raw_storage.size();
        size_t lo = 0, hi = line_offsets.size();
        while (lo < hi) {
            const size_t mid = lo + ((hi - lo) >> 1);
            const char * p   = raw_data + line_offsets[mid];
            const size_t rem = raw_len - line_offsets[mid];
            const char * tab = static_cast<const char *>(std::memchr(p, '\t', rem));
            const size_t klen = tab ? static_cast<size_t>(tab - p) : 0;
            const int cmp = std::string_view(p, klen).compare(key);
            if (cmp < 0) lo = mid + 1;
            else if (cmp > 0) hi = mid;
            else {
                const char * vstart = tab + 1;
                const char * nl = static_cast<const char *>(std::memchr(vstart, '\n', raw_len - static_cast<size_t>(vstart - raw_data)));
                const size_t vlen = nl ? static_cast<size_t>(nl - vstart) : (raw_len - static_cast<size_t>(vstart - raw_data));
                val.assign(vstart, vlen);
                return true;
            }
        }
        return false;
    }

    static bool ends_with(const std::string & s, const std::string & suf) {
        return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
    }

    static std::string plural_suffix(const std::string & ipa) {
        static const char * kSib[] = {"s", "z", "ʃ", "ʒ", "tʃ", "dʒ"};
        for (const char * x : kSib) if (ends_with(ipa, x)) return "ᵻz";
        static const char * kVl[] = {"p", "t", "k", "f", "θ"};
        for (const char * x : kVl) if (ends_with(ipa, x)) return "s";
        return "z";
    }

    static std::string past_suffix(const std::string & ipa) {
        if (ends_with(ipa, "t") || ends_with(ipa, "d")) return "ᵻd";
        static const char * kVl[] = {"p", "t", "k", "f", "θ", "s", "ʃ", "tʃ"};
        for (const char * x : kVl) if (ends_with(ipa, x)) return "t";
        return "d";
    }

    static std::string spell_letter_ipa(char upper_c, bool primary, bool is_gb) {
        const char * s = primary ? "ˈ" : "ˌ";
        switch (upper_c) {
            case 'A': return std::string(s) + "eɪ";
            case 'B': return std::string("b") + s + "iː";
            case 'C': return std::string("s") + s + "iː";
            case 'D': return std::string("d") + s + "iː";
            case 'E': return std::string(s) + "iː";
            case 'F': return std::string(s) + "ɛf";
            case 'G': return std::string("dʒ") + s + "iː";
            case 'H': return std::string(s) + "eɪtʃ";
            case 'I': return std::string(s) + "aɪ";
            case 'J': return std::string("dʒ") + s + "eɪ";
            case 'K': return std::string("k") + s + "eɪ";
            case 'L': return std::string(s) + "ɛl";
            case 'M': return std::string(s) + "ɛm";
            case 'N': return std::string(s) + "ɛn";
            case 'O': return std::string(s) + (is_gb ? "əʊ" : "oʊ");
            case 'P': return std::string("p") + s + "iː";
            case 'Q': return std::string("kj") + s + "uː";
            case 'R': return std::string(s) + (is_gb ? "ɑː" : "ɑːɹ");
            case 'S': return std::string(s) + "ɛs";
            case 'T': return std::string("t") + s + "iː";
            case 'U': return std::string("j") + s + "uː";
            case 'V': return std::string("v") + s + "iː";
            case 'W': return std::string("d") + s + "ʌbəljuː";
            case 'X': return std::string(s) + "ɛks";
            case 'Y': return std::string("w") + s + "aɪ";
            case 'Z': return std::string("z") + s + (is_gb ? "ɛd" : "iː");
            default:  return {};
        }
    }

    static bool is_single_upper_letter(const std::string & tok, char & out_c, bool & out_pl) {
        if (tok.size() == 1 && tok[0] >= 'A' && tok[0] <= 'Z') {
            out_c = tok[0]; out_pl = false; return true;
        }
        if (tok.size() == 3 && tok[0] >= 'A' && tok[0] <= 'Z' && tok[1] == '\'' && (tok[2] == 's' || tok[2] == 'S')) {
            out_c = tok[0]; out_pl = true; return true;
        }
        return false;
    }

    std::string lookup_word(const std::string & raw, bool is_gb = false) const {
        if (raw.empty()) return {};
        // Single uppercase letter plural/possessive (e.g. "U's", "I's", "A's") -> true alphabet letter + /z/
        char sc = 0; bool spl = false;
        if (is_single_upper_letter(raw, sc, spl) && spl) {
            std::string b = spell_letter_ipa(sc, true, is_gb);
            return b + plural_suffix(b);
        }
        std::string found;
        if (find_lex(raw, found)) return found;
        const std::string low = to_lower_ascii(raw);
        bool all_upper = raw.size() >= 2 && raw.size() <= 5;
        for (char c : raw) if (c < 'A' || c > 'Z') { all_upper = false; break; }
        if (all_upper && !find_lex(low, found)) {
            std::string spelled;
            for (size_t i = 0; i < raw.size(); ++i) {
                spelled += spell_letter_ipa(raw[i], i + 1 == raw.size(), is_gb);
            }
            if (!spelled.empty()) return spelled;
        }
        if (find_lex(low, found)) return found;
        if (ends_with(low, "'s") && raw.size() > 2) {
            std::string base = lookup_word(raw.substr(0, raw.size() - 2), is_gb);
            if (!base.empty()) return base + plural_suffix(base);
        }
        auto find_stem = [&](std::string_view sw, std::string & out) -> bool {
            if (find_lex(sw, out)) return true;
            if (sw.size() > 3 && sw.back() == 's' && find_lex(sw.substr(0, sw.size() - 1), out)) {
                out += plural_suffix(out);
                return true;
            }
            if (sw.size() > 4 && sw.substr(sw.size() - 2) == "ed") {
                if (find_lex(sw.substr(0, sw.size() - 2), out) || find_lex(sw.substr(0, sw.size() - 1), out)) {
                    out += past_suffix(out);
                    return true;
                }
            }
            if (sw.size() > 5 && sw.substr(sw.size() - 3) == "ing") {
                if (find_lex(sw.substr(0, sw.size() - 3), out)) {
                    out += "ɪŋ";
                    return true;
                }
                std::string we(sw.substr(0, sw.size() - 3));
                we.push_back('e');
                if (find_lex(we, out)) {
                    out += "ɪŋ";
                    return true;
                }
            }
            return false;
        };
        if (find_stem(low, found)) return found;

        // Hyphenated split BEFORE neural KG2P so "pre-fill" / "auto-reload" use exact lexicon stems
        const size_t dash = low.find('-');
        if (dash != std::string::npos && dash > 0 && dash + 1 < low.size()) {
            const std::string lhs = low.substr(0, dash);
            const std::string rhs = low.substr(dash + 1);
            if (const char * p_ipa = g2p::lookup_productive_prefix_ipa(lhs, is_gb)) {
                std::string b = lookup_word(rhs, is_gb);
                if (!b.empty()) return std::string(p_ipa) + b;
            }
            std::string a = lookup_word(lhs, is_gb);
            std::string b = lookup_word(rhs, is_gb);
            if (!a.empty() && !b.empty()) return a + " " + b;
        }

        // Modern English OOV stems + productive prefix decomposition ("prefill", "prewarm", "dequantize")
        if (std::string comp = g2p::resolve_oov_compound_ipa(low, is_gb, find_stem); !comp.empty()) {
            return comp;
        }

        std::string g = g2p.phonemes(low);
        if (!g.empty()) return g;
        return {};
    }

    std::string sentence_to_ipa(
        const std::string &                                    sentence,
        bool                                                   is_gb = false,
        const std::unordered_map<std::string, std::string> *   ipa_slots = nullptr,
        bool                                                   allow_lex_override = true) const {
        struct Item { std::string text; bool is_punct = false; };
        std::vector<Item> items;
        size_t i = 0;
        const size_t n = sentence.size();
        while (i < n) {
            const unsigned char c = static_cast<unsigned char>(sentence[i]);
            if (std::isspace(c)) { ++i; continue; }
            if (c == '.' || c == ',' || c == '!' || c == '?' || c == ';' || c == ':') {
                items.push_back({std::string(1, static_cast<char>(c)), true});
                ++i;
                continue;
            }
            if (std::isalpha(c)) {
                size_t j = i;
                while (j < n) {
                    const unsigned char cj = static_cast<unsigned char>(sentence[j]);
                    if (std::isalpha(cj) || cj == '\'' || cj == '-') ++j;
                    else if (j + 2 < n && static_cast<uint8_t>(sentence[j]) == 0xE2 &&
                             static_cast<uint8_t>(sentence[j + 1]) == 0x80 &&
                             static_cast<uint8_t>(sentence[j + 2]) == 0x99) j += 3;
                    else break;
                }
                std::string tok;
                for (size_t k = i; k < j; ) {
                    if (k + 2 < j && static_cast<uint8_t>(sentence[k]) == 0xE2 &&
                        static_cast<uint8_t>(sentence[k + 1]) == 0x80 &&
                        static_cast<uint8_t>(sentence[k + 2]) == 0x99) { tok.push_back('\''); k += 3; }
                    else { tok.push_back(sentence[k]); ++k; }
                }
                while (!tok.empty() && (tok.front() == '\'' || tok.front() == '-')) tok.erase(tok.begin());
                while (!tok.empty() && (tok.back() == '\'' || tok.back() == '-')) tok.pop_back();
                if (!tok.empty()) items.push_back({std::move(tok), false});
                i = j;
                continue;
            }
            ++i;
        }

        const bool sent_past = g2p::has_past_tense_cue(to_lower_ascii(sentence));
        std::vector<std::string> out;
        for (size_t idx = 0; idx < items.size(); ) {
            if (items[idx].is_punct) {
                if (!out.empty()) out.back() += items[idx].text;
                ++idx;
                continue;
            }
            // 1. Inline [word](/ipa/) placeholder -> exact IPA verbatim
            if (ipa_slots && !ipa_slots->empty()) {
                auto sit = ipa_slots->find(to_lower_ascii(items[idx].text));
                if (sit != ipa_slots->end()) {
                    out.push_back(sit->second);
                    ++idx;
                    continue;
                }
            }
            // 2. Live --pronunciations-file custom override (O(1) hash lookup, 0 VRAM)
            if (allow_lex_override && PronunciationLexicon::global().has_entries()) {
                PronunciationEntry pe;
                if (PronunciationLexicon::global().lookup(items[idx].text, pe)) {
                    if (!pe.ipa.empty()) {
                        out.push_back(pe.ipa);
                        ++idx;
                        continue;
                    }
                    if (!pe.say.empty()) {
                        std::string sub = sentence_to_ipa(pe.say, is_gb, nullptr, /*allow_lex_override=*/false);
                        if (!sub.empty()) out.push_back(std::move(sub));
                        ++idx;
                        continue;
                    }
                }
            }
            // Join consecutive single-uppercase-letter initialisms (e.g. "A P I's" -> "ˌeɪpˌiːˈaɪz", "G P U's" -> "dʒˌiːpˌiːjˈuːz")
            char c0 = 0; bool pl0 = false;
            if (is_single_upper_letter(items[idx].text, c0, pl0) && !pl0) {
                size_t end = idx + 1;
                bool last_pl = false;
                while (end < items.size() && end - idx < 6 && !items[end].is_punct) {
                    char ck = 0; bool plk = false;
                    if (!is_single_upper_letter(items[end].text, ck, plk)) break;
                    ++end;
                    if (plk) { last_pl = true; break; }
                }
                if (end - idx >= 2) {
                    std::string joined;
                    for (size_t k = idx; k < end; ++k) {
                        char ck = 0; bool plk = false;
                        is_single_upper_letter(items[k].text, ck, plk);
                        joined += spell_letter_ipa(ck, k + 1 == end, is_gb);
                    }
                    if (last_pl) joined += plural_suffix(joined);
                    out.push_back(std::move(joined));
                    idx = end;
                    continue;
                }
                // Standalone mid-sentence uppercase "A" (e.g. "Plan A", "Grade A") -> letter "ˈeɪ", not schwa "ɐ"
                if (c0 == 'A' && idx > 0 && !items[idx - 1].is_punct) {
                    out.push_back(spell_letter_ipa('A', true, is_gb));
                    ++idx;
                    continue;
                }
            }
            const std::string prev_w = (idx > 0 && !items[idx - 1].is_punct) ? items[idx - 1].text : std::string{};
            const std::string next_w = (idx + 1 < items.size() && !items[idx + 1].is_punct) ? items[idx + 1].text : std::string{};
            std::string p = g2p::resolve_english_homograph_ipa(items[idx].text, prev_w, next_w, sent_past, is_gb);
            if (p.empty()) p = lookup_word(items[idx].text, is_gb);
            if (!p.empty()) out.push_back(std::move(p));
            ++idx;
        }
        std::string res;
        for (size_t k = 0; k < out.size(); ++k) {
            if (k) res.push_back(' ');
            res += out[k];
        }
        return res;
    }
};

// Lightweight sentence splitter keeping chunks safely under Kokoro's 510-phoneme limit
std::vector<std::string> split_sentences(const std::string & text) {
    std::vector<std::string> out;
    std::string cur;
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        cur.push_back(c);
        const bool is_end = ((c == '.' && !StreamChunker::is_abbreviation_dot(text, i)) || c == '!' || c == '?' || c == '\n');
        const bool next_space_or_end = (i + 1 >= text.size() || std::isspace(static_cast<unsigned char>(text[i + 1])));
        if ((is_end && next_space_or_end && cur.size() >= 6) || cur.size() >= 220) {
            size_t b = 0;
            while (b < cur.size() && std::isspace(static_cast<unsigned char>(cur[b]))) ++b;
            size_t e = cur.size();
            while (e > b && std::isspace(static_cast<unsigned char>(cur[e - 1]))) --e;
            if (e > b) out.push_back(cur.substr(b, e - b));
            cur.clear();
        }
    }
    size_t b = 0;
    while (b < cur.size() && std::isspace(static_cast<unsigned char>(cur[b]))) ++b;
    size_t e = cur.size();
    while (e > b && std::isspace(static_cast<unsigned char>(cur[e - 1]))) --e;
    if (e > b) out.push_back(cur.substr(b, e - b));
    return out;
}

// ============================================================================
// Pure C++20 BiLSTM (PyTorch gate order: i, f, g, o) + AdaLayerNorm
// ============================================================================

struct BiLstmW {
    int in_dim = 0;
    int hid    = 0; // per direction (output = 2 * hid)
    std::vector<float> f_wih, f_whh, f_b; // [4*hid, in_dim], [4*hid, hid], [4*hid]
    std::vector<float> r_wih, r_whh, r_b;
    std::vector<ggml_fp16_t> f_whh_f16, r_whh_f16; // compact L2-resident F16 recurrent weights (512 KB)
};

static inline void dot4_f32_f32(
    const float * r0, const float * r1, const float * r2, const float * r3,
    const float * x, int n, float & o0, float & o1, float & o2, float & o3) {
    int i = 0;
#if defined(__AVX512F__)
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        const __m512 xv = _mm512_loadu_ps(x + i);
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + i), xv, a0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + i), xv, a1);
        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + i), xv, a2);
        a3 = _mm512_fmadd_ps(_mm512_loadu_ps(r3 + i), xv, a3);
    }
    o0 = _mm512_reduce_add_ps(a0); o1 = _mm512_reduce_add_ps(a1);
    o2 = _mm512_reduce_add_ps(a2); o3 = _mm512_reduce_add_ps(a3);
#elif defined(__AVX2__)
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        const __m256 xv = _mm256_loadu_ps(x + i);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i), xv, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i), xv, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + i), xv, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + i), xv, a3);
    }
    auto hsum8 = [](__m256 v) -> float {
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        return _mm_cvtss_f32(s);
    };
    o0 = hsum8(a0); o1 = hsum8(a1); o2 = hsum8(a2); o3 = hsum8(a3);
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    for (; i + 4 <= n; i += 4) {
        const float32x4_t xv = vld1q_f32(x + i);
        a0 = vfmaq_f32(a0, vld1q_f32(r0 + i), xv);
        a1 = vfmaq_f32(a1, vld1q_f32(r1 + i), xv);
        a2 = vfmaq_f32(a2, vld1q_f32(r2 + i), xv);
        a3 = vfmaq_f32(a3, vld1q_f32(r3 + i), xv);
    }
    o0 = vaddvq_f32(a0); o1 = vaddvq_f32(a1); o2 = vaddvq_f32(a2); o3 = vaddvq_f32(a3);
#else
    o0 = o1 = o2 = o3 = 0.0f;
#endif
    for (; i < n; ++i) {
        const float xv = x[i];
        o0 += r0[i] * xv; o1 += r1[i] * xv; o2 += r2[i] * xv; o3 += r3[i] * xv;
    }
}

static inline void dot4_f16_f32(
    const ggml_fp16_t * r0, const ggml_fp16_t * r1, const ggml_fp16_t * r2, const ggml_fp16_t * r3,
    const float * x, int n, float & o0, float & o1, float & o2, float & o3) {
    int i = 0;
#if defined(__AVX512F__)
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        const __m512 xv = _mm512_loadu_ps(x + i);
        a0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(r0 + i))), xv, a0);
        a1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(r1 + i))), xv, a1);
        a2 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(r2 + i))), xv, a2);
        a3 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(r3 + i))), xv, a3);
    }
    o0 = _mm512_reduce_add_ps(a0); o1 = _mm512_reduce_add_ps(a1);
    o2 = _mm512_reduce_add_ps(a2); o3 = _mm512_reduce_add_ps(a3);
#elif defined(__AVX2__) && defined(__F16C__)
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        const __m256 xv = _mm256_loadu_ps(x + i);
        a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(r0 + i))), xv, a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(r1 + i))), xv, a1);
        a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(r2 + i))), xv, a2);
        a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(r3 + i))), xv, a3);
    }
    auto hsum8 = [](__m256 v) -> float {
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        return _mm_cvtss_f32(s);
    };
    o0 = hsum8(a0); o1 = hsum8(a1); o2 = hsum8(a2); o3 = hsum8(a3);
#else
    o0 = o1 = o2 = o3 = 0.0f;
#endif
    for (; i < n; ++i) {
        const float xv = x[i];
        o0 += ggml_fp16_to_fp32(r0[i]) * xv;
        o1 += ggml_fp16_to_fp32(r1[i]) * xv;
        o2 += ggml_fp16_to_fp32(r2[i]) * xv;
        o3 += ggml_fp16_to_fp32(r3[i]) * xv;
    }
}

static bool use_fast_bilstm() {
    static const bool enabled = []() {
        const char * e = std::getenv("GGML_ARIFI_KOKORO_FAST_LSTM");
        return !(e && std::strcmp(e, "0") == 0);
    }();
    return enabled;
}

static void run_bilstm(const BiLstmW & w, const float * x, int L, float * out, int n_threads = 4) {
    const int H  = w.hid;
    const int D  = w.in_dim;
    const int H4 = 4 * H;
    if (!use_fast_bilstm()) {
        auto run_dir = [&](const std::vector<float> & wih, const std::vector<float> & whh,
                           const std::vector<float> & b, bool rev, int out_off) {
            std::vector<float> h(H, 0.0f), c(H, 0.0f), g(H4, 0.0f);
            for (int step = 0; step < L; ++step) {
                const int t = rev ? (L - 1 - step) : step;
                const float * xt = x + static_cast<size_t>(t) * D;
                for (int k = 0; k < H4; ++k) {
                    g[k] = b[k] + dot_f(&wih[static_cast<size_t>(k) * D], xt, D) +
                           dot_f(&whh[static_cast<size_t>(k) * H], h.data(), H);
                }
                float * yt = out + static_cast<size_t>(t) * (2 * H) + out_off;
                for (int k = 0; k < H; ++k) {
                    const float gi = sigmoid_f(g[k]);
                    const float gf = sigmoid_f(g[H + k]);
                    const float gg = std::tanh(g[2 * H + k]);
                    const float go = sigmoid_f(g[3 * H + k]);
                    c[k] = gf * c[k] + gi * gg;
                    h[k] = go * std::tanh(c[k]);
                    yt[k] = h[k];
                }
            }
        };
        if (L >= 16) {
            std::thread th([&]() { run_dir(w.r_wih, w.r_whh, w.r_b, true, H); });
            run_dir(w.f_wih, w.f_whh, w.f_b, false, 0);
            th.join();
        } else {
            run_dir(w.f_wih, w.f_whh, w.f_b, false, 0);
            run_dir(w.r_wih, w.r_whh, w.r_b, true, H);
        }
        return;
    }

    // Fast Path:
    // 1. Precompute ih_f[L, H4] and ih_r[L, H4] with L1-tiled 4-row weight reuse across all L timesteps
    //    (reads W_ih ONCE per synthesis instead of L times!) in parallel across CPU threads.
    // 2. Run forward & backward recurrences in parallel with 4-row simultaneous F16 (L2-resident!) W_hh matvec.
    std::vector<float> ih_f(static_cast<size_t>(L) * H4);
    std::vector<float> ih_r(static_cast<size_t>(L) * H4);

    auto compute_ih_range = [&](const float * wih, const float * b, float * dst, int k0, int k1) {
        int k = k0;
        for (; k + 4 <= k1; k += 4) {
            const float * r0 = wih + static_cast<size_t>(k + 0) * D;
            const float * r1 = wih + static_cast<size_t>(k + 1) * D;
            const float * r2 = wih + static_cast<size_t>(k + 2) * D;
            const float * r3 = wih + static_cast<size_t>(k + 3) * D;
            const float b0 = b[k + 0], b1 = b[k + 1], b2 = b[k + 2], b3 = b[k + 3];
            for (int t = 0; t < L; ++t) {
                float o0, o1, o2, o3;
                dot4_f32_f32(r0, r1, r2, r3, x + static_cast<size_t>(t) * D, D, o0, o1, o2, o3);
                float * dt = dst + static_cast<size_t>(t) * H4 + k;
                dt[0] = b0 + o0; dt[1] = b1 + o1; dt[2] = b2 + o2; dt[3] = b3 + o3;
            }
        }
        for (; k < k1; ++k) {
            const float * rk = wih + static_cast<size_t>(k) * D;
            const float bk = b[k];
            for (int t = 0; t < L; ++t) {
                dst[static_cast<size_t>(t) * H4 + k] = bk + dot_f(rk, x + static_cast<size_t>(t) * D, D);
            }
        }
    };

    const int nt = (L >= 16) ? std::clamp(n_threads, 2, 8) : 1;
    if (nt <= 1) {
        compute_ih_range(w.f_wih.data(), w.f_b.data(), ih_f.data(), 0, H4);
        compute_ih_range(w.r_wih.data(), w.r_b.data(), ih_r.data(), 0, H4);
    } else {
        // Split 2 * H4 rows across nt threads (even split between fwd and rev)
        const int total_rows = 2 * H4;
        const int chunk = ((total_rows + nt - 1) / nt + 3) & ~3;
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(nt - 1));
        auto work_slice = [&](int r_begin, int r_end) {
            const int f_b = std::min(r_begin, H4), f_e = std::min(r_end, H4);
            if (f_b < f_e) compute_ih_range(w.f_wih.data(), w.f_b.data(), ih_f.data(), f_b, f_e);
            const int rv_b = std::max(0, r_begin - H4), rv_e = std::max(0, r_end - H4);
            if (rv_b < rv_e) compute_ih_range(w.r_wih.data(), w.r_b.data(), ih_r.data(), rv_b, rv_e);
        };
        for (int ti = 1; ti < nt; ++ti) {
            const int rb = ti * chunk;
            const int re = std::min(total_rows, rb + chunk);
            if (rb < re) workers.emplace_back(work_slice, rb, re);
        }
        work_slice(0, std::min(total_rows, chunk));
        for (auto & th : workers) th.join();
    }

    auto run_rec = [&](const std::vector<float> & ih,
                       const std::vector<float> & whh,
                       const std::vector<ggml_fp16_t> & whh_f16,
                       bool rev, int out_off) {
        std::vector<float> h(H, 0.0f), c(H, 0.0f), g(H4, 0.0f);
#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__F16C__))
        const bool use_f16 = (whh_f16.size() == whh.size());
#else
        const bool use_f16 = false;
        (void) whh_f16;
#endif
        for (int step = 0; step < L; ++step) {
            const int t = rev ? (L - 1 - step) : step;
            const float * iht = ih.data() + static_cast<size_t>(t) * H4;
            if (step == 0) {
                std::memcpy(g.data(), iht, static_cast<size_t>(H4) * sizeof(float));
            } else {
                int k = 0;
                if (use_f16) {
                    const ggml_fp16_t * wp = whh_f16.data();
                    for (; k + 4 <= H4; k += 4) {
                        float o0, o1, o2, o3;
                        dot4_f16_f32(wp + static_cast<size_t>(k + 0) * H,
                                     wp + static_cast<size_t>(k + 1) * H,
                                     wp + static_cast<size_t>(k + 2) * H,
                                     wp + static_cast<size_t>(k + 3) * H,
                                     h.data(), H, o0, o1, o2, o3);
                        g[k + 0] = iht[k + 0] + o0;
                        g[k + 1] = iht[k + 1] + o1;
                        g[k + 2] = iht[k + 2] + o2;
                        g[k + 3] = iht[k + 3] + o3;
                    }
                } else {
                    const float * wp = whh.data();
                    for (; k + 4 <= H4; k += 4) {
                        float o0, o1, o2, o3;
                        dot4_f32_f32(wp + static_cast<size_t>(k + 0) * H,
                                     wp + static_cast<size_t>(k + 1) * H,
                                     wp + static_cast<size_t>(k + 2) * H,
                                     wp + static_cast<size_t>(k + 3) * H,
                                     h.data(), H, o0, o1, o2, o3);
                        g[k + 0] = iht[k + 0] + o0;
                        g[k + 1] = iht[k + 1] + o1;
                        g[k + 2] = iht[k + 2] + o2;
                        g[k + 3] = iht[k + 3] + o3;
                    }
                }
                for (; k < H4; ++k) {
                    g[k] = iht[k] + dot_f(&whh[static_cast<size_t>(k) * H], h.data(), H);
                }
            }
            float * yt = out + static_cast<size_t>(t) * (2 * H) + out_off;
            for (int k = 0; k < H; ++k) {
                const float gi = sigmoid_f(g[k]);
                const float gf = sigmoid_f(g[H + k]);
                const float gg = std::tanh(g[2 * H + k]);
                const float go = sigmoid_f(g[3 * H + k]);
                c[k] = gf * c[k] + gi * gg;
                h[k] = go * std::tanh(c[k]);
                yt[k] = h[k];
            }
        }
    };

    if (L >= 8) {
        std::thread th([&]() { run_rec(ih_r, w.r_whh, w.r_whh_f16, true, H); });
        run_rec(ih_f, w.f_whh, w.f_whh_f16, false, 0);
        th.join();
    } else {
        run_rec(ih_f, w.f_whh, w.f_whh_f16, false, 0);
        run_rec(ih_r, w.r_whh, w.r_whh_f16, true, H);
    }
}

struct LinearCpu {
    int out_dim = 0;
    int in_dim  = 0;
    std::vector<float> w; // [out_dim, in_dim]
    std::vector<float> b; // [out_dim]

    void compute(const float * x, float * y) const {
        for (int o = 0; o < out_dim; ++o) {
            y[o] = b[o] + dot_f(&w[static_cast<size_t>(o) * in_dim], x, in_dim);
        }
    }
};

// Precomputed AdaIN1d per-channel affine parameters from style vector s [128]
struct AdaInParams {
    std::vector<float> gamma1; // 1 + gamma [C]
    std::vector<float> beta;   // beta [C]
};

static AdaInParams eval_adain(const LinearCpu & fc, const float * s128) {
    const int C = fc.out_dim / 2;
    std::vector<float> h(fc.out_dim);
    fc.compute(s128, h.data());
    AdaInParams p;
    p.gamma1.resize(C);
    p.beta.resize(C);
    for (int c = 0; c < C; ++c) {
        p.gamma1[c] = 1.0f + h[c];
        p.beta[c]   = h[C + c];
    }
    return p;
}

static void apply_ada_layernorm_cpu(float * x, int L, int C, const LinearCpu & fc, const float * s128) {
    const auto p = eval_adain(fc, s128);
    for (int t = 0; t < L; ++t) {
        float * row = x + static_cast<size_t>(t) * C;
        double mu = 0.0;
        for (int c = 0; c < C; ++c) mu += row[c];
        mu /= static_cast<double>(C);
        double var = 0.0;
        for (int c = 0; c < C; ++c) {
            const double d = row[c] - mu;
            var += d * d;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(var / static_cast<double>(C) + 1e-5));
        for (int c = 0; c < C; ++c) {
            row[c] = p.gamma1[c] * ((row[c] - static_cast<float>(mu)) * inv) + p.beta[c];
        }
    }
}

// ============================================================================
// Exact 20-point Periodic Hann STFT / iSTFT (n_fft=20, hop=5) + SineGen
// ============================================================================

struct Stft20 {
    static constexpr int N    = 20;
    static constexpr int HOP  = 5;
    static constexpr int BINS = 11;
    static constexpr int PAD  = 10;

    float win[N]{};
    float w2[N]{};
    float cos_t[BINS][N]{};
    float sin_t[BINS][N]{};

    Stft20() {
        for (int n = 0; n < N; ++n) {
            win[n] = 0.5f * (1.0f - std::cos(kTwoPi * static_cast<float>(n) / static_cast<float>(N)));
            w2[n]  = win[n] * win[n];
        }
        for (int k = 0; k < BINS; ++k) {
            for (int n = 0; n < N; ++n) {
                const float a = kTwoPi * static_cast<float>(k * n) / static_cast<float>(N);
                cos_t[k][n] = std::cos(a);
                sin_t[k][n] = std::sin(a);
            }
        }
    }

    // Forward STFT of x[L] (center=True, reflect pad=10) -> har [n_frames, 22] in GGML [W=n_frames, C=22]
    std::vector<float> forward_har_lc(std::span<const float> x, int & out_frames, int n_threads = 1) const {
        const int L = static_cast<int>(x.size());
        std::vector<float> xp(static_cast<size_t>(L + 2 * PAD));
        for (int i = 0; i < PAD; ++i) {
            const int src = std::min(L - 1, PAD - i);
            xp[i] = x[src];
        }
        std::memcpy(xp.data() + PAD, x.data(), static_cast<size_t>(L) * sizeof(float));
        for (int i = 0; i < PAD; ++i) {
            const int src = std::max(0, L - 2 - i);
            xp[PAD + L + i] = x[src];
        }

        out_frames = L / HOP + 1;
        // GGML [W=out_frames, C=22] -> channel c at offset c * out_frames + m
        std::vector<float> har(static_cast<size_t>(22) * out_frames, 0.0f);
        auto run_range = [&](int m0, int m1) {
            for (int m = m0; m < m1; ++m) {
                const float * seg = xp.data() + m * HOP;
                float xw[N];
                for (int n = 0; n < N; ++n) xw[n] = seg[n] * win[n];
                for (int k = 0; k < BINS; ++k) {
                    float re = 0.0f, im = 0.0f;
                    const float * ct = cos_t[k];
                    const float * st = sin_t[k];
                    for (int n = 0; n < N; ++n) {
                        re += xw[n] * ct[n];
                        im -= xw[n] * st[n];
                    }
                    har[static_cast<size_t>(k) * out_frames + m]        = std::sqrt(re * re + im * im);
                    har[static_cast<size_t>(BINS + k) * out_frames + m] = std::atan2(im, re);
                }
            }
        };
        const int nt = (n_threads > 1 && out_frames >= 2048) ? std::min(n_threads, 8) : 1;
        if (nt == 1) {
            run_range(0, out_frames);
        } else {
            std::vector<std::thread> pool;
            pool.reserve(static_cast<size_t>(nt - 1));
            for (int t = 1; t < nt; ++t) {
                const int m0 = (out_frames * t) / nt;
                const int m1 = (out_frames * (t + 1)) / nt;
                pool.emplace_back(run_range, m0, m1);
            }
            run_range(0, out_frames / nt);
            for (auto & th : pool) th.join();
        }
        return har;
    }

    // Inverse STFT from post [W=n_frames, C=22]: spec = exp(c=0..10), phase = sin(c=11..21)
    std::vector<float> inverse_from_post_lc(const float * post, int n_frames, int n_threads = 1) const {
        const int out_full = (n_frames - 1) * HOP + N;
        std::vector<float> y(out_full, 0.0f);
        std::vector<float> env(out_full, 0.0f);
        const float inv_n = 1.0f / static_cast<float>(N);

        const int nt = (n_threads > 1 && n_frames >= 4096) ? std::min(n_threads, 4) : 1;
        if (nt == 1) {
            for (int m = 0; m < n_frames; ++m) {
                float re[BINS], im[BINS];
                for (int k = 0; k < BINS; ++k) {
                    const float mag = std::exp(std::clamp(post[static_cast<size_t>(k) * n_frames + m], -20.0f, 20.0f));
                    const float ph  = std::sin(post[static_cast<size_t>(BINS + k) * n_frames + m]);
                    re[k] = mag * std::cos(ph);
                    im[k] = mag * std::sin(ph);
                }
                const int base = m * HOP;
                for (int n = 0; n < N; ++n) {
                    float val = re[0] + ((n & 1) ? -re[BINS - 1] : re[BINS - 1]);
                    for (int k = 1; k < BINS - 1; ++k) {
                        val += 2.0f * (re[k] * cos_t[k][n] - im[k] * sin_t[k][n]);
                    }
                    y[base + n]   += (val * inv_n) * win[n];
                    env[base + n] += w2[n];
                }
            }
        } else {
            // Compute per-frame windowed time-domain frames in parallel, then deterministic OLA sum
            std::vector<float> frames(static_cast<size_t>(n_frames) * N);
            auto run_idft = [&](int m0, int m1) {
                for (int m = m0; m < m1; ++m) {
                    float re[BINS], im[BINS];
                    for (int k = 0; k < BINS; ++k) {
                        const float mag = std::exp(std::clamp(post[static_cast<size_t>(k) * n_frames + m], -20.0f, 20.0f));
                        const float ph  = std::sin(post[static_cast<size_t>(BINS + k) * n_frames + m]);
                        re[k] = mag * std::cos(ph);
                        im[k] = mag * std::sin(ph);
                    }
                    float * dst = frames.data() + static_cast<size_t>(m) * N;
                    for (int n = 0; n < N; ++n) {
                        float val = re[0] + ((n & 1) ? -re[BINS - 1] : re[BINS - 1]);
                        for (int k = 1; k < BINS - 1; ++k) {
                            val += 2.0f * (re[k] * cos_t[k][n] - im[k] * sin_t[k][n]);
                        }
                        dst[n] = (val * inv_n) * win[n];
                    }
                }
            };
            std::vector<std::thread> pool;
            pool.reserve(static_cast<size_t>(nt - 1));
            for (int t = 1; t < nt; ++t) {
                pool.emplace_back(run_idft, (n_frames * t) / nt, (n_frames * (t + 1)) / nt);
            }
            run_idft(0, n_frames / nt);
            for (auto & th : pool) th.join();
            for (int m = 0; m < n_frames; ++m) {
                const int base = m * HOP;
                const float * src = frames.data() + static_cast<size_t>(m) * N;
                for (int n = 0; n < N; ++n) {
                    y[base + n]   += src[n];
                    env[base + n] += w2[n];
                }
            }
        }

        const int wav_len = (n_frames - 1) * HOP;
        std::vector<float> wav(wav_len, 0.0f);
        for (int i = 0; i < wav_len; ++i) {
            const float e = env[PAD + i];
            wav[i] = (e > 1e-8f) ? (y[PAD + i] / e) : 0.0f;
        }
        return wav;
    }
};

// Exact SineGen + SourceModuleHnNSF from hexgrad/kokoro istftnet.py
std::vector<float> run_sine_gen(
    std::span<const float> f0_2t,
    const float *          src_w9,
    float                  src_b,
    uint64_t               rng_seed,
    bool                   zero_noise,
    int                    n_threads = 1,
    bool                   fast_path = true) {
    constexpr int   kScale = 300;
    constexpr int   kDim   = 9;
    constexpr float kSr    = 24000.0f;
    constexpr float kAmp   = 0.1f;
    constexpr float kNstd  = 0.003f;
    constexpr float kVth   = 10.0f;

    const int T2   = static_cast<int>(f0_2t.size());
    const int Nwav = T2 * kScale;

    // rad_low[t, h] after align_corners=False linear downsample by 1/300:
    std::vector<float> phase_low(static_cast<size_t>(T2) * kDim, 0.0f);
    double acc[kDim]{};
    for (int t = 0; t < T2; ++t) {
        const double f0 = static_cast<double>(f0_2t[t]);
        for (int h = 0; h < kDim; ++h) {
            double r = std::fmod(f0 * static_cast<double>(h + 1) / static_cast<double>(kSr), 1.0);
            if (r < 0.0) r += 1.0;
            acc[h] += r;
            phase_low[static_cast<size_t>(t) * kDim + h] = static_cast<float>(acc[h] * static_cast<double>(kTwoPi) * kScale);
        }
    }

    std::vector<float> har_source(Nwav, 0.0f);
    if (!fast_path) {
        std::mt19937_64 rng(rng_seed);
        std::normal_distribution<float> norm(0.0f, 1.0f);
        for (int k = 0; k < Nwav; ++k) {
            const float f0 = f0_2t[k / kScale];
            const float uv = (f0 > kVth) ? 1.0f : 0.0f;
            const float n_amp = uv * kNstd + (1.0f - uv) * (kAmp / 3.0f);

            float src = (static_cast<float>(k) + 0.5f) / static_cast<float>(kScale) - 0.5f;
            src = std::clamp(src, 0.0f, static_cast<float>(T2 - 1));
            const int i0 = static_cast<int>(src);
            const int i1 = std::min(T2 - 1, i0 + 1);
            const float fr = src - static_cast<float>(i0);
            const float * p0 = &phase_low[static_cast<size_t>(i0) * kDim];
            const float * p1 = &phase_low[static_cast<size_t>(i1) * kDim];

            float sum = src_b;
            for (int h = 0; h < kDim; ++h) {
                const float ph = p0[h] + fr * (p1[h] - p0[h]);
                const float n  = zero_noise ? 0.0f : (n_amp * norm(rng));
                const float sw = (std::sin(ph) * kAmp) * uv + n;
                sum += src_w9[h] * sw;
            }
            har_source[k] = std::tanh(sum);
        }
        return har_source;
    }

    // Fast parallel path: exact harmonic phase interpolation, skips 9x sin() on unvoiced blocks,
    // and collapses sum_h(src_w9[h] * N(0,1)) into exact distribution-equivalent ||src_w9||_2 * N(0,1)
    // via Box-Muller SplitMix64 (zero_noise=true remains bit-exact!).
    float w_norm2 = 0.0f;
    for (int h = 0; h < kDim; ++h) w_norm2 += src_w9[h] * src_w9[h];
    const float w_norm = std::sqrt(w_norm2);
    const float inv_scale = 1.0f / static_cast<float>(kScale);
    const float max_idx   = static_cast<float>(T2 - 1);

    auto run_blocks = [&](int b0, int b1, int tid) {
        uint64_t s = rng_seed ^ (static_cast<uint64_t>(tid + 1) * 0x9e3779b97f4a7c15ULL);
        auto next_u64 = [&]() -> uint64_t {
            s += 0x9e3779b97f4a7c15ULL;
            uint64_t z = s;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        };
        bool has_spare = false;
        float spare = 0.0f;
        auto next_gauss = [&]() -> float {
            if (has_spare) { has_spare = false; return spare; }
            const float u1 = std::max(1e-7f, static_cast<float>((next_u64() >> 11) * (1.0 / 9007199254740992.0)));
            const float u2 = static_cast<float>((next_u64() >> 11) * (1.0 / 9007199254740992.0));
            const float r  = std::sqrt(-2.0f * std::log(u1));
            const float th = kTwoPi * u2;
            spare = r * std::sin(th);
            has_spare = true;
            return r * std::cos(th);
        };

        for (int t = b0; t < b1; ++t) {
            const bool voiced = (f0_2t[t] > kVth);
            const float n_sig = (voiced ? kNstd : (kAmp / 3.0f)) * w_norm;
            const int k_base = t * kScale;
            if (!voiced) {
                if (zero_noise) {
                    const float c = std::tanh(src_b);
                    for (int j = 0; j < kScale; ++j) har_source[k_base + j] = c;
                } else {
                    for (int j = 0; j < kScale; ++j) {
                        har_source[k_base + j] = std::tanh(src_b + n_sig * next_gauss());
                    }
                }
                continue;
            }
            for (int j = 0; j < kScale; ++j) {
                const int k = k_base + j;
                float src = (static_cast<float>(k) + 0.5f) * inv_scale - 0.5f;
                if (src < 0.0f) src = 0.0f;
                else if (src > max_idx) src = max_idx;
                const int i0 = static_cast<int>(src);
                const int i1 = (i0 + 1 < T2) ? (i0 + 1) : (T2 - 1);
                const float fr = src - static_cast<float>(i0);
                const float * p0 = &phase_low[static_cast<size_t>(i0) * kDim];
                const float * p1 = &phase_low[static_cast<size_t>(i1) * kDim];
                float sum = src_b + (zero_noise ? 0.0f : (n_sig * next_gauss()));
                for (int h = 0; h < kDim; ++h) {
                    const float ph = p0[h] + fr * (p1[h] - p0[h]);
                    sum += (src_w9[h] * kAmp) * std::sin(ph);
                }
                har_source[k] = std::tanh(sum);
            }
        }
    };

    const int nt = (n_threads > 1 && T2 >= 64) ? std::min(n_threads, 8) : 1;
    if (nt == 1) {
        run_blocks(0, T2, 0);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(nt - 1));
        for (int th = 1; th < nt; ++th) {
            pool.emplace_back(run_blocks, (T2 * th) / nt, (T2 * (th + 1)) / nt, th);
        }
        run_blocks(0, T2 / nt, 0);
        for (auto & th : pool) th.join();
    }
    return har_source;
}

// ============================================================================
// GGML Graph Building Helpers (100% standard ops: Vulkan + Metal + CPU!)
// ============================================================================

// Conv1d on x [L, IC] with w [K, IC, OC], optional b [OC] -> [OW, OC]
// On GPU (use_lc_gemm=true), uses im2col -> [K*IC, OW] and mul_mat(im2d, w2d) -> [OW, OC] directly (zero transpose!)
ggml_tensor * conv1d_lc(
    ggml_context * ctx,
    ggml_tensor *  x_lc,
    ggml_tensor *  w,
    ggml_tensor *  b,
    int            stride,
    int            pad,
    int            dilation,
    bool           use_lc_gemm = false) {
    const int64_t L  = x_lc->ne[0];
    const int64_t K  = w->ne[0];
    const int64_t IC = w->ne[1];
    const int64_t OC = w->ne[2];

    if (K == 1 && stride == 1 && pad == 0 && dilation == 1) {
        ggml_tensor * xt   = ggml_cont(ctx, ggml_transpose(ctx, x_lc)); // [IC, L]
        ggml_tensor * w2d  = ggml_reshape_2d(ctx, w, IC, OC);          // [IC, OC]
        ggml_tensor * y_cl = ggml_mul_mat(ctx, w2d, xt);               // [OC, L]
        if (b) y_cl = ggml_add(ctx, y_cl, ggml_reshape_2d(ctx, b, OC, 1));
        return ggml_cont(ctx, ggml_transpose(ctx, y_cl));              // [L, OC]
    }

    const ggml_type im_type = (use_lc_gemm && w->type == GGML_TYPE_F16) ? GGML_TYPE_F16 : GGML_TYPE_F32;
    ggml_tensor * x3d  = ggml_reshape_3d(ctx, x_lc, L, IC, 1);
    ggml_tensor * im   = ggml_im2col(ctx, w, x3d, stride, 0, pad, 0, dilation, 0, false, im_type);
    const int64_t OW   = im->ne[1];
    ggml_tensor * w2d  = ggml_reshape_2d(ctx, w, K * IC, OC);
    ggml_tensor * im2d = ggml_reshape_2d(ctx, im, K * IC, OW);
    if (use_lc_gemm && im_type == w->type) {
        // Direct [OW, OC] output with ZERO post-GEMM transpose (F16xF16 or F32xF32)!
        ggml_tensor * y_lc = ggml_mul_mat(ctx, im2d, w2d); // [OW, OC]
        if (b) y_lc = ggml_add(ctx, y_lc, ggml_reshape_2d(ctx, b, 1, OC));
        return y_lc;
    }
    ggml_tensor * y_cl = ggml_mul_mat(ctx, w2d, im2d); // [OC, OW]
    if (b) y_cl = ggml_add(ctx, y_cl, ggml_reshape_2d(ctx, b, OC, 1));
    return ggml_cont(ctx, ggml_transpose(ctx, y_cl)); // [OW, OC]
}

// ConvTranspose1d on x [L, IC] with F32 w [K, OC, IC], b [OC], stride s, crop pad -> [L*s, OC]
ggml_tensor * conv_transpose1d_lc(
    ggml_context * ctx,
    ggml_tensor *  x_lc,
    ggml_tensor *  w,
    ggml_tensor *  b,
    int            stride,
    int            pad) {
    const int64_t L  = x_lc->ne[0];
    const int64_t OC = w->ne[1];
    ggml_tensor * up = ggml_conv_transpose_1d(ctx, w, x_lc, stride, 0, 1); // [(L-1)*s+K, OC]
    const int64_t out_L = L * stride;
    if (pad > 0) {
        up = ggml_cont(ctx, ggml_view_2d(ctx, up, out_L, OC, up->nb[1], static_cast<size_t>(pad) * sizeof(float)));
    }
    if (b) up = ggml_add(ctx, up, ggml_reshape_2d(ctx, b, 1, OC));
    return up;
}

// AdaIN1d on x [T, C] with precomputed gamma1 [1, C] and beta [1, C]
ggml_tensor * adain1d_lc(ggml_context * ctx, ggml_tensor * x_lc, ggml_tensor * g1, ggml_tensor * beta) {
    ggml_tensor * n = ggml_norm(ctx, x_lc, 1e-5f); // InstanceNorm1d across ne[0] = T
    return ggml_add(ctx, ggml_mul(ctx, n, g1), beta);
}

// Snake1D on x [T, C] with alpha [1, C] and inv_alpha [1, C]
// On GPU: 5-op graph fuses into SNAKE MUL shader. On CPU: single-pass AVX-512/AVX2/NEON custom op.
ggml_tensor * snake1d_lc(ggml_context * ctx, ggml_tensor * x_lc, ggml_tensor * alpha, ggml_tensor * inv_alpha, bool is_gpu) {
    return llama_voice::cpu_vocoder::apply_snake_lc_maybe_cpu_fused(ctx, x_lc, alpha, inv_alpha, is_gpu);
}

// Nearest 2x upsample strictly along ne[0] (T -> 2T), preserving ne[1] (C)
ggml_tensor * upsample2x_nearest_lc(ggml_context * ctx, ggml_tensor * x_lc) {
    const int64_t T = x_lc->ne[0];
    const int64_t C = x_lc->ne[1];
    ggml_tensor * x3  = ggml_reshape_3d(ctx, x_lc, 1, T, C);
    ggml_tensor * dup = ggml_concat(ctx, x3, x3, 0); // [2, T, C]
    return ggml_reshape_2d(ctx, dup, 2 * T, C);
}

// Exact depthwise ConvTranspose1d(C, C, k=3, s=2, p=1, out_p=1) purely in GGML ops!
// y[2t] = w1*x[t] + b;  y[2t+1] = w2*x[t] + w0*x[t+1] + b (x[T]=0)
ggml_tensor * dw_pool_upsample_lc(
    ggml_context * ctx,
    ggml_tensor *  x_lc,
    ggml_tensor *  w0_1c,
    ggml_tensor *  w1_1c,
    ggml_tensor *  w2_1c,
    ggml_tensor *  b_1c,
    ggml_tensor *  zero_1c) {
    const int64_t T = x_lc->ne[0];
    const int64_t C = x_lc->ne[1];
    ggml_tensor * y_even = ggml_add(ctx, ggml_mul(ctx, x_lc, w1_1c), b_1c); // [T, C]
    ggml_tensor * x_next = zero_1c;
    if (T > 1) {
        ggml_tensor * tail = ggml_cont(ctx, ggml_view_2d(ctx, x_lc, T - 1, C, x_lc->nb[1], sizeof(float)));
        x_next = ggml_concat(ctx, tail, zero_1c, 0); // [T, C]
    }
    ggml_tensor * y_odd = ggml_add(ctx, ggml_add(ctx, ggml_mul(ctx, x_lc, w2_1c), ggml_mul(ctx, x_next, w0_1c)), b_1c);
    ggml_tensor * st = ggml_concat(ctx, ggml_reshape_3d(ctx, y_even, 1, T, C), ggml_reshape_3d(ctx, y_odd, 1, T, C), 0);
    return ggml_reshape_2d(ctx, st, 2 * T, C); // [2T, C]
}

struct AdainResBlkW {
    ggml_tensor * c1_w = nullptr, * c1_b = nullptr;
    ggml_tensor * c2_w = nullptr, * c2_b = nullptr;
    ggml_tensor * sc_w = nullptr;
    LinearCpu     n1_fc, n2_fc;
    bool          upsample = false;
    // Split depthwise pool weights [1, C] on backend when upsample=true
    ggml_tensor * pool_w0 = nullptr, * pool_w1 = nullptr, * pool_w2 = nullptr, * pool_b = nullptr;
};

struct GenResBlkW {
    ggml_tensor * c1_w[3]{}, * c1_b[3]{};
    ggml_tensor * c2_w[3]{}, * c2_b[3]{};
    LinearCpu     a1_fc[3], a2_fc[3];
    ggml_tensor * al1[3]{}, * inv_al1[3]{};
    ggml_tensor * al2[3]{}, * inv_al2[3]{};
};

// Helper to copy a GGUF tensor directly to host float vector (supports F32, F16, BF16, Q8_0, Q5_0, Q4_0, K-quants)
std::vector<float> read_tensor_f32(std::ifstream & f, uint64_t data_off, gguf_context * gctx, ggml_context * meta_ctx, const std::string & name, int64_t * out_ne = nullptr) {
    const int64_t tid = gguf_find_tensor(gctx, name.c_str());
    if (tid < 0) throw std::runtime_error("Kokoro GGUF missing tensor: " + name);
    const ggml_type tp = gguf_get_tensor_type(gctx, tid);
    const size_t nbytes = gguf_get_tensor_size(gctx, tid);
    const uint64_t off  = data_off + gguf_get_tensor_offset(gctx, tid);
    f.seekg(static_cast<std::streamoff>(off));
    if (tp == GGML_TYPE_F32) {
        std::vector<float> out(nbytes / sizeof(float));
        f.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(nbytes));
        if (out_ne) *out_ne = static_cast<int64_t>(out.size());
        return out;
    } else if (tp == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(nbytes / sizeof(ggml_fp16_t));
        f.read(reinterpret_cast<char *>(tmp.data()), static_cast<std::streamsize>(nbytes));
        std::vector<float> out(tmp.size());
        for (size_t i = 0; i < tmp.size(); ++i) out[i] = ggml_fp16_to_fp32(tmp[i]);
        if (out_ne) *out_ne = static_cast<int64_t>(out.size());
        return out;
    }
    const ggml_type_traits * traits = ggml_get_type_traits(tp);
    ggml_tensor * mt = meta_ctx ? ggml_get_tensor(meta_ctx, name.c_str()) : nullptr;
    if (traits && traits->to_float && mt) {
        const int64_t nel = ggml_nelements(mt);
        std::vector<uint8_t> raw(nbytes);
        f.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(nbytes));
        std::vector<float> out(static_cast<size_t>(nel));
        traits->to_float(raw.data(), out.data(), nel);
        if (out_ne) *out_ne = nel;
        return out;
    }
    throw std::runtime_error("Unsupported tensor dtype for host read: " + name);
}

std::vector<uint8_t> read_tensor_bytes(std::ifstream & f, uint64_t data_off, gguf_context * gctx, const std::string & name) {
    const int64_t tid = gguf_find_tensor(gctx, name.c_str());
    if (tid < 0) return {};
    const size_t nbytes = gguf_get_tensor_size(gctx, tid);
    const uint64_t off  = data_off + gguf_get_tensor_offset(gctx, tid);
    std::vector<uint8_t> out(nbytes);
    f.seekg(static_cast<std::streamoff>(off));
    f.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(nbytes));
    return out;
}

} // namespace

// ============================================================================
// KokoroTtsModel::Impl
// ============================================================================

struct KokoroTtsModel::Impl {
    uint32_t sample_rate_val = 24000;
    uint32_t plbert_layers   = 12;
    uint32_t plbert_heads    = 12;
    uint32_t plbert_hidden   = 768;
    int      cpu_threads     = 8;
    std::string backend_name_str;

    ggml_backend_t        backend      = nullptr;
    bool                  owns_backend = true;
    bool                  is_gpu       = false;
    ggml_context *        ctx_weights  = nullptr;
    ggml_backend_buffer_t buf_weights  = nullptr;
    ggml_context *        ctx_derived  = nullptr; // inv_alpha, split pool_w0/1/2
    ggml_backend_buffer_t buf_derived  = nullptr;
    mutable ggml_gallocr_t allocr      = nullptr;
    mutable bool          owns_allocr  = true;

    // Frontend & Voices (host RAM)
    std::unordered_map<uint32_t, int32_t> vocab;
    std::vector<KokoroVoiceInfo>          voice_list;
    std::unordered_map<std::string, std::vector<float>> voice_packs; // [510 * 256]
    AccentFrontend fe_us, fe_gb;
    Stft20         stft20;

    // Host-side embeddings & BiLSTMs & AdaLayerNorm/small projs
    std::vector<float> bert_emb_word, bert_emb_pos, bert_emb_type, bert_emb_ln_w, bert_emb_ln_b;
    std::vector<float> tenc_emb; // [178, 512]
    BiLstmW            tenc_lstm;
    BiLstmW            denc_lstm[3];
    LinearCpu          denc_norm[3];
    BiLstmW            dur_lstm;
    LinearCpu          dur_proj;
    BiLstmW            shared_lstm;
    std::vector<float> f0_proj_w, f0_proj_b, n_proj_w, n_proj_b;
    std::vector<float> gen_src_w, gen_src_b;

    // Backend tensors: PL-BERT + bert_enc
    bool          use_kokoro_opt = true;
    ggml_tensor * bert_in_w = nullptr, * bert_in_b = nullptr;
    ggml_tensor * bert_q_w = nullptr, * bert_q_b = nullptr;
    ggml_tensor * bert_k_w = nullptr, * bert_k_b = nullptr;
    ggml_tensor * bert_v_w = nullptr, * bert_v_b = nullptr;
    ggml_tensor * bert_qkv_w = nullptr, * bert_qkv_b = nullptr; // load-time fused [768, 2304], 0 extra VRAM!
    ggml_tensor * bert_o_w = nullptr, * bert_o_b = nullptr;
    ggml_tensor * bert_aln_w = nullptr, * bert_aln_b = nullptr;
    ggml_tensor * bert_ff1_w = nullptr, * bert_ff1_b = nullptr;
    ggml_tensor * bert_ff2_w = nullptr, * bert_ff2_b = nullptr;
    ggml_tensor * bert_fln_w = nullptr, * bert_fln_b = nullptr;
    ggml_tensor * bert_enc_w = nullptr, * bert_enc_b = nullptr;

    // Backend tensors: TextEncoder CNN
    ggml_tensor * tenc_c_w[3]{}, * tenc_c_b[3]{}, * tenc_ln_w[3]{}, * tenc_ln_b[3]{};

    // Backend tensors: Predictor F0 & N
    AdainResBlkW pred_f0[3], pred_n[3];

    // Backend tensors: Decoder
    ggml_tensor * dec_f0_w = nullptr, * dec_f0_b = nullptr;
    ggml_tensor * dec_n_w  = nullptr, * dec_n_b  = nullptr;
    ggml_tensor * dec_asr_w = nullptr, * dec_asr_b = nullptr;
    AdainResBlkW  dec_enc, dec_d[4];

    // Backend tensors: Generator
    bool          use_col2im_ups   = true;
    ggml_tensor * gen_ups_w[2]{}, * gen_ups_w_gemm[2]{}, * gen_ups_b[2]{};
    int           gen_ups_oc[2]{256, 128};
    ggml_tensor * gen_nconv_w[2]{}, * gen_nconv_b[2]{};
    GenResBlkW    gen_nres[2];
    GenResBlkW    gen_res[6];
    ggml_tensor * gen_stage_bias[2]{}; // exact algebraically folded [1, 256] / [1, 128] stage bias!
    ggml_tensor * gen_post_w = nullptr, * gen_post_b = nullptr;

    ~Impl() { reset(); }

    void reset() {
        if (allocr) {
            if (owns_allocr) ggml_gallocr_free(allocr);
            allocr      = nullptr;
            owns_allocr = true;
        }
        if (buf_derived) { ggml_backend_buffer_free(buf_derived); buf_derived = nullptr; }
        if (ctx_derived) { ggml_free(ctx_derived); ctx_derived = nullptr; }
        if (buf_weights) { ggml_backend_buffer_free(buf_weights); buf_weights = nullptr; }
        if (ctx_weights) { ggml_free(ctx_weights); ctx_weights = nullptr; }
        if (backend) {
            if (owns_backend) ggml_backend_free(backend);
            backend      = nullptr;
            owns_backend = true;
        }
        voice_list.clear();
        voice_packs.clear();
        vocab.clear();
    }

    // Graph helper: build one AdainResBlk1d on backend, registering AdaIN input tensors for upload
    struct PendingUpload {
        ggml_tensor *      tensor = nullptr;
        std::vector<float> data;
    };

    ggml_tensor * build_adain_resblk(
        ggml_context *               ctx,
        ggml_tensor *                x_lc,
        const AdainResBlkW &         blk,
        const float *                s128,
        std::vector<PendingUpload> & uploads) const {
        const auto p1 = eval_adain(blk.n1_fc, s128);
        const auto p2 = eval_adain(blk.n2_fc, s128);
        const int64_t C1 = static_cast<int64_t>(p1.gamma1.size());
        const int64_t C2 = static_cast<int64_t>(p2.gamma1.size());

        auto add_1c = [&](const std::vector<float> & v) -> ggml_tensor * {
            ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, static_cast<int64_t>(v.size()));
            ggml_set_input(t);
            uploads.push_back({t, v});
            return t;
        };

        // Residual path (c1_b cancels identically in subsequent InstanceNorm1d when use_kokoro_opt is ON!)
        ggml_tensor * h = adain1d_lc(ctx, x_lc, add_1c(p1.gamma1), add_1c(p1.beta));
        h = ggml_leaky_relu(ctx, h, 0.2f, false);
        if (blk.upsample) {
            std::vector<float> z(static_cast<size_t>(C1), 0.0f);
            h = dw_pool_upsample_lc(ctx, h, blk.pool_w0, blk.pool_w1, blk.pool_w2, blk.pool_b, add_1c(z));
        }
        h = conv1d_lc(ctx, h, blk.c1_w, use_kokoro_opt ? nullptr : blk.c1_b, 1, 1, 1, is_gpu);
        h = adain1d_lc(ctx, h, add_1c(p2.gamma1), add_1c(p2.beta));
        h = ggml_leaky_relu(ctx, h, 0.2f, false);
        h = conv1d_lc(ctx, h, blk.c2_w, blk.c2_b, 1, 1, 1, is_gpu);

        // Shortcut path
        ggml_tensor * sc = x_lc;
        if (blk.upsample) sc = upsample2x_nearest_lc(ctx, sc);
        if (blk.sc_w)     sc = conv1d_lc(ctx, sc, blk.sc_w, nullptr, 1, 0, 1, is_gpu);

        (void) C2;
        return ggml_scale(ctx, ggml_add(ctx, h, sc), kInvSqrt2);
    }

    ggml_tensor * build_gen_resblk(
        ggml_context *               ctx,
        ggml_tensor *                x_lc,
        const GenResBlkW &           blk,
        const float *                s128,
        std::vector<PendingUpload> & uploads,
        bool                         fold_biases = false,
        ggml_tensor *                pre_norm0   = nullptr) const {
        constexpr int kDil[3] = {1, 3, 5};
        auto add_1c = [&](const std::vector<float> & v) -> ggml_tensor * {
            ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, static_cast<int64_t>(v.size()));
            ggml_set_input(t);
            uploads.push_back({t, v});
            return t;
        };
        ggml_tensor * x = x_lc;
        for (int j = 0; j < 3; ++j) {
            const int K  = static_cast<int>(blk.c1_w[j]->ne[0]);
            const int p1 = (K * kDil[j] - kDil[j]) / 2;
            const int p2 = (K - 1) / 2;
            const auto a1 = eval_adain(blk.a1_fc[j], s128);
            const auto a2 = eval_adain(blk.a2_fc[j], s128);
            ggml_tensor * xt = (j == 0 && pre_norm0)
                ? ggml_add(ctx, ggml_mul(ctx, pre_norm0, add_1c(a1.gamma1)), add_1c(a1.beta))
                : adain1d_lc(ctx, x, add_1c(a1.gamma1), add_1c(a1.beta));
            xt = snake1d_lc(ctx, xt, blk.al1[j], blk.inv_al1[j], is_gpu);
            xt = conv1d_lc(ctx, xt, blk.c1_w[j], fold_biases ? nullptr : blk.c1_b[j], 1, p1, kDil[j], is_gpu);
            xt = adain1d_lc(ctx, xt, add_1c(a2.gamma1), add_1c(a2.beta));
            xt = snake1d_lc(ctx, xt, blk.al2[j], blk.inv_al2[j], is_gpu);
            xt = conv1d_lc(ctx, xt, blk.c2_w[j], fold_biases ? nullptr : blk.c2_b[j], 1, p2, 1, is_gpu);
            x  = ggml_add(ctx, xt, x);
        }
        return x;
    }

    // Stage A: PL-BERT (12 shared layers + bert_enc) + TextEncoder 3x CNN -> d_en [L, 512], tenc_cnn [L, 512]
    void run_stage_a(
        const std::vector<int32_t> & full_ids,
        std::vector<float> &         d_en_out,
        std::vector<float> &         tenc_cnn_out) const {
        const int L = static_cast<int>(full_ids.size());

        // Host embedding lookup + LayerNorm(128, eps=1e-12) for ALBERT, and [L, 512] lookup for TextEncoder
        std::vector<float> bert_in_128(static_cast<size_t>(L) * 128);
        std::vector<float> tenc_in_lc(static_cast<size_t>(L) * 512);
        for (int t = 0; t < L; ++t) {
            const int id = std::clamp(full_ids[t], 0, 177);
            double mu = 0.0;
            float tmp[128];
            for (int d = 0; d < 128; ++d) {
                tmp[d] = bert_emb_word[id * 128 + d] + bert_emb_pos[t * 128 + d] + bert_emb_type[d];
                mu += tmp[d];
            }
            mu /= 128.0;
            double var = 0.0;
            for (int d = 0; d < 128; ++d) { const double df = tmp[d] - mu; var += df * df; }
            const float inv = static_cast<float>(1.0 / std::sqrt(var / 128.0 + 1e-12));
            for (int d = 0; d < 128; ++d) {
                bert_in_128[static_cast<size_t>(t) * 128 + d] =
                    bert_emb_ln_w[d] * ((tmp[d] - static_cast<float>(mu)) * inv) + bert_emb_ln_b[d];
            }
            for (int c = 0; c < 512; ++c) {
                tenc_in_lc[static_cast<size_t>(c) * L + t] = tenc_emb[static_cast<size_t>(id) * 512 + c];
            }
        }

        const size_t max_nodes = 2048;
        const size_t ctx_sz    = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        std::vector<uint8_t> buf(ctx_sz);
        ggml_context * ctx = ggml_init({ctx_sz, buf.data(), true});

        // 1. PL-BERT: [128, L] -> [768, L] -> 12 shared ALBERT layers -> [512, L]
        ggml_tensor * tb_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, L);
        ggml_set_input(tb_in);
        ggml_tensor * x = ggml_add(ctx, ggml_mul_mat(ctx, bert_in_w, tb_in), bert_in_b); // [768, L]

        const int64_t nh = static_cast<int64_t>(plbert_heads);
        const int64_t hd = static_cast<int64_t>(plbert_hidden / plbert_heads);
        const float   sc = 1.0f / std::sqrt(static_cast<float>(hd));

        for (uint32_t lay = 0; lay < plbert_layers; ++lay) {
            ggml_tensor * q = nullptr;
            ggml_tensor * k = nullptr;
            ggml_tensor * v = nullptr;
            if (bert_qkv_w && bert_qkv_b) {
                ggml_tensor * qkv = ggml_add(ctx, ggml_mul_mat(ctx, bert_qkv_w, x), bert_qkv_b); // [3*D, L]
                const int64_t D = static_cast<int64_t>(plbert_hidden);
                q = ggml_view_3d(ctx, qkv, hd, nh, L, hd * sizeof(float), qkv->nb[1], 0);
                k = ggml_view_3d(ctx, qkv, hd, nh, L, hd * sizeof(float), qkv->nb[1], static_cast<size_t>(D) * sizeof(float));
                v = ggml_view_3d(ctx, qkv, hd, nh, L, hd * sizeof(float), qkv->nb[1], static_cast<size_t>(2 * D) * sizeof(float));
            } else {
                q = ggml_reshape_3d(ctx, ggml_add(ctx, ggml_mul_mat(ctx, bert_q_w, x), bert_q_b), hd, nh, L);
                k = ggml_reshape_3d(ctx, ggml_add(ctx, ggml_mul_mat(ctx, bert_k_w, x), bert_k_b), hd, nh, L);
                v = ggml_reshape_3d(ctx, ggml_add(ctx, ggml_mul_mat(ctx, bert_v_w, x), bert_v_b), hd, nh, L);
            }

            q = ggml_permute(ctx, q, 0, 2, 1, 3); // [hd, L, nh]
            k = ggml_permute(ctx, k, 0, 2, 1, 3); // [hd, L, nh]
            v = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3)); // [L, hd, nh]

            ggml_tensor * kq = ggml_mul_mat(ctx, k, q); // [L, L, nh]
            kq = ggml_soft_max_ext(ctx, kq, nullptr, sc, 0.0f);
            ggml_tensor * av = ggml_mul_mat(ctx, v, kq); // [hd, L, nh]
            av = ggml_cont(ctx, ggml_permute(ctx, av, 0, 2, 1, 3)); // [hd, nh, L]
            av = ggml_reshape_2d(ctx, av, plbert_hidden, L);

            ggml_tensor * ao = ggml_add(ctx, ggml_mul_mat(ctx, bert_o_w, av), bert_o_b);
            x = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, ggml_add(ctx, x, ao), 1e-12f), bert_aln_w), bert_aln_b);

            ggml_tensor * ff = ggml_gelu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, bert_ff1_w, x), bert_ff1_b));
            ff = ggml_add(ctx, ggml_mul_mat(ctx, bert_ff2_w, ff), bert_ff2_b);
            x = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, ggml_add(ctx, x, ff), 1e-12f), bert_fln_w), bert_fln_b);
        }
        ggml_tensor * d_en = ggml_add(ctx, ggml_mul_mat(ctx, bert_enc_w, x), bert_enc_b); // [512, L]
        ggml_set_output(d_en);

        // 2. TextEncoder 3x [Conv1d(512->512, k=5, p=2), LayerNorm(512, eps=1e-5 over C), LeakyReLU(0.2)]
        ggml_tensor * tt_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L, 512);
        ggml_set_input(tt_in);
        ggml_tensor * tx = tt_in; // [L, 512]
        for (int i = 0; i < 3; ++i) {
            tx = conv1d_lc(ctx, tx, tenc_c_w[i], tenc_c_b[i], 1, 2, 1, is_gpu); // [L, 512]
            // Channel LayerNorm over C=512: transpose to [512, L], norm(1e-5), affine, LeakyReLU(0.2)
            ggml_tensor * tcl = ggml_cont(ctx, ggml_transpose(ctx, tx)); // [512, L]
            tcl = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, tcl, 1e-5f), tenc_ln_w[i]), tenc_ln_b[i]);
            tcl = ggml_leaky_relu(ctx, tcl, 0.2f, false);
            if (i < 2) {
                tx = ggml_cont(ctx, ggml_transpose(ctx, tcl)); // [L, 512]
            } else {
                tx = tcl; // Output [512, L] directly for CPU BiLSTM [L, 512]!
            }
        }
        ggml_set_output(tx);

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        ggml_build_forward_expand(gf, d_en);
        ggml_build_forward_expand(gf, tx);

        if (!allocr) {
            allocr      = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            owns_allocr = true;
        }
        if (!ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("Kokoro Stage A alloc failed");
        }
        ggml_backend_tensor_set(tb_in, bert_in_128.data(), 0, bert_in_128.size() * sizeof(float));
        ggml_backend_tensor_set(tt_in, tenc_in_lc.data(), 0, tenc_in_lc.size() * sizeof(float));
        ggml_backend_graph_compute(backend, gf);

        d_en_out.resize(static_cast<size_t>(L) * 512);
        tenc_cnn_out.resize(static_cast<size_t>(L) * 512);
        ggml_backend_tensor_get(d_en, d_en_out.data(), 0, d_en_out.size() * sizeof(float));
        ggml_backend_tensor_get(tx, tenc_cnn_out.data(), 0, tenc_cnn_out.size() * sizeof(float));

        ggml_free(ctx);
    }

    // Stage C: F0 & N AdainResBlk1d branches -> F0_pred [2T], N_pred [2T]
    void run_stage_c(
        const std::vector<float> & sh_tl, // [T, 512] row-major (time outer)
        int                        T,
        const float *              s_pro128,
        std::vector<float> &       f0_out,
        std::vector<float> &       n_out) const {
        // Transpose sh [T, 512] -> GGML [T, 512] (time inner = ne[0]=T, C=512)
        std::vector<float> sh_lc(static_cast<size_t>(T) * 512);
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < 512; ++c) {
                sh_lc[static_cast<size_t>(c) * T + t] = sh_tl[static_cast<size_t>(t) * 512 + c];
            }
        }

        const size_t max_nodes = 1024;
        const size_t ctx_sz    = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        std::vector<uint8_t> buf(ctx_sz);
        ggml_context * ctx = ggml_init({ctx_sz, buf.data(), true});
        std::vector<PendingUpload> uploads;

        ggml_tensor * t_sh = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T, 512);
        ggml_set_input(t_sh);

        ggml_tensor * f0 = t_sh;
        for (int i = 0; i < 3; ++i) f0 = build_adain_resblk(ctx, f0, pred_f0[i], s_pro128, uploads);
        ggml_set_output(f0); // [2T, 256]

        ggml_tensor * np = t_sh;
        for (int i = 0; i < 3; ++i) np = build_adain_resblk(ctx, np, pred_n[i], s_pro128, uploads);
        ggml_set_output(np); // [2T, 256]

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        ggml_build_forward_expand(gf, f0);
        ggml_build_forward_expand(gf, np);

        if (!allocr) {
            allocr      = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            owns_allocr = true;
        }
        if (!ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("Kokoro Stage C alloc failed");
        }
        ggml_backend_tensor_set(t_sh, sh_lc.data(), 0, sh_lc.size() * sizeof(float));
        for (const auto & u : uploads) {
            ggml_backend_tensor_set(u.tensor, u.data.data(), 0, u.data.size() * sizeof(float));
        }
        ggml_backend_graph_compute(backend, gf);

        const int T2 = 2 * T;
        std::vector<float> f0_feat(static_cast<size_t>(T2) * 256);
        std::vector<float> n_feat(static_cast<size_t>(T2) * 256);
        ggml_backend_tensor_get(f0, f0_feat.data(), 0, f0_feat.size() * sizeof(float));
        ggml_backend_tensor_get(np, n_feat.data(), 0, n_feat.size() * sizeof(float));
        ggml_free(ctx);

        // Final 1x1 projections [256 -> 1]
        f0_out.assign(T2, f0_proj_b[0]);
        n_out.assign(T2, n_proj_b[0]);
        for (int c = 0; c < 256; ++c) {
            const float wf = f0_proj_w[c];
            const float wn = n_proj_w[c];
            const float * fc = f0_feat.data() + static_cast<size_t>(c) * T2;
            const float * nc = n_feat.data() + static_cast<size_t>(c) * T2;
            for (int t = 0; t < T2; ++t) {
                f0_out[t] += wf * fc[t];
                n_out[t]  += wn * nc[t];
            }
        }
    }

    // Stage D: Full Fused Decoder + iSTFTNet Generator on GPU -> post [n_stft, 22]
    std::vector<float> run_stage_d(
        const std::vector<float> & asr_lc,  // [T, 512]
        const std::vector<float> & f0_2t,   // [2T]
        const std::vector<float> & n_2t,    // [2T]
        const std::vector<float> & har_lc,  // [n_stft, 22]
        int                        T,
        int                        n_stft,
        const float *              s_dec128) const {
        const size_t max_nodes = 4096;
        const size_t ctx_sz    = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        std::vector<uint8_t> buf(ctx_sz);
        ggml_context * ctx = ggml_init({ctx_sz, buf.data(), true});
        std::vector<PendingUpload> uploads;

        ggml_tensor * t_asr = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T, 512);
        ggml_tensor * t_f0  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * T, 1);
        ggml_tensor * t_n   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * T, 1);
        ggml_tensor * t_har = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_stft, 22);
        ggml_set_input(t_asr);
        ggml_set_input(t_f0);
        ggml_set_input(t_n);
        ggml_set_input(t_har);

        // Decoder stem
        ggml_tensor * f0_c = conv1d_lc(ctx, t_f0, dec_f0_w, dec_f0_b, 2, 1, 1); // [T, 1]
        ggml_tensor * n_c  = conv1d_lc(ctx, t_n,  dec_n_w,  dec_n_b,  2, 1, 1); // [T, 1]
        ggml_tensor * x    = ggml_concat(ctx, ggml_concat(ctx, t_asr, f0_c, 1), n_c, 1); // [T, 514]
        x = build_adain_resblk(ctx, x, dec_enc, s_dec128, uploads); // [T, 1024]

        ggml_tensor * asr_res = conv1d_lc(ctx, t_asr, dec_asr_w, dec_asr_b, 1, 0, 1); // [T, 64]
        ggml_tensor * tail_cat = ggml_concat(ctx, ggml_concat(ctx, asr_res, f0_c, 1), n_c, 1); // [T, 66]

        for (int i = 0; i < 4; ++i) {
            x = ggml_concat(ctx, x, tail_cat, 1); // [T, 1090]
            x = build_adain_resblk(ctx, x, dec_d[i], s_dec128, uploads);
        }
        // Now x is [2T, 512]

        auto run_upsample = [&](ggml_tensor * in_lc, int idx, int stride, int pad, bool skip_bias) -> ggml_tensor * {
            if (use_col2im_ups && gen_ups_w_gemm[idx]) {
                ggml_tensor * xt  = ggml_cont(ctx, ggml_transpose(ctx, in_lc));          // [IC, L]
                ggml_tensor * col = ggml_mul_mat(ctx, gen_ups_w_gemm[idx], xt);          // [OC*K, L]
                ggml_tensor * up  = ggml_col2im_1d(ctx, col, stride, gen_ups_oc[idx], pad); // [L*stride, OC]
                if (!skip_bias && gen_ups_b[idx]) {
                    up = ggml_add(ctx, up, ggml_reshape_2d(ctx, gen_ups_b[idx], 1, gen_ups_oc[idx]));
                }
                return up;
            }
            return conv_transpose1d_lc(ctx, in_lc, gen_ups_w[idx], skip_bias ? nullptr : gen_ups_b[idx], stride, pad);
        };

        const bool fold_b = use_kokoro_opt && gen_stage_bias[0] && gen_stage_bias[1];

        // Generator Stage 0 (u=10, k=20, pad=5, C=256)
        // When fold_b is enabled: 24 full-res bias ADDs collapse algebraically into 1 post-stage bias ADD,
        // and r0/r1/r2 share a single initial ggml_norm(x) with exact mathematical identity!
        {
            x = ggml_leaky_relu(ctx, x, 0.1f, false);
            ggml_tensor * xs = conv1d_lc(ctx, t_har, gen_nconv_w[0], fold_b ? nullptr : gen_nconv_b[0], 6, 3, 1, is_gpu); // [20T, 256]
            xs = build_gen_resblk(ctx, xs, gen_nres[0], s_dec128, uploads, fold_b);
            x  = run_upsample(x, 0, 10, 5, fold_b); // [20T, 256]
            x  = ggml_add(ctx, x, xs);

            ggml_tensor * xn = fold_b ? ggml_norm(ctx, x, 1e-5f) : nullptr;
            ggml_tensor * r0 = build_gen_resblk(ctx, x, gen_res[0], s_dec128, uploads, fold_b, xn);
            ggml_tensor * r1 = build_gen_resblk(ctx, x, gen_res[1], s_dec128, uploads, fold_b, xn);
            ggml_tensor * r2 = build_gen_resblk(ctx, x, gen_res[2], s_dec128, uploads, fold_b, xn);
            x = ggml_scale(ctx, ggml_add(ctx, ggml_add(ctx, r0, r1), r2), 1.0f / 3.0f);
            if (fold_b) x = ggml_add(ctx, x, gen_stage_bias[0]);
        }

        // Generator Stage 1 (u=6, k=12, pad=3, C=128)
        {
            x = ggml_leaky_relu(ctx, x, 0.1f, false);
            ggml_tensor * xs = conv1d_lc(ctx, t_har, gen_nconv_w[1], fold_b ? nullptr : gen_nconv_b[1], 1, 0, 1, is_gpu); // [120T+1, 128]
            xs = build_gen_resblk(ctx, xs, gen_nres[1], s_dec128, uploads, fold_b);
            x  = run_upsample(x, 1, 6, 3, fold_b); // [120T, 128]
            x  = ggml_pad_reflect_1d(ctx, x, 1, 0); // [120T+1, 128]
            x  = ggml_add(ctx, x, xs);

            ggml_tensor * xn = fold_b ? ggml_norm(ctx, x, 1e-5f) : nullptr;
            ggml_tensor * r3 = build_gen_resblk(ctx, x, gen_res[3], s_dec128, uploads, fold_b, xn);
            ggml_tensor * r4 = build_gen_resblk(ctx, x, gen_res[4], s_dec128, uploads, fold_b, xn);
            ggml_tensor * r5 = build_gen_resblk(ctx, x, gen_res[5], s_dec128, uploads, fold_b, xn);
            x = ggml_scale(ctx, ggml_add(ctx, ggml_add(ctx, r3, r4), r5), 1.0f / 3.0f);
            if (fold_b) x = ggml_add(ctx, x, gen_stage_bias[1]);
        }

        // Final LeakyReLU(0.01) + conv_post(128 -> 22, k=7, pad=3)
        x = ggml_leaky_relu(ctx, x, 0.01f, false);
        ggml_tensor * post = conv1d_lc(ctx, x, gen_post_w, gen_post_b, 1, 3, 1, is_gpu); // [n_stft, 22]
        ggml_set_output(post);

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        ggml_build_forward_expand(gf, post);

        if (!allocr) {
            allocr      = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            owns_allocr = true;
        }
        if (!ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("Kokoro Stage D alloc failed");
        }
        ggml_backend_tensor_set(t_asr, asr_lc.data(), 0, asr_lc.size() * sizeof(float));
        ggml_backend_tensor_set(t_f0,  f0_2t.data(),  0, f0_2t.size() * sizeof(float));
        ggml_backend_tensor_set(t_n,   n_2t.data(),   0, n_2t.size() * sizeof(float));
        ggml_backend_tensor_set(t_har, har_lc.data(), 0, har_lc.size() * sizeof(float));
        for (const auto & u : uploads) {
            ggml_backend_tensor_set(u.tensor, u.data.data(), 0, u.data.size() * sizeof(float));
        }

        ggml_backend_graph_compute(backend, gf);

        std::vector<float> out(static_cast<size_t>(n_stft) * 22);
        ggml_backend_tensor_get(post, out.data(), 0, out.size() * sizeof(float));

        ggml_free(ctx);
        return out;
    }
};

// ============================================================================
// KokoroTtsModel public API
// ============================================================================

KokoroTtsModel::KokoroTtsModel() : impl_(std::make_unique<Impl>()) {}
KokoroTtsModel::~KokoroTtsModel() = default;
KokoroTtsModel::KokoroTtsModel(KokoroTtsModel &&) noexcept = default;
KokoroTtsModel & KokoroTtsModel::operator=(KokoroTtsModel &&) noexcept = default;

bool KokoroTtsModel::is_kokoro_gguf(const std::string & gguf_path) {
    gguf_init_params gp{true, nullptr};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!gctx) return false;
    bool ok = false;
    const int64_t id = gguf_find_key(gctx, "general.architecture");
    if (id >= 0) {
        const char * arch = gguf_get_val_str(gctx, id);
        if (arch && std::strcmp(arch, "kokoro_82m") == 0) ok = true;
    }
    gguf_free(gctx);
    return ok;
}

std::vector<KokoroVoiceInfo> KokoroTtsModel::peek_voices(const std::string & gguf_path) {
    std::vector<KokoroVoiceInfo> out;
    gguf_init_params gp{true, nullptr};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!gctx) return out;
    const int64_t kn = gguf_find_key(gctx, "kokoro.voices.names");
    const int64_t kl = gguf_find_key(gctx, "kokoro.voices.langs");
    if (kn >= 0) {
        const size_t n = gguf_get_arr_n(gctx, kn);
        out.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            KokoroVoiceInfo vi;
            vi.id       = gguf_get_arr_str(gctx, kn, i);
            vi.language = (kl >= 0 && i < gguf_get_arr_n(gctx, kl)) ? gguf_get_arr_str(gctx, kl, i) : "en-us";
            out.push_back(std::move(vi));
        }
    }
    gguf_free(gctx);
    return out;
}

bool KokoroTtsModel::is_loaded() const noexcept {
    return impl_ && impl_->backend != nullptr && impl_->buf_weights != nullptr;
}

void KokoroTtsModel::unload() {
    if (impl_) impl_->reset();
}

uint32_t KokoroTtsModel::sample_rate() const noexcept { return impl_ ? impl_->sample_rate_val : 24000; }
const std::string & KokoroTtsModel::backend_name() const noexcept { return impl_->backend_name_str; }
void * KokoroTtsModel::raw_backend() const noexcept { return impl_ ? static_cast<void *>(impl_->backend) : nullptr; }
void KokoroTtsModel::set_shared_allocr(void * allocr) noexcept {
    if (impl_ && !impl_->owns_allocr) {
        impl_->allocr = static_cast<ggml_gallocr_t>(allocr);
    }
}
const std::vector<KokoroVoiceInfo> & KokoroTtsModel::voices() const noexcept { return impl_->voice_list; }

bool KokoroTtsModel::has_voice(const std::string & name) const noexcept {
    if (!impl_) return false;
    return impl_->voice_packs.find(to_lower_ascii(name)) != impl_->voice_packs.end();
}

std::string KokoroTtsModel::resolve_voice(const std::string & name) const {
    if (!impl_ || impl_->voice_list.empty()) return "af_heart";
    const std::string low = to_lower_ascii(name);
    if (impl_->voice_packs.count(low)) return low;
    if (impl_->voice_packs.count("af_heart")) return "af_heart";
    return impl_->voice_list[0].id;
}

bool KokoroTtsModel::load(const std::string & gguf_path, KokoroLoadOptions opts, std::string * err) {
    impl_->reset();
    impl_->cpu_threads = std::max(1, opts.cpu_threads);

    if (opts.shared_backend) {
        impl_->backend      = static_cast<ggml_backend_t>(opts.shared_backend);
        impl_->owns_backend = false;
    } else {
        impl_->backend      = static_cast<ggml_backend_t>(create_shared_gpu_backend(opts.use_vulkan, opts.gpu_device, impl_->cpu_threads));
        impl_->owns_backend = true;
    }
    impl_->backend_name_str = ggml_backend_name(impl_->backend);
    impl_->is_gpu = (impl_->backend_name_str != "CPU");
    if (opts.shared_allocr) {
        impl_->allocr      = static_cast<ggml_gallocr_t>(opts.shared_allocr);
        impl_->owns_allocr = false;
    }

    ggml_context * meta_ctx = nullptr;
    gguf_init_params gp{true, &meta_ctx};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!gctx || !meta_ctx) {
        if (err) *err = "Failed to open Kokoro-82M GGUF: " + gguf_path;
        impl_->reset();
        return false;
    }

    auto get_u32 = [&](const char * k, uint32_t def) -> uint32_t {
        const int64_t idx = gguf_find_key(gctx, k);
        return idx >= 0 ? gguf_get_val_u32(gctx, idx) : def;
    };
    impl_->sample_rate_val = get_u32("kokoro.sample_rate", 24000);
    impl_->plbert_layers   = get_u32("kokoro.plbert.n_layers", 12);
    impl_->plbert_heads    = get_u32("kokoro.plbert.n_heads", 12);
    impl_->plbert_hidden   = get_u32("kokoro.plbert.hidden_size", 768);

    // Vocab
    {
        const int64_t kt = gguf_find_key(gctx, "kokoro.vocab.tokens");
        const int64_t ki = gguf_find_key(gctx, "kokoro.vocab.ids");
        if (kt >= 0 && ki >= 0) {
            const size_t n = gguf_get_arr_n(gctx, kt);
            const int32_t * ids_arr = static_cast<const int32_t *>(gguf_get_arr_data(gctx, ki));
            for (size_t i = 0; i < n; ++i) {
                const char * s = gguf_get_arr_str(gctx, kt, i);
                if (!s) continue;
                auto cps = utf8_decode(s);
                if (!cps.empty()) impl_->vocab[cps[0]] = ids_arr[i];
            }
        }
    }

    // Voices metadata
    {
        const int64_t kn = gguf_find_key(gctx, "kokoro.voices.names");
        const int64_t kl = gguf_find_key(gctx, "kokoro.voices.langs");
        if (kn >= 0) {
            const size_t n = gguf_get_arr_n(gctx, kn);
            for (size_t i = 0; i < n; ++i) {
                KokoroVoiceInfo vi;
                vi.id       = gguf_get_arr_str(gctx, kn, i);
                vi.language = (kl >= 0 && i < gguf_get_arr_n(gctx, kl)) ? gguf_get_arr_str(gctx, kl, i) : "en-us";
                impl_->voice_list.push_back(std::move(vi));
            }
        }
    }

    std::ifstream file(gguf_path, std::ios::binary);
    if (!file) {
        if (err) *err = "Failed to open GGUF for reading: " + gguf_path;
        gguf_free(gctx);
        ggml_free(meta_ctx);
        impl_->reset();
        return false;
    }
    const uint64_t data_off = gguf_get_data_offset(gctx);

    // ABBA kill-switches: GEMM+COL2IM_1D upsampler & RC6 algebraic bias folding + BERT QKV/FA + parallel SineGen/STFT
    {
        const char * env_c2i = std::getenv("GGML_ARIFI_KOKORO_COL2IM");
        impl_->use_col2im_ups = !(env_c2i && std::strcmp(env_c2i, "0") == 0);
        const char * env_opt = std::getenv("GGML_ARIFI_KOKORO_OPT");
        impl_->use_kokoro_opt = !(env_opt && std::strcmp(env_opt, "0") == 0);
    }

    const int64_t tid_bq = gguf_find_tensor(gctx, "bert.attn.q_w");
    const int64_t tid_bk = gguf_find_tensor(gctx, "bert.attn.k_w");
    const int64_t tid_bv = gguf_find_tensor(gctx, "bert.attn.v_w");
    const bool fuse_bert_qkv = impl_->use_kokoro_opt && tid_bq >= 0 && tid_bk >= 0 && tid_bv >= 0 &&
        gguf_get_tensor_type(gctx, tid_bq) == gguf_get_tensor_type(gctx, tid_bk) &&
        gguf_get_tensor_type(gctx, tid_bq) == gguf_get_tensor_type(gctx, tid_bv);

    // Helper: check if tensor belongs on GPU backend vs host RAM
    auto is_backend_tensor = [&](const std::string & nm) -> bool {
        if (nm.rfind("voice.", 0) == 0) return false;
        if (nm.rfind("frontend.", 0) == 0) return false;
        if (nm.rfind("bert.emb.", 0) == 0) return false;
        if (nm == "tenc.emb") return false;
        if (nm.rfind("tenc.lstm.", 0) == 0) return false;
        if (nm.rfind("pred.denc.", 0) == 0) return false;
        if (nm.rfind("pred.dur_", 0) == 0) return false;
        if (nm.rfind("pred.shared.", 0) == 0) return false;
        if (nm.rfind("pred.f0_proj.", 0) == 0 || nm.rfind("pred.n_proj.", 0) == 0) return false;
        if (nm == "gen.src_w" || nm == "gen.src_b") return false;
        // Zero-VRAM load-time fusion of PL-BERT Q/K/V weights & biases into a single [768, 2304] GEMM!
        if (fuse_bert_qkv && (nm == "bert.attn.q_w" || nm == "bert.attn.k_w" || nm == "bert.attn.v_w" ||
                              nm == "bert.attn.q_b" || nm == "bert.attn.k_b" || nm == "bert.attn.v_b")) return false;
        // When GEMM+COL2IM_1D is enabled, repack gen.ups.*.w directly into F16/F32 weight_gemm (saves 6 MiB VRAM!)
        if (impl_->use_col2im_ups && (nm == "gen.ups.0.w" || nm == "gen.ups.1.w")) return false;
        // AdaIN FC weights & depthwise pool weights are evaluated/split on host
        if (nm.find(".n1_") != std::string::npos || nm.find(".n2_") != std::string::npos) return false;
        if (nm.find(".a1.") != std::string::npos || nm.find(".a2.") != std::string::npos) return false;
        if (nm.find(".pool_") != std::string::npos) return false;
        if (nm.find(".al1.") != std::string::npos || nm.find(".al2.") != std::string::npos) return false;
        return true;
    };

    try {
        auto read_f32 = [&](const std::string & nm) -> std::vector<float> {
            return read_tensor_f32(file, data_off, gctx, meta_ctx, nm);
        };
        // 1. Load host-side tables (embeddings, BiLSTMs, AdaIN FCs, voices, frontend lexicons/G2P)
        impl_->bert_emb_word = read_f32("bert.emb.word");
        impl_->bert_emb_pos  = read_f32("bert.emb.pos");
        impl_->bert_emb_type = read_f32("bert.emb.type");
        impl_->bert_emb_ln_w = read_f32("bert.emb.ln_w");
        impl_->bert_emb_ln_b = read_f32("bert.emb.ln_b");
        impl_->tenc_emb      = read_f32("tenc.emb");

        auto load_lstm = [&](const std::string & pref, int in_d, int hid) -> BiLstmW {
            BiLstmW l;
            l.in_dim = in_d; l.hid = hid;
            l.f_wih = read_f32(pref + ".f.w_ih");
            l.f_whh = read_f32(pref + ".f.w_hh");
            l.f_b   = read_f32(pref + ".f.b");
            l.r_wih = read_f32(pref + ".r.w_ih");
            l.r_whh = read_f32(pref + ".r.w_hh");
            l.r_b   = read_f32(pref + ".r.b");
            l.f_whh_f16.resize(l.f_whh.size());
            l.r_whh_f16.resize(l.r_whh.size());
            for (size_t i = 0; i < l.f_whh.size(); ++i) l.f_whh_f16[i] = ggml_fp32_to_fp16(l.f_whh[i]);
            for (size_t i = 0; i < l.r_whh.size(); ++i) l.r_whh_f16[i] = ggml_fp32_to_fp16(l.r_whh[i]);
            return l;
        };
        auto load_lin = [&](const std::string & w_nm, const std::string & b_nm, int out_d, int in_d) -> LinearCpu {
            LinearCpu l;
            l.out_dim = out_d; l.in_dim = in_d;
            l.w = read_f32(w_nm);
            l.b = read_f32(b_nm);
            return l;
        };

        impl_->tenc_lstm   = load_lstm("tenc.lstm", 512, 256);
        for (int i = 0; i < 3; ++i) {
            impl_->denc_lstm[i] = load_lstm("pred.denc.l" + std::to_string(i), 640, 256);
            impl_->denc_norm[i] = load_lin("pred.denc.n" + std::to_string(i) + ".w",
                                           "pred.denc.n" + std::to_string(i) + ".b", 1024, 128);
        }
        impl_->dur_lstm    = load_lstm("pred.dur_lstm", 640, 256);
        impl_->dur_proj    = load_lin("pred.dur_proj.w", "pred.dur_proj.b", 50, 512);
        impl_->shared_lstm = load_lstm("pred.shared", 640, 256);
        impl_->f0_proj_w   = read_f32("pred.f0_proj.w");
        impl_->f0_proj_b   = read_f32("pred.f0_proj.b");
        impl_->n_proj_w    = read_f32("pred.n_proj.w");
        impl_->n_proj_b    = read_f32("pred.n_proj.b");
        impl_->gen_src_w   = read_f32("gen.src_w");
        impl_->gen_src_b   = read_f32("gen.src_b");

        for (const auto & vi : impl_->voice_list) {
            impl_->voice_packs[to_lower_ascii(vi.id)] = read_f32("voice." + vi.id);
        }

        // Optional embedded English US/GB CMUdict + KG2P frontend tables
        if (auto b = read_tensor_bytes(file, data_off, gctx, "frontend.us.lexicon"); !b.empty())
            impl_->fe_us.load_lexicon(b.data(), b.size());
        if (auto b = read_tensor_bytes(file, data_off, gctx, "frontend.gb.lexicon"); !b.empty())
            impl_->fe_gb.load_lexicon(b.data(), b.size());
        if (auto b = read_tensor_bytes(file, data_off, gctx, "frontend.us.g2p"); !b.empty())
            (void) impl_->fe_us.g2p.load_from_bytes(b.data(), b.size());
        if (auto b = read_tensor_bytes(file, data_off, gctx, "frontend.gb.g2p"); !b.empty())
            (void) impl_->fe_gb.g2p.load_from_bytes(b.data(), b.size());

        // 2. Allocate backend context for GPU/CPU heavy tensors
        const int64_t n_all = gguf_get_n_tensors(gctx);
        std::vector<int64_t> backend_tids;
        backend_tids.reserve(static_cast<size_t>(n_all));
        for (int64_t i = 0; i < n_all; ++i) {
            if (is_backend_tensor(gguf_get_tensor_name(gctx, i))) backend_tids.push_back(i);
        }

        const size_t wctx_sz = ggml_tensor_overhead() * (backend_tids.size() + 36);
        impl_->ctx_weights   = ggml_init({wctx_sz, nullptr, true});
        for (int64_t tid : backend_tids) {
            const char * tname = gguf_get_tensor_name(gctx, tid);
            ggml_tensor * src  = ggml_get_tensor(meta_ctx, tname);
            ggml_tensor * dst  = ggml_dup_tensor(impl_->ctx_weights, src);
            ggml_set_name(dst, tname);
        }
        if (fuse_bert_qkv) {
            ggml_tensor * tq = ggml_get_tensor(meta_ctx, "bert.attn.q_w");
            ggml_tensor * tk = ggml_get_tensor(meta_ctx, "bert.attn.k_w");
            ggml_tensor * tv = ggml_get_tensor(meta_ctx, "bert.attn.v_w");
            impl_->bert_qkv_w = ggml_new_tensor_2d(impl_->ctx_weights, tq->type, tq->ne[0], tq->ne[1] + tk->ne[1] + tv->ne[1]);
            ggml_set_name(impl_->bert_qkv_w, "bert.attn.qkv_w");
            impl_->bert_qkv_b = ggml_new_tensor_1d(impl_->ctx_weights, GGML_TYPE_F32, tq->ne[1] + tk->ne[1] + tv->ne[1]);
            ggml_set_name(impl_->bert_qkv_b, "bert.attn.qkv_b");
        }
        impl_->buf_weights = ggml_backend_alloc_ctx_tensors(impl_->ctx_weights, impl_->backend);
        if (!impl_->buf_weights) throw std::runtime_error("Failed to allocate Kokoro backend weights buffer");

        std::vector<uint8_t> io_buf;
        for (int64_t tid : backend_tids) {
            const char * tname  = gguf_get_tensor_name(gctx, tid);
            ggml_tensor * dst   = ggml_get_tensor(impl_->ctx_weights, tname);
            const size_t nbytes = ggml_nbytes(dst);
            io_buf.resize(nbytes);
            file.seekg(static_cast<std::streamoff>(data_off + gguf_get_tensor_offset(gctx, tid)));
            file.read(reinterpret_cast<char *>(io_buf.data()), static_cast<std::streamsize>(nbytes));
            ggml_backend_tensor_set(dst, io_buf.data(), 0, nbytes);
        }
        if (fuse_bert_qkv) {
            const int64_t tids[3] = {tid_bq, tid_bk, tid_bv};
            size_t off = 0;
            for (int k = 0; k < 3; ++k) {
                const size_t nb = gguf_get_tensor_size(gctx, tids[k]);
                io_buf.resize(nb);
                file.seekg(static_cast<std::streamoff>(data_off + gguf_get_tensor_offset(gctx, tids[k])));
                file.read(reinterpret_cast<char *>(io_buf.data()), static_cast<std::streamsize>(nb));
                ggml_backend_tensor_set(impl_->bert_qkv_w, io_buf.data(), off, nb);
                off += nb;
            }
            std::vector<float> qb = read_f32("bert.attn.q_b");
            std::vector<float> kb = read_f32("bert.attn.k_b");
            std::vector<float> vb = read_f32("bert.attn.v_b");
            std::vector<float> qkvb;
            qkvb.reserve(qb.size() + kb.size() + vb.size());
            qkvb.insert(qkvb.end(), qb.begin(), qb.end());
            qkvb.insert(qkvb.end(), kb.begin(), kb.end());
            qkvb.insert(qkvb.end(), vb.begin(), vb.end());
            ggml_backend_tensor_set(impl_->bert_qkv_b, qkvb.data(), 0, qkvb.size() * sizeof(float));
        }

        // 3. Derived small backend tensors: [1, C] alpha + inv_alpha for Snake1D, [1, C] pool_w0/w1/w2/b,
        //    and optional F16 GEMM-packed ConvTranspose1d weights for ggml_col2im_1d!
        impl_->ctx_derived = ggml_init({ggml_tensor_overhead() * 256, nullptr, true});
        std::vector<std::pair<ggml_tensor *, std::vector<float>>> derived_uploads;
        std::vector<std::pair<ggml_tensor *, std::vector<ggml_fp16_t>>> derived_uploads_f16;
        auto make_1c = [&](const std::vector<float> & v) -> ggml_tensor * {
            ggml_tensor * t = ggml_new_tensor_2d(impl_->ctx_derived, GGML_TYPE_F32, 1, static_cast<int64_t>(v.size()));
            derived_uploads.push_back({t, v});
            return t;
        };

        auto req = [&](const std::string & nm) -> ggml_tensor * {
            ggml_tensor * t = ggml_get_tensor(impl_->ctx_weights, nm.c_str());
            if (!t) throw std::runtime_error("Missing Kokoro backend tensor: " + nm);
            return t;
        };

        // Bind PL-BERT + bert_enc
        impl_->bert_in_w  = req("bert.in_proj.w");  impl_->bert_in_b  = req("bert.in_proj.b");
        if (!fuse_bert_qkv) {
            impl_->bert_q_w = req("bert.attn.q_w"); impl_->bert_q_b = req("bert.attn.q_b");
            impl_->bert_k_w = req("bert.attn.k_w"); impl_->bert_k_b = req("bert.attn.k_b");
            impl_->bert_v_w = req("bert.attn.v_w"); impl_->bert_v_b = req("bert.attn.v_b");
        }
        impl_->bert_o_w   = req("bert.attn.o_w");   impl_->bert_o_b   = req("bert.attn.o_b");
        impl_->bert_aln_w = req("bert.attn.ln_w");  impl_->bert_aln_b = req("bert.attn.ln_b");
        impl_->bert_ff1_w = req("bert.ffn.w1");     impl_->bert_ff1_b = req("bert.ffn.b1");
        impl_->bert_ff2_w = req("bert.ffn.w2");     impl_->bert_ff2_b = req("bert.ffn.b2");
        impl_->bert_fln_w = req("bert.ffn.ln_w");   impl_->bert_fln_b = req("bert.ffn.ln_b");
        impl_->bert_enc_w = req("bert_enc.w");      impl_->bert_enc_b = req("bert_enc.b");

        for (int i = 0; i < 3; ++i) {
            const std::string p = "tenc.cnn." + std::to_string(i);
            impl_->tenc_c_w[i]  = req(p + ".w");    impl_->tenc_c_b[i]  = req(p + ".b");
            impl_->tenc_ln_w[i] = req(p + ".ln_w"); impl_->tenc_ln_b[i] = req(p + ".ln_b");
        }

        auto bind_adain = [&](AdainResBlkW & dst, const std::string & p, int c_in, int c_out, bool has_sc, bool has_pool) {
            dst.c1_w = req(p + ".c1_w"); dst.c1_b = req(p + ".c1_b");
            dst.c2_w = req(p + ".c2_w"); dst.c2_b = req(p + ".c2_b");
            dst.sc_w = has_sc ? req(p + ".sc_w") : nullptr;
            dst.n1_fc = load_lin(p + ".n1_w", p + ".n1_b", 2 * c_in, 128);
            dst.n2_fc = load_lin(p + ".n2_w", p + ".n2_b", 2 * c_out, 128);
            dst.upsample = has_pool;
            if (has_pool) {
                auto pw = read_f32(p + ".pool_w"); // [C, 3]
                auto pb = read_f32(p + ".pool_b"); // [C]
                std::vector<float> w0(c_in), w1(c_in), w2(c_in);
                for (int c = 0; c < c_in; ++c) {
                    w0[c] = pw[static_cast<size_t>(c) * 3 + 0];
                    w1[c] = pw[static_cast<size_t>(c) * 3 + 1];
                    w2[c] = pw[static_cast<size_t>(c) * 3 + 2];
                }
                dst.pool_w0 = make_1c(w0);
                dst.pool_w1 = make_1c(w1);
                dst.pool_w2 = make_1c(w2);
                dst.pool_b  = make_1c(pb);
            }
        };

        bind_adain(impl_->pred_f0[0], "pred.f0.0", 512, 512, false, false);
        bind_adain(impl_->pred_f0[1], "pred.f0.1", 512, 256, true,  true);
        bind_adain(impl_->pred_f0[2], "pred.f0.2", 256, 256, false, false);
        bind_adain(impl_->pred_n[0],  "pred.n.0",  512, 512, false, false);
        bind_adain(impl_->pred_n[1],  "pred.n.1",  512, 256, true,  true);
        bind_adain(impl_->pred_n[2],  "pred.n.2",  256, 256, false, false);

        // Decoder
        // Note: dec.f0_conv.w and dec.n_conv.w are [3] -> reshape to [3, 1, 1] via derived 3D tensor
        auto f0_cw = read_f32("dec.f0_conv.w");
        auto n_cw  = read_f32("dec.n_conv.w");
        impl_->dec_f0_w = ggml_new_tensor_3d(impl_->ctx_derived, GGML_TYPE_F32, 3, 1, 1);
        derived_uploads.push_back({impl_->dec_f0_w, f0_cw});
        impl_->dec_f0_b = req("dec.f0_conv.b");
        impl_->dec_n_w  = ggml_new_tensor_3d(impl_->ctx_derived, GGML_TYPE_F32, 3, 1, 1);
        derived_uploads.push_back({impl_->dec_n_w, n_cw});
        impl_->dec_n_b  = req("dec.n_conv.b");
        impl_->dec_asr_w = req("dec.asr_res.w");
        impl_->dec_asr_b = req("dec.asr_res.b");

        bind_adain(impl_->dec_enc,  "dec.enc", 514,  1024, true, false);
        bind_adain(impl_->dec_d[0], "dec.d0",  1090, 1024, true, false);
        bind_adain(impl_->dec_d[1], "dec.d1",  1090, 1024, true, false);
        bind_adain(impl_->dec_d[2], "dec.d2",  1090, 1024, true, false);
        bind_adain(impl_->dec_d[3], "dec.d3",  1090, 512,  true, true);

        // Generator
        auto bind_gen_res = [&](GenResBlkW & dst, const std::string & p, int C) {
            for (int j = 0; j < 3; ++j) {
                const std::string js = std::to_string(j);
                dst.c1_w[j] = req(p + ".c1." + js + ".w"); dst.c1_b[j] = req(p + ".c1." + js + ".b");
                dst.c2_w[j] = req(p + ".c2." + js + ".w"); dst.c2_b[j] = req(p + ".c2." + js + ".b");
                dst.a1_fc[j] = load_lin(p + ".a1." + js + ".w", p + ".a1." + js + ".b", 2 * C, 128);
                dst.a2_fc[j] = load_lin(p + ".a2." + js + ".w", p + ".a2." + js + ".b", 2 * C, 128);
                auto al1 = read_f32(p + ".al1." + js);
                auto al2 = read_f32(p + ".al2." + js);
                std::vector<float> inv1(C), inv2(C);
                for (int c = 0; c < C; ++c) {
                    inv1[c] = 1.0f / (al1[c] == 0.0f ? 1e-9f : al1[c]);
                    inv2[c] = 1.0f / (al2[c] == 0.0f ? 1e-9f : al2[c]);
                }
                dst.al1[j]     = make_1c(al1);
                dst.inv_al1[j] = make_1c(inv1);
                dst.al2[j]     = make_1c(al2);
                dst.inv_al2[j] = make_1c(inv2);
            }
        };

        for (int i = 0; i < 2; ++i) {
            const std::string is = std::to_string(i);
            const std::string wn = "gen.ups." + is + ".w";
            if (impl_->use_col2im_ups) {
                ggml_tensor * mt = ggml_get_tensor(meta_ctx, wn.c_str());
                if (!mt) throw std::runtime_error("Missing Kokoro tensor: " + wn);
                const int64_t K  = mt->ne[0];
                const int64_t OC = mt->ne[1];
                const int64_t IC = mt->ne[2];
                impl_->gen_ups_oc[i] = static_cast<int>(OC);
                const auto wf = read_f32(wn); // flat [IC, OC, K]
                if (impl_->is_gpu) {
                    std::vector<ggml_fp16_t> w_gemm(static_cast<size_t>(OC * K * IC));
                    for (int64_t oc = 0; oc < OC; ++oc) {
                        for (int64_t k = 0; k < K; ++k) {
                            ggml_fp16_t * dst_row = &w_gemm[static_cast<size_t>(oc * K + k) * IC];
                            for (int64_t ic = 0; ic < IC; ++ic) {
                                dst_row[ic] = ggml_fp32_to_fp16(wf[static_cast<size_t>(ic * OC + oc) * K + k]);
                            }
                        }
                    }
                    impl_->gen_ups_w_gemm[i] = ggml_new_tensor_2d(impl_->ctx_derived, GGML_TYPE_F16, IC, OC * K);
                    derived_uploads_f16.push_back({impl_->gen_ups_w_gemm[i], std::move(w_gemm)});
                } else {
                    std::vector<float> w_gemm(static_cast<size_t>(OC * K * IC));
                    for (int64_t oc = 0; oc < OC; ++oc) {
                        for (int64_t k = 0; k < K; ++k) {
                            float * dst_row = &w_gemm[static_cast<size_t>(oc * K + k) * IC];
                            for (int64_t ic = 0; ic < IC; ++ic) {
                                dst_row[ic] = wf[static_cast<size_t>(ic * OC + oc) * K + k];
                            }
                        }
                    }
                    impl_->gen_ups_w_gemm[i] = ggml_new_tensor_2d(impl_->ctx_derived, GGML_TYPE_F32, IC, OC * K);
                    derived_uploads.push_back({impl_->gen_ups_w_gemm[i], std::move(w_gemm)});
                }
                impl_->gen_ups_w[i] = nullptr;
            } else {
                impl_->gen_ups_w[i] = req(wn);
                impl_->gen_ups_w_gemm[i] = nullptr;
            }
            impl_->gen_ups_b[i]   = req("gen.ups." + is + ".b");
            impl_->gen_nconv_w[i] = req("gen.nconv." + is + ".w");
            impl_->gen_nconv_b[i] = req("gen.nconv." + is + ".b");
            bind_gen_res(impl_->gen_nres[i], "gen.nres." + is, i == 0 ? 256 : 128);
        }
        for (int r = 0; r < 6; ++r) {
            bind_gen_res(impl_->gen_res[r], "gen.res." + std::to_string(r), r < 3 ? 256 : 128);
        }
        // Precompute exact algebraically folded per-stage bias vectors [1, 256] and [1, 128]:
        // stage_b = ups_b + nconv_b + sum(nres.c2_b) + (1/3) * sum_{r=0..2} sum(res[r].c2_b)
        for (int s = 0; s < 2; ++s) {
            const int C = (s == 0) ? 256 : 128;
            const std::string ss = std::to_string(s);
            std::vector<float> sb = read_f32("gen.ups." + ss + ".b");
            const auto ncb = read_f32("gen.nconv." + ss + ".b");
            for (int c = 0; c < C; ++c) sb[c] += ncb[c];
            for (int j = 0; j < 3; ++j) {
                const auto b = read_f32("gen.nres." + ss + ".c2." + std::to_string(j) + ".b");
                for (int c = 0; c < C; ++c) sb[c] += b[c];
            }
            std::vector<float> rb_sum(C, 0.0f);
            for (int r = 0; r < 3; ++r) {
                const std::string rs = std::to_string(s * 3 + r);
                for (int j = 0; j < 3; ++j) {
                    const auto b = read_f32("gen.res." + rs + ".c2." + std::to_string(j) + ".b");
                    for (int c = 0; c < C; ++c) rb_sum[c] += b[c];
                }
            }
            for (int c = 0; c < C; ++c) sb[c] += rb_sum[c] * (1.0f / 3.0f);
            impl_->gen_stage_bias[s] = make_1c(sb);
        }
        impl_->gen_post_w = req("gen.post.w");
        impl_->gen_post_b = req("gen.post.b");

        // Allocate & upload derived tensors
        impl_->buf_derived = ggml_backend_alloc_ctx_tensors(impl_->ctx_derived, impl_->backend);
        if (!impl_->buf_derived) throw std::runtime_error("Failed to allocate Kokoro derived buffer");
        for (const auto & kv : derived_uploads) {
            ggml_backend_tensor_set(kv.first, kv.second.data(), 0, kv.second.size() * sizeof(float));
        }
        for (const auto & kv : derived_uploads_f16) {
            ggml_backend_tensor_set(kv.first, kv.second.data(), 0, kv.second.size() * sizeof(ggml_fp16_t));
        }
    } catch (const std::exception & ex) {
        if (err) *err = ex.what();
        gguf_free(gctx);
        ggml_free(meta_ctx);
        impl_->reset();
        return false;
    }

    gguf_free(gctx);
    ggml_free(meta_ctx);
    return true;
}

std::string KokoroTtsModel::text_to_ipa(const std::string & sentence, const std::string & lang) const {
    if (!impl_) return {};
    const auto pre = PronunciationLexicon::preprocess_inline(sentence, /*for_phoneme_engine=*/true);
    const std::string clean_sent = VoiceDirectives::strip_breeze_parenthetical_cues(pre.text);
    if (g2p::is_romance_lang(lang)) {
        const std::string norm = TextNormalizer::normalize(clean_sent, lang);
        std::string ipa = g2p::romance_sentence_to_ipa(norm, lang);
        for (const auto & [slot, exact] : pre.ipa_slots) {
            size_t pos = 0;
            while ((pos = ipa.find(slot, pos)) != std::string::npos) {
                ipa.replace(pos, slot.size(), exact);
                pos += exact.size();
            }
        }
        return ipa;
    }
    const std::string norm = TextNormalizer::normalize(clean_sent, lang);
    const auto * slots = pre.ipa_slots.empty() ? nullptr : &pre.ipa_slots;
    if (lang == "en-gb" && !impl_->fe_gb.empty()) return impl_->fe_gb.sentence_to_ipa(norm, /*is_gb=*/true, slots);
    if (!impl_->fe_us.empty()) return impl_->fe_us.sentence_to_ipa(norm, /*is_gb=*/false, slots);
    return norm;
}

std::vector<int32_t> KokoroTtsModel::ipa_to_ids(const std::string & ipa) const {
    std::vector<int32_t> ids;
    if (!impl_) return ids;
    for (uint32_t cp : utf8_decode(ipa)) {
        auto it = impl_->vocab.find(cp);
        if (it != impl_->vocab.end()) ids.push_back(it->second);
    }
    if (ids.size() > 510) ids.resize(510);
    return ids;
}

KokoroSynthResult KokoroTtsModel::synthesize_ids(
    std::span<const int32_t>   ids,
    const KokoroSynthOptions & opts,
    const float *              external_style_256) const {
    KokoroSynthResult res;
    res.sample_rate = impl_->sample_rate_val;
    if (!is_loaded() || ids.empty()) return res;

    const auto t0 = std::chrono::steady_clock::now();
    const size_t n_ph = std::min<size_t>(510, ids.size());

    // Resolve 256-dim style vector ref_s = pack[n_ph - 1]
    std::array<float, 256> ref_s{};
    if (external_style_256) {
        std::memcpy(ref_s.data(), external_style_256, 256 * sizeof(float));
    } else {
        const std::string vname = resolve_voice(opts.voice);
        const auto & vp = impl_->voice_packs.at(vname);
        const size_t max_rows = vp.size() / 256;
        const size_t row = std::min(n_ph - 1, max_rows > 0 ? max_rows - 1 : 0);
        std::memcpy(ref_s.data(), vp.data() + row * 256, 256 * sizeof(float));
    }
    const float * s_dec = ref_s.data();       // [0..127]
    const float * s_pro = ref_s.data() + 128; // [128..255]

    // Build padded input_ids: [0, *ids, 0]
    std::vector<int32_t> full_ids;
    full_ids.reserve(n_ph + 2);
    full_ids.push_back(0);
    for (size_t i = 0; i < n_ph; ++i) full_ids.push_back(ids[i]);
    full_ids.push_back(0);
    const int L = static_cast<int>(full_ids.size());

    // Stage A: PL-BERT + TextEncoder CNN (GPU/Backend)
    std::vector<float> d_en, tenc_cnn;
    impl_->run_stage_a(full_ids, d_en, tenc_cnn);
    const auto t1 = std::chrono::steady_clock::now();

    // Stage B: DurationEncoder (3x BiLSTM + AdaLayerNorm) + Dur head + TextEncoder BiLSTM + Shared BiLSTM
    // Note: tenc_lstm depends only on tenc_cnn (independent of denc_lstm[0..2] + dur_lstm) -> overlap in parallel!
    std::vector<float> t_en(static_cast<size_t>(L) * 512);
    const int lstm_threads = impl_->cpu_threads;
    std::thread tenc_thread;
    if (use_fast_bilstm() && L >= 16) {
        tenc_thread = std::thread([&]() {
            run_bilstm(impl_->tenc_lstm, tenc_cnn.data(), L, t_en.data(), std::max(2, lstm_threads / 2));
        });
    }

    std::vector<float> cur(static_cast<size_t>(L) * 640);
    for (int t = 0; t < L; ++t) {
        std::memcpy(&cur[static_cast<size_t>(t) * 640], &d_en[static_cast<size_t>(t) * 512], 512 * sizeof(float));
        std::memcpy(&cur[static_cast<size_t>(t) * 640 + 512], s_pro, 128 * sizeof(float));
    }
    std::vector<float> h512(static_cast<size_t>(L) * 512);
    const int denc_threads = tenc_thread.joinable() ? std::max(2, lstm_threads / 2) : lstm_threads;
    for (int i = 0; i < 3; ++i) {
        run_bilstm(impl_->denc_lstm[i], cur.data(), L, h512.data(), denc_threads);
        apply_ada_layernorm_cpu(h512.data(), L, 512, impl_->denc_norm[i], s_pro);
        for (int t = 0; t < L; ++t) {
            std::memcpy(&cur[static_cast<size_t>(t) * 640], &h512[static_cast<size_t>(t) * 512], 512 * sizeof(float));
            std::memcpy(&cur[static_cast<size_t>(t) * 640 + 512], s_pro, 128 * sizeof(float));
        }
    }
    // Duration LSTM + projection
    std::vector<float> dur_h(static_cast<size_t>(L) * 512);
    run_bilstm(impl_->dur_lstm, cur.data(), L, dur_h.data(), denc_threads);
    const float spd = std::clamp(opts.speed, 0.25f, 4.0f);
    std::vector<int> pred_dur(L, 1);
    int T = 0;
    float dlog[50];
    for (int t = 0; t < L; ++t) {
        impl_->dur_proj.compute(&dur_h[static_cast<size_t>(t) * 512], dlog);
        float sum = 0.0f;
        for (int k = 0; k < 50; ++k) sum += sigmoid_f(dlog[k]);
        const int d = std::max(1, static_cast<int>(std::nearbyint(sum / spd)));
        pred_dur[t] = d;
        T += d;
    }

    // Wait for parallel TextEncoder BiLSTM (or run sequentially when L < 16 / legacy mode)
    if (tenc_thread.joinable()) {
        tenc_thread.join();
    } else {
        run_bilstm(impl_->tenc_lstm, tenc_cnn.data(), L, t_en.data(), lstm_threads);
    }

    // Expand cur [L, 640] -> en [T, 640] and t_en [L, 512] -> asr_lc [T, 512] (GGML [T, 512])
    std::vector<float> en(static_cast<size_t>(T) * 640);
    std::vector<float> asr_lc(static_cast<size_t>(T) * 512);
    int pos = 0;
    for (int t = 0; t < L; ++t) {
        for (int r = 0; r < pred_dur[t]; ++r) {
            std::memcpy(&en[static_cast<size_t>(pos) * 640], &cur[static_cast<size_t>(t) * 640], 640 * sizeof(float));
            for (int c = 0; c < 512; ++c) {
                asr_lc[static_cast<size_t>(c) * T + pos] = t_en[static_cast<size_t>(t) * 512 + c];
            }
            ++pos;
        }
    }

    // Shared BiLSTM -> sh [T, 512]
    std::vector<float> sh(static_cast<size_t>(T) * 512);
    run_bilstm(impl_->shared_lstm, en.data(), T, sh.data(), lstm_threads);

    // Stage C: F0 & N AdainResBlk1d on Backend
    std::vector<float> f0_pred, n_pred;
    impl_->run_stage_c(sh, T, s_pro, f0_pred, n_pred);
    const auto t2 = std::chrono::steady_clock::now();

    // SineGen + 20-pt STFT -> har [n_stft, 22]
    const int dsp_threads = impl_->use_kokoro_opt ? impl_->cpu_threads : 1;
    auto har_src = run_sine_gen(f0_pred, impl_->gen_src_w.data(), impl_->gen_src_b[0],
                                opts.rng_seed, opts.zero_noise, dsp_threads, impl_->use_kokoro_opt);
    int n_stft = 0;
    auto har_lc = impl_->stft20.forward_har_lc(har_src, n_stft, dsp_threads);

    // Stage D: Fused Decoder + iSTFTNet Generator on Backend
    auto post = impl_->run_stage_d(asr_lc, f0_pred, n_pred, har_lc, T, n_stft, s_dec);
    const auto t3 = std::chrono::steady_clock::now();

    // Stage E: 20-pt Periodic Hann iSTFT -> 24 kHz float32 audio
    res.audio = impl_->stft20.inverse_from_post_lc(post.data(), n_stft, dsp_threads);
    if (opts.studio_fx && !res.audio.empty()) {
        dsp::StudioFxChain::trim_edge_silence(res.audio, static_cast<float>(res.sample_rate));
        dsp::StudioFxChain::level_speech_rms(res.audio);
        dsp::StudioFxConfig fxc;
        fxc.sample_rate_hz = static_cast<float>(res.sample_rate);
        dsp::StudioFxChain fx(fxc);
        fx.process_inplace(res.audio);
        dsp::StudioFxChain::apply_edge_fades(res.audio, fxc.sample_rate_hz, 6.0f, 8.0f);
    }
    const auto t4 = std::chrono::steady_clock::now();

    res.num_frames = T;
    res.bert_ms    = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.pred_ms    = std::chrono::duration<double, std::milli>(t2 - t1).count();
    res.dec_ms     = std::chrono::duration<double, std::milli>(t3 - t2).count();
    res.istft_ms   = std::chrono::duration<double, std::milli>(t4 - t3).count();
    res.total_ms   = std::chrono::duration<double, std::milli>(t4 - t0).count();
    return res;
}

KokoroSynthResult KokoroTtsModel::synthesize_stream(
    const std::string & text,
    const KokoroSynthOptions & opts,
    const std::function<bool(std::span<const float>, double)> & on_chunk) const {
    KokoroSynthResult total;
    total.sample_rate = impl_->sample_rate_val;
    if (!is_loaded() || text.empty()) return total;

    const auto t_all0 = std::chrono::steady_clock::now();
    const std::string vname = resolve_voice(opts.voice);
    std::string vlang = "en-us";
    for (const auto & vi : impl_->voice_list) {
        if (to_lower_ascii(vi.id) == vname) { vlang = vi.language; break; }
    }

    const bool low_ttfa = (on_chunk != nullptr);
    std::vector<std::string> chunks;
    if (opts.is_phonemes) {
        chunks.push_back(text);
    } else {
        chunks = StreamChunker::split_for_synthesis(text, {}, low_ttfa);
        if (chunks.empty()) chunks = split_sentences(text);
    }

    auto pause_samples_after = [&](const std::string & prev_chunk) -> size_t {
        if (opts.sentence_gap_s <= 0.0f) return 0;
        char tail = 0;
        for (auto it = prev_chunk.rbegin(); it != prev_chunk.rend(); ++it) {
            if (!std::isspace(static_cast<unsigned char>(*it)) && *it != '"' && *it != '\'' && *it != ')') {
                tail = *it;
                break;
            }
        }
        float gap_s = 0.045f;
        if (tail == '.' || tail == '!' || tail == '?') gap_s = std::max(opts.sentence_gap_s, 0.18f);
        else if (tail == ';' || tail == ':')           gap_s = std::min(opts.sentence_gap_s, 0.11f);
        else if (tail == ',')                          gap_s = 0.055f;
        return static_cast<size_t>(gap_s * static_cast<float>(total.sample_rate));
    };

    KokoroSynthOptions sub_opts = opts;
    sub_opts.studio_fx = false; // Master cohesively across chunks (persistent filter + smooth loudness)

    dsp::StudioFxConfig fxc;
    fxc.sample_rate_hz = static_cast<float>(total.sample_rate);
    dsp::StudioFxChain stream_fx(fxc);
    float running_gain = 1.0f;
    bool  have_gain    = false;

    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        const auto tf0 = std::chrono::steady_clock::now();
        const std::string ipa = opts.is_phonemes ? chunks[ci] : text_to_ipa(chunks[ci], vlang);
        const auto ids = ipa_to_ids(ipa);
        const auto tf1 = std::chrono::steady_clock::now();
        const double fe_ms = std::chrono::duration<double, std::milli>(tf1 - tf0).count();
        total.frontend_ms += fe_ms;
        if (ids.empty()) continue;

        auto sub = synthesize_ids(ids, sub_opts, nullptr);
        total.bert_ms    += sub.bert_ms;
        total.pred_ms    += sub.pred_ms;
        total.dec_ms     += sub.dec_ms;
        total.istft_ms   += sub.istft_ms;
        total.num_frames += sub.num_frames;

        const size_t gap_n = (ci > 0) ? pause_samples_after(chunks[ci - 1]) : 0;
        if (on_chunk) {
            if (opts.studio_fx && !sub.audio.empty()) {
                dsp::StudioFxChain::trim_edge_silence(sub.audio, fxc.sample_rate_hz);
                const float g = dsp::StudioFxChain::compute_speech_gain(sub.audio);
                running_gain = have_gain ? (0.70f * running_gain + 0.30f * g) : g;
                have_gain = true;
                float pk = 0.0f;
                for (float x : sub.audio) {
                    if (std::isfinite(x)) pk = std::max(pk, std::fabs(x));
                }
                const float safe_g = (pk > 1e-6f) ? std::min(running_gain, 0.88f / pk) : running_gain;
                if (std::fabs(safe_g - 1.0f) > 1e-4f) {
                    for (float & x : sub.audio) if (std::isfinite(x)) x *= safe_g;
                }
                stream_fx.process_inplace(sub.audio);
                dsp::StudioFxChain::apply_edge_fades(sub.audio, fxc.sample_rate_hz, 6.0f, 8.0f);
            } else if (chunks.size() > 1 && !sub.audio.empty()) {
                dsp::StudioFxChain::apply_edge_fades(sub.audio, fxc.sample_rate_hz, 5.0f, 6.0f);
            }
            if (gap_n > 0) {
                std::vector<float> gap(gap_n, 0.0f);
                if (!on_chunk(gap, 0.0)) break;
            }
            if (!on_chunk(sub.audio, fe_ms + sub.total_ms)) break;
        } else {
            if (opts.studio_fx && !sub.audio.empty()) {
                dsp::StudioFxChain::trim_edge_silence(sub.audio, fxc.sample_rate_hz);
            }
            if ((opts.studio_fx || chunks.size() > 1) && !sub.audio.empty()) {
                dsp::StudioFxChain::apply_edge_fades(sub.audio, fxc.sample_rate_hz, 6.0f, 8.0f);
            }
            if (gap_n > 0 && !total.audio.empty()) {
                total.audio.insert(total.audio.end(), gap_n, 0.0f);
            }
            total.audio.insert(total.audio.end(), sub.audio.begin(), sub.audio.end());
        }
    }
    if (!on_chunk && opts.studio_fx && !total.audio.empty()) {
        dsp::StudioFxChain::level_speech_rms(total.audio);
        dsp::StudioFxChain fx(fxc);
        fx.process_inplace(total.audio);
        dsp::StudioFxChain::apply_edge_fades(total.audio, fxc.sample_rate_hz, 6.0f, 8.0f);
    }
    total.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all0).count();
    return total;
}

KokoroSynthResult KokoroTtsModel::synthesize(const std::string & text, const KokoroSynthOptions & opts) const {
    return synthesize_stream(text, opts, nullptr);
}

} // namespace llama_voice
