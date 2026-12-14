#include "llama_voice/homographs.hpp"
#include "llama_voice/kale_tts.hpp"
#include "llama_voice/platform.hpp"
#include "llama_voice/pronunciation.hpp"
#include "llama_voice/stream_chunker.hpp"
#include "llama_voice/studio_fx.hpp"
#include "llama_voice/text_normalizer.hpp"
#include "llama_voice/voice_directives.hpp"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <ggml.h>
#include <gguf.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace llama_voice {
namespace {

constexpr float kPi    = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kInvSqrt2 = 0.70710678118654752440f;

// ============================================================================
// UTF-8 utilities (zero external dependencies)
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
            uint32_t cp = ((c & 0x1F) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3F);
            out.push_back(cp);
            i += 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < n) {
            uint32_t cp = ((c & 0x0F) << 12) |
                          ((static_cast<uint8_t>(s[i + 1]) & 0x3F) << 6) |
                          (static_cast<uint8_t>(s[i + 2]) & 0x3F);
            out.push_back(cp);
            i += 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < n) {
            uint32_t cp = ((c & 0x07) << 18) |
                          ((static_cast<uint8_t>(s[i + 1]) & 0x3F) << 12) |
                          ((static_cast<uint8_t>(s[i + 2]) & 0x3F) << 6) |
                          (static_cast<uint8_t>(s[i + 3]) & 0x3F);
            out.push_back(cp);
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

// ============================================================================
// Pure C++20 KG2P Neural Grapheme-to-Phoneme Model (exact port of kaleTts.js)
// ============================================================================

struct GruWeights {
    int size = 0;
    int cols = 0;
    std::vector<float> w_ih; // [3*size, cols]
    std::vector<float> w_hh; // [3*size, size]
    std::vector<float> b_ih; // [3*size]
    std::vector<float> b_hh; // [3*size]
};

static inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static inline float dot_f(const float * a, const float * b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

static void gru_cell(const GruWeights & g, const float * x, const float * h_prev, float * out) {
    const int H = g.size;
    const int C = g.cols;
    for (int k = 0; k < H; ++k) {
        const float r = sigmoid_f(
            g.b_ih[k] + dot_f(&g.w_ih[k * C], x, C) +
            g.b_hh[k] + dot_f(&g.w_hh[k * H], h_prev, H));
        const float z = sigmoid_f(
            g.b_ih[H + k] + dot_f(&g.w_ih[(H + k) * C], x, C) +
            g.b_hh[H + k] + dot_f(&g.w_hh[(H + k) * H], h_prev, H));
        const float c = std::tanh(
            g.b_ih[2 * H + k] + dot_f(&g.w_ih[(2 * H + k) * C], x, C) +
            r * (g.b_hh[2 * H + k] + dot_f(&g.w_hh[(2 * H + k) * H], h_prev, H)));
        out[k] = (1.0f - z) * c + z * h_prev[k];
    }
}

struct KG2pModel {
    bool loaded = false;
    int e = 0, h = 0, d = 0, n_in = 0, n_out = 0, max_out = 0;
    std::unordered_map<uint32_t, int> in_index;
    std::vector<uint32_t> outputs;

    std::vector<float> emb_in;
    GruWeights         enc_fwd;
    GruWeights         enc_bwd;
    std::vector<float> init_w, init_b;
    std::vector<float> emb_out;
    GruWeights         dec;
    std::vector<float> att_w;
    std::vector<float> comb_w, comb_b;
    std::vector<float> out_w, out_b;

    bool load_from_bytes(const uint8_t * buf, size_t len) {
        if (!buf || len < 32 || std::memcmp(buf, "KG2P", 4) != 0) return false;
        size_t o = 4;
        auto read_i32 = [&]() -> int32_t {
            int32_t v = 0;
            std::memcpy(&v, buf + o, 4);
            o += 4;
            return v;
        };
        const int32_t ver = read_i32();
        if (ver != 1) return false;
        e       = read_i32();
        h       = read_i32();
        d       = read_i32();
        n_in    = read_i32();
        n_out   = read_i32();
        max_out = read_i32();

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
            g.cols = cols;
            g.size = size;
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
            hf = hnext;
            fwd[t] = hf;
        }
        for (int t = n - 1; t >= 0; --t) {
            gru_cell(enc_bwd, &emb_in[ids[t] * e], hb.data(), hnext.data());
            hb = hnext;
            bwd[t] = hb;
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
        for (int k = 0; k < d; ++k) {
            state[k] = std::tanh(init_b[k] + dot_f(&init_w[k * 2 * h], hfb.data(), 2 * h));
        }

        std::vector<float> ctx(2 * h, 0.0f);
        std::vector<float> dec_in(e + 2 * h);
        std::vector<float> next_state(d);
        std::vector<float> q(2 * h);
        std::vector<float> scores(n);
        std::vector<float> sc(d + 2 * h);
        std::vector<float> hid(d);

        int prev = 1; // BOS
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
            for (int t = 0; t < n; ++t) {
                scores[t] = std::exp(scores[t] - top);
                total += scores[t];
            }
            std::fill(ctx.begin(), ctx.end(), 0.0f);
            const float inv_tot = 1.0f / total;
            for (int t = 0; t < n; ++t) {
                const float w_att = scores[t] * inv_tot;
                for (int k = 0; k < 2 * h; ++k) ctx[k] += w_att * enc[t][k];
            }
            std::copy(state.begin(), state.end(), sc.begin());
            std::copy(ctx.begin(), ctx.end(), sc.begin() + d);
            for (int k = 0; k < d; ++k) {
                hid[k] = std::tanh(comb_b[k] + dot_f(&comb_w[k * (d + 2 * h)], sc.data(), d + 2 * h));
            }
            int best = 0;
            float best_v = -1e30f;
            for (int i = 0; i < n_out; ++i) {
                const float v = out_b[i] + dot_f(&out_w[i * d], hid.data(), d);
                if (v > best_v) {
                    best_v = v;
                    best = i;
                }
            }
            if (best == 2) {
                ended = true;
                break;
            }
            if (best < 3) return {};
            out += utf8_encode_cp(outputs[best]);
            prev = best;
        }
        return ended ? out : std::string{};
    }
};

struct AccentFrontend {
    const char *          raw_data = nullptr;
    size_t                raw_len  = 0;
    std::vector<uint32_t> line_offsets;
    KG2pModel             g2p;

    bool empty() const noexcept { return line_offsets.empty(); }

    void load_lexicon(const uint8_t * data, size_t len) {
        raw_data = reinterpret_cast<const char *>(data);
        raw_len  = len;
        line_offsets.clear();
        if (!data || len == 0) return;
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
        size_t lo = 0, hi = line_offsets.size();
        while (lo < hi) {
            const size_t mid = lo + ((hi - lo) >> 1);
            const char * p   = raw_data + line_offsets[mid];
            const size_t rem = raw_len - line_offsets[mid];
            const char * tab = static_cast<const char *>(std::memchr(p, '\t', rem));
            const size_t klen = tab ? static_cast<size_t>(tab - p) : 0;
            const int cmp = std::string_view(p, klen).compare(key);
            if (cmp < 0) {
                lo = mid + 1;
            } else if (cmp > 0) {
                hi = mid;
            } else {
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
        char sc = 0; bool spl = false;
        if (is_single_upper_letter(raw, sc, spl) && spl) {
            std::string b = spell_letter_ipa(sc, true, is_gb);
            return b + plural_suffix(b);
        }
        std::string found;
        // Exact match first (handles abbreviations / case-sensitive entries)
        if (find_lex(raw, found)) return found;
        const std::string low = to_lower_ascii(raw);
        // Acronym spelling if 2-5 all-caps letters and not a common lowercase word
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

        // Possessive / 's
        if (ends_with(low, "'s") && raw.size() > 2) {
            std::string base = lookup_word(raw.substr(0, raw.size() - 2), is_gb);
            if (!base.empty()) return base + plural_suffix(base);
        }
        // Simple inflectional fallbacks + reusable stem lookup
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

        // Neural KG2P fallback for remaining OOV words
        std::string g = g2p.phonemes(low);
        if (!g.empty()) return g;
        return {};
    }

    std::string sentence_to_ipa(
        const std::string &                                  sentence,
        bool                                                 is_gb = false,
        const std::unordered_map<std::string, std::string> * ipa_slots = nullptr,
        bool                                                 allow_lex_override = true) const {
        struct Item { std::string text; bool is_punct = false; };
        std::vector<Item> items;
        size_t i = 0;
        const size_t n = sentence.size();
        while (i < n) {
            const unsigned char c = static_cast<unsigned char>(sentence[i]);
            if (std::isspace(c)) {
                ++i;
                continue;
            }
            if (c == '.' || c == ',' || c == '!' || c == '?' || c == ';' || c == ':') {
                items.push_back({std::string(1, static_cast<char>(c)), true});
                ++i;
                continue;
            }
            if (std::isalpha(c)) {
                size_t j = i;
                while (j < n) {
                    const unsigned char cj = static_cast<unsigned char>(sentence[j]);
                    if (std::isalpha(cj) || cj == '\'' || cj == '-') {
                        ++j;
                    } else if (j + 2 < n && static_cast<uint8_t>(sentence[j]) == 0xE2 &&
                               static_cast<uint8_t>(sentence[j + 1]) == 0x80 &&
                               static_cast<uint8_t>(sentence[j + 2]) == 0x99) {
                        j += 3; // curly apostrophe
                    } else {
                        break;
                    }
                }
                std::string tok;
                for (size_t k = i; k < j; ) {
                    if (k + 2 < j && static_cast<uint8_t>(sentence[k]) == 0xE2 &&
                        static_cast<uint8_t>(sentence[k + 1]) == 0x80 &&
                        static_cast<uint8_t>(sentence[k + 2]) == 0x99) {
                        tok.push_back('\'');
                        k += 3;
                    } else {
                        tok.push_back(sentence[k]);
                        ++k;
                    }
                }
                while (!tok.empty() && (tok.front() == '\'' || tok.front() == '-')) tok.erase(tok.begin());
                while (!tok.empty() && (tok.back() == '\'' || tok.back() == '-')) tok.pop_back();
                if (!tok.empty()) items.push_back({std::move(tok), false});
                i = j;
                continue;
            }
            ++i;
        }
        const bool sent_past = g2p::has_past_tense_cue(g2p::homograph_lower(sentence));
        std::vector<std::string> out;
        for (size_t idx = 0; idx < items.size(); ) {
            if (items[idx].is_punct) {
                if (!out.empty()) out.back() += items[idx].text;
                ++idx;
                continue;
            }
            if (ipa_slots && !ipa_slots->empty()) {
                auto sit = ipa_slots->find(PronunciationLexicon::to_lower_ascii(items[idx].text));
                if (sit != ipa_slots->end()) {
                    out.push_back(sit->second);
                    ++idx;
                    continue;
                }
            }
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
                if (c0 == 'A' && idx > 0 && !items[idx - 1].is_punct) {
                    out.push_back(spell_letter_ipa('A', true, is_gb));
                    ++idx;
                    continue;
                }
            }
            const std::string prev_w = (idx > 0 && !items[idx - 1].is_punct) ? items[idx - 1].text : std::string{};
            const std::string next_w = (idx + 1 < items.size() && !items[idx + 1].is_punct) ? items[idx + 1].text : std::string{};
            std::string ipa = g2p::resolve_english_homograph_ipa(items[idx].text, prev_w, next_w, sent_past, is_gb);
            if (ipa.empty()) ipa = lookup_word(items[idx].text, is_gb);
            if (!ipa.empty()) out.push_back(std::move(ipa));
            ++idx;
        }
        std::string res;
        for (size_t k = 0; k < out.size(); ++k) {
            if (k > 0) res.push_back(' ');
            res += out[k];
        }
        return res;
    }
};

// Exact port of kale_tts.py `kn_ipa(chars, gb)`
std::vector<uint32_t> apply_kn_ipa(const std::vector<uint32_t> & chars, bool gb) {
    auto match_pair = [&](uint32_t a, uint32_t b) -> uint32_t {
        if (a == 'e' && b == 0x026A) return 'A';      // eɪ -> A
        if (a == 'a' && b == 0x026A) return 'I';      // aɪ -> I
        if (a == 'a' && b == 0x028A) return 'W';      // aʊ -> W
        if (a == 0x0254 && b == 0x026A) return 'Y';   // ɔɪ -> Y
        if (a == 't' && b == 0x0283) return 0x02A7;   // tʃ -> ʧ
        if (a == 'd' && b == 0x0292) return 0x02A4;   // dʒ -> ʤ
        if (gb && a == 0x0259 && b == 0x028A) return 'Q'; // əʊ -> Q
        if (!gb && a == 'o' && b == 0x028A) return 'O';   // oʊ -> O
        return 0;
    };
    std::vector<uint32_t> out;
    out.reserve(chars.size());
    size_t i = 0;
    while (i < chars.size()) {
        if (i + 1 < chars.size()) {
            const uint32_t mapped = match_pair(chars[i], chars[i + 1]);
            if (mapped != 0) {
                out.push_back(mapped);
                i += 2;
                continue;
            }
        }
        const uint32_t c = chars[i++];
        if (gb) {
            out.push_back(c);
            continue;
        }
        if (c == 0x02D0) continue; // drop ː in en-us
        if (c == 0x025A) { out.push_back(0x0259); out.push_back(0x0279); } // ɚ -> əɹ
        else if (c == 0x025D) { out.push_back(0x025C); out.push_back(0x0279); } // ɝ -> ɜɹ
        else if (c == 0x027E) { out.push_back('T'); } // ɾ -> T
        else { out.push_back(c); }
    }
    static const std::unordered_set<uint32_t> kVow = []() {
        const auto v = utf8_decode("aeiouɑɐɒæəɘɚɛɜɝɞɪɨʊʉʌɔøœɤɯʏyAIWOYᵊᵻ");
        return std::unordered_set<uint32_t>(v.begin(), v.end());
    }();
    auto is_end = [](uint32_t c) {
        return c == ' ' || c == '.' || c == ',' || c == '!' || c == '?' || c == ';' || c == ':';
    };
    for (size_t k = 1; k + 1 < out.size(); ++k) {
        if (out[k] == 0x0259 && (out[k + 1] == 'l' || out[k + 1] == 'n' || out[k + 1] == 'm') &&
            (k + 2 == out.size() || is_end(out[k + 2])) &&
            kVow.find(out[k - 1]) == kVow.end() &&
            out[k - 1] != 0x02C8 && out[k - 1] != 0x02CC && out[k - 1] != ' ') {
            out[k] = 0x1D4A; // ᵊ
        }
    }
    return out;
}

std::vector<std::string> split_sentences(const std::string & text) {
    std::vector<std::string> raw_parts;
    std::string cur;
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (c == '\n') {
            if (!cur.empty()) { raw_parts.push_back(cur); cur.clear(); }
            continue;
        }
        cur.push_back(c);
        if ((c == '.' || c == '!' || c == '?') &&
            (i + 1 == text.size() || std::isspace(static_cast<unsigned char>(text[i + 1]))) &&
            !(c == '.' && StreamChunker::is_abbreviation_dot(text, i))) {
            raw_parts.push_back(cur);
            cur.clear();
        }
    }
    if (!cur.empty()) raw_parts.push_back(cur);

    auto trim = [](std::string s) {
        size_t a = 0;
        while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
        size_t b = s.size();
        while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
        return s.substr(a, b - a);
    };
    auto word_count = [](const std::string & s) {
        int cnt = 0;
        bool in_w = false;
        for (unsigned char c : s) {
            if (std::isalnum(c)) {
                if (!in_w) { ++cnt; in_w = true; }
            } else if (c != '\'') {
                in_w = false;
            }
        }
        return cnt;
    };

    std::vector<std::string> out;
    std::string carry;
    for (auto & p : raw_parts) {
        std::string s = trim(p);
        if (s.empty()) continue;
        std::string joined = carry.empty() ? s : (carry + " " + s);
        if (word_count(joined) <= 1) {
            carry = joined;
            continue;
        }
        out.push_back(std::move(joined));
        carry.clear();
    }
    if (!carry.empty()) {
        if (!out.empty()) out.back() += " " + carry;
        else out.push_back(std::move(carry));
    }
    return out;
}

// ============================================================================
// Fast BiLSTM (ONNX gate order [i, o, f, c], hidden=96, bidirectional)
// ============================================================================

struct LstmWeights {
    int in_dim = 0;
    int hidden = 96;
    std::vector<float> w; // [2, 4*H, in_dim]
    std::vector<float> r; // [2, 4*H, H]
    std::vector<float> b; // [2, 4*H]
};

static void unpack_tensor_f32(const ggml_tensor * t, std::vector<float> & dst) {
    const size_t n = static_cast<size_t>(ggml_nelements(t));
    dst.resize(n);
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(dst.data(), t->data, n * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        const auto * src = static_cast<const ggml_fp16_t *>(t->data);
        for (size_t i = 0; i < n; ++i) dst[i] = ggml_fp16_to_fp32(src[i]);
    } else {
        throw std::runtime_error("Unsupported Kale tensor dtype for CPU unpack");
    }
}

// Input x: [L, in_dim] row-major. Output y: [L, 2*H] row-major.
// Runs forward & backward directions concurrently with 4x4 tiled input projection & 4-row recurrence.
static void run_bilstm(const LstmWeights & lw, const float * x, int L, float * y, int n_threads = 2, bool fast_opt = true) {
    const int H  = lw.hidden;
    const int H4 = 4 * H;
    const int D  = lw.in_dim;

    if (!fast_opt) {
        auto run_dir = [&](int dir) {
            const float * W = lw.w.data() + static_cast<size_t>(dir) * H4 * D;
            const float * R = lw.r.data() + static_cast<size_t>(dir) * H4 * H;
            const float * B = lw.b.data() + static_cast<size_t>(dir) * H4;

            std::vector<float> xw(static_cast<size_t>(L) * H4);
            for (int t = 0; t < L; ++t) {
                const float * xt = x + static_cast<size_t>(t) * D;
                float * out_t = xw.data() + static_cast<size_t>(t) * H4;
                for (int row = 0; row < H4; row += 4) {
                    const float * w0 = W + static_cast<size_t>(row + 0) * D;
                    const float * w1 = W + static_cast<size_t>(row + 1) * D;
                    const float * w2 = W + static_cast<size_t>(row + 2) * D;
                    const float * w3 = W + static_cast<size_t>(row + 3) * D;
                    float s0 = B[row + 0], s1 = B[row + 1], s2 = B[row + 2], s3 = B[row + 3];
                    for (int j = 0; j < D; ++j) {
                        const float xj = xt[j];
                        s0 += w0[j] * xj;
                        s1 += w1[j] * xj;
                        s2 += w2[j] * xj;
                        s3 += w3[j] * xj;
                    }
                    out_t[row + 0] = s0;
                    out_t[row + 1] = s1;
                    out_t[row + 2] = s2;
                    out_t[row + 3] = s3;
                }
            }

            std::vector<float> h(H, 0.0f), c(H, 0.0f), gates(H4);
            for (int step = 0; step < L; ++step) {
                const int t = (dir == 0) ? step : (L - 1 - step);
                const float * xwt = xw.data() + static_cast<size_t>(t) * H4;
                for (int row = 0; row < H4; row += 4) {
                    const float * r0 = R + static_cast<size_t>(row + 0) * H;
                    const float * r1 = R + static_cast<size_t>(row + 1) * H;
                    const float * r2 = R + static_cast<size_t>(row + 2) * H;
                    const float * r3 = R + static_cast<size_t>(row + 3) * H;
                    float s0 = xwt[row + 0], s1 = xwt[row + 1], s2 = xwt[row + 2], s3 = xwt[row + 3];
                    for (int j = 0; j < H; ++j) {
                        const float hj = h[j];
                        s0 += r0[j] * hj;
                        s1 += r1[j] * hj;
                        s2 += r2[j] * hj;
                        s3 += r3[j] * hj;
                    }
                    gates[row + 0] = s0;
                    gates[row + 1] = s1;
                    gates[row + 2] = s2;
                    gates[row + 3] = s3;
                }
                float * yt = y + static_cast<size_t>(t) * (2 * H) + dir * H;
                for (int k = 0; k < H; ++k) {
                    const float gi = sigmoid_f(gates[k]);
                    const float go = sigmoid_f(gates[H + k]);
                    const float gf = sigmoid_f(gates[2 * H + k]);
                    const float gc = std::tanh(gates[3 * H + k]);
                    const float ck = gf * c[k] + gi * gc;
                    const float hk = go * std::tanh(ck);
                    c[k]  = ck;
                    h[k]  = hk;
                    yt[k] = hk;
                }
            }
        };
        std::thread bwd_thread(run_dir, 1);
        run_dir(0);
        bwd_thread.join();
        return;
    }

    // Fast path: multi-threaded 4-frame x 4-row register-blocked input GEMM across both directions,
    // followed by concurrent forward + backward recurrence.
    std::vector<float> xw_f(static_cast<size_t>(L) * H4);
    std::vector<float> xw_b(static_cast<size_t>(L) * H4);
    const float * Wf = lw.w.data();
    const float * Wb = lw.w.data() + static_cast<size_t>(H4) * D;
    const float * Bf = lw.b.data();
    const float * Bb = lw.b.data() + H4;

    auto compute_xw_slice = [&](int t0, int t1) {
        auto do_dir = [&](const float * W, const float * B, float * dst) {
            int t = t0;
            for (; t + 4 <= t1; t += 4) {
                const float * x0 = x + static_cast<size_t>(t + 0) * D;
                const float * x1 = x + static_cast<size_t>(t + 1) * D;
                const float * x2 = x + static_cast<size_t>(t + 2) * D;
                const float * x3 = x + static_cast<size_t>(t + 3) * D;
                float * o0 = dst + static_cast<size_t>(t + 0) * H4;
                float * o1 = dst + static_cast<size_t>(t + 1) * H4;
                float * o2 = dst + static_cast<size_t>(t + 2) * H4;
                float * o3 = dst + static_cast<size_t>(t + 3) * H4;
                for (int row = 0; row < H4; row += 4) {
                    const float * w0 = W + static_cast<size_t>(row + 0) * D;
                    const float * w1 = W + static_cast<size_t>(row + 1) * D;
                    const float * w2 = W + static_cast<size_t>(row + 2) * D;
                    const float * w3 = W + static_cast<size_t>(row + 3) * D;
                    float a00 = B[row + 0], a01 = B[row + 1], a02 = B[row + 2], a03 = B[row + 3];
                    float a10 = a00, a11 = a01, a12 = a02, a13 = a03;
                    float a20 = a00, a21 = a01, a22 = a02, a23 = a03;
                    float a30 = a00, a31 = a01, a32 = a02, a33 = a03;
                    for (int j = 0; j < D; ++j) {
                        const float u0 = w0[j], u1 = w1[j], u2 = w2[j], u3 = w3[j];
                        const float v0 = x0[j], v1 = x1[j], v2 = x2[j], v3 = x3[j];
                        a00 += u0 * v0; a01 += u1 * v0; a02 += u2 * v0; a03 += u3 * v0;
                        a10 += u0 * v1; a11 += u1 * v1; a12 += u2 * v1; a13 += u3 * v1;
                        a20 += u0 * v2; a21 += u1 * v2; a22 += u2 * v2; a23 += u3 * v2;
                        a30 += u0 * v3; a31 += u1 * v3; a32 += u2 * v3; a33 += u3 * v3;
                    }
                    o0[row + 0] = a00; o0[row + 1] = a01; o0[row + 2] = a02; o0[row + 3] = a03;
                    o1[row + 0] = a10; o1[row + 1] = a11; o1[row + 2] = a12; o1[row + 3] = a13;
                    o2[row + 0] = a20; o2[row + 1] = a21; o2[row + 2] = a22; o2[row + 3] = a23;
                    o3[row + 0] = a30; o3[row + 1] = a31; o3[row + 2] = a32; o3[row + 3] = a33;
                }
            }
            for (; t < t1; ++t) {
                const float * xt = x + static_cast<size_t>(t) * D;
                float * out_t = dst + static_cast<size_t>(t) * H4;
                for (int row = 0; row < H4; row += 4) {
                    const float * w0 = W + static_cast<size_t>(row + 0) * D;
                    const float * w1 = W + static_cast<size_t>(row + 1) * D;
                    const float * w2 = W + static_cast<size_t>(row + 2) * D;
                    const float * w3 = W + static_cast<size_t>(row + 3) * D;
                    float s0 = B[row + 0], s1 = B[row + 1], s2 = B[row + 2], s3 = B[row + 3];
                    for (int j = 0; j < D; ++j) {
                        const float xj = xt[j];
                        s0 += w0[j] * xj; s1 += w1[j] * xj; s2 += w2[j] * xj; s3 += w3[j] * xj;
                    }
                    out_t[row + 0] = s0; out_t[row + 1] = s1; out_t[row + 2] = s2; out_t[row + 3] = s3;
                }
            }
        };
        do_dir(Wf, Bf, xw_f.data());
        do_dir(Wb, Bb, xw_b.data());
    };

    const int nt = (n_threads > 1 && L >= 48) ? std::min(n_threads, 8) : 1;
    if (nt == 1) {
        compute_xw_slice(0, L);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(nt - 1));
        for (int th = 1; th < nt; ++th) {
            pool.emplace_back(compute_xw_slice, (L * th) / nt, (L * (th + 1)) / nt);
        }
        compute_xw_slice(0, L / nt);
        for (auto & th : pool) th.join();
    }

    auto run_rec = [&](int dir, const float * xw_dir) {
        const float * R = lw.r.data() + static_cast<size_t>(dir) * H4 * H;
        std::vector<float> h(H, 0.0f), c(H, 0.0f), gates(H4);
        for (int step = 0; step < L; ++step) {
            const int t = (dir == 0) ? step : (L - 1 - step);
            const float * xwt = xw_dir + static_cast<size_t>(t) * H4;
            for (int row = 0; row < H4; row += 4) {
                const float * r0 = R + static_cast<size_t>(row + 0) * H;
                const float * r1 = R + static_cast<size_t>(row + 1) * H;
                const float * r2 = R + static_cast<size_t>(row + 2) * H;
                const float * r3 = R + static_cast<size_t>(row + 3) * H;
                float s0 = xwt[row + 0], s1 = xwt[row + 1], s2 = xwt[row + 2], s3 = xwt[row + 3];
                for (int j = 0; j < H; ++j) {
                    const float hj = h[j];
                    s0 += r0[j] * hj;
                    s1 += r1[j] * hj;
                    s2 += r2[j] * hj;
                    s3 += r3[j] * hj;
                }
                gates[row + 0] = s0;
                gates[row + 1] = s1;
                gates[row + 2] = s2;
                gates[row + 3] = s3;
            }
            float * yt = y + static_cast<size_t>(t) * (2 * H) + dir * H;
            for (int k = 0; k < H; ++k) {
                const float gi = sigmoid_f(gates[k]);
                const float go = sigmoid_f(gates[H + k]);
                const float gf = sigmoid_f(gates[2 * H + k]);
                const float gc = std::tanh(gates[3 * H + k]);
                const float ck = gf * c[k] + gi * gc;
                const float hk = go * std::tanh(ck);
                c[k]  = ck;
                h[k]  = hk;
                yt[k] = hk;
            }
        }
    };

    std::thread bwd_thread(run_rec, 1, xw_b.data());
    run_rec(0, xw_f.data());
    bwd_thread.join();
}

// ============================================================================
// Multi-threaded GGML custom CPU ops (depthwise conv, depthwise pool, upsample)
// ============================================================================

// Depthwise ConvTranspose1d: k=3, stride=2, pad=1, output_padding=1
// src[0] = x [T, C], src[1] = w [3, 1, C], src[2] = b [C] -> dst [2*T, C]
static void op_dw_conv_transpose_k3s2(struct ggml_tensor * dst, int ith, int nth, void * /*userdata*/) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * w = dst->src[1];
    const ggml_tensor * b = dst->src[2];
    const int T = static_cast<int>(x->ne[0]);
    const int C = static_cast<int>(x->ne[1]);
    const int c0 = (C * ith) / nth;
    const int c1 = (C * (ith + 1)) / nth;

    const float * xp = static_cast<const float *>(x->data);
    const float * wp = static_cast<const float *>(w->data);
    const float * bp = static_cast<const float *>(b->data);
    float * yp       = static_cast<float *>(dst->data);

    for (int c = c0; c < c1; ++c) {
        const float * xc = xp + static_cast<size_t>(c) * T;
        const float w0 = wp[c * 3 + 0];
        const float w1 = wp[c * 3 + 1];
        const float w2 = wp[c * 3 + 2];
        const float bc = bp[c];
        float * yc     = yp + static_cast<size_t>(c) * (2 * T);
        for (int t = 0; t < T; ++t) {
            const float xt = xc[t];
            yc[2 * t]     = bc + xt * w1;
            yc[2 * t + 1] = bc + xt * w2 + (t + 1 < T ? xc[t + 1] * w0 : 0.0f);
        }
    }
}

// Nearest-neighbor 2x upsample along ne[0]: src[0] = x [T, C] -> dst [2*T, C]
static void op_nearest_upsample_2x(struct ggml_tensor * dst, int ith, int nth, void * /*userdata*/) {
    const ggml_tensor * x = dst->src[0];
    const int T = static_cast<int>(x->ne[0]);
    const int C = static_cast<int>(x->ne[1]);
    const int c0 = (C * ith) / nth;
    const int c1 = (C * (ith + 1)) / nth;

    const float * xp = static_cast<const float *>(x->data);
    float * yp       = static_cast<float *>(dst->data);
    for (int c = c0; c < c1; ++c) {
        const float * xc = xp + static_cast<size_t>(c) * T;
        float * yc       = yp + static_cast<size_t>(c) * (2 * T);
        for (int t = 0; t < T; ++t) {
            yc[2 * t]     = xc[t];
            yc[2 * t + 1] = xc[t];
        }
    }
}

// Depthwise Conv1d k=7, pad=3, stride=1: src[0] = x [T, C], src[1] = w [7, 1, C], src[2] = b [C] -> dst [T, C]
static void op_dw_conv1d_k7p3(struct ggml_tensor * dst, int ith, int nth, void * /*userdata*/) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * w = dst->src[1];
    const ggml_tensor * b = dst->src[2];
    const int T = static_cast<int>(x->ne[0]);
    const int C = static_cast<int>(x->ne[1]);
    const int c0 = (C * ith) / nth;
    const int c1 = (C * (ith + 1)) / nth;

    const float * xp = static_cast<const float *>(x->data);
    const float * wp = static_cast<const float *>(w->data);
    const float * bp = static_cast<const float *>(b->data);
    float * yp       = static_cast<float *>(dst->data);

    for (int c = c0; c < c1; ++c) {
        const float * xc = xp + static_cast<size_t>(c) * T;
        const float * wc = wp + static_cast<size_t>(c) * 7;
        const float bc   = bp[c];
        float * yc       = yp + static_cast<size_t>(c) * T;

        for (int t = 0; t < T; ++t) {
            float s = bc;
            const int k_lo = std::max(0, 3 - t);
            const int k_hi = std::min(7, T + 3 - t);
            for (int k = k_lo; k < k_hi; ++k) {
                s += xc[t + k - 3] * wc[k];
            }
            yc[t] = s;
        }
    }
}

// ============================================================================
// Fast Factored Cooley-Tukey Real FFT / IFFT (N = N1 * N2: 600=25*24, 150=15*10)
// ============================================================================

struct FactoredRfft {
    int N = 0, N1 = 0, N2 = 0, bins = 0;
    std::vector<float> win;     // [N] periodic Hann
    std::vector<float> w2;      // [N] win^2
    std::vector<float> c1, s1;  // [N1 * N1] cos/sin(-2*pi*k1*n1/N1)
    std::vector<float> c2, s2;  // [N2 * N2] cos/sin(-2*pi*k2*n2/N2)
    std::vector<float> twc, tws;// [N1 * N2] cos/sin(-2*pi*k1*n2/N)

    void init(int n1, int n2) {
        N1 = n1;
        N2 = n2;
        N  = n1 * n2;
        bins = N / 2 + 1;
        win.resize(N);
        w2.resize(N);
        for (int i = 0; i < N; ++i) {
            const float w = 0.5f * (1.0f - std::cos(kTwoPi * static_cast<float>(i) / static_cast<float>(N)));
            win[i] = w;
            w2[i]  = w * w;
        }
        c1.resize(N1 * N1);
        s1.resize(N1 * N1);
        for (int k = 0; k < N1; ++k) {
            for (int n = 0; n < N1; ++n) {
                const float a = -kTwoPi * static_cast<float>(k * n) / static_cast<float>(N1);
                c1[k * N1 + n] = std::cos(a);
                s1[k * N1 + n] = std::sin(a);
            }
        }
        c2.resize(N2 * N2);
        s2.resize(N2 * N2);
        for (int k = 0; k < N2; ++k) {
            for (int n = 0; n < N2; ++n) {
                const float a = -kTwoPi * static_cast<float>(k * n) / static_cast<float>(N2);
                c2[k * N2 + n] = std::cos(a);
                s2[k * N2 + n] = std::sin(a);
            }
        }
        twc.resize(N1 * N2);
        tws.resize(N1 * N2);
        for (int k1 = 0; k1 < N1; ++k1) {
            for (int n2 = 0; n2 < N2; ++n2) {
                const float a = -kTwoPi * static_cast<float>(k1 * n2) / static_cast<float>(N);
                twc[k1 * N2 + n2] = std::cos(a);
                tws[k1 * N2 + n2] = std::sin(a);
            }
        }
    }

    // Forward real FFT: x[N] (already windowed) -> Xr[bins], Xi[bins]
    // Unit-stride inner loops over n2 (contiguous 24 or 10 floats -> auto-vectorizes to AVX2/AVX-512!)
    // + Hermitian symmetry A[N1-k1, n2] = conj(A[k1, n2]) for real input x (2x fewer ops).
    void rfft(const float * x, float * Xr, float * Xi, float * tmp_r, float * tmp_i) const {
        const int half1 = N1 / 2;
        // k1 = 0 (purely real, twiddle = 1)
        {
            float * tr0 = tmp_r;
            float * ti0 = tmp_i;
            for (int n2 = 0; n2 < N2; ++n2) { tr0[n2] = x[n2]; ti0[n2] = 0.0f; }
            for (int n1 = 1; n1 < N1; ++n1) {
                const float * row = x + n1 * N2;
                for (int n2 = 0; n2 < N2; ++n2) tr0[n2] += row[n2];
            }
        }
        float ar[32], ai[32];
        for (int k1 = 1; k1 <= half1; ++k1) {
            for (int n2 = 0; n2 < N2; ++n2) { ar[n2] = 0.0f; ai[n2] = 0.0f; }
            const float * c1k = &c1[k1 * N1];
            const float * s1k = &s1[k1 * N1];
            for (int n1 = 0; n1 < N1; ++n1) {
                const float cv = c1k[n1];
                const float sv = s1k[n1];
                const float * row = x + n1 * N2;
                for (int n2 = 0; n2 < N2; ++n2) {
                    const float xv = row[n2];
                    ar[n2] += xv * cv;
                    ai[n2] += xv * sv;
                }
            }
            const float * tc = &twc[k1 * N2];
            const float * ts = &tws[k1 * N2];
            float * tr = &tmp_r[k1 * N2];
            float * ti = &tmp_i[k1 * N2];
            for (int n2 = 0; n2 < N2; ++n2) {
                tr[n2] = ar[n2] * tc[n2] - ai[n2] * ts[n2];
                ti[n2] = ar[n2] * ts[n2] + ai[n2] * tc[n2];
            }
            const int mk1 = N1 - k1;
            if (mk1 != k1) {
                const float * mtc = &twc[mk1 * N2];
                const float * mts = &tws[mk1 * N2];
                float * mtr = &tmp_r[mk1 * N2];
                float * mti = &tmp_i[mk1 * N2];
                for (int n2 = 0; n2 < N2; ++n2) {
                    mtr[n2] = ar[n2] * mtc[n2] + ai[n2] * mts[n2];
                    mti[n2] = ar[n2] * mts[n2] - ai[n2] * mtc[n2];
                }
            }
        }
        // Step 2: N1 complex DFTs of length N2 (contiguous unit-stride over n2!)
        for (int k2 = 0; k2 < N2; ++k2) {
            const float * c2k = &c2[k2 * N2];
            const float * s2k = &s2[k2 * N2];
            const int k_base = N1 * k2;
            const int k1_max = std::min(N1, bins - k_base);
            if (k1_max <= 0) break;
            for (int k1 = 0; k1 < k1_max; ++k1) {
                const float * tr = &tmp_r[k1 * N2];
                const float * ti = &tmp_i[k1 * N2];
                float zr = 0.0f, zi = 0.0f;
                for (int n2 = 0; n2 < N2; ++n2) {
                    zr += tr[n2] * c2k[n2] - ti[n2] * s2k[n2];
                    zi += tr[n2] * s2k[n2] + ti[n2] * c2k[n2];
                }
                Xr[k_base + k1] = zr;
                Xi[k_base + k1] = zi;
            }
        }
    }

    // Inverse real FFT: Xr[bins], Xi[bins] -> x_out[N] (unit-stride AVX-512 friendly!)
    void irfft(const float * Xr, const float * Xi, float * x_out,
               float * full_r, float * full_i, float * tmp_r, float * tmp_i) const {
        full_r[0] = Xr[0];
        full_i[0] = 0.0f;
        for (int k = 1; k < bins - 1; ++k) {
            full_r[k]     = Xr[k];
            full_i[k]     = -Xi[k];
            full_r[N - k] = Xr[k];
            full_i[N - k] = Xi[k];
        }
        full_r[bins - 1] = Xr[bins - 1];
        full_i[bins - 1] = 0.0f;

        float ar[32], ai[32];
        for (int k1 = 0; k1 < N1; ++k1) {
            for (int n2 = 0; n2 < N2; ++n2) { ar[n2] = 0.0f; ai[n2] = 0.0f; }
            const float * c1k = &c1[k1 * N1];
            const float * s1k = &s1[k1 * N1];
            for (int n1 = 0; n1 < N1; ++n1) {
                const float cv = c1k[n1];
                const float sv = s1k[n1];
                const float * rr = full_r + n1 * N2;
                const float * ri = full_i + n1 * N2;
                for (int n2 = 0; n2 < N2; ++n2) {
                    ar[n2] += rr[n2] * cv - ri[n2] * sv;
                    ai[n2] += rr[n2] * sv + ri[n2] * cv;
                }
            }
            const float * tc = &twc[k1 * N2];
            const float * ts = &tws[k1 * N2];
            float * tr = &tmp_r[k1 * N2];
            float * ti = &tmp_i[k1 * N2];
            for (int n2 = 0; n2 < N2; ++n2) {
                tr[n2] = ar[n2] * tc[n2] - ai[n2] * ts[n2];
                ti[n2] = ar[n2] * ts[n2] + ai[n2] * tc[n2];
            }
        }
        const float inv_n = 1.0f / static_cast<float>(N);
        for (int k2 = 0; k2 < N2; ++k2) {
            const float * c2k = &c2[k2 * N2];
            const float * s2k = &s2[k2 * N2];
            const int n_base = N1 * k2;
            for (int k1 = 0; k1 < N1; ++k1) {
                const float * tr = &tmp_r[k1 * N2];
                const float * ti = &tmp_i[k1 * N2];
                float zr = 0.0f;
                for (int n2 = 0; n2 < N2; ++n2) {
                    zr += tr[n2] * c2k[n2] - ti[n2] * s2k[n2];
                }
                x_out[n_base + k1] = zr * inv_n;
            }
        }
    }
};

static void reflect_pad(const float * in, int len, int pad, std::vector<float> & out) {
    out.resize(static_cast<size_t>(len + 2 * pad));
    for (int i = 0; i < pad; ++i) {
        int idx = pad - i;
        if (idx >= len) idx = len - 1;
        out[i] = in[idx];
    }
    std::memcpy(out.data() + pad, in, static_cast<size_t>(len) * sizeof(float));
    for (int i = 0; i < pad; ++i) {
        int idx = len - 2 - i;
        if (idx < 0) idx = 0;
        out[pad + len + i] = in[idx];
    }
}

// ============================================================================
// Tensor structures for Kale-TTS-1-Nano
// ============================================================================

struct AdainBlockWeights {
    ggml_tensor * norm1_w    = nullptr;
    ggml_tensor * norm1_b    = nullptr;
    ggml_tensor * norm1_fc_w = nullptr;
    ggml_tensor * norm1_fc_b = nullptr;
    ggml_tensor * conv1_w    = nullptr;
    ggml_tensor * conv1_b    = nullptr;
    ggml_tensor * norm2_w    = nullptr;
    ggml_tensor * norm2_b    = nullptr;
    ggml_tensor * norm2_fc_w = nullptr;
    ggml_tensor * norm2_fc_b = nullptr;
    ggml_tensor * conv2_w    = nullptr;
    ggml_tensor * conv2_b    = nullptr;
    ggml_tensor * pool_w     = nullptr;
    ggml_tensor * pool_b     = nullptr;
    ggml_tensor * conv1x1_w  = nullptr;

    // Pre-unpacked FC & InstanceNorm affine weights for instant CPU AdaIN folding
    std::vector<float> fc1_w_f32, fc1_b_f32, norm1_w_f32, norm1_b_f32;
    std::vector<float> fc2_w_f32, fc2_b_f32, norm2_w_f32, norm2_b_f32;
    int c_in = 0, c_out = 0, s_dim = 0;
};

struct ConvNextBlockWeights {
    ggml_tensor * dw_w   = nullptr;
    ggml_tensor * dw_b   = nullptr;
    ggml_tensor * norm_w = nullptr;
    ggml_tensor * norm_b = nullptr;
    ggml_tensor * pw1_w  = nullptr;
    ggml_tensor * pw1_b  = nullptr;
    ggml_tensor * pw2_w  = nullptr;
    ggml_tensor * pw2_b  = nullptr;
    ggml_tensor * gamma  = nullptr;
};

struct VoiceData {
    KaleVoiceInfo info;
    std::array<float, 32> prosody{};
    std::array<float, 16> sound{};
    float pitch_floor = 0.0f;
    float clamp_tail  = 36.0f;
    float clamp_thr   = 50.0f;
    float unvoice_hz  = 60.0f;
};

static std::vector<float> linear_vec(const std::vector<float> & W, const std::vector<float> & b,
                                     const float * x, int out_dim, int in_dim) {
    std::vector<float> y(out_dim);
    for (int r = 0; r < out_dim; ++r) {
        y[r] = b[r] + dot_f(&W[static_cast<size_t>(r) * in_dim], x, in_dim);
    }
    return y;
}

} // namespace

// ============================================================================
// KaleTtsModel::Impl
// ============================================================================

struct KaleTtsModel::Impl {
    bool loaded = false;
    bool use_kale_opt = true;
    int cpu_threads = 8;
    uint32_t sample_rate = 24000;
    uint32_t albert_n_layers = 6;
    uint32_t albert_n_heads  = 4;

    ggml_backend_t        backend     = nullptr;
    ggml_context        * ctx_weights = nullptr;
    ggml_backend_buffer_t buf_weights = nullptr;
    platform::MappedFile  mapped;
    mutable ggml_gallocr_t allocr     = nullptr;

    // Vocab & Voices & Frontends
    std::unordered_map<uint32_t, int32_t> vocab;
    std::vector<KaleVoiceInfo>            voice_infos;
    std::unordered_map<std::string, VoiceData> voices_by_id;
    std::unordered_map<std::string, std::string> voice_alias_to_id;
    AccentFrontend frontend_us;
    AccentFrontend frontend_gb;

    // Precomputed FFT engines
    FactoredRfft rfft_st; // 600 = 25 * 24
    FactoredRfft rfft_sb; // 150 = 15 * 10

    // PL-BERT weights
    ggml_tensor * bert_word_emb = nullptr;
    ggml_tensor * bert_pos_emb  = nullptr;
    ggml_tensor * bert_type_emb = nullptr;
    ggml_tensor * bert_emb_ln_w = nullptr, * bert_emb_ln_b = nullptr;
    ggml_tensor * bert_emb_proj_w = nullptr, * bert_emb_proj_b = nullptr;
    ggml_tensor * bert_q_w = nullptr, * bert_q_b = nullptr;
    ggml_tensor * bert_k_w = nullptr, * bert_k_b = nullptr;
    ggml_tensor * bert_v_w = nullptr, * bert_v_b = nullptr;
    ggml_tensor * bert_o_w = nullptr, * bert_o_b = nullptr;
    ggml_tensor * bert_attn_ln_w = nullptr, * bert_attn_ln_b = nullptr;
    ggml_tensor * bert_ffn_up_w = nullptr, * bert_ffn_up_b = nullptr;
    ggml_tensor * bert_ffn_dn_w = nullptr, * bert_ffn_dn_b = nullptr;
    ggml_tensor * bert_full_ln_w = nullptr, * bert_full_ln_b = nullptr;
    ggml_tensor * bert_out_proj_w = nullptr, * bert_out_proj_b = nullptr;

    // Predictor LSTMs + AdaLN + duration proj (CPU F32 unpacked)
    LstmWeights pred_te_lstm[3];
    std::vector<float> pred_te_aln_w[3], pred_te_aln_b[3]; // [384, 32], [384]
    LstmWeights pred_dur_lstm;
    std::vector<float> pred_dur_proj_w, pred_dur_proj_b;   // [50, 192], [50]
    LstmWeights pred_shared_lstm;

    // Predictor F0 & N AdainResBlk1d
    AdainBlockWeights pred_f0[3];
    AdainBlockWeights pred_n[3];
    ggml_tensor * pred_f0_proj_w = nullptr, * pred_f0_proj_b = nullptr;
    ggml_tensor * pred_n_proj_w  = nullptr, * pred_n_proj_b  = nullptr;

    // Acoustic Text Encoder
    ggml_tensor * te_emb = nullptr;
    ggml_tensor * te_cnn_w[3]{}, * te_cnn_b[3]{};
    ggml_tensor * te_ln_w[3]{}, * te_ln_b[3]{};
    LstmWeights   te_lstm;

    // Decoder
    std::array<float, 3> dec_f0_conv_w{}, dec_n_conv_w{};
    float dec_f0_conv_b = 0.0f, dec_n_conv_b = 0.0f;
    AdainBlockWeights dec_encode;
    ggml_tensor * dec_asr_res_w = nullptr, * dec_asr_res_b = nullptr;
    AdainBlockWeights dec_blk[4];

    // Vocos ConvNeXt Head
    ggml_tensor * head_inp_w = nullptr, * head_inp_b = nullptr;
    ggml_tensor * head_norm0_w = nullptr, * head_norm0_b = nullptr;
    ConvNextBlockWeights head_blk[4];
    ggml_tensor * head_norm1_w = nullptr, * head_norm1_b = nullptr;
    ggml_tensor * head_out_w = nullptr, * head_out_b = nullptr;
    ggml_tensor * head_out_b_w = nullptr, * head_out_b_b = nullptr;
    ggml_tensor * head_mel_main = nullptr; // [80, 301] in ggml (ne0=80, ne1=301)
    ggml_tensor * head_mel_sb   = nullptr; // [24, 76]
    std::vector<float> head_fr;            // [301]

    ~Impl() { reset(); }

    void reset() {
        if (allocr)      { ggml_gallocr_free(allocr); allocr = nullptr; }
        if (buf_weights) { ggml_backend_buffer_free(buf_weights); buf_weights = nullptr; }
        if (ctx_weights) { ggml_free(ctx_weights); ctx_weights = nullptr; }
        if (backend)     { ggml_backend_free(backend); backend = nullptr; }
        mapped.close();
        vocab.clear();
        voice_infos.clear();
        voices_by_id.clear();
        voice_alias_to_id.clear();
        loaded = false;
    }

    ggml_tensor * req(const std::string & name) const {
        ggml_tensor * t = ggml_get_tensor(ctx_weights, name.c_str());
        if (!t) throw std::runtime_error("Missing tensor in Kale GGUF: " + name);
        return t;
    }

    void load_lstm(LstmWeights & dst, const std::string & prefix) {
        ggml_tensor * tw = req(prefix + ".w");
        ggml_tensor * tr = req(prefix + ".r");
        ggml_tensor * tb = req(prefix + ".b");
        dst.in_dim = static_cast<int>(tw->ne[0]);
        dst.hidden = static_cast<int>(tr->ne[0]);
        unpack_tensor_f32(tw, dst.w);
        unpack_tensor_f32(tr, dst.r);
        unpack_tensor_f32(tb, dst.b);
    }

    void load_adain(AdainBlockWeights & blk, const std::string & prefix, bool has_pool, bool has_1x1) {
        blk.norm1_w    = req(prefix + ".norm1.w");
        blk.norm1_b    = req(prefix + ".norm1.b");
        blk.norm1_fc_w = req(prefix + ".norm1.fc.w");
        blk.norm1_fc_b = req(prefix + ".norm1.fc.b");
        blk.conv1_w    = req(prefix + ".conv1.w");
        blk.conv1_b    = req(prefix + ".conv1.b");
        blk.norm2_w    = req(prefix + ".norm2.w");
        blk.norm2_b    = req(prefix + ".norm2.b");
        blk.norm2_fc_w = req(prefix + ".norm2.fc.w");
        blk.norm2_fc_b = req(prefix + ".norm2.fc.b");
        blk.conv2_w    = req(prefix + ".conv2.w");
        blk.conv2_b    = req(prefix + ".conv2.b");
        if (has_pool) {
            blk.pool_w = req(prefix + ".pool.w");
            blk.pool_b = req(prefix + ".pool.b");
        }
        if (has_1x1) {
            blk.conv1x1_w = req(prefix + ".conv1x1.w");
        }
        blk.c_in  = static_cast<int>(blk.norm1_w->ne[0]);
        blk.c_out = static_cast<int>(blk.norm2_w->ne[0]);
        blk.s_dim = static_cast<int>(blk.norm1_fc_w->ne[0]);
        unpack_tensor_f32(blk.norm1_fc_w, blk.fc1_w_f32);
        unpack_tensor_f32(blk.norm1_fc_b, blk.fc1_b_f32);
        unpack_tensor_f32(blk.norm1_w,    blk.norm1_w_f32);
        unpack_tensor_f32(blk.norm1_b,    blk.norm1_b_f32);
        unpack_tensor_f32(blk.norm2_fc_w, blk.fc2_w_f32);
        unpack_tensor_f32(blk.norm2_fc_b, blk.fc2_b_f32);
        unpack_tensor_f32(blk.norm2_w,    blk.norm2_w_f32);
        unpack_tensor_f32(blk.norm2_b,    blk.norm2_b_f32);
    }

    // Helper: LayerNorm over ne[0]
    static ggml_tensor * add_ln(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, float eps) {
        ggml_tensor * y = ggml_norm(ctx, x, eps);
        if (w) y = ggml_mul(ctx, y, w);
        if (b) y = ggml_add(ctx, y, b);
        return y;
    }

    // Helper: Linear W [in, out] * x [in, T] + b [out]
    static ggml_tensor * add_linear(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
        ggml_tensor * y = ggml_mul_mat(ctx, w, x);
        if (b) y = ggml_add(ctx, y, b);
        return y;
    }

    // Helper: Conv1d(k=1) on x [T, C_in] with w [1, C_in, C_out] + optional b [C_out] -> [T, C_out]
    static ggml_tensor * add_conv1x1(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
        const int64_t c_in  = w->ne[1];
        const int64_t c_out = w->ne[2];
        ggml_tensor * w2d  = ggml_reshape_2d(ctx, w, c_in, c_out);
        ggml_tensor * x_ct = ggml_cont(ctx, ggml_transpose(ctx, x)); // [C_in, T]
        ggml_tensor * y_ct = ggml_mul_mat(ctx, w2d, x_ct);           // [C_out, T]
        if (b) y_ct = ggml_add(ctx, y_ct, b);
        return ggml_cont(ctx, ggml_transpose(ctx, y_ct));            // [T, C_out]
    }

    // Helper: Conv1d(k>1) on x [T, C_in] with F16 w [K, C_in, C_out] + b [C_out] -> [T, C_out]
    static ggml_tensor * add_conv1d(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b,
                                    int s0, int p0) {
        ggml_tensor * y = ggml_conv_1d(ctx, w, x, s0, p0, 1); // [T_out, C_out]
        if (b) {
            ggml_tensor * b2 = ggml_reshape_2d(ctx, b, 1, b->ne[0]);
            y = ggml_add(ctx, y, b2);
        }
        return y;
    }

    // Helper: AdainResBlk1d on x [T, C_in] -> [T_out, C_out]
    // When fold_affine=true, g1/b1 and g2/b2 already incorporate norm_w/norm_b on host (44 fewer CPU ops)
    // and conv1_b is dropped because norm2's InstanceNorm1d cancels any per-channel constant (11 fewer ADDs)!
    static ggml_tensor * add_adain_block(
        ggml_context * ctx,
        ggml_tensor * x,
        const AdainBlockWeights & blk,
        ggml_tensor * g1, ggml_tensor * b1,
        ggml_tensor * g2, ggml_tensor * b2,
        bool fold_affine = true) {
        ggml_tensor * h = ggml_norm(ctx, x, 1e-5f);
        if (!fold_affine) {
            h = ggml_mul(ctx, h, ggml_reshape_2d(ctx, blk.norm1_w, 1, blk.c_in));
            h = ggml_add(ctx, h, ggml_reshape_2d(ctx, blk.norm1_b, 1, blk.c_in));
        }
        h = ggml_mul(ctx, h, g1);
        h = ggml_add(ctx, h, b1);
        h = ggml_leaky_relu(ctx, h, 0.2f, false);

        if (blk.pool_w) {
            ggml_tensor * args[3] = { h, blk.pool_w, blk.pool_b };
            h = ggml_custom_4d(ctx, GGML_TYPE_F32, h->ne[0] * 2, h->ne[1], 1, 1,
                               args, 3, op_dw_conv_transpose_k3s2, GGML_N_TASKS_MAX, nullptr);
        }

        h = add_conv1d(ctx, h, blk.conv1_w, fold_affine ? nullptr : blk.conv1_b, 1, 1);

        // norm2
        h = ggml_norm(ctx, h, 1e-5f);
        if (!fold_affine) {
            h = ggml_mul(ctx, h, ggml_reshape_2d(ctx, blk.norm2_w, 1, blk.c_out));
            h = ggml_add(ctx, h, ggml_reshape_2d(ctx, blk.norm2_b, 1, blk.c_out));
        }
        h = ggml_mul(ctx, h, g2);
        h = ggml_add(ctx, h, b2);
        h = ggml_leaky_relu(ctx, h, 0.2f, false);

        h = add_conv1d(ctx, h, blk.conv2_w, blk.conv2_b, 1, 1);

        // Residual path
        ggml_tensor * res = x;
        if (blk.pool_w) {
            ggml_tensor * args[1] = { res };
            res = ggml_custom_4d(ctx, GGML_TYPE_F32, res->ne[0] * 2, res->ne[1], 1, 1,
                                 args, 1, op_nearest_upsample_2x, GGML_N_TASKS_MAX, nullptr);
        }
        if (blk.conv1x1_w) {
            res = add_conv1x1(ctx, res, blk.conv1x1_w, nullptr);
        }
        return ggml_scale(ctx, ggml_add(ctx, h, res), kInvSqrt2);
    }
};

// ============================================================================
// Public KaleTtsModel Implementation
// ============================================================================

KaleTtsModel::KaleTtsModel() : impl_(std::make_unique<Impl>()) {}
KaleTtsModel::~KaleTtsModel() = default;
KaleTtsModel::KaleTtsModel(KaleTtsModel &&) noexcept = default;
KaleTtsModel & KaleTtsModel::operator=(KaleTtsModel &&) noexcept = default;

bool KaleTtsModel::is_loaded() const noexcept { return impl_ && impl_->loaded; }
uint32_t KaleTtsModel::sample_rate() const noexcept { return impl_ ? impl_->sample_rate : 24000; }
const std::vector<KaleVoiceInfo> & KaleTtsModel::voices() const noexcept { return impl_->voice_infos; }

void KaleTtsModel::unload() {
    if (impl_) impl_->reset();
}

bool KaleTtsModel::has_voice(const std::string & name_or_id) const noexcept {
    if (!impl_ || !impl_->loaded) return false;
    const std::string k = to_lower_ascii(name_or_id);
    return impl_->voice_alias_to_id.find(k) != impl_->voice_alias_to_id.end();
}

std::string KaleTtsModel::resolve_voice(const std::string & name_or_id) const {
    if (!impl_ || !impl_->loaded || impl_->voice_infos.empty()) return {};
    if (name_or_id.empty()) return impl_->voice_infos[0].id;
    const std::string k = to_lower_ascii(name_or_id);
    auto it = impl_->voice_alias_to_id.find(k);
    if (it != impl_->voice_alias_to_id.end()) return it->second;
    return impl_->voice_infos[0].id;
}

bool KaleTtsModel::load(const std::string & gguf_path, KaleLoadOptions opts, std::string * err) {
    impl_->reset();
    impl_->cpu_threads = std::max(1, opts.cpu_threads);
    const char * env_kopt = std::getenv("GGML_ARIFI_KALE_OPT");
    impl_->use_kale_opt = !(env_kopt && std::strcmp(env_kopt, "0") == 0);

    ggml_context * meta_ctx = nullptr;
    gguf_init_params gparams{ /*no_alloc=*/true, &meta_ctx };
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gparams);
    if (!gctx || !meta_ctx) {
        if (err) *err = "Failed to open Kale GGUF: " + gguf_path;
        if (gctx) gguf_free(gctx);
        return false;
    }

    auto get_u32 = [&](const char * key, uint32_t def) -> uint32_t {
        const int64_t kid = gguf_find_key(gctx, key);
        return (kid >= 0) ? gguf_get_val_u32(gctx, kid) : def;
    };

    try {
        impl_->sample_rate     = get_u32("kale.sample_rate", 24000);
        impl_->albert_n_layers = get_u32("kale.albert_n_layers", 6);
        impl_->albert_n_heads  = get_u32("kale.albert_n_heads", 4);

        // Read vocab
        const int64_t k_tok = gguf_find_key(gctx, "kale.vocab.tokens");
        const int64_t k_ids = gguf_find_key(gctx, "kale.vocab.ids");
        if (k_tok < 0 || k_ids < 0) throw std::runtime_error("Missing kale.vocab.* in GGUF");
        const size_t n_voc = gguf_get_arr_n(gctx, k_tok);
        const int32_t * id_arr = static_cast<const int32_t *>(gguf_get_arr_data(gctx, k_ids));
        for (size_t i = 0; i < n_voc; ++i) {
            const char * s = gguf_get_arr_str(gctx, k_tok, i);
            const auto cps = utf8_decode(s ? s : "");
            if (!cps.empty()) impl_->vocab[cps[0]] = id_arr[i];
        }

        // Read voice list metadata
        const int64_t k_vids  = gguf_find_key(gctx, "kale.voices.ids");
        const int64_t k_vname = gguf_find_key(gctx, "kale.voices.names");
        const int64_t k_vacc  = gguf_find_key(gctx, "kale.voices.accents");
        const int64_t k_valia = gguf_find_key(gctx, "kale.voices.aliases");
        const int64_t k_vdesc = gguf_find_key(gctx, "kale.voices.descriptions");
        if (k_vids < 0) throw std::runtime_error("Missing kale.voices.ids in GGUF");
        const size_t n_voices = gguf_get_arr_n(gctx, k_vids);
        impl_->voice_infos.reserve(n_voices);
        for (size_t i = 0; i < n_voices; ++i) {
            KaleVoiceInfo vi;
            vi.id          = gguf_get_arr_str(gctx, k_vids, i);
            vi.name        = (k_vname >= 0) ? gguf_get_arr_str(gctx, k_vname, i) : vi.id;
            vi.accent      = (k_vacc  >= 0) ? gguf_get_arr_str(gctx, k_vacc, i) : "en-us";
            vi.description = (k_vdesc >= 0) ? gguf_get_arr_str(gctx, k_vdesc, i) : "";
            if (k_valia >= 0) {
                std::string al = gguf_get_arr_str(gctx, k_valia, i);
                std::stringstream ss(al);
                std::string tok;
                while (std::getline(ss, tok, ',')) {
                    if (!tok.empty()) vi.aliases.push_back(to_lower_ascii(tok));
                }
            }
            impl_->voice_infos.push_back(vi);
        }

        // Initialize CPU backend & bind tensors via zero-copy read-only mmap (fallback to heap read)
        impl_->backend = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(impl_->backend, impl_->cpu_threads);
        impl_->ctx_weights = meta_ctx;
        meta_ctx = nullptr;
        const size_t data_off = gguf_get_data_offset(gctx);
        const int64_t n_tensors = gguf_get_n_tensors(gctx);
        if (impl_->mapped.open(gguf_path, nullptr) && data_off < impl_->mapped.size()) {
            uint8_t * base = impl_->mapped.data() + data_off;
            const size_t data_sz = impl_->mapped.size() - data_off;
            impl_->buf_weights = ggml_backend_cpu_buffer_from_ptr(base, data_sz);
            if (!impl_->buf_weights) throw std::runtime_error("Failed to wrap mmap buffer for Kale");
            for (int64_t i = 0; i < n_tensors; ++i) {
                const char * tname = gguf_get_tensor_name(gctx, i);
                ggml_tensor * t = ggml_get_tensor(impl_->ctx_weights, tname);
                if (!t) continue;
                const size_t toff = gguf_get_tensor_offset(gctx, i);
                if (toff + ggml_nbytes(t) > data_sz) {
                    throw std::runtime_error(std::string("Truncated Kale tensor in mmap: ") + tname);
                }
                t->data   = base + toff;
                t->buffer = impl_->buf_weights;
            }
        } else {
            impl_->mapped.close();
            impl_->buf_weights = ggml_backend_alloc_ctx_tensors(impl_->ctx_weights, impl_->backend);
            if (!impl_->buf_weights) throw std::runtime_error("Failed to allocate CPU weight buffer");
            std::ifstream fin(gguf_path, std::ios::binary);
            if (!fin) throw std::runtime_error("Failed to open GGUF stream: " + gguf_path);
            for (int64_t i = 0; i < n_tensors; ++i) {
                const char * tname = gguf_get_tensor_name(gctx, i);
                ggml_tensor * t = ggml_get_tensor(impl_->ctx_weights, tname);
                if (!t) continue;
                const size_t off  = data_off + gguf_get_tensor_offset(gctx, i);
                const size_t nbytes = ggml_nbytes(t);
                fin.seekg(static_cast<std::streamoff>(off));
                fin.read(static_cast<char *>(t->data), static_cast<std::streamsize>(nbytes));
                if (!fin) throw std::runtime_error(std::string("Short read on tensor: ") + tname);
            }
        }

        // Load voice tensors
        for (const auto & vi : impl_->voice_infos) {
            VoiceData vd;
            vd.info = vi;
            ggml_tensor * tp = impl_->req("voice." + vi.id + ".prosody");
            ggml_tensor * ts = impl_->req("voice." + vi.id + ".sound");
            ggml_tensor * tm = impl_->req("voice." + vi.id + ".params");
            std::memcpy(vd.prosody.data(), tp->data, 32 * sizeof(float));
            std::memcpy(vd.sound.data(),   ts->data, 16 * sizeof(float));
            const float * pm = static_cast<const float *>(tm->data);
            vd.pitch_floor = pm[0];
            vd.clamp_tail  = pm[1];
            vd.clamp_thr   = pm[2];
            vd.unvoice_hz  = pm[3];
            impl_->voices_by_id[vi.id] = vd;
            impl_->voice_alias_to_id[to_lower_ascii(vi.id)]   = vi.id;
            impl_->voice_alias_to_id[to_lower_ascii(vi.name)] = vi.id;
            for (const auto & a : vi.aliases) impl_->voice_alias_to_id[a] = vi.id;
        }

        // Bind model weights
        impl_->bert_word_emb   = impl_->req("bert.word_emb");
        impl_->bert_pos_emb    = impl_->req("bert.pos_emb");
        impl_->bert_type_emb   = impl_->req("bert.type_emb");
        impl_->bert_emb_ln_w   = impl_->req("bert.emb_ln.w");
        impl_->bert_emb_ln_b   = impl_->req("bert.emb_ln.b");
        impl_->bert_emb_proj_w = impl_->req("bert.emb_proj.w");
        impl_->bert_emb_proj_b = impl_->req("bert.emb_proj.b");
        impl_->bert_q_w        = impl_->req("bert.attn.q.w");
        impl_->bert_q_b        = impl_->req("bert.attn.q.b");
        impl_->bert_k_w        = impl_->req("bert.attn.k.w");
        impl_->bert_k_b        = impl_->req("bert.attn.k.b");
        impl_->bert_v_w        = impl_->req("bert.attn.v.w");
        impl_->bert_v_b        = impl_->req("bert.attn.v.b");
        impl_->bert_o_w        = impl_->req("bert.attn.o.w");
        impl_->bert_o_b        = impl_->req("bert.attn.o.b");
        impl_->bert_attn_ln_w  = impl_->req("bert.attn.ln.w");
        impl_->bert_attn_ln_b  = impl_->req("bert.attn.ln.b");
        impl_->bert_ffn_up_w   = impl_->req("bert.ffn.up.w");
        impl_->bert_ffn_up_b   = impl_->req("bert.ffn.up.b");
        impl_->bert_ffn_dn_w   = impl_->req("bert.ffn.dn.w");
        impl_->bert_ffn_dn_b   = impl_->req("bert.ffn.dn.b");
        impl_->bert_full_ln_w  = impl_->req("bert.full_ln.w");
        impl_->bert_full_ln_b  = impl_->req("bert.full_ln.b");
        impl_->bert_out_proj_w = impl_->req("bert.out_proj.w");
        impl_->bert_out_proj_b = impl_->req("bert.out_proj.b");

        for (int i = 0; i < 3; ++i) {
            impl_->load_lstm(impl_->pred_te_lstm[i], "pred.te.lstm." + std::to_string(i));
            unpack_tensor_f32(impl_->req("pred.te.aln." + std::to_string(i) + ".fc.w"), impl_->pred_te_aln_w[i]);
            unpack_tensor_f32(impl_->req("pred.te.aln." + std::to_string(i) + ".fc.b"), impl_->pred_te_aln_b[i]);
        }
        impl_->load_lstm(impl_->pred_dur_lstm, "pred.dur_lstm");
        unpack_tensor_f32(impl_->req("pred.dur_proj.w"), impl_->pred_dur_proj_w);
        unpack_tensor_f32(impl_->req("pred.dur_proj.b"), impl_->pred_dur_proj_b);
        impl_->load_lstm(impl_->pred_shared_lstm, "pred.shared_lstm");

        impl_->load_adain(impl_->pred_f0[0], "pred.f0.0", false, false);
        impl_->load_adain(impl_->pred_f0[1], "pred.f0.1", true,  true);
        impl_->load_adain(impl_->pred_f0[2], "pred.f0.2", false, false);
        impl_->pred_f0_proj_w = impl_->req("pred.f0_proj.w");
        impl_->pred_f0_proj_b = impl_->req("pred.f0_proj.b");

        impl_->load_adain(impl_->pred_n[0], "pred.n.0", false, false);
        impl_->load_adain(impl_->pred_n[1], "pred.n.1", true,  true);
        impl_->load_adain(impl_->pred_n[2], "pred.n.2", false, false);
        impl_->pred_n_proj_w = impl_->req("pred.n_proj.w");
        impl_->pred_n_proj_b = impl_->req("pred.n_proj.b");

        impl_->te_emb = impl_->req("te.emb");
        for (int i = 0; i < 3; ++i) {
            impl_->te_cnn_w[i] = impl_->req("te.cnn." + std::to_string(i) + ".conv.w");
            impl_->te_cnn_b[i] = impl_->req("te.cnn." + std::to_string(i) + ".conv.b");
            impl_->te_ln_w[i]  = impl_->req("te.cnn." + std::to_string(i) + ".ln.w");
            impl_->te_ln_b[i]  = impl_->req("te.cnn." + std::to_string(i) + ".ln.b");
        }
        impl_->load_lstm(impl_->te_lstm, "te.lstm");

        std::memcpy(impl_->dec_f0_conv_w.data(), impl_->req("dec.f0_conv.w")->data, 3 * sizeof(float));
        impl_->dec_f0_conv_b = *static_cast<const float *>(impl_->req("dec.f0_conv.b")->data);
        std::memcpy(impl_->dec_n_conv_w.data(), impl_->req("dec.n_conv.w")->data, 3 * sizeof(float));
        impl_->dec_n_conv_b = *static_cast<const float *>(impl_->req("dec.n_conv.b")->data);

        impl_->load_adain(impl_->dec_encode, "dec.encode", false, true);
        impl_->dec_asr_res_w = impl_->req("dec.asr_res.w");
        impl_->dec_asr_res_b = impl_->req("dec.asr_res.b");
        impl_->load_adain(impl_->dec_blk[0], "dec.blk.0", false, true);
        impl_->load_adain(impl_->dec_blk[1], "dec.blk.1", false, true);
        impl_->load_adain(impl_->dec_blk[2], "dec.blk.2", false, true);
        impl_->load_adain(impl_->dec_blk[3], "dec.blk.3", true,  true);

        impl_->head_inp_w   = impl_->req("head.inp.w");
        impl_->head_inp_b   = impl_->req("head.inp.b");
        impl_->head_norm0_w = impl_->req("head.norm0.w");
        impl_->head_norm0_b = impl_->req("head.norm0.b");
        for (int i = 0; i < 4; ++i) {
            const std::string p = "head.blk." + std::to_string(i);
            impl_->head_blk[i].dw_w   = impl_->req(p + ".dw.w");
            impl_->head_blk[i].dw_b   = impl_->req(p + ".dw.b");
            impl_->head_blk[i].norm_w = impl_->req(p + ".norm.w");
            impl_->head_blk[i].norm_b = impl_->req(p + ".norm.b");
            impl_->head_blk[i].pw1_w  = impl_->req(p + ".pw1.w");
            impl_->head_blk[i].pw1_b  = impl_->req(p + ".pw1.b");
            impl_->head_blk[i].pw2_w  = impl_->req(p + ".pw2.w");
            impl_->head_blk[i].pw2_b  = impl_->req(p + ".pw2.b");
            impl_->head_blk[i].gamma  = impl_->req(p + ".gamma");
        }
        impl_->head_norm1_w  = impl_->req("head.norm1.w");
        impl_->head_norm1_b  = impl_->req("head.norm1.b");
        impl_->head_out_w    = impl_->req("head.out.w");
        impl_->head_out_b    = impl_->req("head.out.b");
        impl_->head_out_b_w  = impl_->req("head.out_b.w");
        impl_->head_out_b_b  = impl_->req("head.out_b.b");
        impl_->head_mel_main = impl_->req("head.mel_main");
        impl_->head_mel_sb   = impl_->req("head.mel_sb");
        unpack_tensor_f32(impl_->req("head.fr"), impl_->head_fr);

        // Load embedded pure-C++20 English frontends
        if (ggml_tensor * t = ggml_get_tensor(impl_->ctx_weights, "frontend.us.lexicon")) {
            impl_->frontend_us.load_lexicon(static_cast<const uint8_t *>(t->data), ggml_nbytes(t));
        }
        if (ggml_tensor * t = ggml_get_tensor(impl_->ctx_weights, "frontend.gb.lexicon")) {
            impl_->frontend_gb.load_lexicon(static_cast<const uint8_t *>(t->data), ggml_nbytes(t));
        }
        if (ggml_tensor * t = ggml_get_tensor(impl_->ctx_weights, "frontend.us.g2p")) {
            impl_->frontend_us.g2p.load_from_bytes(static_cast<const uint8_t *>(t->data), ggml_nbytes(t));
        }
        if (ggml_tensor * t = ggml_get_tensor(impl_->ctx_weights, "frontend.gb.g2p")) {
            impl_->frontend_gb.g2p.load_from_bytes(static_cast<const uint8_t *>(t->data), ggml_nbytes(t));
        }

        // Precompute factored Cooley-Tukey FFT tables
        impl_->rfft_st.init(25, 24); // 600
        impl_->rfft_sb.init(15, 10); // 150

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

std::string KaleTtsModel::text_to_ipa(const std::string & sentence, const std::string & accent) const {
    if (!impl_ || !impl_->loaded) return {};
    const bool is_gb = (accent == "en-gb");
    const auto & fe = (is_gb && !impl_->frontend_gb.empty())
                          ? impl_->frontend_gb
                          : impl_->frontend_us;
    const auto pre = PronunciationLexicon::preprocess_inline(sentence, /*for_phoneme_engine=*/true);
    const std::string clean_sent = VoiceDirectives::strip_breeze_parenthetical_cues(pre.text);
    const auto * slots = pre.ipa_slots.empty() ? nullptr : &pre.ipa_slots;
    return fe.sentence_to_ipa(clean_sent, is_gb, slots);
}

std::vector<int32_t> KaleTtsModel::ipa_to_ids(const std::string & ipa, const std::string & accent) const {
    if (!impl_ || !impl_->loaded) return {};
    const auto cps = utf8_decode(ipa);
    std::vector<uint32_t> filtered;
    filtered.reserve(cps.size());
    for (uint32_t cp : cps) {
        if (impl_->vocab.find(cp) != impl_->vocab.end()) filtered.push_back(cp);
    }
    const auto mapped = apply_kn_ipa(filtered, accent == "en-gb");
    std::vector<int32_t> ids;
    ids.reserve(mapped.size());
    for (uint32_t cp : mapped) {
        auto it = impl_->vocab.find(cp);
        if (it != impl_->vocab.end()) ids.push_back(it->second);
    }
    return ids;
}

KaleSynthResult KaleTtsModel::synthesize(const std::string & text, const KaleSynthOptions & opts) const {
    KaleSynthResult total;
    total.sample_rate = impl_->sample_rate;
    if (!impl_ || !impl_->loaded || text.empty()) return total;

    const auto t0 = std::chrono::steady_clock::now();
    const std::string vid = resolve_voice(opts.voice);
    const VoiceData & v = impl_->voices_by_id.at(vid);
    const auto pre = PronunciationLexicon::preprocess_inline(text, /*for_phoneme_engine=*/true);
    const std::string clean_txt = VoiceDirectives::strip_breeze_parenthetical_cues(pre.text);
    const std::string norm = TextNormalizer::normalize(clean_txt);
    const auto sents = split_sentences(norm);
    const bool is_gb = (v.info.accent == "en-gb");
    const auto & fe = (is_gb && !impl_->frontend_gb.empty()) ? impl_->frontend_gb : impl_->frontend_us;
    const auto * slots = pre.ipa_slots.empty() ? nullptr : &pre.ipa_slots;

    auto pause_samples_after = [&](const std::string & prev_sent) -> size_t {
        if (opts.sentence_gap_s <= 0.0f) return 0;
        char tail = 0;
        for (auto it = prev_sent.rbegin(); it != prev_sent.rend(); ++it) {
            if (!std::isspace(static_cast<unsigned char>(*it)) && *it != '"' && *it != '\'' && *it != ')') {
                tail = *it;
                break;
            }
        }
        float gap_s = opts.sentence_gap_s;
        if (tail == '.' || tail == '!' || tail == '?') gap_s = std::max(opts.sentence_gap_s, 0.18f);
        else if (tail == ';' || tail == ':')           gap_s = std::min(opts.sentence_gap_s, 0.11f);
        else if (tail == ',')                          gap_s = 0.055f;
        return static_cast<size_t>(std::lround(gap_s * impl_->sample_rate));
    };
    uint64_t seed = opts.rng_seed;

    for (size_t si = 0; si < sents.size(); ++si) {
        const auto tf0 = std::chrono::steady_clock::now();
        const std::string ipa = fe.sentence_to_ipa(sents[si], is_gb, slots);
        const auto ids = ipa_to_ids(ipa, v.info.accent);
        const auto tf1 = std::chrono::steady_clock::now();
        total.frontend_ms += std::chrono::duration<double, std::milli>(tf1 - tf0).count();
        if (ids.empty()) continue;

        KaleSynthOptions sopt = opts;
        sopt.voice     = vid;
        sopt.rng_seed  = seed + si * 9973ULL;
        sopt.studio_fx = false; // apply once at the end if requested
        auto part = synthesize_ids(ids, sopt);
        total.bert_ms    += part.bert_ms;
        total.pred_ms    += part.pred_ms;
        total.dec_ms     += part.dec_ms;
        total.vocoder_ms += part.vocoder_ms;
        total.num_frames += part.num_frames;

        if (opts.studio_fx && !part.audio.empty()) {
            dsp::StudioFxChain::trim_edge_silence(part.audio, static_cast<float>(impl_->sample_rate));
        }
        if ((opts.studio_fx || sents.size() > 1) && !part.audio.empty()) {
            dsp::StudioFxChain::apply_edge_fades(part.audio, static_cast<float>(impl_->sample_rate), 6.0f, 8.0f);
        }
        const size_t gap_samples = (si > 0) ? pause_samples_after(sents[si - 1]) : 0;
        if (!total.audio.empty() && gap_samples > 0) {
            total.audio.insert(total.audio.end(), gap_samples, 0.0f);
        }
        total.audio.insert(total.audio.end(), part.audio.begin(), part.audio.end());
    }

    if (opts.studio_fx && !total.audio.empty()) {
        dsp::StudioFxChain::level_speech_rms(total.audio);
        dsp::StudioFxConfig fxc;
        fxc.sample_rate_hz = static_cast<float>(impl_->sample_rate);
        dsp::StudioFxChain fx(fxc);
        fx.process_inplace(total.audio);
        dsp::StudioFxChain::apply_edge_fades(total.audio, fxc.sample_rate_hz, 6.0f, 8.0f);
    }
    const auto t1 = std::chrono::steady_clock::now();
    total.total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return total;
}

KaleSynthResult KaleTtsModel::synthesize_ids(
    std::span<const int32_t> raw_ids,
    const KaleSynthOptions & opts,
    const float * external_noise,
    KaleDebugOutputs * debug_out) const {
    KaleSynthResult res;
    res.sample_rate = impl_->sample_rate;
    if (!impl_ || !impl_->loaded || raw_ids.empty()) return res;

    const auto t_start = std::chrono::steady_clock::now();
    const std::string vid = resolve_voice(opts.voice);
    const VoiceData & v = impl_->voices_by_id.at(vid);

    // Pad with leading & trailing 0 (max 510 interior tokens -> max L=512)
    const int n_inner = std::min(static_cast<int>(raw_ids.size()), 510);
    const int L = n_inner + 2;
    std::vector<int32_t> ids(L, 0);
    std::vector<int32_t> pos(L, 0);
    for (int i = 0; i < n_inner; ++i) ids[i + 1] = raw_ids[i];
    for (int i = 0; i < L; ++i) pos[i] = i;

    // ------------------------------------------------------------------------
    // Stage 1 (Graph A): PL-BERT (6 shared ALBERT layers) + ra.te 3x Conv1d CNN
    // ------------------------------------------------------------------------
    std::vector<float> bert_out(static_cast<size_t>(L) * 192);
    std::vector<float> te_cnn_out(static_cast<size_t>(L) * 192);
    {
        const size_t ctx_sz = ggml_tensor_overhead() * 512 + ggml_graph_overhead_custom(4096, false);
        ggml_init_params p_in{ ggml_tensor_overhead() * 8, nullptr, true };
        ggml_context * ctx_in = ggml_init(p_in);
        ggml_tensor * t_ids = ggml_new_tensor_1d(ctx_in, GGML_TYPE_I32, L);
        ggml_tensor * t_pos = ggml_new_tensor_1d(ctx_in, GGML_TYPE_I32, L);
        ggml_tensor * t_z0  = ggml_new_tensor_1d(ctx_in, GGML_TYPE_I32, 1);

        ggml_init_params p_g{ ctx_sz, nullptr, true };
        ggml_context * ctx_g = ggml_init(p_g);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx_g, 4096, false);

        // PL-BERT embeddings
        ggml_tensor * x = ggml_add(ctx_g,
                                   ggml_get_rows(ctx_g, impl_->bert_word_emb, t_ids),
                                   ggml_get_rows(ctx_g, impl_->bert_pos_emb, t_pos));
        x = ggml_add(ctx_g, x, ggml_get_rows(ctx_g, impl_->bert_type_emb, t_z0));
        x = Impl::add_ln(ctx_g, x, impl_->bert_emb_ln_w, impl_->bert_emb_ln_b, 1e-12f);
        x = Impl::add_linear(ctx_g, x, impl_->bert_emb_proj_w, impl_->bert_emb_proj_b); // [256, L]

        const int n_heads = static_cast<int>(impl_->albert_n_heads);
        const int hdim    = 256 / n_heads;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hdim));

        for (uint32_t layer = 0; layer < impl_->albert_n_layers; ++layer) {
            ggml_tensor * q = Impl::add_linear(ctx_g, x, impl_->bert_q_w, impl_->bert_q_b);
            ggml_tensor * k = Impl::add_linear(ctx_g, x, impl_->bert_k_w, impl_->bert_k_b);
            ggml_tensor * vv = Impl::add_linear(ctx_g, x, impl_->bert_v_w, impl_->bert_v_b);

            q  = ggml_permute(ctx_g, ggml_reshape_3d(ctx_g, q,  hdim, n_heads, L), 0, 2, 1, 3); // [64, L, 4]
            k  = ggml_permute(ctx_g, ggml_reshape_3d(ctx_g, k,  hdim, n_heads, L), 0, 2, 1, 3); // [64, L, 4]
            vv = ggml_cont(ctx_g, ggml_permute(ctx_g, ggml_reshape_3d(ctx_g, vv, hdim, n_heads, L), 1, 2, 0, 3)); // [L, 64, 4]

            ggml_tensor * scores = ggml_mul_mat(ctx_g, k, q); // [L_k, L_q, 4]
            scores = ggml_soft_max_ext(ctx_g, scores, nullptr, attn_scale, 0.0f);
            ggml_tensor * att = ggml_mul_mat(ctx_g, vv, scores); // [64, L, 4]
            att = ggml_cont(ctx_g, ggml_permute(ctx_g, att, 0, 2, 1, 3)); // [64, 4, L]
            att = ggml_reshape_2d(ctx_g, att, 256, L);

            ggml_tensor * o = Impl::add_linear(ctx_g, att, impl_->bert_o_w, impl_->bert_o_b);
            ggml_tensor * h = Impl::add_ln(ctx_g, ggml_add(ctx_g, x, o), impl_->bert_attn_ln_w, impl_->bert_attn_ln_b, 1e-12f);

            ggml_tensor * ff = Impl::add_linear(ctx_g, h, impl_->bert_ffn_up_w, impl_->bert_ffn_up_b);
            ff = ggml_gelu(ctx_g, ff); // tanh approx matches ONNX ALBERT
            ff = Impl::add_linear(ctx_g, ff, impl_->bert_ffn_dn_w, impl_->bert_ffn_dn_b);
            x  = Impl::add_ln(ctx_g, ggml_add(ctx_g, h, ff), impl_->bert_full_ln_w, impl_->bert_full_ln_b, 1e-12f);
        }
        ggml_tensor * t_bert_out = Impl::add_linear(ctx_g, x, impl_->bert_out_proj_w, impl_->bert_out_proj_b); // [192, L]

        // Acoustic Text Encoder CNN (3x Conv1d k=5 + LayerNorm + LeakyReLU(0.2))
        ggml_tensor * te = ggml_get_rows(ctx_g, impl_->te_emb, t_ids); // [192, L]
        te = ggml_cont(ctx_g, ggml_transpose(ctx_g, te));               // [L, 192]
        for (int i = 0; i < 3; ++i) {
            te = Impl::add_conv1d(ctx_g, te, impl_->te_cnn_w[i], impl_->te_cnn_b[i], 1, 2); // [L, 192]
            te = ggml_cont(ctx_g, ggml_transpose(ctx_g, te));                               // [192, L]
            te = Impl::add_ln(ctx_g, te, impl_->te_ln_w[i], impl_->te_ln_b[i], 1e-5f);
            te = ggml_leaky_relu(ctx_g, te, 0.2f, false);
            if (i < 2) te = ggml_cont(ctx_g, ggml_transpose(ctx_g, te));                    // [L, 192]
        }
        // te is now [192, L] (time-major rows of 192!)

        ggml_build_forward_expand(gf, t_bert_out);
        ggml_build_forward_expand(gf, te);

        ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, impl_->backend);
        std::memcpy(t_ids->data, ids.data(), L * sizeof(int32_t));
        std::memcpy(t_pos->data, pos.data(), L * sizeof(int32_t));
        const int32_t z0 = 0;
        std::memcpy(t_z0->data, &z0, sizeof(int32_t));

        if (!impl_->allocr) impl_->allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(impl_->backend));
        if (!ggml_gallocr_alloc_graph(impl_->allocr, gf)) throw std::runtime_error("Kale Graph A alloc failed");
        if (ggml_backend_graph_compute(impl_->backend, gf) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Kale Graph A compute failed");
        }
        std::memcpy(bert_out.data(),   t_bert_out->data, bert_out.size() * sizeof(float));
        std::memcpy(te_cnn_out.data(), te->data,         te_cnn_out.size() * sizeof(float));

        ggml_backend_buffer_free(buf_in);
        ggml_free(ctx_g);
        ggml_free(ctx_in);
    }
    const auto t_after_bert = std::chrono::steady_clock::now();
    res.bert_ms = std::chrono::duration<double, std::milli>(t_after_bert - t_start).count();

    if (debug_out) debug_out->bert_out = bert_out;

    // ------------------------------------------------------------------------
    // Stage 2 (CPU BiLSTMs): Duration predictor + Alignment + Shared & TE BiLSTM
    // Note: te_lstm is independent of pred_te_lstm[0..2] + pred_dur_lstm -> overlap!
    // ------------------------------------------------------------------------
    const bool kopt = impl_->use_kale_opt;
    std::vector<float> te_out(static_cast<size_t>(L) * 192);
    std::thread te_thread;
    if (kopt && L >= 16) {
        te_thread = std::thread([&]() {
            run_bilstm(impl_->te_lstm, te_cnn_out.data(), L, te_out.data(), std::max(2, impl_->cpu_threads / 2), true);
        });
    }

    std::vector<float> d_cat(static_cast<size_t>(L) * 224);
    for (int t = 0; t < L; ++t) {
        std::memcpy(&d_cat[t * 224],       &bert_out[t * 192], 192 * sizeof(float));
        std::memcpy(&d_cat[t * 224 + 192], v.prosody.data(),    32 * sizeof(float));
    }
    std::vector<float> h192(static_cast<size_t>(L) * 192);
    const int pred_th = te_thread.joinable() ? std::max(2, impl_->cpu_threads / 2) : impl_->cpu_threads;

    for (int layer = 0; layer < 3; ++layer) {
        run_bilstm(impl_->pred_te_lstm[layer], d_cat.data(), L, h192.data(), pred_th, kopt);
        // AdaLayerNorm over 192 channels, conditioned on v.prosody [32]
        const auto gb = linear_vec(impl_->pred_te_aln_w[layer], impl_->pred_te_aln_b[layer],
                                   v.prosody.data(), 384, 32);
        for (int t = 0; t < L; ++t) {
            const float * src = &h192[t * 192];
            float mean = 0.0f;
            for (int c = 0; c < 192; ++c) mean += src[c];
            mean /= 192.0f;
            float var = 0.0f;
            for (int c = 0; c < 192; ++c) {
                const float d = src[c] - mean;
                var += d * d;
            }
            const float inv_std = 1.0f / std::sqrt(var / 192.0f + 1e-5f);
            float * dst = &d_cat[t * 224];
            for (int c = 0; c < 192; ++c) {
                dst[c] = (1.0f + gb[c]) * ((src[c] - mean) * inv_std) + gb[192 + c];
            }
            std::memcpy(dst + 192, v.prosody.data(), 32 * sizeof(float));
        }
    }

    // Duration BiLSTM -> duration_proj (192 -> 50) -> sigmoid sum / speed -> round half to even
    run_bilstm(impl_->pred_dur_lstm, d_cat.data(), L, h192.data(), pred_th, kopt);
    std::vector<int32_t> durations(L, 1);
    int T = 0;
    const float speed = std::max(0.25f, opts.speed);
    for (int t = 0; t < L; ++t) {
        const float * ht = &h192[t * 192];
        float dur_sum = 0.0f;
        for (int k = 0; k < 50; ++k) {
            const float logit = impl_->pred_dur_proj_b[k] +
                                dot_f(&impl_->pred_dur_proj_w[static_cast<size_t>(k) * 192], ht, 192);
            dur_sum += sigmoid_f(logit);
        }
        const int d_val = std::max(1, static_cast<int>(std::nearbyint(dur_sum / speed)));
        durations[t] = d_val;
        T += d_val;
    }
    res.num_frames = T;
    if (debug_out) debug_out->durations = durations;

    // Wait for overlapped Acoustic Text Encoder BiLSTM (or run sequentially)
    if (te_thread.joinable()) {
        te_thread.join();
    } else {
        run_bilstm(impl_->te_lstm, te_cnn_out.data(), L, te_out.data(), impl_->cpu_threads, kopt);
    }

    // Expand d_cat [L, 224] -> en [T, 224] and te_out [L, 192] -> asr [T, 192] (stored channel-major [192, T] for GGML!)
    std::vector<float> en(static_cast<size_t>(T) * 224);
    std::vector<float> asr_ct(static_cast<size_t>(192) * T); // [T, 192] in GGML (ne0=T, ne1=192)
    {
        int cur = 0;
        for (int i = 0; i < L; ++i) {
            const float * drow = &d_cat[static_cast<size_t>(i) * 224];
            const float * trow = &te_out[static_cast<size_t>(i) * 192];
            for (int r = 0; r < durations[i]; ++r) {
                std::memcpy(&en[static_cast<size_t>(cur) * 224], drow, 224 * sizeof(float));
                for (int c = 0; c < 192; ++c) {
                    asr_ct[static_cast<size_t>(c) * T + cur] = trow[c];
                }
                ++cur;
            }
        }
    }
    if (debug_out) debug_out->asr = asr_ct;

    // Shared BiLSTM: en [T, 224] -> shared [T, 192] -> transpose to [ne0=T, ne1=192]
    std::vector<float> shared_lc(static_cast<size_t>(T) * 192);
    run_bilstm(impl_->pred_shared_lstm, en.data(), T, shared_lc.data(), impl_->cpu_threads, kopt);
    std::vector<float> shared_tc(static_cast<size_t>(192) * T);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < 192; ++c) {
            shared_tc[static_cast<size_t>(c) * T + t] = shared_lc[static_cast<size_t>(t) * 192 + c];
        }
    }

    // ------------------------------------------------------------------------
    // Stage 3 (Graph B): Predictor F0.{0,1,2} & N.{0,1,2} + kale_clamp
    // ------------------------------------------------------------------------
    const int T2 = 2 * T;
    std::vector<float> f0(T2), n_pred(T2);
    {
        struct StyleLeaf { ggml_tensor * g1; ggml_tensor * b1; ggml_tensor * g2; ggml_tensor * b2; };
        ggml_init_params p_in{ ggml_tensor_overhead() * 48, nullptr, true };
        ggml_context * ctx_in = ggml_init(p_in);
        ggml_tensor * t_shared = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, T, 192);

        StyleLeaf f0_s[3], n_s[3];
        auto make_style_leaves = [&](const AdainBlockWeights & blk) -> StyleLeaf {
            return {
                ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 1, blk.c_in),
                ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 1, blk.c_in),
                ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 1, blk.c_out),
                ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 1, blk.c_out),
            };
        };
        for (int i = 0; i < 3; ++i) {
            f0_s[i] = make_style_leaves(impl_->pred_f0[i]);
            n_s[i]  = make_style_leaves(impl_->pred_n[i]);
        }

        ggml_init_params p_g{ ggml_tensor_overhead() * 512 + ggml_graph_overhead_custom(4096, false), nullptr, true };
        ggml_context * ctx_g = ggml_init(p_g);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx_g, 4096, false);

        ggml_tensor * xf = t_shared;
        for (int i = 0; i < 3; ++i) {
            xf = Impl::add_adain_block(ctx_g, xf, impl_->pred_f0[i], f0_s[i].g1, f0_s[i].b1, f0_s[i].g2, f0_s[i].b2, kopt);
        }
        ggml_tensor * t_f0 = Impl::add_conv1x1(ctx_g, xf, impl_->pred_f0_proj_w, impl_->pred_f0_proj_b); // [2T, 1]

        ggml_tensor * xn = t_shared;
        for (int i = 0; i < 3; ++i) {
            xn = Impl::add_adain_block(ctx_g, xn, impl_->pred_n[i], n_s[i].g1, n_s[i].b1, n_s[i].g2, n_s[i].b2, kopt);
        }
        ggml_tensor * t_n = Impl::add_conv1x1(ctx_g, xn, impl_->pred_n_proj_w, impl_->pred_n_proj_b); // [2T, 1]

        ggml_build_forward_expand(gf, t_f0);
        ggml_build_forward_expand(gf, t_n);

        ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, impl_->backend);
        std::memcpy(t_shared->data, shared_tc.data(), shared_tc.size() * sizeof(float));
        auto fill_style = [&](const AdainBlockWeights & blk, const StyleLeaf & sl, const float * svec) {
            const auto gb1 = linear_vec(blk.fc1_w_f32, blk.fc1_b_f32, svec, 2 * blk.c_in, blk.s_dim);
            const auto gb2 = linear_vec(blk.fc2_w_f32, blk.fc2_b_f32, svec, 2 * blk.c_out, blk.s_dim);
            float * g1p = static_cast<float *>(sl.g1->data);
            float * b1p = static_cast<float *>(sl.b1->data);
            for (int c = 0; c < blk.c_in; ++c) {
                const float g = 1.0f + gb1[c];
                g1p[c] = kopt ? (g * blk.norm1_w_f32[c]) : g;
                b1p[c] = kopt ? (g * blk.norm1_b_f32[c] + gb1[blk.c_in + c]) : gb1[blk.c_in + c];
            }
            float * g2p = static_cast<float *>(sl.g2->data);
            float * b2p = static_cast<float *>(sl.b2->data);
            for (int c = 0; c < blk.c_out; ++c) {
                const float g = 1.0f + gb2[c];
                g2p[c] = kopt ? (g * blk.norm2_w_f32[c]) : g;
                b2p[c] = kopt ? (g * blk.norm2_b_f32[c] + gb2[blk.c_out + c]) : gb2[blk.c_out + c];
            }
        };
        for (int i = 0; i < 3; ++i) {
            fill_style(impl_->pred_f0[i], f0_s[i], v.prosody.data());
            fill_style(impl_->pred_n[i],  n_s[i],  v.prosody.data());
        }

        if (!impl_->allocr) impl_->allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(impl_->backend));
        if (!ggml_gallocr_alloc_graph(impl_->allocr, gf)) throw std::runtime_error("Kale Graph B alloc failed");
        if (ggml_backend_graph_compute(impl_->backend, gf) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Kale Graph B compute failed");
        }
        std::memcpy(f0.data(),     t_f0->data, T2 * sizeof(float));
        std::memcpy(n_pred.data(), t_n->data,  T2 * sizeof(float));

        ggml_backend_buffer_free(buf_in);
        ggml_free(ctx_g);
        ggml_free(ctx_in);
    }

    // kale_clamp + voice_unvoice_hz (exact match to nodes 1480..1506)
    {
        int voiced_cnt = 0;
        int last_voiced = -1;
        for (int i = 0; i < T2; ++i) {
            if (f0[i] > v.clamp_thr) {
                ++voiced_cnt;
                last_voiced = i;
            }
        }
        if (voiced_cnt >= 5 && last_voiced >= 0) {
            const float lo = static_cast<float>(last_voiced) - v.clamp_tail;
            for (int i = 0; i <= last_voiced; ++i) {
                if (f0[i] > v.clamp_thr && static_cast<float>(i) >= lo) {
                    f0[i] = std::max(f0[i], v.pitch_floor);
                }
            }
        }
        for (int i = 0; i < T2; ++i) {
            if (f0[i] < v.unvoice_hz) f0[i] = 0.0f;
        }
    }
    if (debug_out) {
        debug_out->f0     = f0;
        debug_out->n_pred = n_pred;
    }
    const auto t_after_pred = std::chrono::steady_clock::now();
    res.pred_ms = std::chrono::duration<double, std::milli>(t_after_pred - t_after_bert).count();

    // ------------------------------------------------------------------------
    // Stage 4 (Graph C): Acoustic Decoder + Vocos ConvNeXt Head + Mel projections
    // ------------------------------------------------------------------------
    // Compute F0_conv & N_conv (k=3, s=2, p=1) on CPU in < 1 us: [T2] -> [T]
    std::vector<float> f0_ds(T), n_ds(T);
    auto conv1d_1ch_k3s2 = [](const std::vector<float> & x, const std::array<float, 3> & w, float b, std::vector<float> & y) {
        const int n_in  = static_cast<int>(x.size());
        const int n_out = static_cast<int>(y.size());
        for (int o = 0; o < n_out; ++o) {
            const int i0 = 2 * o - 1;
            float s = b;
            if (i0 >= 0 && i0 < n_in)         s += x[i0]     * w[0];
            if (i0 + 1 >= 0 && i0 + 1 < n_in) s += x[i0 + 1] * w[1];
            if (i0 + 2 >= 0 && i0 + 2 < n_in) s += x[i0 + 2] * w[2];
            y[o] = s;
        }
    };
    conv1d_1ch_k3s2(f0,     impl_->dec_f0_conv_w, impl_->dec_f0_conv_b, f0_ds);
    conv1d_1ch_k3s2(n_pred, impl_->dec_n_conv_w,  impl_->dec_n_conv_b,  n_ds);

    const int F_st = 2 * T2 + 1;
    const int F_sb = 4 * T2;
    std::vector<float> spec_main_flat(static_cast<size_t>(F_st) * 8 * 301); // [301, 8, F_st]
    std::vector<float> delay_raw(static_cast<size_t>(F_st));
    std::vector<float> sb_env_flat(static_cast<size_t>(F_sb) * 76);         // [76, F_sb]
    {
        struct StyleLeaf { ggml_tensor * g1; ggml_tensor * b1; ggml_tensor * g2; ggml_tensor * b2; };
        ggml_init_params p_in{ ggml_tensor_overhead() * 48, nullptr, true };
        ggml_context * ctx_in = ggml_init(p_in);
        ggml_tensor * t_asr = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, T, 192);
        ggml_tensor * t_f0d = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, T, 1);
        ggml_tensor * t_nd  = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, T, 1);

        auto make_style_leaves = [&](const AdainBlockWeights & blk) -> StyleLeaf {
            return {
                ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 1, blk.c_in),
                ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 1, blk.c_in),
                ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 1, blk.c_out),
                ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 1, blk.c_out),
            };
        };
        StyleLeaf enc_s = make_style_leaves(impl_->dec_encode);
        StyleLeaf dec_s[4];
        for (int i = 0; i < 4; ++i) dec_s[i] = make_style_leaves(impl_->dec_blk[i]);

        ggml_init_params p_g{ ggml_tensor_overhead() * 640 + ggml_graph_overhead_custom(4096, false), nullptr, true };
        ggml_context * ctx_g = ggml_init(p_g);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx_g, 4096, false);

        // encode(concat(asr, f0_ds, n_ds)) -> [T, 256]
        ggml_tensor * f0_n = ggml_concat(ctx_g, t_f0d, t_nd, 1); // [T, 2]
        ggml_tensor * x = Impl::add_adain_block(ctx_g, ggml_concat(ctx_g, t_asr, f0_n, 1),
                                                impl_->dec_encode, enc_s.g1, enc_s.b1, enc_s.g2, enc_s.b2, kopt);
        ggml_tensor * asr_res = Impl::add_conv1x1(ctx_g, t_asr, impl_->dec_asr_res_w, impl_->dec_asr_res_b); // [T, 64]
        ggml_tensor * tail66  = ggml_concat(ctx_g, asr_res, f0_n, 1); // [T, 66]

        for (int i = 0; i < 4; ++i) {
            ggml_tensor * inp = ggml_concat(ctx_g, x, tail66, 1); // [T, 322]
            x = Impl::add_adain_block(ctx_g, inp, impl_->dec_blk[i],
                                      dec_s[i].g1, dec_s[i].b1, dec_s[i].g2, dec_s[i].b2, kopt);
        }
        ggml_tensor * t_dec_out = x; // [2T, 128]

        // Vocos ConvNeXt Head
        ggml_tensor * h = Impl::add_conv1d(ctx_g, t_dec_out, impl_->head_inp_w, impl_->head_inp_b, 1, 3); // [2T, 160]
        h = ggml_cont(ctx_g, ggml_transpose(ctx_g, h)); // [160, 2T]
        h = Impl::add_ln(ctx_g, h, impl_->head_norm0_w, impl_->head_norm0_b, 1e-5f);
        h = ggml_cont(ctx_g, ggml_transpose(ctx_g, h)); // [2T, 160]

        for (int i = 0; i < 4; ++i) {
            const auto & cb = impl_->head_blk[i];
            ggml_tensor * args[3] = { h, cb.dw_w, cb.dw_b };
            ggml_tensor * dw = ggml_custom_4d(ctx_g, GGML_TYPE_F32, T2, 160, 1, 1,
                                              args, 3, op_dw_conv1d_k7p3, GGML_N_TASKS_MAX, nullptr);
            ggml_tensor * r = ggml_cont(ctx_g, ggml_transpose(ctx_g, dw)); // [160, 2T]
            r = Impl::add_ln(ctx_g, r, cb.norm_w, cb.norm_b, 1e-5f);
            r = Impl::add_linear(ctx_g, r, cb.pw1_w, cb.pw1_b);            // [480, 2T]
            r = ggml_gelu_erf(ctx_g, r);
            r = Impl::add_linear(ctx_g, r, cb.pw2_w, cb.pw2_b);            // [160, 2T]
            r = ggml_mul(ctx_g, r, cb.gamma);
            r = ggml_cont(ctx_g, ggml_transpose(ctx_g, r));                // [2T, 160]
            h = ggml_add(ctx_g, h, r);
        }

        h = ggml_cont(ctx_g, ggml_transpose(ctx_g, h));                    // [160, 2T]
        h = Impl::add_ln(ctx_g, h, impl_->head_norm1_w, impl_->head_norm1_b, 1e-5f);

        ggml_tensor * t_hout  = Impl::add_linear(ctx_g, h, impl_->head_out_w,   impl_->head_out_b);   // [1282, 2T]
        ggml_tensor * t_houtb = Impl::add_linear(ctx_g, h, impl_->head_out_b_w, impl_->head_out_b_b); // [96, 2T]

        // Duplicate last sub-frame for main branch: [641, 2*T2] -> [641, 2*T2 + 1]
        ggml_tensor * y_sub  = ggml_reshape_2d(ctx_g, t_hout, 641, 2 * T2);
        ggml_tensor * y_last = ggml_view_2d(ctx_g, y_sub, 641, 1, y_sub->nb[1], static_cast<size_t>(2 * T2 - 1) * y_sub->nb[1]);
        ggml_tensor * y_all  = ggml_concat(ctx_g, y_sub, y_last, 1); // [641, F_st]

        // Slice first 640 -> [80, 8 * F_st] -> mel_main [80, 301] -> [301, 8 * F_st]
        ggml_tensor * y_640 = ggml_cont(ctx_g, ggml_view_2d(ctx_g, y_all, 640, F_st, y_all->nb[1], 0));
        ggml_tensor * y_80  = ggml_reshape_2d(ctx_g, y_640, 80, 8 * F_st);
        ggml_tensor * t_spec_main = ggml_mul_mat(ctx_g, impl_->head_mel_main, y_80); // [301, 8 * F_st]

        // Slice 640th channel (delay) -> [1, F_st]
        ggml_tensor * t_delay = ggml_cont(ctx_g, ggml_view_2d(ctx_g, y_all, 1, F_st, y_all->nb[1], 640 * sizeof(float)));

        // Sub-band branch: [96, T2] -> [24, 4*T2] -> mel_sb [24, 76] -> [76, 4*T2]
        ggml_tensor * yb_24 = ggml_reshape_2d(ctx_g, t_houtb, 24, F_sb);
        ggml_tensor * t_sb_raw = ggml_mul_mat(ctx_g, impl_->head_mel_sb, yb_24); // [76, F_sb]

        ggml_build_forward_expand(gf, t_spec_main);
        ggml_build_forward_expand(gf, t_delay);
        ggml_build_forward_expand(gf, t_sb_raw);
        if (debug_out) {
            ggml_set_output(t_dec_out);
            ggml_set_output(t_hout);
            ggml_set_output(t_houtb);
            ggml_build_forward_expand(gf, t_dec_out);
            ggml_build_forward_expand(gf, t_hout);
            ggml_build_forward_expand(gf, t_houtb);
        }

        ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, impl_->backend);
        std::memcpy(t_asr->data, asr_ct.data(), asr_ct.size() * sizeof(float));
        std::memcpy(t_f0d->data, f0_ds.data(),  T * sizeof(float));
        std::memcpy(t_nd->data,  n_ds.data(),   T * sizeof(float));

        auto fill_style = [&](const AdainBlockWeights & blk, const StyleLeaf & sl, const float * svec) {
            const auto gb1 = linear_vec(blk.fc1_w_f32, blk.fc1_b_f32, svec, 2 * blk.c_in, blk.s_dim);
            const auto gb2 = linear_vec(blk.fc2_w_f32, blk.fc2_b_f32, svec, 2 * blk.c_out, blk.s_dim);
            float * g1p = static_cast<float *>(sl.g1->data);
            float * b1p = static_cast<float *>(sl.b1->data);
            for (int c = 0; c < blk.c_in; ++c) {
                const float g = 1.0f + gb1[c];
                g1p[c] = kopt ? (g * blk.norm1_w_f32[c]) : g;
                b1p[c] = kopt ? (g * blk.norm1_b_f32[c] + gb1[blk.c_in + c]) : gb1[blk.c_in + c];
            }
            float * g2p = static_cast<float *>(sl.g2->data);
            float * b2p = static_cast<float *>(sl.b2->data);
            for (int c = 0; c < blk.c_out; ++c) {
                const float g = 1.0f + gb2[c];
                g2p[c] = kopt ? (g * blk.norm2_w_f32[c]) : g;
                b2p[c] = kopt ? (g * blk.norm2_b_f32[c] + gb2[blk.c_out + c]) : gb2[blk.c_out + c];
            }
        };
        fill_style(impl_->dec_encode, enc_s, v.sound.data());
        for (int i = 0; i < 4; ++i) fill_style(impl_->dec_blk[i], dec_s[i], v.sound.data());

        if (!impl_->allocr) impl_->allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(impl_->backend));
        if (!ggml_gallocr_alloc_graph(impl_->allocr, gf)) throw std::runtime_error("Kale Graph C alloc failed");
        if (ggml_backend_graph_compute(impl_->backend, gf) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Kale Graph C compute failed");
        }
        std::memcpy(spec_main_flat.data(), t_spec_main->data, spec_main_flat.size() * sizeof(float));
        std::memcpy(delay_raw.data(),      t_delay->data,     delay_raw.size() * sizeof(float));
        std::memcpy(sb_env_flat.data(),    t_sb_raw->data,    sb_env_flat.size() * sizeof(float));
        if (debug_out) {
            debug_out->dec_out.resize(static_cast<size_t>(128) * T2);
            debug_out->head_out.resize(static_cast<size_t>(T2) * 1282);
            debug_out->head_out_b.resize(static_cast<size_t>(T2) * 96);
            std::memcpy(debug_out->dec_out.data(),    t_dec_out->data, debug_out->dec_out.size() * sizeof(float));
            std::memcpy(debug_out->head_out.data(),   t_hout->data,    debug_out->head_out.size() * sizeof(float));
            std::memcpy(debug_out->head_out_b.data(), t_houtb->data,   debug_out->head_out_b.size() * sizeof(float));
        }

        ggml_backend_buffer_free(buf_in);
        ggml_free(ctx_g);
        ggml_free(ctx_in);
    }
    const auto t_after_dec = std::chrono::steady_clock::now();
    res.dec_ms = std::chrono::duration<double, std::milli>(t_after_dec - t_after_pred).count();

    // ------------------------------------------------------------------------
    // Stage 5 (CPU DSP): Harmonic + Modulated-Noise + Sub-Band iSTFT Vocoder
    // ------------------------------------------------------------------------
    const int nsamp = T2 * 300;
    std::vector<float> phi_base(T2), df(T2);
    {
        float cs = 0.0f;
        for (int i = 0; i < T2; ++i) {
            df[i] = f0[i] * (300.0f / 24000.0f);
            cs += df[i];
            phi_base[i] = cs - std::floor(cs);
        }
    }

    std::vector<float> harm(nsamp);
    std::vector<float> noise(nsamp);
    std::vector<float> vn_c1(nsamp), vn_s1(nsamp), vn_c2(nsamp), vn_s2(nsamp);

    if (external_noise) {
        std::memcpy(noise.data(), external_noise, static_cast<size_t>(nsamp) * sizeof(float));
    } else if (opts.zero_noise) {
        std::fill(noise.begin(), noise.end(), 0.0f);
    } else {
        std::mt19937_64 rng(opts.rng_seed);
        std::normal_distribution<float> norm_dist(0.0f, 1.0f);
        for (int i = 0; i < nsamp; ++i) noise[i] = norm_dist(rng);
    }

    const int nth = std::max(1, std::min(impl_->cpu_threads, 8));
    if (kopt) {
        // Parallelized harmonic & modulated-noise source synthesis using exact double-angle trig identities:
        // p1 = 2*h -> c1 = cd^2 - sd^2, s1 = 2*sd*cd; p2 = 2*p1 -> c2 = c1^2 - s1^2, s2 = 2*s1*c1 (5 fewer trig calls/sample!)
        auto synth_src_blocks = [&](int b0, int b1) {
            constexpr float inv300 = 1.0f / 300.0f;
            for (int blk = b0; blk < b1; ++blk) {
                const int i_base = blk * 300;
                const float f0_s = f0[blk];
                if (f0_s <= 10.0f) {
                    std::memset(harm.data()  + i_base, 0, 300 * sizeof(float));
                    std::memset(vn_c1.data() + i_base, 0, 300 * sizeof(float));
                    std::memset(vn_s1.data() + i_base, 0, 300 * sizeof(float));
                    std::memset(vn_c2.data() + i_base, 0, 300 * sizeof(float));
                    std::memset(vn_s2.data() + i_base, 0, 300 * sizeof(float));
                    continue;
                }
                const float K = std::clamp(std::ceil(11000.0f / f0_s) - 1.0f, 0.0f, 64.0f);
                for (int j = 0; j < 300; ++j) {
                    const int i = i_base + j;
                    const float u  = (static_cast<float>(i) + 0.5f) * inv300 - 0.5f;
                    const float fu = (u > 0.0f) ? std::floor(u) : 0.0f;
                    const int i0   = std::min(static_cast<int>(fu), T2 - 1);
                    const float frac = std::clamp(u - fu, 0.0f, 1.0f);
                    const float df_next = (i0 + 1 < T2) ? df[i0 + 1] : 0.0f;
                    const float phi = phi_base[i0] + frac * df_next;

                    const float h  = kPi * phi;
                    const float sd = std::sin(h);
                    const float cd = std::cos(h);
                    const float sk = std::sin(K * h);
                    const float ck = std::cos(K * h);
                    const float sk1 = sk * cd + ck * sd; // sin((K + 1) * h)
                    const float q  = (std::fabs(sd) < 1e-6f) ? 0.0f : (sk * sk1 / sd);
                    harm[i] = 0.1f * q;

                    const float vn = noise[i];
                    const float c1 = cd * cd - sd * sd;
                    const float s1 = 2.0f * sd * cd;
                    const float c2 = c1 * c1 - s1 * s1;
                    const float s2 = 2.0f * s1 * c1;
                    vn_c1[i] = vn * c1;
                    vn_s1[i] = vn * s1;
                    vn_c2[i] = vn * c2;
                    vn_s2[i] = vn * s2;
                }
            }
        };
        if (nth > 1 && T2 >= 16) {
            std::vector<std::thread> pool;
            pool.reserve(static_cast<size_t>(nth - 1));
            for (int t = 1; t < nth; ++t) pool.emplace_back(synth_src_blocks, (T2 * t) / nth, (T2 * (t + 1)) / nth);
            synth_src_blocks(0, T2 / nth);
            for (auto & th : pool) th.join();
        } else {
            synth_src_blocks(0, T2);
        }
    } else {
        for (int i = 0; i < nsamp; ++i) {
            const float u = (static_cast<float>(i) + 0.5f) / 300.0f - 0.5f;
            const float fu = std::max(std::floor(u), 0.0f);
            const int i0 = std::min(static_cast<int>(fu), T2 - 1);
            const float frac = std::clamp(u - fu, 0.0f, 1.0f);
            const float df_next = (i0 + 1 < T2) ? df[i0 + 1] : 0.0f;
            const float phi = phi_base[i0] + frac * df_next;

            const float f0_s = f0[i / 300];
            const float voiced = (f0_s > 10.0f) ? 1.0f : 0.0f;
            if (voiced > 0.0f) {
                const float K = std::clamp(std::ceil(11000.0f / f0_s) - 1.0f, 0.0f, 64.0f);
                const float h = kPi * phi;
                const float sd = std::sin(h);
                const float q = (std::fabs(sd) < 1e-6f)
                                    ? 0.0f
                                    : (std::sin(K * h) * std::sin((K + 1.0f) * h) / sd);
                harm[i] = 0.1f * q;
                const float vn = noise[i];
                const float p1 = kTwoPi * phi;
                const float p2 = 2.0f * p1;
                vn_c1[i] = vn * std::cos(p1);
                vn_s1[i] = vn * std::sin(p1);
                vn_c2[i] = vn * std::cos(p2);
                vn_s2[i] = vn * std::sin(p2);
            } else {
                harm[i]  = 0.0f;
                vn_c1[i] = 0.0f;
                vn_s1[i] = 0.0f;
                vn_c2[i] = 0.0f;
                vn_s2[i] = 0.0f;
            }
        }
    }
    if (debug_out) debug_out->harm_src = harm;

    // 5A & 5B: Multi-threaded main 600-pt STFT/iSTFT + sub-band 150-pt STFT/iSTFT
    const auto & st = impl_->rfft_st;
    const auto & sb = impl_->rfft_sb;
    const int pad_st = 300, hop_st = 150;
    const int pad_sb = 75,  hop_sb = 75;
    const int F_sb_pad = F_sb + 1;

    std::vector<float> pads[6];
    reflect_pad(harm.data(),  nsamp, pad_st, pads[0]);
    reflect_pad(noise.data(), nsamp, pad_st, pads[1]);
    reflect_pad(vn_c1.data(), nsamp, pad_st, pads[2]);
    reflect_pad(vn_s1.data(), nsamp, pad_st, pads[3]);
    reflect_pad(vn_c2.data(), nsamp, pad_st, pads[4]);
    reflect_pad(vn_s2.data(), nsamp, pad_st, pads[5]);

    std::vector<float> rev_noise(nsamp);
    for (int i = 0; i < nsamp; ++i) rev_noise[i] = noise[nsamp - 1 - i];
    std::vector<float> sb_pad;
    reflect_pad(rev_noise.data(), nsamp, pad_sb, sb_pad);

    // Precompute which STFT frames have ANY voiced sample inside their 600-pt window
    // (unvoiced frames have pads[0,2,3,4,5] == 0 identically -> skip 5 of 6 600-pt RFFTs!)
    std::vector<uint8_t> st_voiced(static_cast<size_t>(F_st), 1u);
    if (kopt) {
        for (int f = 0; f < F_st; ++f) {
            // Window covers unpadded sample range [f*150 - 300, f*150 + 299], reflected at boundaries
            const int s_lo = f * hop_st - pad_st;
            const int s_hi = s_lo + 599;
            const int b_lo = std::max(0, (s_lo < 0 ? 0 : s_lo) / 300);
            const int b_hi = std::min(T2 - 1, std::max(0, s_hi) / 300);
            bool any_v = false;
            // Include reflected boundary blocks when touching edges
            if (s_lo < 0 && T2 > 0) {
                const int r_hi = std::min(T2 - 1, (-s_lo) / 300);
                for (int b = 0; b <= r_hi; ++b) if (f0[b] > 10.0f) { any_v = true; break; }
            }
            if (!any_v && s_hi >= nsamp && T2 > 0) {
                const int r_lo = std::max(0, (nsamp - 2 - (s_hi - nsamp)) / 300);
                for (int b = r_lo; b < T2; ++b) if (f0[b] > 10.0f) { any_v = true; break; }
            }
            for (int b = b_lo; !any_v && b <= b_hi; ++b) {
                if (f0[b] > 10.0f) any_v = true;
            }
            st_voiced[static_cast<size_t>(f)] = any_v ? 1u : 0u;
        }
    }

    // Parallelize frame synthesis across cpu_threads into per-frame output buffers, then overlap-add
    std::vector<float> st_frames(static_cast<size_t>(F_st) * 600);
    std::vector<float> sb_frames(static_cast<size_t>(F_sb_pad) * 150);

    auto worker = [&](int tid) {
        // Main 600-pt STFT slice
        const int f0_st = (F_st * tid) / nth;
        const int f1_st = (F_st * (tid + 1)) / nth;
        if (f0_st < f1_st) {
            std::array<float, 600> xw{}, full_r{}, full_i{}, tmp_r{}, tmp_i{};
            std::array<float, 301> Xr[6]{}, Xi[6]{}, Yr{}, Yi{};
            const float * fr = impl_->head_fr.data();

            for (int f = f0_st; f < f1_st; ++f) {
                const int off = f * hop_st;
                const float * s_base = spec_main_flat.data() + static_cast<size_t>(f) * 8 * 301;
                if (kopt && !st_voiced[static_cast<size_t>(f)]) {
                    // Exact unvoiced fast path: pads[0,2,3,4,5] are identically zero -> 1 RFFT instead of 6!
                    const float * src = pads[1].data() + off;
                    for (int n = 0; n < 600; ++n) xw[n] = src[n] * st.win[n];
                    st.rfft(xw.data(), Xr[1].data(), Xi[1].data(), tmp_r.data(), tmp_i.data());
                    const float * s3 = s_base + 3 * 301;
                    for (int b = 0; b < 301; ++b) {
                        const float amp_n = std::exp(std::min(s3[b], 6.0f));
                        Yr[b] = Xr[1][b] * amp_n;
                        Yi[b] = Xi[1][b] * amp_n;
                    }
                    float * fout = st_frames.data() + static_cast<size_t>(f) * 600;
                    st.irfft(Yr.data(), Yi.data(), fout, full_r.data(), full_i.data(), tmp_r.data(), tmp_i.data());
                    continue;
                }
                for (int ch = 0; ch < 6; ++ch) {
                    const float * src = pads[ch].data() + off;
                    for (int n = 0; n < 600; ++n) xw[n] = src[n] * st.win[n];
                    st.rfft(xw.data(), Xr[ch].data(), Xi[ch].data(), tmp_r.data(), tmp_i.data());
                }

                const float * s0 = s_base + 0 * 301;
                const float * s1 = s_base + 1 * 301;
                const float * s2 = s_base + 2 * 301;
                const float * s3 = s_base + 3 * 301;
                const float * s4 = s_base + 4 * 301;
                const float * s5 = s_base + 5 * 301;
                const float * s6 = s_base + 6 * 301;
                const float * s7 = s_base + 7 * 301;

                const float f0_half = (f < 2 * T2) ? f0[f / 2] : f0[T2 - 1];
                const float inv_f0  = 1.0f / std::max(f0_half, 60.0f);
                const float d_scale = kTwoPi * inv_f0 * (0.5f * std::tanh(delay_raw[f]));

                for (int b = 0; b < 301; ++b) {
                    const float amp_h = std::exp(std::min(s0[b], 6.0f));
                    const float amp_n = std::exp(std::min(s3[b], 6.0f));
                    const float nrm   = std::max(std::sqrt(s1[b] * s1[b] + s2[b] * s2[b]), 1e-4f);
                    const float pr    = s1[b] / nrm;
                    const float pi    = s2[b] / nrm;
                    const float th    = fr[b] * d_scale;
                    const float ct    = std::cos(th);
                    const float sn    = std::sin(th);
                    const float hr    = amp_h * (pr * ct - pi * sn);
                    const float hi    = amp_h * (pr * sn + pi * ct);

                    const float nr = Xr[1][b] + s4[b] * Xr[2][b] + s5[b] * Xr[3][b] + s6[b] * Xr[4][b] + s7[b] * Xr[5][b];
                    const float ni = Xi[1][b] + s4[b] * Xi[2][b] + s5[b] * Xi[3][b] + s6[b] * Xi[4][b] + s7[b] * Xi[5][b];

                    Yr[b] = (Xr[0][b] * hr - Xi[0][b] * hi) + nr * amp_n;
                    Yi[b] = (Xr[0][b] * hi + Xi[0][b] * hr) + ni * amp_n;
                }

                float * fout = st_frames.data() + static_cast<size_t>(f) * 600;
                st.irfft(Yr.data(), Yi.data(), fout, full_r.data(), full_i.data(), tmp_r.data(), tmp_i.data());
            }
        }

        // Sub-band 150-pt STFT slice
        const int f0_sb = (F_sb_pad * tid) / nth;
        const int f1_sb = (F_sb_pad * (tid + 1)) / nth;
        if (f0_sb < f1_sb) {
            std::array<float, 150> xw{}, full_r{}, full_i{}, tmp_r{}, tmp_i{};
            std::array<float, 76> Xr{}, Xi{};
            for (int f = f0_sb; f < f1_sb; ++f) {
                const float * src = sb_pad.data() + static_cast<size_t>(f) * hop_sb;
                for (int n = 0; n < 150; ++n) xw[n] = src[n] * sb.win[n];
                sb.rfft(xw.data(), Xr.data(), Xi.data(), tmp_r.data(), tmp_i.data());

                const int ef = std::min(f, F_sb - 1);
                const float * env_raw = sb_env_flat.data() + static_cast<size_t>(ef) * 76;
                for (int b = 0; b < 76; ++b) {
                    const float g = std::exp(std::min(env_raw[b], 6.0f));
                    Xr[b] *= g;
                    Xi[b] *= g;
                }
                float * fout = sb_frames.data() + static_cast<size_t>(f) * 150;
                sb.irfft(Xr.data(), Xi.data(), fout, full_r.data(), full_i.data(), tmp_r.data(), tmp_i.data());
            }
        }
    };

    if (nth > 1) {
        std::vector<std::thread> pool;
        pool.reserve(nth - 1);
        for (int t = 1; t < nth; ++t) pool.emplace_back(worker, t);
        worker(0);
        for (auto & th : pool) th.join();
    } else {
        worker(0);
    }

    const int out_st_len = (F_st - 1) * hop_st + 600;
    std::vector<float> st_acc(out_st_len, 0.0f), st_wsum(out_st_len, 0.0f);
    for (int f = 0; f < F_st; ++f) {
        const int off = f * hop_st;
        const float * fout = st_frames.data() + static_cast<size_t>(f) * 600;
        for (int n = 0; n < 600; ++n) {
            st_acc[off + n]  += fout[n] * st.win[n];
            st_wsum[off + n] += st.w2[n];
        }
    }

    const int out_sb_len = (F_sb_pad - 1) * hop_sb + 150;
    std::vector<float> sb_acc(out_sb_len, 0.0f), sb_wsum(out_sb_len, 0.0f);
    for (int f = 0; f < F_sb_pad; ++f) {
        const int off = f * hop_sb;
        const float * fout = sb_frames.data() + static_cast<size_t>(f) * 150;
        for (int n = 0; n < 150; ++n) {
            sb_acc[off + n]  += fout[n] * sb.win[n];
            sb_wsum[off + n] += sb.w2[n];
        }
    }

    // Sum main + sub-band waveforms (trim pad_st=300 and pad_sb=75 from each end)
    res.audio.resize(nsamp);
    for (int i = 0; i < nsamp; ++i) {
        const float a = st_acc[pad_st + i] / std::max(st_wsum[pad_st + i], 1e-8f);
        const float b = sb_acc[pad_sb + i] / std::max(sb_wsum[pad_sb + i], 1e-8f);
        res.audio[i] = a + b;
    }

    if (opts.studio_fx && !res.audio.empty()) {
        dsp::StudioFxChain::trim_edge_silence(res.audio, static_cast<float>(impl_->sample_rate));
        dsp::StudioFxChain::level_speech_rms(res.audio);
        dsp::StudioFxConfig fxc;
        fxc.sample_rate_hz = static_cast<float>(impl_->sample_rate);
        dsp::StudioFxChain fx(fxc);
        fx.process_inplace(res.audio);
        dsp::StudioFxChain::apply_edge_fades(res.audio, fxc.sample_rate_hz, 6.0f, 8.0f);
    }

    const auto t_end = std::chrono::steady_clock::now();
    res.vocoder_ms = std::chrono::duration<double, std::milli>(t_end - t_after_dec).count();
    res.total_ms   = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return res;
}

} // namespace llama_voice
