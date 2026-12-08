#pragma once

#include <cctype>
#include <string>
#include <string_view>
#include <unordered_set>

namespace llama_voice::g2p {

inline std::string homograph_lower(const std::string & s) {
    std::string out = s;
    for (char & c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

// Context-aware English homograph IPA disambiguator shared by Kokoro-82M and Kale-Nano G2P.
// Returns an exact IPA override when surrounding words make the pronunciation unambiguous,
// or an empty string to fall back to the default lexicon entry.
inline std::string resolve_english_homograph_ipa(
    const std::string & word_raw,
    const std::string & prev_raw,
    const std::string & next_raw,
    bool                sentence_has_past_cue,
    bool                is_gb) {
    const std::string w    = homograph_lower(word_raw);
    const std::string prev = homograph_lower(prev_raw);
    const std::string next = homograph_lower(next_raw);

    // 1. "read": present /ɹˈiːd/ vs past /ɹˈɛd/
    if (w == "read") {
        static const std::unordered_set<std::string> kPresPrev = {
            "to", "will", "would", "can", "could", "should", "must", "may", "might", "shall",
            "do", "does", "did", "don't", "doesn't", "didn't", "can't", "won't", "please",
            "let's", "never", "always", "often", "usually", "go", "help", "re",
        };
        static const std::unordered_set<std::string> kPastPrev = {
            "have", "has", "had", "was", "were", "been", "be", "being", "is", "are",
            "got", "just", "already", "recently", "ever", "well", "widely", "easily",
            "i've", "you've", "we've", "they've", "he's", "she's", "it's",
        };
        static const std::unordered_set<std::string> kSubjPrev = {
            "i", "you", "he", "she", "we", "they", "who", "it", "everyone", "someone", "nobody",
        };
        if (kPresPrev.count(prev)) return "ɹˈiːd";
        if (kPastPrev.count(prev)) return "ɹˈɛd";
        if (sentence_has_past_cue && kSubjPrev.count(prev)) return "ɹˈɛd";
        return {};
    }

    // 2. "live": verb /lˈɪv/ vs adjective/adverb /lˈaɪv/
    if (w == "live") {
        static const std::unordered_set<std::string> kVerbNext = {
            "in", "at", "on", "with", "near", "here", "there", "together", "alone",
            "forever", "long", "well", "up", "off", "out", "by", "through", "without", "for",
        };
        static const std::unordered_set<std::string> kAdjNext = {
            "stream", "streaming", "streams", "broadcast", "broadcasts", "show", "shows",
            "concert", "music", "audio", "video", "feed", "feeds", "chat", "demo", "mode",
            "server", "service", "services", "test", "tests", "mic", "microphone", "wire",
            "wires", "data", "update", "updates", "status", "telemetry", "voice", "session",
            "event", "events", "coverage", "tv", "radio", "performance", "action", "view",
            "reload", "reloading", "assistant", "transcription", "captions", "wake", "room",
        };
        static const std::unordered_set<std::string> kAdjPrev = {
            "go", "going", "went", "goes", "gone", "is", "are", "was", "were", "now",
            "currently", "already", "still", "stay", "back", "broadcast", "broadcasting",
            "stream", "streaming", "streamed", "recorded", "performed", "played", "heard",
            "watched", "watching", "listen", "listening", "running",
        };
        static const std::unordered_set<std::string> kVerbPrev = {
            "to", "will", "would", "can", "could", "should", "must", "do", "does", "did",
            "don't", "doesn't", "didn't", "i", "you", "we", "they", "still",
        };
        if (kAdjNext.count(next)) return "lˈaɪv";
        if (kVerbNext.count(next)) return "lˈɪv";
        if (prev == "still" && next.empty()) return "lˈaɪv";
        if (kAdjPrev.count(prev) && prev != "still") return "lˈaɪv";
        if (kVerbPrev.count(prev)) return "lˈɪv";
        return {};
    }

    // 3. "lead": verb/front /lˈiːd/ vs metal /lˈɛd/
    if (w == "lead") {
        static const std::unordered_set<std::string> kMetalNext = {
            "pipe", "pipes", "paint", "pencil", "pencils", "weight", "weights",
            "shield", "shielding", "acid", "battery", "batteries", "solder", "poisoning",
            "shot", "bullet", "bullets", "glass", "crystal", "lining", "apron",
            "oxide", "free", "based", "metal", "sheet", "sheets", "ball", "balls",
        };
        static const std::unordered_set<std::string> kMetalPrev = {
            "solid", "pure", "molten", "toxic", "of", "as", "contains", "containing",
            "zero", "without", "heavy",
        };
        if (kMetalNext.count(next)) return "lˈɛd";
        if (kMetalPrev.count(prev) && (next.empty() || next == "and" || next == "or" || next == "in")) {
            return "lˈɛd";
        }
        return {};
    }

    // 4. "wind": moving air /wˈɪnd/ vs coil/turn /wˈaɪnd/
    if (w == "wind") {
        static const std::unordered_set<std::string> kCoilNext = {
            "up", "down", "around", "back", "through", "its", "their", "tight", "tightly",
        };
        static const std::unordered_set<std::string> kCoilPrev = {
            "to", "will", "would", "can", "could", "should", "must", "please", "let's",
            "don't", "didn't",
        };
        if (kCoilNext.count(next)) return "wˈaɪnd";
        if (kCoilPrev.count(prev) && next != "speed" && next != "chill" && next != "turbine") {
            return "wˈaɪnd";
        }
        return {};
    }

    // 5. "close": verb /klˈoʊz/ vs adjective /klˈoʊs/
    if (w == "close") {
        const char * adj_ipa  = is_gb ? "klˈəʊs" : "klˈoʊs";
        const char * verb_ipa = is_gb ? "klˈəʊz" : "klˈoʊz";
        static const std::unordered_set<std::string> kAdjNext = {
            "to", "enough", "by", "call", "friend", "friends", "family", "look",
            "match", "range", "quarter", "quarters", "proximity", "attention", "tie",
            "race", "second", "eye", "contact", "knit",
        };
        static const std::unordered_set<std::string> kVerbNext = {
            "the", "a", "an", "this", "that", "these", "those", "my", "your", "our",
            "their", "all", "it", "them", "down", "out", "up", "shop", "off",
        };
        static const std::unordered_set<std::string> kAdjPrev = {
            "very", "so", "too", "pretty", "quite", "really", "getting", "got", "stay",
            "staying", "stand", "standing", "come", "coming", "came", "is", "are", "was",
            "were", "be", "been", "how", "as", "up", "a", "relatively", "fairly", "real",
        };
        static const std::unordered_set<std::string> kVerbPrev = {
            "to", "will", "would", "can", "could", "should", "must", "please", "let's",
            "do", "does", "did", "don't", "doesn't", "didn't", "won't", "help",
        };
        if (kAdjNext.count(next)) return adj_ipa;
        if (kVerbNext.count(next)) return verb_ipa;
        if (kAdjPrev.count(prev)) return adj_ipa;
        if (kVerbPrev.count(prev)) return verb_ipa;
        return {};
    }

    // 6. "tear": rip /tˈɛɹ/ vs eye drop /tˈɪɹ/
    if (w == "tear") {
        const char * rip_ipa  = is_gb ? "tˈɛə" : "tˈɛɹ";
        const char * drop_ipa = is_gb ? "tˈɪə" : "tˈɪɹ";
        static const std::unordered_set<std::string> kRipNext = {
            "down", "up", "apart", "off", "out", "open", "into", "through", "it", "them", "the", "a",
        };
        static const std::unordered_set<std::string> kDropNext = {
            "drop", "drops", "duct", "ducts", "gas", "fell", "rolled", "streaked",
        };
        static const std::unordered_set<std::string> kDropPrev = {
            "single", "shed", "wiped", "wipe", "dry", "tiny", "lonely",
        };
        if (kRipNext.count(next)) return rip_ipa;
        if (kDropNext.count(next) || kDropPrev.count(prev)) return drop_ipa;
        return {};
    }

    return {};
}

inline bool has_past_tense_cue(const std::string & sentence_lower) {
    static const char * const kCues[] = {
        "yesterday", " ago", "last night", "last week", "last month", "last year",
        "earlier", "previously", "already", "recently", "in eighteen", "in nineteen",
        "in seventeen", "in sixteen", "in twenty", "was ", "were ",
    };
    for (const char * c : kCues) {
        if (sentence_lower.find(c) != std::string::npos) return true;
    }
    return false;
}

// General modern English terms absent from 1998 CMUdict (only consulted on OOV words).
inline std::string lookup_modern_oov_ipa(std::string_view low, bool is_gb) {
    if (low == "quantize")     return is_gb ? "kwˈɒntaɪz"      : "kwˈɑːntaɪz";
    if (low == "quantized")    return is_gb ? "kwˈɒntaɪzd"     : "kwˈɑːntaɪzd";
    if (low == "quantizing")   return is_gb ? "kwˈɒntaɪzɪŋ"    : "kwˈɑːntaɪzɪŋ";
    if (low == "quantizer")    return is_gb ? "kwˈɒntaɪzə"     : "kwˈɑːntaɪzɚ";
    if (low == "quantization") return is_gb ? "kwˌɒntəzˈeɪʃən" : "kwˌɑːntəzˈeɪʃən";
    if (low == "tokenize")     return is_gb ? "tˈəʊkənaɪz"     : "tˈoʊkənaɪz";
    if (low == "tokenized")    return is_gb ? "tˈəʊkənaɪzd"    : "tˈoʊkənaɪzd";
    if (low == "tokenizing")   return is_gb ? "tˈəʊkənaɪzɪŋ"   : "tˈoʊkənaɪzɪŋ";
    if (low == "tokenizer")    return is_gb ? "tˈəʊkənaɪzə"    : "tˈoʊkənaɪzɚ";
    if (low == "tokenization") return is_gb ? "tˌəʊkənəzˈeɪʃən": "tˌoʊkənəzˈeɪʃən";
    if (low == "diarize")      return "dˈaɪəɹaɪz";
    if (low == "diarized")     return "dˈaɪəɹaɪzd";
    if (low == "diarizing")    return "dˈaɪəɹaɪzɪŋ";
    if (low == "diarization")  return "dˌaɪəɹəzˈeɪʃən";
    if (low == "denoise")      return "dˌiːnˈɔɪz";
    if (low == "denoised")     return "dˌiːnˈɔɪzd";
    if (low == "denoising")    return "dˌiːnˈɔɪzɪŋ";
    if (low == "denoiser")     return is_gb ? "dˌiːnˈɔɪzə"     : "dˌiːnˈɔɪzɚ";
    if (low == "reverb")       return is_gb ? "ɹˈiːvɜːb"       : "ɹˈiːvɜːɹb";
    if (low == "dereverb")     return is_gb ? "dˌiːɹˈiːvɜːb"   : "dˌiːɹˈiːvɜːɹb";
    if (low == "softmax")      return is_gb ? "sˈɒftmæks"      : "sˈɔːftmæks";
    if (low == "argmax")       return is_gb ? "ˈɑːɡmæks"       : "ˈɑːɹɡmæks";
    if (low == "matmul")       return "mˈætmʌl";
    if (low == "matvec")       return "mˈætvɛk";
    if (low == "logprob")      return is_gb ? "lˈɒɡpɹɒb"       : "lˈɔːɡpɹɑːb";
    if (low == "vulkan")       return "vˈʌlkən";
    if (low == "ollama")       return is_gb ? "əʊlˈɑːmə"       : "oʊlˈɑːmə";
    if (low == "kokoro")       return is_gb ? "kəkˈɔːɹəʊ"      : "kəkˈɔːɹoʊ";
    return {};
}

// Secondary-stress IPA for productive English prefixes (used for OOV compounds like
// "prefill", "pre-fill", "prewarm", "prefetch", "reencode", "dequantize", "subword").
inline const char * lookup_productive_prefix_ipa(std::string_view pref, bool is_gb, size_t * min_stem_out = nullptr) {
    struct PrefixRule { const char * p; const char * us; const char * gb; size_t min_stem; };
    static const PrefixRule kRules[] = {
        {"multi", "mˌʌlti",  "mˌʌlti",  3},
        {"micro", "mˌaɪkɹoʊ","mˌaɪkɹəʊ",3},
        {"macro", "mˌækɹoʊ", "mˌækɹəʊ", 3},
        {"hyper", "hˌaɪpɚ",  "hˌaɪpə",  3},
        {"ultra", "ˌʌltɹə",  "ˌʌltɹə",  3},
        {"super", "sˌuːpɚ",  "sˌuːpə",  4},
        {"inter", "ˌɪntɚ",   "ˌɪntə",   4},
        {"under", "ˌʌndɚ",   "ˌʌndə",   3},
        {"cross", "kɹˌɔːs",  "kɹˌɒs",   4},
        {"auto",  "ˌɔːtoʊ",  "ˌɔːtəʊ",  3},
        {"over",  "ˌoʊvɚ",   "ˌəʊvə",   3},
        {"semi",  "sˌɛmi",   "sˌɛmi",   3},
        {"anti",  "ˌænti",   "ˌænti",   4},
        {"meta",  "mˌɛtə",   "mˌɛtə",   4},
        {"post",  "pˌoʊst",  "pˌəʊst",  3},
        {"self",  "sˌɛlf",   "sˌɛlf",   4},
        {"back",  "bˌæk",    "bˌæk",    4},
        {"down",  "dˌaʊn",   "dˌaʊn",   4},
        {"pre",   "pɹˌiː",   "pɹˌiː",   3},
        {"non",   "nˌɑːn",   "nˌɒn",    3},
        {"sub",   "sˌʌb",    "sˌʌb",    3},
        {"mis",   "mˌɪs",    "mˌɪs",    4},
        {"out",   "ˌaʊt",    "ˌaʊt",    4},
        {"re",    "ɹˌiː",    "ɹˌiː",    4},
        {"de",    "dˌiː",    "dˌiː",    4},
        {"un",    "ˌʌn",     "ˌʌn",     3},
        {"up",    "ˌʌp",     "ˌʌp",     5},
    };
    for (const auto & r : kRules) {
        if (pref == r.p) {
            if (min_stem_out) *min_stem_out = r.min_stem;
            return is_gb ? r.gb : r.us;
        }
    }
    return nullptr;
}

// Resolve OOV English words via modern dictionary stems and productive prefix decomposition
// BEFORE falling back to neural KG2P (prevents "prefill" -> /pɹˈɛfɪl/ and "prewarm" -> /pɹˈuːɚm/).
// stem_lookup(stem_view, ipa_out) should check ONLY lexicon/inflections (not neural KG2P).
template <typename StemLookupFn>
inline std::string resolve_oov_compound_ipa(std::string_view low, bool is_gb, StemLookupFn && stem_lookup) {
    if (std::string m = lookup_modern_oov_ipa(low, is_gb); !m.empty()) return m;

    // Productive prefix + known dictionary stem (longest prefix first)
    static constexpr const char * kPrefixes[] = {
        "multi", "micro", "macro", "hyper", "ultra", "super", "inter", "under", "cross",
        "auto", "over", "semi", "anti", "meta", "post", "self", "back", "down",
        "pre", "non", "sub", "mis", "out", "re", "de", "un", "up",
    };
    for (const char * p : kPrefixes) {
        const std::string_view pv(p);
        if (low.size() <= pv.size()) continue;
        if (low.substr(0, pv.size()) != pv) continue;
        size_t min_stem = 3;
        const char * p_ipa = lookup_productive_prefix_ipa(pv, is_gb, &min_stem);
        const std::string_view stem = low.substr(pv.size());
        if (!p_ipa || stem.size() < min_stem) continue;
        std::string stem_ipa;
        if (stem_lookup(stem, stem_ipa) && !stem_ipa.empty()) {
            return std::string(p_ipa) + stem_ipa;
        }
        if (std::string m = lookup_modern_oov_ipa(stem, is_gb); !m.empty()) {
            return std::string(p_ipa) + m;
        }
    }
    return {};
}

} // namespace llama_voice::g2p
