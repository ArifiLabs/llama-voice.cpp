#pragma once

#include <cctype>
#include <string>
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

} // namespace llama_voice::g2p
