#pragma once

#include <string>

namespace llama_voice {

// Pure C++20 zero-dependency text normalizer / verbalizer for TTS front-ends.
// Normalizes smart quotes/dashes/ellipses, brackets, abbreviations, currency ($12.50),
// percentages (24%), times (3:30 PM), temperatures (72°F), ordinals (1st/2nd/3rd),
// decimals (3.14), years (2026), and integers into natural spoken English words.
class TextNormalizer {
public:
    static std::string normalize(const std::string & text, const std::string & language = "en");
    static std::string int_to_words(int64_t n);
    static std::string ordinal_to_words(int64_t n);
};

} // namespace llama_voice
