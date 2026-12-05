#include "llama_voice/text_normalizer.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

int main() {
    using llama_voice::TextNormalizer;
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"All systems are online.", "All systems are online."},
        {"It costs $12.50 today.", "It costs twelve dollars and fifty cents today."},
        {"Battery is at 98% and 72°F.", "Battery is at ninety eight percent and seventy two degrees Fahrenheit."},
        {"Meet Dr. Smith at 3:05 on the 21st floor.", "Meet Doctor Smith at three oh five on the twenty first floor."},
        {"Latency dropped to 150ms at 24kHz (2.5x faster).", "Latency dropped to one hundred fifty milliseconds at twenty four kilohertz two point five times faster."},
        {"In 2026 we hit 1,024 tokens.", "In twenty twenty six we hit one thousand twenty four tokens."},
    };

    bool ok = true;
    for (const auto & [in, want] : cases) {
        const std::string got = TextNormalizer::normalize(in, "en");
        if (got != want) {
            std::fprintf(stderr, "FAIL:\n  in:   %s\n  got:  %s\n  want: %s\n", in.c_str(), got.c_str(), want.c_str());
            ok = false;
        }
    }
    if (!ok) return EXIT_FAILURE;
    std::printf("PASS: test_text_normalizer (%zu cases)\n", cases.size());
    return EXIT_SUCCESS;
}
