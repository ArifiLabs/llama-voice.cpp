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
        // Space-separated units, binary units, singular/plural & UTF-8 math
        {"Running at 24 kHz in 44.3 ms with 117 MiB RAM and 65 dB SNR.",
         "Running at twenty four kilohertz in forty four point three milliseconds with one hundred seventeen mebibytes RAM and sixty five decibels S N R."},
        {"Only 1 ms delay on a 35 W mini PC at 99.4× RT.",
         "Only one millisecond delay on a thirty five watts mini P C at ninety nine point four times real time."},
        // Hardware identifiers, C++20, AVX-512, acronyms, versions
        {"Radeon 780M iGPU runs C++20 and AVX-512 in v0.1.0.",
         "Radeon seven hundred eighty M I G P U runs C plus plus twenty and A V X five twelve in version zero point one point zero."},
        {"Turn off the living room TV and AC, and check the GPU VRAM.",
         "Turn off the living room T V and A C, and check the G P U V ram."},
        {"Stream 128 kbps MP3 or FLAC on x64 and arm64 in Q5_0.",
         "Stream one hundred twenty eight kilobits per second M P three or flack on X sixty four and arm sixty four in Q five zero."},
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
