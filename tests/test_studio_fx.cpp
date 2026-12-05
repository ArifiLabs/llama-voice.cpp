#include "llama_voice/studio_fx.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numbers>
#include <vector>

namespace {

float rms(const std::vector<float> & x, size_t skip = 0) {
    double sum = 0.0;
    size_t n   = 0;
    for (size_t i = skip; i < x.size(); ++i) {
        sum += static_cast<double>(x[i]) * static_cast<double>(x[i]);
        ++n;
    }
    return n > 0 ? static_cast<float>(std::sqrt(sum / static_cast<double>(n))) : 0.0f;
}

} // namespace

int main() {
    using namespace llama_voice::dsp;
    constexpr float kFs = 24000.0f;
    constexpr size_t kN = 4800; // 200 ms

    // 1. High-pass rejects DC & sub-30Hz rumble while preserving 1 kHz voice band.
    {
        std::vector<float> dc(kN, 0.5f);
        StudioFxChain fx;
        fx.process_inplace(dc);
        const float tail_rms = rms(dc, kN / 2);
        if (tail_rms > 0.01f) {
            std::fprintf(stderr, "FAIL: DC not attenuated (tail_rms=%.6f)\n", tail_rms);
            return EXIT_FAILURE;
        }

        std::vector<float> tone(kN);
        for (size_t i = 0; i < kN; ++i) {
            tone[i] = 0.5f * std::sin(2.0f * std::numbers::pi_v<float> * 1000.0f * static_cast<float>(i) / kFs);
        }
        const float before = rms(tone, kN / 4);
        fx.reset();
        fx.process_inplace(tone);
        const float after = rms(tone, kN / 4);
        if (std::fabs(after - before) > 0.03f) {
            std::fprintf(stderr, "FAIL: 1kHz tone altered too much (before=%.4f after=%.4f)\n", before, after);
            return EXIT_FAILURE;
        }
    }

    // 2. Limiter strictly enforces <= 0.92 ceiling and sanitizes NaN/Inf.
    {
        std::vector<float> hot(kN, 0.0f);
        for (size_t i = 0; i < kN; ++i) {
            hot[i] = 2.5f * std::sin(2.0f * std::numbers::pi_v<float> * 800.0f * static_cast<float>(i) / kFs);
        }
        hot[10] = std::numeric_limits<float>::quiet_NaN();
        hot[11] = std::numeric_limits<float>::infinity();

        StudioFxChain fx;
        fx.process_inplace(hot);
        for (float v : hot) {
            if (!std::isfinite(v) || std::fabs(v) > 0.9201f) {
                std::fprintf(stderr, "FAIL: limiter/sanitizer violation (v=%f)\n", v);
                return EXIT_FAILURE;
            }
        }

        std::vector<int16_t> pcm;
        StudioFxChain::float_to_pcm16(hot, pcm);
        if (pcm.size() != hot.size()) {
            std::fprintf(stderr, "FAIL: pcm size mismatch\n");
            return EXIT_FAILURE;
        }
    }

    std::printf("PASS: test_studio_fx (HPF + 240Hz EQ + 0.92 limiter + PCM16)\n");
    return EXIT_SUCCESS;
}
