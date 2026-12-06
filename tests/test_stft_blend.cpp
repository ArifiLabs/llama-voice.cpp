#include "llama_voice/stft_blend.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numbers>
#include <vector>

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg)); \
            return EXIT_FAILURE;                                                   \
        }                                                                          \
    } while (0)

int main() {
    using namespace llama_voice::dsp;
    constexpr float kTwoPi = 2.0f * std::numbers::pi_v<float>;
    constexpr size_t N     = 16000; // 1.0 s at 16 kHz

    // Build synthetic speech-like tone (440 Hz + 880 Hz) + out-of-band noise (3200 Hz)
    std::vector<int16_t> orig(N), clean(N);
    for (size_t i = 0; i < N; ++i) {
        const float t   = static_cast<float>(i) / 16000.0f;
        const float sig = 8000.0f * std::sin(kTwoPi * 440.0f * t) + 3000.0f * std::sin(kTwoPi * 880.0f * t);
        const float nse = 4000.0f * std::sin(kTwoPi * 3200.0f * t);
        // Cleaned track suppresses 3200 Hz noise AND shifts phase by +1.2 rad (like neural voice isolator!)
        const float cln = 8000.0f * std::sin(kTwoPi * 440.0f * t + 1.2f) + 3000.0f * std::sin(kTwoPi * 880.0f * t + 1.2f);
        orig[i]  = static_cast<int16_t>(std::lround(sig + nse));
        clean[i] = static_cast<int16_t>(std::lround(cln));
    }

    // 1. strength=0 -> exact identity
    auto b0 = phase_preserving_stft_blend(orig, clean, 0.0f);
    CHECK(b0 == orig, "strength=0 must return exact original PCM");

    // 2. strength=0.5 -> preserves 440 Hz phase (high correlation vs orig's 440 Hz!) while reducing 3200 Hz noise
    auto b5 = phase_preserving_stft_blend(orig, clean, 0.5f);
    CHECK(b5.size() == N, "blended output length mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0;
    double nse_orig = 0.0, nse_blend = 0.0;
    for (size_t i = 1000; i < N - 1000; ++i) {
        const float t   = static_cast<float>(i) / 16000.0f;
        const double ref440 = std::sin(kTwoPi * 440.0f * t);
        const double ref3k2 = std::sin(kTwoPi * 3200.0f * t);
        dot += ref440 * b5[i];
        na  += ref440 * ref440;
        nb  += static_cast<double>(b5[i]) * b5[i];
        nse_orig  += ref3k2 * orig[i];
        nse_blend += ref3k2 * b5[i];
    }
    const double corr440 = dot / std::sqrt(na * nb);
    const double ratio3k2 = std::fabs(nse_blend) / std::fabs(nse_orig);
    std::printf("STFT blend(0.5): corr_440_raw_phase=%.4f, noise_3200_ratio=%.4f\n", corr440, ratio3k2);
    CHECK(corr440 > 0.85, "expected phase-preserving blend to retain raw 440 Hz phase");
    CHECK(ratio3k2 < 0.60, "expected 3200 Hz noise to be attenuated by ~50%");

    // 3. RoomNoiseFilter suppresses stationary low-level noise cleanly
    RoomNoiseFilter rnf;
    std::vector<int16_t> quiet_noise(16000);
    uint32_t rng = 123456789u;
    for (size_t i = 0; i < quiet_noise.size(); ++i) {
        rng = rng * 1664525u + 1013904223u;
        const float u = static_cast<float>(static_cast<int32_t>(rng >> 16) - 32768) / 32768.0f;
        quiet_noise[i] = static_cast<int16_t>(std::lround(u * 350.0f));
    }
    auto filt = rnf.process(quiet_noise);
    CHECK(filt.size() >= 15000, "RoomNoiseFilter output too short");
    double rms_in = 0.0, rms_out = 0.0;
    for (size_t i = 4000; i < filt.size(); ++i) {
        rms_in  += static_cast<double>(quiet_noise[i]) * quiet_noise[i];
        rms_out += static_cast<double>(filt[i]) * filt[i];
    }
    const double atten_db = 10.0 * std::log10((rms_out + 1e-9) / (rms_in + 1e-9));
    std::printf("RoomNoiseFilter stationary noise attenuation: %.2f dB\n", atten_db);
    CHECK(atten_db < -6.0, "expected RoomNoiseFilter to attenuate stationary noise by > 6 dB");

    std::printf("PASS: test_stft_blend\n");
    return EXIT_SUCCESS;
}
