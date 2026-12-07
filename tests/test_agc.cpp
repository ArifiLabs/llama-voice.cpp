#include "llama_voice/agc.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

double rms_range(const std::vector<float> & x, size_t start, size_t end) {
    double s = 0.0;
    size_t cnt = 0;
    for (size_t i = start; i < end && i < x.size(); ++i) {
        s += static_cast<double>(x[i]) * static_cast<double>(x[i]);
        ++cnt;
    }
    return cnt > 0 ? std::sqrt(s / static_cast<double>(cnt)) : 0.0;
}

float peak_abs(const std::vector<float> & x) {
    float p = 0.0f;
    for (float v : x) {
        const float av = std::fabs(v);
        if (av > p) p = av;
    }
    return p;
}

std::vector<float> make_tone_burst(size_t n, int sr, float rms_target) {
    std::vector<float> out(n);
    const float amp = rms_target * std::sqrt(2.0f);
    for (size_t i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(sr);
        out[i] = amp * static_cast<float>(std::sin(2.0 * kPi * 320.0 * t));
    }
    return out;
}

} // namespace

int main() {
    using namespace llama_voice::dsp;
    constexpr int kSr = 16000;

    // 1. Quiet denoised background / silence MUST NOT be boosted (gain stays ~0 dB!)
    {
        SpeechGatedAgc agc;
        std::vector<float> quiet_floor(kSr * 2, 0.0f);
        uint32_t seed = 12345u;
        for (float & v : quiet_floor) {
            seed = seed * 1664525u + 1013904223u;
            const float r = static_cast<float>(static_cast<int32_t>(seed) >> 8) * (1.0f / 8388608.0f);
            v = r * 0.0008f; // ~ -65 dBFS denoised floor
        }
        const double rms_in = rms_range(quiet_floor, 0, quiet_floor.size());
        agc.process_inplace(quiet_floor);
        const double rms_out = rms_range(quiet_floor, 0, quiet_floor.size());
        const auto st = agc.stats();
        std::printf("[AGC Silence Floor] rms_in=%.6f rms_out=%.6f gain=%.2f dB active=%d\n",
                    rms_in, rms_out, st.current_gain_db, st.speech_active ? 1 : 0);
        if (rms_out > rms_in * 1.05 || std::fabs(st.current_gain_db) > 0.2f || st.speech_active) {
            std::fprintf(stderr, "FAIL: AGC boosted background silence!\n");
            return EXIT_FAILURE;
        }
    }

    // 2. Far-field quiet speech (-34 dBFS) MUST be lifted cleanly toward -18 dBFS (+12..+15 dB boost!)
    {
        SpeechGatedAgc agc;
        // 0.5 s quiet floor + 1.0 s far-field speech (-34 dBFS ~= 0.020 RMS) + 1.0 s silence tail
        std::vector<float> buf(static_cast<size_t>(kSr) * 5 / 2, 0.0f);
        auto sp = make_tone_burst(kSr, kSr, 0.020f);
        for (size_t i = 0; i < sp.size(); ++i) buf[static_cast<size_t>(kSr / 2) + i] = sp[i];

        const double rms_before = rms_range(buf, kSr * 3 / 4, kSr * 3 / 2);
        const auto t0 = std::chrono::steady_clock::now();
        agc.process_inplace(buf);
        const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const double rms_after  = rms_range(buf, kSr * 3 / 4, kSr * 3 / 2);
        const double gain_db    = 20.0 * std::log10(rms_after / std::max(rms_before, 1e-9));
        const auto st_end       = agc.stats();

        std::printf("[AGC Far-Field Lift] rms: %.4f -> %.4f (+%.2f dB) | end_gain=%.2f dB | %.3f ms (%.0fx RT)\n",
                    rms_before, rms_after, gain_db, st_end.current_gain_db, elapsed_ms,
                    2500.0 / std::max(elapsed_ms, 0.001));
        if (gain_db < 12.0 || gain_db > 15.6) {
            std::fprintf(stderr, "FAIL: far-field lift out of expected range [12, 15.6] dB (got %.2f dB)\n", gain_db);
            return EXIT_FAILURE;
        }
        // After 1.0 s silence tail, gain should smoothly decay back near 0 dB
        if (st_end.current_gain_db > 2.0f || st_end.speech_active) {
            std::fprintf(stderr, "FAIL: AGC did not release after silence tail (gain=%.2f dB active=%d)\n",
                         st_end.current_gain_db, st_end.speech_active ? 1 : 0);
            return EXIT_FAILURE;
        }
    }

    // 3. Normal-level speech (-18 dBFS) MUST remain near unity (~0 dB)
    {
        SpeechGatedAgc agc;
        auto buf = make_tone_burst(kSr, kSr, 0.126f); // -18 dBFS
        const double rms_before = rms_range(buf, kSr / 4, kSr);
        agc.process_inplace(buf);
        const double rms_after  = rms_range(buf, kSr / 4, kSr);
        const double diff_db    = std::fabs(20.0 * std::log10(rms_after / rms_before));
        std::printf("[AGC Unity Nominal] rms: %.4f -> %.4f (|diff|=%.2f dB)\n", rms_before, rms_after, diff_db);
        if (diff_db > 1.0) {
            std::fprintf(stderr, "FAIL: nominal speech altered by %.2f dB\n", diff_db);
            return EXIT_FAILURE;
        }
    }

    // 4. Loud shout / transient MUST be soft-limited strictly below 0.985 (zero hard clipping!)
    {
        SpeechGatedAgc agc;
        auto buf = make_tone_burst(kSr, kSr, 0.65f); // ~ -3.7 dBFS, peak ~ 0.92
        buf[800] = 1.5f; // artificial overload spike
        agc.process_inplace(buf);
        const float p = peak_abs(buf);
        std::printf("[AGC Soft Limiter] peak=%.4f (ceiling <= 0.985)\n", p);
        if (p > 0.985f || !std::isfinite(p)) {
            std::fprintf(stderr, "FAIL: AGC limiter exceeded ceiling: %.4f\n", p);
            return EXIT_FAILURE;
        }
    }

    std::printf("PASS: test_agc\n");
    return EXIT_SUCCESS;
}
