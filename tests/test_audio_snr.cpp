#include "llama_voice/audio_snr.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL: %s (line %d)\n", (msg), __LINE__);                 \
            return EXIT_FAILURE;                                                           \
        }                                                                                  \
    } while (0)

namespace {

struct XorShift32 {
    uint32_t s = 0x13579BDFu;
    float next_gauss() {
        auto u = [&]() {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            return static_cast<float>(s & 0x00FFFFFFu) / 16777216.0f;
        };
        const float u1 = std::max(1e-6f, u());
        const float u2 = u();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
    }
};

// Realistic speech-like signal with alternating voiced vowels + high-band sibilant consonants + closures.
std::vector<float> synth_speech(int sr, float dur_s, bool nonstop, XorShift32 & rng) {
    const size_t n = static_cast<size_t>(sr * dur_s);
    std::vector<float> x(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(sr);
        // 4 Hz syllable cycle
        const float cyc = std::fmod(t, 0.25f);
        float env = 0.0f;
        bool is_sib = false;
        if (!nonstop && (t < 0.28f || t > dur_s - 0.28f)) {
            env = 0.0f;
        } else if (cyc < 0.14f) {
            env = std::sin(3.14159265f * cyc / 0.14f);
        } else if (cyc < 0.19f) {
            env = 0.45f * std::sin(3.14159265f * (cyc - 0.14f) / 0.05f);
            is_sib = true;
        } else {
            env = 0.0f; // 60 ms natural stop closure
        }
        float v = 0.0f;
        if (is_sib) {
            // High-frequency fricative (/s/, /f/, /t/) burst around 2.5..5.5 kHz
            v = 0.18f * rng.next_gauss() * std::sin(6.2831853f * 3200.0f * t);
        } else {
            // Voiced harmonic vowel (140 Hz + formants)
            v = 0.22f * std::sin(6.2831853f * 140.0f * t) +
                0.14f * std::sin(6.2831853f * 560.0f * t) +
                0.08f * std::sin(6.2831853f * 1680.0f * t);
        }
        x[i] = env * v + 1e-4f * rng.next_gauss(); // -80 dB clean floor
    }
    return x;
}

} // namespace

int main() {
    constexpr int kSr = 16000;
    XorShift32 rng;

    // 1. Clean close-mic speech (including nonstop continuous speech without long pauses)
    {
        auto clean   = synth_speech(kSr, 3.0f, false, rng);
        auto nonstop = synth_speech(kSr, 2.2f, true,  rng);
        auto p1 = llama_voice::dsp::analyze_audio_snr(clean, kSr);
        auto p2 = llama_voice::dsp::analyze_audio_snr(nonstop, kSr);
        std::printf("[TEST 1] Clean: eff=%.1f worst=%.1f | Nonstop: eff=%.1f worst=%.1f\n",
                    p1.effective_snr_db, p1.worst_segment_snr_db, p2.effective_snr_db, p2.worst_segment_snr_db);
        CHECK(p1.is_clean_clip(), "clean close-mic must classify as clean");
        CHECK(p2.is_clean_clip(), "nonstop clean close-mic must not false-trigger as noisy");
    }

    // 2. Adversarial brief 150 ms silence dip in a noisy ambient room (exact 112744 bug regression!)
    {
        auto x = synth_speech(kSr, 2.5f, false, rng);
        for (float & s : x) s += 0.045f * rng.next_gauss(); // ~ -27 dBFS ambient noise floor
        // Inject 150 ms deep silence dip (-44 dBFS) at 2.10..2.25 s
        const size_t d0 = static_cast<size_t>(2.10f * kSr);
        const size_t d1 = static_cast<size_t>(2.25f * kSr);
        for (size_t i = d0; i < d1 && i < x.size(); ++i) x[i] = 0.006f * rng.next_gauss();
        auto p = llama_voice::dsp::analyze_audio_snr(x, kSr);
        std::printf("[TEST 2] Noisy room + 150ms quiet dip: eff=%.1f worst=%.1f (must be < 12 dB)\n",
                    p.effective_snr_db, p.worst_segment_snr_db);
        CHECK(!p.is_clean_clip(), "brief 150ms quiet dip must NEVER fool estimator into classifying noisy room as clean");
        CHECK(p.effective_snr_db < 12.0f, "noisy room effective SNR must stay realistic (< 12 dB)");
    }

    // 3. Mid-sentence changing noise (first half clean, second half sudden 0 dB fan)
    {
        auto x = synth_speech(kSr, 4.0f, false, rng);
        const size_t half = x.size() / 2;
        for (size_t i = half; i < x.size(); ++i) x[i] += 0.14f * rng.next_gauss();
        auto p = llama_voice::dsp::analyze_audio_snr(x, kSr);
        std::printf("[TEST 3] Mid-sentence clean->fan: eff=%.1f worst=%.1f best=%.1f spread=%.1f\n",
                    p.effective_snr_db, p.worst_segment_snr_db, p.best_segment_snr_db, p.non_stationary_spread_db);
        CHECK(!p.is_clean_clip(), "mid-sentence fan clip must NOT classify as clean");
        CHECK(p.worst_segment_snr_db < 6.0f, "noisy half must report worst_segment_snr_db < 6 dB");
        CHECK(p.best_segment_snr_db > 15.0f, "clean half must report best_segment_snr_db > 15 dB");
        CHECK(p.non_stationary_spread_db >= 10.0f, "spread must detect mid-sentence transition");
    }

    // 4. Mid-sentence reverse transition (first half 0 dB fan, second half studio-clean)
    {
        auto x = synth_speech(kSr, 4.0f, false, rng);
        const size_t half = x.size() / 2;
        for (size_t i = 0; i < half; ++i) x[i] += 0.14f * rng.next_gauss();
        auto p = llama_voice::dsp::analyze_audio_snr(x, kSr);
        std::printf("[TEST 4] Mid-sentence fan->clean: eff=%.1f worst=%.1f best=%.1f spread=%.1f\n",
                    p.effective_snr_db, p.worst_segment_snr_db, p.best_segment_snr_db, p.non_stationary_spread_db);
        CHECK(!p.is_clean_clip(), "fan->clean clip must NOT classify as clean");
        CHECK(p.worst_segment_snr_db < 6.0f, "fan half must report worst_segment_snr_db < 6 dB");
        CHECK(p.non_stationary_spread_db >= 10.0f, "spread must detect fan->clean transition");
    }

    // 5. Gain invariance (0.1x, 1.0x, 3.0x scaling must produce identical SNR within 0.1 dB!)
    {
        auto x = synth_speech(kSr, 3.0f, false, rng);
        for (float & s : x) s += 0.03f * rng.next_gauss();
        auto x_lo = x, x_hi = x;
        for (float & s : x_lo) s *= 0.1f;
        for (float & s : x_hi) s *= 3.0f;
        auto p0 = llama_voice::dsp::analyze_audio_snr(x, kSr);
        auto pl = llama_voice::dsp::analyze_audio_snr(x_lo, kSr);
        auto ph = llama_voice::dsp::analyze_audio_snr(x_hi, kSr);
        std::printf("[TEST 5] Gain invariance: 0.1x=%.2f 1.0x=%.2f 3.0x=%.2f\n",
                    pl.effective_snr_db, p0.effective_snr_db, ph.effective_snr_db);
        CHECK(std::fabs(p0.effective_snr_db - pl.effective_snr_db) < 0.2f, "0.1x gain must preserve SNR");
        CHECK(std::fabs(p0.effective_snr_db - ph.effective_snr_db) < 0.2f, "3.0x gain must preserve SNR");
    }

    std::printf("ALL 5 test_audio_snr CHECKS PASSED!\n");
    return 0;
}
