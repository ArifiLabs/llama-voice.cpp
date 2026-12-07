#include "llama_voice/beamformer.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr double kPi           = 3.14159265358979323846;
constexpr double kSpeedOfSound = 343.0;

std::vector<float> make_broadband_speech(size_t n, int sr, uint32_t seed, float f0_hz) {
    std::vector<float> out(n, 0.0f);
    uint32_t s = seed;
    auto randf = [&]() -> float {
        s = s * 1664525u + 1013904223u;
        return static_cast<float>(static_cast<int32_t>(s) >> 8) * (1.0f / 8388608.0f);
    };
    double phase = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double t   = static_cast<double>(i) / static_cast<double>(sr);
        const double f0  = f0_hz * (1.0 + 0.12 * std::sin(2.0 * kPi * 2.1 * t + seed));
        phase += 2.0 * kPi * f0 / static_cast<double>(sr);
        const double env = 0.60 + 0.40 * std::sin(2.0 * kPi * 3.3 * t + 0.4 * seed);
        double v = 0.0;
        for (int h = 1; h <= 8; ++h) v += std::sin(phase * h) / (0.5 + 0.45 * h);
        out[i] = static_cast<float>(0.30 * env * (0.25 * v + 0.35 * randf()));
    }
    return out;
}

// Fractional delay via Hann-windowed sinc interpolation (exact acoustic propagation!)
std::vector<float> fractional_delay(const std::vector<float> & x, double delay_samples) {
    std::vector<float> out(x.size(), 0.0f);
    constexpr int kHalf = 8;
    for (size_t i = 0; i < x.size(); ++i) {
        const double pos = static_cast<double>(i) - delay_samples;
        const int    c   = static_cast<int>(std::floor(pos));
        double acc = 0.0;
        for (int k = -kHalf + 1; k <= kHalf; ++k) {
            const int idx = c + k;
            if (idx < 0 || idx >= static_cast<int>(x.size())) continue;
            const double d = pos - static_cast<double>(idx);
            const double sinc = (std::fabs(d) < 1e-8) ? 1.0 : std::sin(kPi * d) / (kPi * d);
            const double w = 0.5 * (1.0 + std::cos(kPi * d / static_cast<double>(kHalf)));
            acc += static_cast<double>(x[static_cast<size_t>(idx)]) * sinc * w;
        }
        out[i] = static_cast<float>(acc);
    }
    return out;
}

// Simulate an M-element linear array receiving a far-field source at angle `deg`.
std::vector<float> simulate_linear_array(
    const std::vector<float> & src,
    int                        M,
    int                        sr,
    float                      spacing_m,
    float                      angle_deg) {
    const double theta = static_cast<double>(angle_deg) * (kPi / 180.0);
    const double mid   = 0.5 * static_cast<double>(M - 1);
    std::vector<std::vector<float>> chs(static_cast<size_t>(M));
    for (int m = 0; m < M; ++m) {
        const double xm    = (static_cast<double>(m) - mid) * static_cast<double>(spacing_m);
        const double tau_s = (xm * std::sin(theta)) / kSpeedOfSound;
        chs[static_cast<size_t>(m)] = fractional_delay(src, tau_s * static_cast<double>(sr));
    }
    std::vector<float> interleaved(src.size() * static_cast<size_t>(M));
    for (size_t i = 0; i < src.size(); ++i) {
        for (int m = 0; m < M; ++m) {
            interleaved[i * static_cast<size_t>(M) + static_cast<size_t>(m)] = chs[static_cast<size_t>(m)][i];
        }
    }
    return interleaved;
}

double energy(const std::vector<float> & x, size_t s, size_t e) {
    double acc = 0.0;
    for (size_t i = s; i < e && i < x.size(); ++i) acc += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    return acc;
}

double corr(const std::vector<float> & a, const std::vector<float> & b, size_t s, size_t e) {
    double d = 0.0, ea = 0.0, eb = 0.0;
    for (size_t i = s; i < e && i < a.size() && i < b.size(); ++i) {
        d  += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        ea += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        eb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return d / std::sqrt(ea * eb + 1e-18);
}

} // namespace

int main() {
    using namespace llama_voice::dsp;
    constexpr int   kSr      = 16000;
    constexpr float kSpacing = 0.065f; // 65 mm USB stereo / ReSpeaker spacing

    // 1. Test GCC-PHAT DOA estimation accuracy across -45, 0, +50 degrees
    {
        auto sig = make_broadband_speech(kSr * 2, kSr, 42, 130.0f);
        for (float true_deg : {-45.0f, 0.0f, 50.0f}) {
            auto arr = simulate_linear_array(sig, 2, kSr, kSpacing, true_deg);
            std::vector<float> c0(sig.size()), c1(sig.size());
            for (size_t i = 0; i < sig.size(); ++i) {
                c0[i] = arr[i * 2 + 0];
                c1[i] = arr[i * 2 + 1];
            }
            const float est = MultiMicBeamformer::estimate_doa_deg(c0, c1, kSr, kSpacing);
            std::printf("[Beamformer DOA] true=%+5.1f deg -> est=%+5.1f deg (err=%.1f deg)\n",
                        true_deg, est, std::fabs(est - true_deg));
            if (std::fabs(est - true_deg) > 10.0f) {
                std::fprintf(stderr, "FAIL: DOA estimation error too large\n");
                return EXIT_FAILURE;
            }
        }
    }

    // 2. Test 4-mic Linear Array GSC nulling a loud off-axis TV (+60 deg) while preserving on-axis user (0 deg)!
    {
        constexpr int M = 4;
        auto user = make_broadband_speech(kSr * 4, kSr, 101, 185.0f);
        auto tv   = make_broadband_speech(kSr * 4, kSr, 777, 115.0f);
        // TV plays throughout [0..4s]; user speaks during [2.0s .. 3.5s] at 0 dB SIR (equally loud TV!)
        for (size_t i = 0; i < user.size(); ++i) {
            if (i < static_cast<size_t>(kSr * 2) || i >= static_cast<size_t>(kSr * 7 / 2)) user[i] = 0.0f;
        }
        auto arr_user = simulate_linear_array(user, M, kSr, kSpacing, 0.0f);
        auto arr_tv   = simulate_linear_array(tv,   M, kSr, kSpacing, 60.0f);
        std::vector<float> mix(arr_user.size());
        std::vector<float> ch0(user.size());
        for (size_t i = 0; i < mix.size(); ++i) mix[i] = arr_user[i] + arr_tv[i];
        for (size_t i = 0; i < user.size(); ++i) ch0[i] = mix[i * M];

        BeamformerConfig cfg;
        cfg.channels         = M;
        cfg.sample_rate      = kSr;
        cfg.mic_spacing_m    = kSpacing;
        cfg.target_angle_deg = 0.0f;
        cfg.enable_gsc       = true;
        MultiMicBeamformer bf(cfg);
        BeamformerStats st{};
        auto out = bf.process_offline(mix, &st);

        // Measure off-axis TV-only suppression during [1.0s .. 1.95s]
        const double tv_supp_db = 10.0 * std::log10(
            energy(ch0, kSr, kSr * 195 / 100) / std::max(energy(out, kSr, kSr * 195 / 100), 1e-12));
        // Measure on-axis user preservation during simultaneous TV + user [2.0s .. 3.5s]
        const double c_before = corr(ch0, user, kSr * 2, kSr * 7 / 2);
        const double c_after  = corr(out, user, kSr * 2, kSr * 7 / 2);
        const double rt_x     = (st.audio_s * 1000.0) / std::max(st.total_ms, 0.01);
        std::printf("[Beamformer 4-Mic GSC vs +60deg TV] TV_supp=%.2f dB | user_corr: %.3f -> %.3f | %.2f ms (%.1fx RT)\n",
                    tv_supp_db, c_before, c_after, st.total_ms, rt_x);
        if (tv_supp_db < 12.0 || c_after < 0.88 || c_after <= c_before + 0.12) {
            std::fprintf(stderr, "FAIL: 4-mic GSC suppression/preservation below gate (supp=%.2f dB corr=%.3f->%.3f)\n",
                         tv_supp_db, c_before, c_after);
            return EXIT_FAILURE;
        }
    }

    // 3. Test 2-mic Stereo Array GSC nulling a loud off-axis TV (+60 deg)
    {
        constexpr int M = 2;
        auto user = make_broadband_speech(kSr * 4, kSr, 202, 195.0f);
        auto tv   = make_broadband_speech(kSr * 4, kSr, 909, 120.0f);
        for (size_t i = 0; i < user.size(); ++i) {
            if (i < static_cast<size_t>(kSr * 2)) user[i] = 0.0f;
        }
        auto arr_user = simulate_linear_array(user, M, kSr, kSpacing, 0.0f);
        auto arr_tv   = simulate_linear_array(tv,   M, kSr, kSpacing, 60.0f);
        std::vector<float> mix(arr_user.size()), ch0(user.size());
        for (size_t i = 0; i < mix.size(); ++i) mix[i] = arr_user[i] + arr_tv[i];
        for (size_t i = 0; i < user.size(); ++i) ch0[i] = mix[i * M];

        BeamformerConfig cfg;
        cfg.channels = 2; cfg.sample_rate = kSr; cfg.mic_spacing_m = kSpacing; cfg.target_angle_deg = 0.0f;
        MultiMicBeamformer bf(cfg);
        BeamformerStats st{};
        auto out = bf.process_offline(mix, &st);
        const double tv_supp_db = 10.0 * std::log10(
            energy(ch0, kSr, kSr * 195 / 100) / std::max(energy(out, kSr, kSr * 195 / 100), 1e-12));
        const double c_before = corr(ch0, user, kSr * 2, kSr * 4);
        const double c_after  = corr(out, user, kSr * 2, kSr * 4);
        std::printf("[Beamformer 2-Mic Stereo GSC vs +60deg TV] TV_supp=%.2f dB | user_corr: %.3f -> %.3f | %.2f ms (%.1fx RT)\n",
                    tv_supp_db, c_before, c_after, st.total_ms, (st.audio_s * 1000.0) / std::max(st.total_ms, 0.01));
        if (tv_supp_db < 10.0 || c_after < 0.85 || c_after <= c_before + 0.10) {
            std::fprintf(stderr, "FAIL: 2-mic GSC suppression/preservation below gate\n");
            return EXIT_FAILURE;
        }
    }

    std::printf("PASS: test_beamformer\n");
    return EXIT_SUCCESS;
}
