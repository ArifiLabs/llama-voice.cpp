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

// Simulate an M-element uniform circular array (e.g. 4-mic ReSpeaker ring) receiving a far-field source at azimuth `angle_deg` [0..360).
std::vector<float> simulate_circular_array(
    const std::vector<float> & src,
    int                        M,
    int                        sr,
    float                      diameter_m,
    float                      angle_deg) {
    const double theta = static_cast<double>(angle_deg) * (kPi / 180.0);
    const double R     = 0.5 * static_cast<double>(diameter_m);
    std::vector<std::vector<float>> chs(static_cast<size_t>(M));
    for (int m = 0; m < M; ++m) {
        const double phi   = 2.0 * kPi * static_cast<double>(m) / static_cast<double>(M);
        const double tau_s = (R * std::cos(theta - phi)) / kSpeedOfSound;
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

    // 4. Test 4-mic Circular Array full 360-degree SRP-PHAT DOA (zero 180-deg front/back ambiguity!)
    {
        constexpr int M = 4;
        auto sig = make_broadband_speech(kSr * 2, kSr, 314, 150.0f);
        for (float true_deg : {0.0f, 45.0f, 135.0f, 210.0f, 315.0f}) {
            auto arr = simulate_circular_array(sig, M, kSr, kSpacing, true_deg);
            float conf = 0.0f;
            const float est = MultiMicBeamformer::estimate_doa_multimic_deg(arr, M, kSr, kSpacing, true, &conf);
            const float err = std::fabs(MultiMicBeamformer::shortest_angle_diff_deg(true_deg, est));
            std::printf("[Beamformer 4-Mic Circular 360 DOA] true=%5.1f deg -> est=%5.1f deg (err=%.1f deg, conf=%.2f)\n",
                        true_deg, est, err, conf);
            if (err > 6.0f || conf < 0.30f) {
                std::fprintf(stderr, "FAIL: 4-mic circular 360 DOA error too large (true=%.1f est=%.1f err=%.1f conf=%.2f)\n",
                             true_deg, est, err, conf);
                return EXIT_FAILURE;
            }
        }
    }

    // 5. Test Deterministic LCMV Fixed Spatial Null on 4-mic Circular Array (enable_gsc=false -> instant frame-0 null!)
    {
        constexpr int M = 4;
        auto user = make_broadband_speech(kSr * 2, kSr, 505, 190.0f);
        auto tv   = make_broadband_speech(kSr * 2, kSr, 808, 125.0f);
        auto arr_user = simulate_circular_array(user, M, kSr, kSpacing, 0.0f);
        auto arr_tv   = simulate_circular_array(tv,   M, kSr, kSpacing, 90.0f);

        BeamformerConfig cfg;
        cfg.channels         = M;
        cfg.sample_rate      = kSr;
        cfg.mic_spacing_m    = kSpacing;
        cfg.circular         = true;
        cfg.target_angle_deg = 0.0f;
        cfg.has_null_angle   = true;
        cfg.null_angle_deg   = 90.0f;
        cfg.enable_gsc       = false; // Pure quiescent LCMV null, zero adaptive warmup!

        MultiMicBeamformer bf(cfg);
        auto out_tv   = bf.process_offline(arr_tv);
        auto out_user = bf.process_offline(arr_user);
        std::vector<float> tv_ch0(tv.size());
        for (size_t i = 0; i < tv.size(); ++i) tv_ch0[i] = arr_tv[i * M];
        const double tv_null_db = 10.0 * std::log10(
            energy(tv_ch0, kSr / 4, kSr * 7 / 4) / std::max(energy(out_tv, kSr / 4, kSr * 7 / 4), 1e-12));
        const double user_corr = corr(out_user, user, kSr / 4, kSr * 7 / 4);
        std::printf("[Beamformer 4-Mic Circular LCMV Null @90deg] instant_null=%.2f dB | target_corr=%.4f\n",
                    tv_null_db, user_corr);
        if (tv_null_db < 15.0 || user_corr < 0.98) {
            std::fprintf(stderr, "FAIL: LCMV fixed spatial null below gate (null=%.2f dB corr=%.4f)\n",
                         tv_null_db, user_corr);
            return EXIT_FAILURE;
        }

        // Degenerate adversarial check: null_angle == target_angle must NEVER blow up (WNG cap!)
        cfg.null_angle_deg = 0.0f;
        MultiMicBeamformer bf_deg(cfg);
        auto out_deg = bf_deg.process_offline(arr_user);
        for (float v : out_deg) {
            if (!std::isfinite(v)) {
                std::fprintf(stderr, "FAIL: LCMV produced non-finite output when null_angle == target_angle\n");
                return EXIT_FAILURE;
            }
        }
        const double deg_corr = corr(out_deg, user, kSr / 4, kSr * 7 / 4);
        if (deg_corr < 0.98) {
            std::fprintf(stderr, "FAIL: LCMV degenerate null==target degraded target (corr=%.4f)\n", deg_corr);
            return EXIT_FAILURE;
        }
    }

    // 6. Test 4-mic Circular Auto-Steer tracking speaker behind mic (210 deg) while refusing to steer into TV ignore cone (30..60 deg)
    {
        constexpr int M = 4;
        constexpr size_t kSeg1 = 16384; // Exact multiple of 256-sample hop (~1.024 s)
        constexpr size_t kSeg2 = 32768; // Exact multiple of 256-sample hop (~2.048 s)
        auto user = make_broadband_speech(kSeg1 + kSeg2, kSr, 404, 175.0f);
        auto tv   = make_broadband_speech(kSeg1 + kSeg2, kSr, 909, 110.0f);
        // First ~1.0 s: only TV at 45 deg (inside ignore cone 30..60 + fixed null at 45 deg).
        // Next ~2.0 s: user speaks from 210 deg (behind mic!) while TV stays on at -6 dB.
        for (size_t i = 0; i < user.size(); ++i) {
            if (i < kSeg1) user[i] = 0.0f;
            tv[i] *= 0.5f;
        }
        auto arr_user = simulate_circular_array(user, M, kSr, kSpacing, 210.0f);
        auto arr_tv   = simulate_circular_array(tv,   M, kSr, kSpacing, 45.0f);
        std::vector<float> mix(arr_user.size()), ch0(user.size());
        for (size_t i = 0; i < mix.size(); ++i) mix[i] = arr_user[i] + arr_tv[i];
        for (size_t i = 0; i < user.size(); ++i) ch0[i] = mix[i * M];

        BeamformerConfig cfg;
        cfg.channels         = M;
        cfg.sample_rate      = kSr;
        cfg.mic_spacing_m    = kSpacing;
        cfg.circular         = true;
        cfg.target_angle_deg = 0.0f; // Starts pointed wrong way!
        cfg.auto_steer       = true;
        cfg.has_null_angle   = true;
        cfg.null_angle_deg   = 45.0f;
        cfg.has_ignore_cone  = true;
        cfg.ignore_min_deg   = 30.0f;
        cfg.ignore_max_deg   = 60.0f;
        cfg.enable_gsc       = true;

        MultiMicBeamformer bf(cfg);
        // Feed first segment (TV only) -> must NOT lock onto 45 deg!
        (void) bf.process_interleaved(std::span<const float>(mix.data(), kSeg1 * M));
        const auto st_tv = bf.stats();
        if (!st_tv.doa_valid || !st_tv.doa_in_ignored_cone ||
            std::fabs(MultiMicBeamformer::shortest_angle_diff_deg(0.0f, static_cast<float>(st_tv.active_steer_deg))) > 5.0f) {
            std::fprintf(stderr, "FAIL: Auto-steer wrongly steered onto ignored TV cone (doa=%.1f ignored=%d steer=%.1f)\n",
                         st_tv.detected_doa_deg, st_tv.doa_in_ignored_cone ? 1 : 0, st_tv.active_steer_deg);
            return EXIT_FAILURE;
        }
        // Feed next segment (User at 210 deg + TV at 45 deg) -> must auto-steer to ~210 deg and preserve user!
        auto out_u = bf.process_interleaved(std::span<const float>(mix.data() + kSeg1 * M, kSeg2 * M));
        const auto st_u = bf.stats();
        const float steer_err = std::fabs(MultiMicBeamformer::shortest_angle_diff_deg(210.0f, static_cast<float>(st_u.active_steer_deg)));
        // Causal streaming process_interleaved() has exact kHop (256-sample) 50% OLA latency
        constexpr size_t kStreamLatency = 256;
        std::vector<float> out_aligned(out_u.begin() + static_cast<std::ptrdiff_t>(kStreamLatency), out_u.end());
        std::vector<float> ref_user(user.begin() + static_cast<std::ptrdiff_t>(kSeg1), user.end());
        std::vector<float> raw_ch0(ch0.begin() + static_cast<std::ptrdiff_t>(kSeg1), ch0.end());
        const double c_before = corr(raw_ch0, ref_user, kSr / 2, kSr * 7 / 4);
        const double c_user   = corr(out_aligned, ref_user, kSr / 2, kSr * 7 / 4);
        std::printf("[Beamformer 4-Mic Auto-Steer @210deg vs TV@45deg] tv_ignored=%d steer=%.1f deg (err=%.1f deg) user_corr=%.3f -> %.3f\n",
                    st_tv.doa_in_ignored_cone ? 1 : 0, st_u.active_steer_deg, steer_err, c_before, c_user);
        if (steer_err > 12.0f || c_user < 0.88 || c_user <= c_before + 0.05) {
            std::fprintf(stderr, "FAIL: 4-mic circular auto-steer failed to track speaker at 210 deg (steer=%.1f err=%.1f corr=%.3f->%.3f)\n",
                         st_u.active_steer_deg, steer_err, c_before, c_user);
            return EXIT_FAILURE;
        }
    }

    // 7. Test Angular Ignore Cone wrap-around + parse_doa_range edge cases
    {
        float lo = 0.0f, hi = 0.0f;
        if (!MultiMicBeamformer::parse_doa_range("20:50", lo, hi) || lo != 20.0f || hi != 50.0f) return EXIT_FAILURE;
        if (!MultiMicBeamformer::parse_doa_range("345:15", lo, hi) || lo != 345.0f || hi != 15.0f) return EXIT_FAILURE;
        if (!MultiMicBeamformer::parse_doa_range("-15,15", lo, hi) || lo != -15.0f || hi != 15.0f) return EXIT_FAILURE;
        if (MultiMicBeamformer::parse_doa_range("bad", lo, hi)) return EXIT_FAILURE;
        if (MultiMicBeamformer::parse_doa_range("20:", lo, hi)) return EXIT_FAILURE;

        if (!MultiMicBeamformer::angle_in_cone_deg(35.0f, 20.0f, 50.0f)) return EXIT_FAILURE;
        if (MultiMicBeamformer::angle_in_cone_deg(180.0f, 20.0f, 50.0f)) return EXIT_FAILURE;
        if (!MultiMicBeamformer::angle_in_cone_deg(355.0f, 345.0f, 15.0f)) return EXIT_FAILURE;
        if (!MultiMicBeamformer::angle_in_cone_deg(0.0f, 345.0f, 15.0f)) return EXIT_FAILURE;
        if (!MultiMicBeamformer::angle_in_cone_deg(10.0f, -15.0f, 15.0f)) return EXIT_FAILURE;
        if (!MultiMicBeamformer::angle_in_cone_deg(-10.0f, -15.0f, 15.0f)) return EXIT_FAILURE;
        if (MultiMicBeamformer::angle_in_cone_deg(40.0f, 345.0f, 15.0f)) return EXIT_FAILURE;
        std::printf("[Beamformer Ignore Cone] wrap-around & parser checks PASS\n");
    }

    std::printf("PASS: test_beamformer\n");
    return EXIT_SUCCESS;
}
