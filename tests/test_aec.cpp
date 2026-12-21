#include "llama_voice/aec.hpp"
#include "llama_voice/host_loopback.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <thread>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

// Speech-like broadband far-end test signal (rich harmonics + formant modulation + noise bursts)
std::vector<float> make_speech_like(size_t n, int sr, uint32_t seed, float f0_hz) {
    std::vector<float> out(n, 0.0f);
    uint32_t s = seed;
    auto randf = [&]() -> float {
        s = s * 1664525u + 1013904223u;
        return static_cast<float>(static_cast<int32_t>(s) >> 8) * (1.0f / 8388608.0f);
    };
    double phase = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(sr);
        const double f0 = f0_hz * (1.0 + 0.14 * std::sin(2.0 * kPi * 2.3 * t + seed));
        phase += 2.0 * kPi * f0 / static_cast<double>(sr);
        // Syllabic amplitude envelope
        const double env = 0.55 + 0.45 * std::sin(2.0 * kPi * 3.7 * t + 0.5 * seed);
        double v = 0.0;
        for (int h = 1; h <= 9; ++h) {
            v += std::sin(phase * h) / (0.6 + 0.4 * h);
        }
        v = 0.25 * v + 0.35 * randf(); // voiced + unvoiced broadband energy
        out[i] = static_cast<float>(0.32 * env * v);
    }
    return out;
}

// Convolve with realistic multi-reflection room impulse response + bulk acoustic delay
std::vector<float> apply_room_echo(const std::vector<float> & ref, int bulk_delay) {
    std::vector<float> echo(ref.size(), 0.0f);
    struct Tap { int d; float g; };
    const Tap taps[] = {
        {0,    0.62f},
        {23,  -0.28f},
        {71,   0.19f},
        {149, -0.13f},
        {311,  0.08f},
        {547, -0.05f},
        {821,  0.03f},
    };
    for (const auto & tap : taps) {
        const int off = bulk_delay + tap.d;
        for (size_t i = static_cast<size_t>(off); i < ref.size(); ++i) {
            echo[i] += tap.g * ref[i - static_cast<size_t>(off)];
        }
    }
    return echo;
}

double energy(const std::vector<float> & x, size_t start, size_t end) {
    double s = 0.0;
    for (size_t i = start; i < end && i < x.size(); ++i) {
        s += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    }
    return s;
}

double correlation(const std::vector<float> & a, const std::vector<float> & b, size_t start, size_t end) {
    double dot = 0.0, ea = 0.0, eb = 0.0;
    for (size_t i = start; i < end && i < a.size() && i < b.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        ea  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        eb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return dot / std::sqrt(ea * eb + 1e-18);
}

} // namespace

int main() {
    using namespace llama_voice::dsp;
    constexpr int kSr = 16000;

    // 1. Test GCC-PHAT delay estimation across wired (0ms, 42ms), BT (185ms), and HA+BT (620ms) delays!
    {
        auto ref = make_speech_like(kSr * 3, kSr, 42, 130.0f);
        for (int true_delay : {0, 672, 2960, 9920}) {
            auto mic = apply_room_echo(ref, true_delay);
            float conf = 0.0f;
            const int est = AcousticEchoCanceller::estimate_delay_samples(mic, ref, 16000, &conf);
            std::printf("[AEC Delay] true=%d est=%d diff=%d conf=%.3f\n",
                        true_delay, est, std::abs(est - true_delay), conf);
            if (std::abs(est - true_delay) > 4 || conf < 0.5f) {
                std::fprintf(stderr, "FAIL: GCC-PHAT delay error too large (true=%d est=%d conf=%.3f)\n",
                             true_delay, est, conf);
                return EXIT_FAILURE;
            }
        }
    }

    // 1b. Test multi-consumer broadcast PlaybackRefRing (Wake & STT read identical stream without stealing!)
    {
        PlaybackRefRing ring(16000 * 4);
        std::vector<float> ref_24k(2400);
        for (size_t i = 0; i < ref_24k.size(); ++i) ref_24k[i] = std::sin(static_cast<float>(i) * 0.05f);
        ring.push_audio(ref_24k, 24000, 1000);
        uint64_t cur_wake = 0, cur_stt = 0;
        std::vector<float> out_wake, out_stt;
        ring.read_reference(cur_wake, 1600, 1050, out_wake);
        ring.read_reference(cur_stt,  1600, 1050, out_stt);
        if (out_wake.size() != 1600 || out_stt.size() != 1600 || cur_wake != 1600 || cur_stt != 1600) {
            std::fprintf(stderr, "FAIL: broadcast PlaybackRefRing size/cursor mismatch\n");
            return EXIT_FAILURE;
        }
        double max_d = 0.0;
        for (size_t i = 0; i < 1600; ++i) max_d = std::max(max_d, static_cast<double>(std::abs(out_wake[i] - out_stt[i])));
        if (max_d > 1e-6) {
            std::fprintf(stderr, "FAIL: broadcast readers received mismatched samples (max_d=%.6f)\n", max_d);
            return EXIT_FAILURE;
        }
        std::printf("[AEC Broadcast Ring] dual-consumer match exact (max_diff=%.2e)\n", max_d);
    }

    // 2. Test pure far-end echo cancellation with 110 ms bulk delay + multi-reflection RIR
    {
        auto ref = make_speech_like(kSr * 4, kSr, 101, 125.0f);
        auto mic = apply_room_echo(ref, 1760); // 110 ms acoustic/BT delay + 51 ms room tail!

        AecConfig cfg;
        cfg.sample_rate  = kSr;
        cfg.tail_ms      = 160;
        cfg.auto_delay   = true;
        cfg.max_delay_ms = 320;
        AcousticEchoCanceller aec(cfg);
        AecStats st{};
        auto out = aec.cancel_offline(mic, ref, kSr, &st);
        if (out.size() != mic.size()) {
            std::fprintf(stderr, "FAIL: AEC output length mismatch (%zu vs %zu)\n", out.size(), mic.size());
            return EXIT_FAILURE;
        }
        // Measure steady-state ERLE over seconds [1.5 .. 4.0]
        const double e_in  = energy(mic, kSr * 3 / 2, kSr * 4);
        const double e_out = energy(out, kSr * 3 / 2, kSr * 4);
        const double ss_erle = 10.0 * std::log10(e_in / std::max(e_out, 1e-12));
        const double rtf_speed = (st.audio_s * 1000.0) / std::max(st.total_ms, 0.01);
        std::printf("[AEC Echo-Only 4.0s] steady_ERLE=%.2f dB total_ERLE=%.2f dB delay=%.1f ms copies=%d resets=%d time=%.2f ms (%.1fx RT)\n",
                    ss_erle, st.erle_db, st.detected_delay_ms, st.shadow_copies, st.shadow_resets, st.total_ms, rtf_speed);
        if (ss_erle < 18.0) {
            std::fprintf(stderr, "FAIL: steady-state ERLE too low: %.2f dB (expected >= 18 dB)\n", ss_erle);
            return EXIT_FAILURE;
        }
    }

    // 3. Test Double-Talk / Barge-In preservation (0 dB SER near-end speech during active TTS echo!)
    {
        auto ref  = make_speech_like(kSr * 5, kSr, 202, 115.0f);
        auto echo = apply_room_echo(ref, 960); // 60 ms delay
        auto near = make_speech_like(kSr * 5, kSr, 999, 210.0f);
        // Near-end user barges in during [2.0s .. 3.5s], silent elsewhere
        for (size_t i = 0; i < near.size(); ++i) {
            if (i < static_cast<size_t>(kSr * 2) || i >= static_cast<size_t>(kSr * 7 / 2)) {
                near[i] = 0.0f;
            }
        }
        std::vector<float> mic(ref.size());
        for (size_t i = 0; i < mic.size(); ++i) mic[i] = echo[i] + near[i];

        AecConfig cfg;
        cfg.sample_rate = kSr;
        cfg.tail_ms     = 160;
        cfg.auto_delay  = true;
        AcousticEchoCanceller aec(cfg);
        AecStats st{};
        auto out = aec.cancel_offline(mic, ref, kSr, &st);

        const double corr_before = correlation(mic, near, kSr * 2, kSr * 7 / 2);
        const double corr_after  = correlation(out, near, kSr * 2, kSr * 7 / 2);
        const double post_erle   = 10.0 * std::log10(
            energy(mic, kSr * 4, kSr * 5) / std::max(energy(out, kSr * 4, kSr * 5), 1e-12));
        std::printf("[AEC Double-Talk Barge-In] near_corr: %.3f -> %.3f | post_barge_ERLE=%.2f dB (copies=%d resets=%d)\n",
                    corr_before, corr_after, post_erle, st.shadow_copies, st.shadow_resets);
        if (corr_after < 0.85 || corr_after <= corr_before + 0.15) {
            std::fprintf(stderr, "FAIL: double-talk barge-in recovery too weak (%.3f -> %.3f)\n",
                         corr_before, corr_after);
            return EXIT_FAILURE;
        }
        if (post_erle < 12.0) {
            std::fprintf(stderr, "FAIL: AEC diverged after double-talk (post_erle=%.2f dB)\n", post_erle);
            return EXIT_FAILURE;
        }
    }

    // 4. Test PlaybackRefRing (24 kHz -> 16 kHz resampling, FIFO pop, idle auto-clear)
    {
        PlaybackRefRing ring(16000 * 4);
        std::vector<float> tts24(24000, 0.5f); // 1.0 s @ 24 kHz -> 16000 samples @ 16 kHz
        ring.push_audio(tts24, 24000, 1000);
        if (!ring.is_playing(1100)) {
            std::fprintf(stderr, "FAIL: PlaybackRefRing expected is_playing=true\n");
            return EXIT_FAILURE;
        }
        std::vector<float> ref16;
        ring.pop_reference(16000, 1100, ref16);
        if (ref16.size() != 16000 || std::fabs(ref16[8000] - 0.5f) > 1e-3f) {
            std::fprintf(stderr, "FAIL: PlaybackRefRing resampled value mismatch: %.4f\n", ref16.empty() ? 0.0f : ref16[8000]);
            return EXIT_FAILURE;
        }
        // Stale check after >3s
        ring.push_audio(tts24, 24000, 1000);
        ring.pop_reference(1280, 6000, ref16);
        if (std::fabs(ref16[0]) > 1e-6f) {
            std::fprintf(stderr, "FAIL: PlaybackRefRing did not clear stale audio\n");
            return EXIT_FAILURE;
        }
    }

    // 5. Test PlaybackRefRing burst-TTS horizon + multi-consumer broadcast (6.0s TTS pushed in 0.8s!)
    {
        PlaybackRefRing ring; // default 20 s capacity
        std::vector<float> burst24(24000 * 6);
        for (size_t i = 0; i < burst24.size(); ++i) {
            burst24[i] = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 24000.0f);
        }
        ring.push_audio(burst24, 24000, 1000); // playback_end_ms = 7000
        // At t = 5500 (4.5s after push, still 1.5s before speaker finishes!), AEC MUST stay active!
        if (!ring.is_playing(5500, 1200)) {
            std::fprintf(stderr, "FAIL: PlaybackRefRing burst-TTS expired prematurely at t=5500\n");
            return EXIT_FAILURE;
        }
        uint64_t wake_cursor = 0;
        uint64_t stt_cursor  = 0;
        std::vector<float> wake_ref, stt_ref;
        ring.read_reference(wake_cursor, 1280, 5500, wake_ref);
        ring.read_reference(stt_cursor,  1280, 5500, stt_ref);
        double energy_wake = 0.0;
        double max_diff = 0.0;
        for (size_t i = 0; i < 1280; ++i) {
            energy_wake += static_cast<double>(wake_ref[i]) * wake_ref[i];
            max_diff = std::max(max_diff, static_cast<double>(std::fabs(wake_ref[i] - stt_ref[i])));
        }
        if (energy_wake < 1e-3 || max_diff > 0.0) {
            std::fprintf(stderr, "FAIL: PlaybackRefRing multi-consumer mismatch (energy=%.6f max_diff=%.9f)\n",
                         energy_wake, max_diff);
            return EXIT_FAILURE;
        }
        // After playback_end_ms (7000) + hold_ms (1200) -> is_playing must turn false, and > 7000+3000 -> stale zero!
        if (ring.is_playing(8500, 1200)) {
            std::fprintf(stderr, "FAIL: PlaybackRefRing stayed playing past horizon + hold_ms\n");
            return EXIT_FAILURE;
        }
        ring.read_reference(wake_cursor, 1280, 10500, wake_ref);
        if (std::fabs(wake_ref[0]) > 1e-6f) {
            std::fprintf(stderr, "FAIL: PlaybackRefRing did not expire after horizon + 3000ms\n");
            return EXIT_FAILURE;
        }
        std::printf("[AEC PlaybackRefRing] 6.0s burst-TTS horizon + 2-consumer broadcast PASS (max_diff=%.6f)\n", max_diff);
    }

    // 6. Test Live Streaming Online GCC-PHAT Auto-Delay Lock over 280 ms Bluetooth speaker (NO cancel_offline!)
    {
        auto ref = make_speech_like(kSr * 5, kSr, 777, 132.0f);
        auto mic = apply_room_echo(ref, 4480); // 280 ms Bluetooth bulk delay + 51 ms room tail!

        AecConfig cfg;
        cfg.sample_rate  = kSr;
        cfg.tail_ms      = 160;
        cfg.delay_ms     = 0;
        cfg.auto_delay   = true;
        cfg.max_delay_ms = 1000;
        AcousticEchoCanceller aec(cfg);

        std::vector<float> out;
        out.reserve(mic.size());
        const auto t0 = std::chrono::steady_clock::now();
        // Stream 80 ms (1280-sample) chunks just like Wyoming Wake / /v1/realtime!
        for (size_t off = 0; off < mic.size(); off += 1280) {
            const size_t n = std::min<size_t>(1280, mic.size() - off);
            auto chunk = aec.process(
                std::span<const float>(mic.data() + off, n),
                std::span<const float>(ref.data() + off, n));
            out.insert(out.end(), chunk.begin(), chunk.end());
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const auto st = aec.stats();
        // Steady-state ERLE after online lock (seconds [2.5 .. 5.0])
        const double e_in  = energy(mic, kSr * 5 / 2, out.size());
        const double e_out = energy(out, kSr * 5 / 2, out.size());
        const double ss_erle = 10.0 * std::log10(e_in / std::max(e_out, 1e-12));
        std::printf("[AEC Live Streaming Auto-Delay 280ms BT] locked=%d updates=%d delay=%.1f ms conf=%.3f steady_ERLE=%.2f dB in %.2f ms (%.1fx RT)\n",
                    st.delay_locked ? 1 : 0, st.delay_updates, st.detected_delay_ms, st.delay_confidence,
                    ss_erle, ms, 5000.0 / std::max(ms, 0.01));
        if (!st.delay_locked || std::fabs(st.detected_delay_ms - 264.0) > 20.0 || ss_erle < 15.0) {
            std::fprintf(stderr, "FAIL: streaming auto-delay failed (locked=%d delay=%.1fms ss_erle=%.2fdB)\n",
                         st.delay_locked ? 1 : 0, st.detected_delay_ms, ss_erle);
            return EXIT_FAILURE;
        }
    }

    // 7. Test PlaybackRefRing kCursorAuto late-joiner mid-reply alignment & new-burst snap
    {
        PlaybackRefRing ring;
        std::vector<float> burst1(24000 * 4);
        for (size_t i = 0; i < burst1.size(); ++i) burst1[i] = static_cast<float>(i) / static_cast<float>(burst1.size());
        ring.push_audio(burst1, 24000, 10000); // ends at 14000 ms
        // Late joiner connects at t=11500 ms (1.5 s into reply -> ~24000 samples @ 16 kHz -> value ~ 0.375!)
        uint64_t late_cur = PlaybackRefRing::kCursorAuto;
        std::vector<float> late_ref;
        ring.read_reference(late_cur, 1280, 11500, late_ref);
        if (std::fabs(late_ref[0] - 0.375f) > 0.02f) {
            std::fprintf(stderr, "FAIL: PlaybackRefRing kCursorAuto late-joiner misaligned (got %.4f expected ~0.375)\n", late_ref[0]);
            return EXIT_FAILURE;
        }
        // New burst after >3s silence (t=20000 ms) snaps idle wake cursor cleanly to sample 0 of new burst!
        std::vector<float> burst2(24000 * 2, -0.42f);
        ring.push_audio(burst2, 24000, 20000);
        uint64_t idle_cur = 0;
        std::vector<float> new_ref;
        ring.read_reference(idle_cur, 1280, 20050, new_ref);
        if (std::fabs(new_ref[0] - (-0.42f)) > 0.01f) {
            std::fprintf(stderr, "FAIL: PlaybackRefRing idle cursor did not snap to new burst (got %.4f)\n", new_ref[0]);
            return EXIT_FAILURE;
        }
        std::printf("[AEC PlaybackRefRing] kCursorAuto late-join (%.3f) + new-burst snap (%.3f) PASS\n", late_ref[0], new_ref[0]);
    }

    // 8. Test Nonlinear Bluetooth Speaker Distortion + Per-Bin Spectral RES + Barge-In Preservation
    {
        auto ref  = make_speech_like(kSr * 5, kSr, 505, 125.0f);
        // Simulate nonlinear Bluetooth speaker clipping (tanh saturation) BEFORE room impulse response!
        std::vector<float> nl_speaker(ref.size());
        for (size_t i = 0; i < ref.size(); ++i) {
            nl_speaker[i] = 0.55f * std::tanh(2.8f * ref[i]);
        }
        auto echo = apply_room_echo(nl_speaker, 1920); // 120 ms BT lag
        auto near = make_speech_like(kSr * 5, kSr, 888, 225.0f);
        for (size_t i = 0; i < near.size(); ++i) {
            if (i < static_cast<size_t>(kSr * 3) || i >= static_cast<size_t>(kSr * 4)) near[i] = 0.0f;
        }
        std::vector<float> mic(ref.size());
        for (size_t i = 0; i < mic.size(); ++i) mic[i] = echo[i] + near[i];

        AecConfig cfg_lin;
        cfg_lin.sample_rate = kSr; cfg_lin.tail_ms = 160; cfg_lin.auto_delay = true; cfg_lin.post_filter = false;
        AcousticEchoCanceller aec_lin(cfg_lin);
        auto out_lin = aec_lin.cancel_offline(mic, ref, kSr);

        AecConfig cfg_res = cfg_lin;
        cfg_res.post_filter = true;
        AcousticEchoCanceller aec_res(cfg_res);
        AecStats st_res{};
        auto out_res = aec_res.cancel_offline(mic, ref, kSr, &st_res);

        // Echo-only window [1.5s .. 2.9s]
        const double erle_lin = 10.0 * std::log10(energy(mic, kSr * 3 / 2, kSr * 29 / 10) / std::max(energy(out_lin, kSr * 3 / 2, kSr * 29 / 10), 1e-12));
        const double erle_res = 10.0 * std::log10(energy(mic, kSr * 3 / 2, kSr * 29 / 10) / std::max(energy(out_res, kSr * 3 / 2, kSr * 29 / 10), 1e-12));
        // Double-talk barge-in preservation [3.0s .. 4.0s]
        const double corr_barge = correlation(out_res, near, kSr * 3, kSr * 4);
        std::printf("[AEC Nonlinear BT + Spectral RES] lin_ERLE=%.2f dB -> RES_ERLE=%.2f dB (+%.2f dB) | barge_corr=%.3f | recent_ERLE=%.2f dB\n",
                    erle_lin, erle_res, erle_res - erle_lin, corr_barge, st_res.erle_recent_db);
        if (erle_res < erle_lin + 3.0 || corr_barge < 0.85) {
            std::fprintf(stderr, "FAIL: Spectral RES underperformed (lin=%.2f res=%.2f corr=%.3f)\n", erle_lin, erle_res, corr_barge);
            return EXIT_FAILURE;
        }
    }

    // 9. Test Online Streaming Bluetooth Delay Jump Re-Lock (160 ms -> 360 ms speaker switch!)
    {
        auto ref = make_speech_like(kSr * 9, kSr, 313, 140.0f);
        auto echo1 = apply_room_echo(ref, 2560); // 160 ms
        auto echo2 = apply_room_echo(ref, 5760); // 360 ms
        std::vector<float> mic(ref.size());
        for (size_t i = 0; i < mic.size(); ++i) {
            mic[i] = (i < static_cast<size_t>(kSr * 4)) ? echo1[i] : echo2[i];
        }
        AecConfig cfg;
        cfg.sample_rate = kSr; cfg.tail_ms = 160; cfg.delay_ms = 0; cfg.auto_delay = true; cfg.max_delay_ms = 1000;
        AcousticEchoCanceller aec(cfg);
        std::vector<float> out;
        out.reserve(mic.size());
        for (size_t off = 0; off < mic.size(); off += 1280) {
            const size_t n = std::min<size_t>(1280, mic.size() - off);
            auto c = aec.process(std::span<const float>(mic.data() + off, n), std::span<const float>(ref.data() + off, n));
            out.insert(out.end(), c.begin(), c.end());
        }
        const auto st = aec.stats();
        const double post_erle = 10.0 * std::log10(energy(mic, kSr * 7, out.size()) / std::max(energy(out, kSr * 7, out.size()), 1e-12));
        std::printf("[AEC Streaming Delay Jump 160ms->360ms] updates=%d final_delay=%.1f ms post_switch_ERLE=%.2f dB\n",
                    st.delay_updates, st.detected_delay_ms, post_erle);
        if (st.delay_updates < 2 || std::fabs(st.detected_delay_ms - 344.0) > 20.0 || post_erle < 12.0) {
            std::fprintf(stderr, "FAIL: streaming AEC failed to re-lock on delay jump (updates=%d delay=%.1f post_erle=%.2f)\n",
                         st.delay_updates, st.detected_delay_ms, post_erle);
            return EXIT_FAILURE;
        }
    }

    // 10. Test PlaybackRefRing live loopback mode (silence gating + drift-proof re-anchor + fallback)
    {
        PlaybackRefRing ring(16000 * 4);
        std::vector<float> zeros(320, 0.0f);
        ring.push_live_reference(zeros, 16000, 1000);
        if (!ring.is_live_connected(1020) || ring.is_playing(1020)) {
            std::fprintf(stderr, "FAIL: live loopback digital silence must keep is_playing=false\n");
            return EXIT_FAILURE;
        }
        // Push audible host YouTube chunks (20 ms each for 2.0 s)
        std::vector<float> audible(320);
        for (int blk = 0; blk < 100; ++blk) {
            for (int i = 0; i < 320; ++i) audible[static_cast<size_t>(i)] = 0.25f * std::sin(0.1f * static_cast<float>(blk * 320 + i));
            ring.push_live_reference(audible, 16000, 1020 + blk * 20);
        }
        const int64_t t_now = 1020 + 99 * 20;
        if (!ring.is_playing(t_now) || !ring.is_live_active(t_now)) {
            std::fprintf(stderr, "FAIL: live loopback audible playback must set is_playing=true\n");
            return EXIT_FAILURE;
        }
        // Moderate 0.9 s STT/TCP stall lag (14400 samples) stays sample-accurate WITHOUT snapping!
        uint64_t stall_cur = ring.total_live_samples() - 14400;
        std::vector<float> stall_ref;
        ring.read_reference(stall_cur, 1280, t_now, stall_ref);
        if (stall_cur != ring.total_live_samples() - 14400 + 1280) {
            std::fprintf(stderr, "FAIL: live loopback snapped too early during 0.9s burst stall\n");
            return EXIT_FAILURE;
        }
        // Simulate severe clock-drift lag (cursor >1.5s behind write head -> snaps cleanly near live!)
        uint64_t drifted_cur = 100;
        std::vector<float> ref_chunk;
        ring.read_reference(drifted_cur, 1280, t_now, ref_chunk);
        const uint64_t total_w = ring.total_live_samples();
        if (drifted_cur < total_w - 2048 || drifted_cur > total_w) {
            std::fprintf(stderr, "FAIL: live loopback cursor failed drift re-anchor (cur=%llu total=%llu)\n",
                         static_cast<unsigned long long>(drifted_cur),
                         static_cast<unsigned long long>(total_w));
            return EXIT_FAILURE;
        }
        // After silence resumes for > 1600 ms -> is_playing must turn false and idle drift re-anchors silently!
        for (int blk = 0; blk < 90; ++blk) {
            ring.push_live_reference(zeros, 16000, t_now + 20 + blk * 20);
        }
        const int64_t t_quiet = t_now + 20 + 89 * 20;
        if (!ring.is_live_connected(t_quiet) || ring.is_playing(t_quiet, 1200)) {
            std::fprintf(stderr, "FAIL: live loopback did not return to idle after silence\n");
            return EXIT_FAILURE;
        }
        uint64_t quiet_lag_cur = ring.total_live_samples() - 8000;
        std::vector<float> qref;
        ring.read_reference(quiet_lag_cur, 320, t_quiet, qref);
        if (quiet_lag_cur < ring.total_live_samples() - 2048) {
            std::fprintf(stderr, "FAIL: live loopback did not softly re-anchor during silent idle\n");
            return EXIT_FAILURE;
        }
        std::printf("[AEC Live Loopback Ring] silence gate + 0.9s burst safety + drift/idle re-anchor PASS\n");
    }

    // 11. Test HostLoopbackCapture spec parsing & raw file capture -> PlaybackRefRing
    {
        std::string mode, target;
        if (!HostLoopbackCapture::parse_spec("auto", mode, target) || mode != "auto") {
            std::fprintf(stderr, "FAIL: parse_spec('auto') failed\n");
            return EXIT_FAILURE;
        }
        if (!HostLoopbackCapture::parse_spec("pulse:bluez_output.test.monitor", mode, target) ||
            mode != "pulse" || target != "bluez_output.test.monitor") {
            std::fprintf(stderr, "FAIL: parse_spec('pulse:...') failed\n");
            return EXIT_FAILURE;
        }
        if (!HostLoopbackCapture::parse_spec("pw:my-sink", mode, target) || mode != "pw" || target != "my-sink") {
            std::fprintf(stderr, "FAIL: parse_spec('pw:...') failed\n");
            return EXIT_FAILURE;
        }
        if (HostLoopbackCapture::parse_spec("bogus:invalid", mode, target)) {
            std::fprintf(stderr, "FAIL: parse_spec should reject invalid spec\n");
            return EXIT_FAILURE;
        }

        const auto tmp_path = std::filesystem::temp_directory_path() / "llama_voice_test_loopback.pcm";
        {
            std::vector<int16_t> tone(1600);
            for (size_t i = 0; i < tone.size(); ++i) {
                tone[i] = static_cast<int16_t>(std::lround(10000.0 * std::sin(2.0 * kPi * 440.0 * static_cast<double>(i) / 16000.0)));
            }
            std::ofstream out(tmp_path, std::ios::binary);
            out.write(reinterpret_cast<const char *>(tone.data()), static_cast<std::streamsize>(tone.size() * sizeof(int16_t)));
        }

        PlaybackRefRing ring;
        HostLoopbackCapture cap;
        std::string err;
        std::atomic<int64_t> fake_now{5000};
        const bool ok = cap.start(
            std::string("file:") + tmp_path.string(),
            [&](std::span<const int16_t> pcm, uint32_t sr) {
                const int64_t ts = fake_now.fetch_add(20) + 20;
                ring.push_live_reference_pcm16(pcm, sr, ts);
            },
            [&]() { ring.mark_live_disconnected(); },
            &err);
        if (!ok) {
            std::fprintf(stderr, "FAIL: HostLoopbackCapture::start(file) failed: %s\n", err.c_str());
            std::error_code ec;
            std::filesystem::remove(tmp_path, ec);
            return EXIT_FAILURE;
        }
        for (int wait_i = 0; wait_i < 60 && ring.total_live_samples() < 1600; ++wait_i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        const auto st = cap.stats();
        const int64_t check_now = fake_now.load();
        const bool playing = ring.is_playing(check_now);
        cap.stop();
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        if (ring.total_live_samples() < 1600 || st.samples_read < 1600 || !playing) {
            std::fprintf(stderr, "FAIL: HostLoopbackCapture read too few samples (%llu / %llu, is_playing=%d)\n",
                         static_cast<unsigned long long>(st.samples_read),
                         static_cast<unsigned long long>(ring.total_live_samples()),
                         playing ? 1 : 0);
            return EXIT_FAILURE;
        }
        std::printf("[AEC HostLoopbackCapture] file capture (%llu samples, rms=%.1f dBFS) PASS\n",
                    static_cast<unsigned long long>(st.samples_read), ring.live_rms_db());
    }

    // 12. Test Bluetooth A2DP 280 ms & 380 ms delay with nonlinear saturation + >3.6 kHz phase scrambling
    {
        for (const int delay_ms : {280, 380}) {
            const int delay_samp = (delay_ms * kSr) / 1000;
            auto ref = make_speech_like(kSr * 6, kSr, 700 + delay_ms, 130.0f);
            // Simulate Bluetooth A2DP speaker: nonlinear saturation + alternating-sample HF phase distortion
            std::vector<float> bt(ref.size());
            for (size_t i = 0; i < ref.size(); ++i) {
                const float nl = 0.55f * std::tanh(2.5f * ref[i]);
                // Add uncorrelated >4 kHz SBC-like quantization/phase hiss
                const float hf = ((i & 1u) ? 0.04f : -0.04f) * std::sin(static_cast<float>(i) * 0.37f);
                bt[i] = nl + hf;
            }
            auto echo = apply_room_echo(bt, delay_samp);
            AecConfig cfg;
            cfg.sample_rate  = kSr;
            cfg.tail_ms      = 160;
            cfg.delay_ms     = 0;
            cfg.auto_delay   = true;
            cfg.max_delay_ms = 1000;
            cfg.post_filter  = true;
            AcousticEchoCanceller aec(cfg);
            std::vector<float> out;
            out.reserve(echo.size());
            for (size_t off = 0; off < echo.size(); off += 1280) {
                const size_t n = std::min<size_t>(1280, echo.size() - off);
                auto c = aec.process(std::span<const float>(echo.data() + off, n),
                                     std::span<const float>(ref.data() + off, n));
                out.insert(out.end(), c.begin(), c.end());
            }
            const auto st = aec.stats();
            const double erle = 10.0 * std::log10(
                energy(echo, kSr * 3, out.size()) / std::max(energy(out, kSr * 3, out.size()), 1e-12));
            const double expected_ms = static_cast<double>(delay_ms - 16);
            std::printf("[AEC BT A2DP %dms] locked=%d updates=%d detected=%.1f ms conf=%.2f ERLE=%.2f dB\n",
                        delay_ms, st.delay_locked ? 1 : 0, st.delay_updates, st.detected_delay_ms, st.delay_confidence, erle);
            if (!st.delay_locked || std::fabs(st.detected_delay_ms - expected_ms) > 24.0 || erle < 12.0) {
                std::fprintf(stderr, "FAIL: BT A2DP %dms delay lock failed (locked=%d det=%.1f expected=%.1f erle=%.2f)\n",
                             delay_ms, st.delay_locked ? 1 : 0, st.detected_delay_ms, expected_ms, erle);
                return EXIT_FAILURE;
            }
        }
    }

    // 13. Test INC-065 false 0 ms initial lock recovery under RES (--aec-res):
    // First 1.2 s has a spurious 0 ms correlation forcing an initial 0 ms lock, then 6.0 s has real 280 ms BT echo.
    // Linear ERLE monitor MUST unlock from 0 ms and re-lock onto ~264 ms instead of freezing at 0 ms / ~0.6 dB ERLE.
    {
        auto ref = make_speech_like(kSr * 8, kSr, 919, 135.0f);
        auto echo0   = apply_room_echo(ref, 0);
        auto echo280 = apply_room_echo(ref, (280 * kSr) / 1000);
        std::vector<float> mic(ref.size());
        for (size_t i = 0; i < mic.size(); ++i) {
            mic[i] = (i < static_cast<size_t>(kSr * 12 / 10)) ? echo0[i] : echo280[i];
        }
        AecConfig cfg;
        cfg.sample_rate  = kSr;
        cfg.tail_ms      = 160;
        cfg.delay_ms     = 0;
        cfg.auto_delay   = true;
        cfg.max_delay_ms = 1000;
        cfg.post_filter  = true;
        AcousticEchoCanceller aec(cfg);
        std::vector<float> out;
        out.reserve(mic.size());
        for (size_t off = 0; off < mic.size(); off += 1280) {
            const size_t n = std::min<size_t>(1280, mic.size() - off);
            auto c = aec.process(std::span<const float>(mic.data() + off, n),
                                 std::span<const float>(ref.data() + off, n));
            out.insert(out.end(), c.begin(), c.end());
        }
        const auto st = aec.stats();
        const double post_erle = 10.0 * std::log10(
            energy(mic, kSr * 6, out.size()) / std::max(energy(out, kSr * 6, out.size()), 1e-12));
        std::printf("[AEC 0ms->280ms RES Recovery] locked=%d updates=%d detected=%.1f ms post_ERLE=%.2f dB\n",
                    st.delay_locked ? 1 : 0, st.delay_updates, st.detected_delay_ms, post_erle);
        if (!st.delay_locked || st.delay_updates < 2 || std::fabs(st.detected_delay_ms - 264.0) > 24.0 || post_erle < 12.0) {
            std::fprintf(stderr, "FAIL: AEC stayed stuck after 0ms lock (locked=%d updates=%d det=%.1f erle=%.2f)\n",
                         st.delay_locked ? 1 : 0, st.delay_updates, st.detected_delay_ms, post_erle);
            return EXIT_FAILURE;
        }
    }

    // 14. Test Phase-Scrambled Envelope-Only Bulk Delay Estimation (240 ms Bluetooth codec phase destruction):
    // Modulates an aperiodic speech-like word-burst envelope onto an independent broadband noise carrier
    // delayed by 240 ms so fine waveform GCC-PHAT has ~0 phase coherence, proving Stage-2 log-RMS envelope
    // NCC still locks accurately.
    {
        const size_t n_tot = static_cast<size_t>(kSr * 3);
        const int true_lag = (240 * kSr) / 1000; // 3840 samples
        std::vector<float> ref(n_tot, 0.0f);
        std::vector<float> mic(n_tot, 0.0f);
        uint32_t s1 = 444u, s2 = 999u, s_env = 12345u;
        auto rng = [](uint32_t & st) -> float {
            st = st * 1664525u + 1013904223u;
            return static_cast<float>(static_cast<int32_t>(st) >> 8) * (1.0f / 8388608.0f);
        };
        // Aperiodic word/pause amplitude envelope (varying 80..320 ms bursts + silences like real speech)
        std::vector<float> word_env(n_tot, 0.02f);
        size_t pos = 800;
        while (pos < n_tot) {
            const size_t burst = 1280u + (static_cast<size_t>(std::fabs(rng(s_env)) * 3200.0f));
            const size_t pause = 960u  + (static_cast<size_t>(std::fabs(rng(s_env)) * 2800.0f));
            const float  amp   = 0.20f + 0.30f * std::fabs(rng(s_env));
            for (size_t i = pos; i < std::min(n_tot, pos + burst); ++i) {
                word_env[i] = amp;
            }
            pos += burst + pause;
        }
        for (size_t i = 0; i < n_tot; ++i) {
            ref[i] = word_env[i] * rng(s1);
            const float e_del = (static_cast<int>(i) >= true_lag) ? word_env[i - static_cast<size_t>(true_lag)] : 0.02f;
            mic[i] = e_del * rng(s2); // completely uncorrelated waveform phase!
        }
        float conf = 0.0f;
        const int est = AcousticEchoCanceller::estimate_delay_samples(mic, ref, (1000 * kSr) / 1000, &conf);
        const int diff = std::abs(est - true_lag);
        std::printf("[AEC Envelope NCC Phase-Scrambled 240ms] true=%d est=%d diff=%d conf=%.2f\n",
                    true_lag, est, diff, conf);
        if (conf < 0.35f || diff > 384) {
            std::fprintf(stderr, "FAIL: phase-scrambled envelope NCC missed 240ms delay (est=%d true=%d conf=%.2f)\n",
                         est, true_lag, conf);
            return EXIT_FAILURE;
        }
    }

    std::printf("PASS: test_aec\n");
    return EXIT_SUCCESS;
}
