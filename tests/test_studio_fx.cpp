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

    // 3. High-shelf de-harshing attenuates 8 kHz metallic buzz while keeping 1 kHz voice band intact.
    {
        std::vector<float> hi(kN);
        for (size_t i = 0; i < kN; ++i) {
            hi[i] = 0.4f * std::sin(2.0f * std::numbers::pi_v<float> * 8000.0f * static_cast<float>(i) / kFs);
        }
        const float before = rms(hi, kN / 4);
        StudioFxChain fx;
        fx.process_inplace(hi);
        const float after = rms(hi, kN / 4);
        const float db = 20.0f * std::log10((after + 1e-9f) / (before + 1e-9f));
        if (db > -0.7f || db < -2.6f) {
            std::fprintf(stderr, "FAIL: 8kHz de-harsh shelf out of range (%.2f dB)\n", db);
            return EXIT_FAILURE;
        }
    }

    // 4. Raised-cosine edge fades eliminate hard splice steps while preserving interior signal.
    {
        std::vector<float> seg(kN, 0.5f);
        StudioFxChain::apply_edge_fades(seg, kFs, 6.0f, 8.0f);
        if (std::fabs(seg.front()) > 0.01f || std::fabs(seg.back()) > 0.01f ||
            std::fabs(seg[kN / 2] - 0.5f) > 1e-5f) {
            std::fprintf(stderr, "FAIL: edge fades invalid (first=%.5f mid=%.5f last=%.5f)\n",
                         seg.front(), seg[kN / 2], seg.back());
            return EXIT_FAILURE;
        }
    }

    // 5. Speech RMS leveling lifts quiet Kokoro-like audio (~0.05 RMS) smoothly without exceeding headroom.
    {
        std::vector<float> quiet(kN);
        for (size_t i = 0; i < kN; ++i) {
            quiet[i] = 0.07f * std::sin(2.0f * std::numbers::pi_v<float> * 440.0f * static_cast<float>(i) / kFs);
        }
        const float before = rms(quiet);
        const float gain = StudioFxChain::level_speech_rms(quiet, 0.12f, 7.5f, -3.0f, 0.88f);
        const float after = rms(quiet);
        float pk = 0.0f;
        for (float v : quiet) pk = std::max(pk, std::fabs(v));
        if (gain < 1.8f || after < before * 1.8f || pk > 0.881f) {
            std::fprintf(stderr, "FAIL: speech RMS leveling invalid (gain=%.3f before=%.4f after=%.4f pk=%.4f)\n",
                         gain, before, after, pk);
            return EXIT_FAILURE;
        }
    }

    // 6. Edge silence trim strips excess neural pad silence while preserving cushions.
    {
        std::vector<float> padded(24000, 0.0f);
        for (size_t i = 7200; i < 14400; ++i) {
            padded[i] = 0.25f * std::sin(2.0f * std::numbers::pi_v<float> * 440.0f * static_cast<float>(i) / kFs);
        }
        StudioFxChain::trim_edge_silence(padded, kFs, 0.006f, 30.0f, 45.0f);
        // Original active 7200 samples + 720 lead + 1080 trail ~= 9000 samples (down from 24000)
        if (padded.size() < 8500 || padded.size() > 9600) {
            std::fprintf(stderr, "FAIL: trim_edge_silence unexpected len=%zu\n", padded.size());
            return EXIT_FAILURE;
        }
    }

    // 7. Room-air crossfade join bridges gaps without dead digital zero vacuum and overlaps cleanly when gap=0.
    {
        std::vector<float> a(2400, 0.0015f);
        std::vector<float> b(2400, 0.0015f);
        StudioFxChain::join_with_room_air(a, b, kFs, 40.0f, 25.0f);
        if (a.size() != 2400 + 960 + 2400) {
            std::fprintf(stderr, "FAIL: join_with_room_air gap len mismatch (%zu)\n", a.size());
            return EXIT_FAILURE;
        }
        // Bridge region must contain subtle non-zero room air (no dead digital vacuum)
        const float gap_rms = rms(std::vector<float>(a.begin() + 2400, a.begin() + 3360));
        if (gap_rms < 1e-4f || gap_rms > 0.005f) {
            std::fprintf(stderr, "FAIL: join_with_room_air bridge RMS out of range (%.6f)\n", gap_rms);
            return EXIT_FAILURE;
        }

        std::vector<float> c(2400, 0.2f);
        std::vector<float> d(2400, 0.2f);
        StudioFxChain::join_with_room_air(c, d, kFs, 0.0f, 30.0f);
        if (c.size() != 2400 + 2400 - 720) {
            std::fprintf(stderr, "FAIL: join_with_room_air overlap len mismatch (%zu)\n", c.size());
            return EXIT_FAILURE;
        }
    }

    // 8. Anti-boom passband flatness gate: sub-50Hz rumble attenuated >= 4 dB,
    //    120 Hz bass never boosted > +0.8 dB, and 1-4 kHz vocal clarity stays flat within +/- 0.8 dB.
    {
        auto tone_gain_db = [&](float freq_hz) {
            std::vector<float> buf(kN);
            for (size_t i = 0; i < kN; ++i) {
                buf[i] = 0.25f * std::sin(2.0f * std::numbers::pi_v<float> * freq_hz * static_cast<float>(i) / kFs);
            }
            const float before = rms(buf, kN / 2);
            StudioFxChain fx;
            fx.process_inplace(buf);
            const float after = rms(buf, kN / 2);
            return 20.0f * std::log10((after + 1e-9f) / (before + 1e-9f));
        };
        const float g50   = tone_gain_db(50.0f);
        const float g120  = tone_gain_db(120.0f);
        const float g240  = tone_gain_db(240.0f);
        const float g2500 = tone_gain_db(2500.0f);
        if (g50 > -4.0f || g120 > 0.8f || g240 > 0.2f || std::fabs(g2500) > 0.8f) {
            std::fprintf(stderr, "FAIL: anti-boom flatness violated (50Hz=%.2f 120Hz=%.2f 240Hz=%.2f 2500Hz=%.2f dB)\n",
                         g50, g120, g240, g2500);
            return EXIT_FAILURE;
        }
    }

    // 9. Speech-preserving smooth tail fade (Home Lane cinema ambiance cutoff regression):
    //    dissolves 180-200 ms room ambiance/reverb smoothly to 0 while leaving active speech 100% untouched.
    {
        // (a) Full utterance: 800 ms active speech (0.20 peak -> ~0.141 RMS) + 200 ms ambiance (0.056 peak -> ~0.040 RMS)
        const size_t n_speech = static_cast<size_t>(0.800f * kFs);
        const size_t n_amb    = static_cast<size_t>(0.200f * kFs);
        std::vector<float> buf(n_speech + n_amb);
        for (size_t i = 0; i < n_speech; ++i) {
            buf[i] = 0.20f * std::sin(2.0f * std::numbers::pi_v<float> * 320.0f * static_cast<float>(i) / kFs);
        }
        for (size_t i = 0; i < n_amb; ++i) {
            buf[n_speech + i] = 0.056f * std::sin(2.0f * std::numbers::pi_v<float> * 180.0f * static_cast<float>(i) / kFs);
        }
        const float speech_before = rms(std::vector<float>(buf.begin() + 2400, buf.begin() + n_speech - 480));
        StudioFxChain::apply_smooth_tail_fade(buf, kFs, 6.0f, 120.0f, 200.0f);
        const float speech_after  = rms(std::vector<float>(buf.begin() + 2400, buf.begin() + n_speech - 480));
        const size_t win20        = static_cast<size_t>(0.020f * kFs);
        const float last20_rms    = rms(std::vector<float>(buf.end() - static_cast<std::ptrdiff_t>(win20), buf.end()));
        if (speech_after < speech_before * 0.99f || last20_rms > 0.002f || std::fabs(buf.back()) > 0.0005f) {
            std::fprintf(stderr, "FAIL: apply_smooth_tail_fade full utterance failed (speech %.4f->%.4f last20=%.5f end=%.6f)\n",
                         speech_before, speech_after, last20_rms, std::fabs(buf.back()));
            return EXIT_FAILURE;
        }

        // (b) Standalone 200 ms Wyoming tail-hold buffer (pure room ambiance, ~0.040 RMS)
        std::vector<float> tail_hold(n_amb);
        for (size_t i = 0; i < n_amb; ++i) {
            tail_hold[i] = 0.056f * std::sin(2.0f * std::numbers::pi_v<float> * 180.0f * static_cast<float>(i) / kFs);
        }
        const float head_before = rms(std::vector<float>(tail_hold.begin(), tail_hold.begin() + static_cast<std::ptrdiff_t>(win20)));
        StudioFxChain::apply_smooth_tail_fade(tail_hold, kFs, 0.0f, 120.0f, 200.0f);
        const float head_after  = rms(std::vector<float>(tail_hold.begin(), tail_hold.begin() + static_cast<std::ptrdiff_t>(win20)));
        const float tail_last20 = rms(std::vector<float>(tail_hold.end() - static_cast<std::ptrdiff_t>(win20), tail_hold.end()));
        if (head_after < head_before * 0.90f || tail_last20 > 0.002f || std::fabs(tail_hold.back()) > 0.0005f) {
            std::fprintf(stderr, "FAIL: apply_smooth_tail_fade tail_hold failed (head %.4f->%.4f last20=%.5f end=%.6f)\n",
                         head_before, head_after, tail_last20, std::fabs(tail_hold.back()));
            return EXIT_FAILURE;
        }
    }

    // 10. Broadcast narrator preset (Atlas calmbaritone @ 48 kHz):
    //     cuts 120/260 Hz low-mid mud, adds gentle 2.6 kHz vocal clarity lift, compresses hot peaks smoothly,
    //     and preserves stateful continuity across streaming chunks.
    {
        constexpr float kFs48 = 48000.0f;
        constexpr size_t kN48 = 19200; // 400 ms
        auto narrator_tone_db = [&](float freq_hz, float amp) {
            std::vector<float> buf(kN48);
            for (size_t i = 0; i < kN48; ++i) {
                buf[i] = amp * std::sin(2.0f * std::numbers::pi_v<float> * freq_hz * static_cast<float>(i) / kFs48);
            }
            const float before = rms(buf, kN48 / 2);
            StudioFxChain fx(StudioFxConfig::broadcast_narrator(kFs48));
            fx.process_inplace(buf);
            const float after = rms(buf, kN48 / 2);
            return 20.0f * std::log10((after + 1e-9f) / (before + 1e-9f));
        };
        // Below compressor threshold (amp=0.05 -> peak -26 dB < -18 dB): verify pure EQ + +3.5 dB makeup shape
        const float g260  = narrator_tone_db(260.0f, 0.05f);
        const float g2600 = narrator_tone_db(2600.0f, 0.05f);
        // 2.6 kHz presence (+1.4 dB) must sit ~2.9 dB above 260 Hz de-mud (-1.5 dB)
        if ((g2600 - g260) < 2.2f || (g2600 - g260) > 3.6f) {
            std::fprintf(stderr, "FAIL: broadcast_narrator EQ tilt out of range (260Hz=%.2f 2600Hz=%.2f dB)\n",
                         g260, g2600);
            return EXIT_FAILURE;
        }
        // Above compressor threshold (amp=0.50 -> peak -6 dB, +12 dB over -18 dB): gain must drop >= 3.5 dB vs soft tone
        const float g_soft = narrator_tone_db(1000.0f, 0.05f);
        const float g_loud = narrator_tone_db(1000.0f, 0.50f);
        if ((g_soft - g_loud) < 3.5f || (g_soft - g_loud) > 7.5f) {
            std::fprintf(stderr, "FAIL: broadcast_narrator 2:1 compressor reduction out of range (soft=%.2f loud=%.2f dB)\n",
                         g_soft, g_loud);
            return EXIT_FAILURE;
        }
        // Streaming chunk parity: stateful process_inplace across 4 chunks matches single-pass bit-for-bit
        std::vector<float> full(kN48), chunked(kN48);
        for (size_t i = 0; i < kN48; ++i) {
            const float v = 0.25f * std::sin(2.0f * std::numbers::pi_v<float> * 180.0f * static_cast<float>(i) / kFs48)
                          + 0.12f * std::sin(2.0f * std::numbers::pi_v<float> * 2600.0f * static_cast<float>(i) / kFs48);
            full[i] = v;
            chunked[i] = v;
        }
        StudioFxChain fx_full(StudioFxConfig::broadcast_narrator(kFs48));
        fx_full.process_inplace(full);
        StudioFxChain fx_chunk(StudioFxConfig::broadcast_narrator(kFs48));
        for (size_t off = 0; off < kN48; off += kN48 / 4) {
            fx_chunk.process_inplace(std::span<float>(chunked.data() + off, kN48 / 4));
        }
        float max_diff = 0.0f;
        for (size_t i = 0; i < kN48; ++i) {
            max_diff = std::max(max_diff, std::fabs(full[i] - chunked[i]));
        }
        if (max_diff > 1e-6f) {
            std::fprintf(stderr, "FAIL: broadcast_narrator chunked parity drifted (max_diff=%g)\n", max_diff);
            return EXIT_FAILURE;
        }
    }

    std::printf("PASS: test_studio_fx (HPF + warmth + 240Hz EQ + 6.5kHz de-harsh + anti-boom flatness + broadcast narrator + tanh soft-knee + edge fades + smooth tail fade + silence trim + RMS leveling + room-air join)\n");
    return EXIT_SUCCESS;
}
