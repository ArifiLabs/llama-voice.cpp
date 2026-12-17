#include "llama_voice/dereverb.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using llama_voice::dsp::DereverbConfig;
using llama_voice::dsp::DereverbStats;
using llama_voice::dsp::OnlineDereverberator;

namespace {

constexpr float kPi = 3.14159265358979323846f;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

// Synthesize speech-like harmonic bursts (syllables) with crisp gaps to measure late-tail decay!
std::vector<float> make_speech_bursts(int sr, float dur_s) {
    const size_t n = static_cast<size_t>(sr * dur_s);
    std::vector<float> x(n, 0.0f);
    // Active 240 ms syllable bursts every 700 ms (leaving 460 ms clean silence gaps for tail measurement)
    const int period = static_cast<int>(0.70f * sr);
    const int burst  = static_cast<int>(0.24f * sr);
    for (size_t i = 0; i < n; ++i) {
        const int pos = static_cast<int>(i) % period;
        if (pos < burst) {
            const float t   = static_cast<float>(i) / static_cast<float>(sr);
            const float env = std::sin(kPi * static_cast<float>(pos) / static_cast<float>(burst));
            const float f0  = 145.0f + 35.0f * std::sin(2.0f * kPi * 1.3f * t);
            float s = 0.0f;
            s += 0.45f * std::sin(2.0f * kPi * f0 * t);
            s += 0.30f * std::sin(2.0f * kPi * 2.0f * f0 * t + 0.4f);
            s += 0.18f * std::sin(2.0f * kPi * 3.0f * f0 * t + 1.1f);
            s += 0.10f * std::sin(2.0f * kPi * 5.0f * f0 * t + 2.0f);
            x[i] = 0.35f * env * s;
        }
    }
    return x;
}

// Deterministic synthetic Room Impulse Response (direct delta + exponential diffuse reverb with given RT60)
std::vector<float> make_room_rir(int sr, float rt60_s, float drr_db = -3.0f) {
    const int len = std::min(sr, static_cast<int>(rt60_s * static_cast<float>(sr) * 1.1f));
    std::vector<float> h(static_cast<size_t>(len), 0.0f);
    h[0] = 1.0f; // Direct sound
    // Deterministic LCG diffuse reflections starting at 28 ms (past early reflection window)
    const int start_late = static_cast<int>(0.028f * sr);
    uint32_t rng = 0x13579BDFu;
    double late_e = 0.0;
    for (int i = start_late; i < len; ++i) {
        rng = rng * 1664525u + 1013904223u;
        const float u = static_cast<float>(static_cast<int32_t>(rng)) / 2147483648.0f;
        const float t = static_cast<float>(i) / static_cast<float>(sr);
        const float decay = std::exp(-6.907755f * t / rt60_s);
        h[static_cast<size_t>(i)] = u * decay;
        late_e += static_cast<double>(h[static_cast<size_t>(i)]) * static_cast<double>(h[static_cast<size_t>(i)]);
    }
    // Scale late tail to match requested Direct-to-Reverberant Ratio (drr_db)
    const double target_late_e = std::pow(10.0, -static_cast<double>(drr_db) / 10.0);
    const float sc = static_cast<float>(std::sqrt(target_late_e / std::max(late_e, 1e-12)));
    for (int i = start_late; i < len; ++i) h[static_cast<size_t>(i)] *= sc;
    return h;
}

std::vector<float> convolve_same(const std::vector<float> & x, const std::vector<float> & h) {
    std::vector<float> y(x.size(), 0.0f);
    const size_t n = x.size();
    const size_t m = h.size();
    for (size_t i = 0; i < n; ++i) {
        const size_t kmax = std::min(m, i + 1);
        double acc = 0.0;
        for (size_t k = 0; k < kmax; ++k) {
            acc += static_cast<double>(x[i - k]) * static_cast<double>(h[k]);
        }
        y[i] = static_cast<float>(acc);
    }
    return y;
}

double correlation(const std::vector<float> & a, const std::vector<float> & b, size_t start = 0) {
    const size_t n = std::min(a.size(), b.size());
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (size_t i = start; i < n; ++i) {
        ab += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        aa += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        bb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return ab / std::sqrt(std::max(aa * bb, 1e-18));
}

// Measure late-reverb tail energy in the quiet gap [burst + 40 ms .. period - 40 ms] across bursts after settle
double gap_tail_energy(const std::vector<float> & sig, int sr, float skip_s) {
    const int period = static_cast<int>(0.70f * sr);
    const int gap_a  = static_cast<int>(0.28f * sr);
    const int gap_b  = static_cast<int>(0.64f * sr);
    const size_t start = static_cast<size_t>(skip_s * sr);
    double e = 0.0;
    size_t cnt = 0;
    for (size_t i = start; i < sig.size(); ++i) {
        const int pos = static_cast<int>(i) % period;
        if (pos >= gap_a && pos < gap_b) {
            e += static_cast<double>(sig[i]) * static_cast<double>(sig[i]);
            ++cnt;
        }
    }
    return e / std::max<size_t>(cnt, 1u);
}

} // namespace

int main() {
    constexpr int kSr = 16000;
    const auto dry = make_speech_bursts(kSr, 5.0f);

    // 1. Dry speech preservation: zero reverb -> must keep speech clean & high correlation!
    {
        DereverbConfig cfg;
        cfg.sample_rate = kSr;
        OnlineDereverberator dr(cfg);
        DereverbStats st{};
        auto out = dr.process_offline(dry, &st);
        CHECK(out.size() == dry.size(), "offline size must match input");
        const double corr = correlation(dry, out, 0);
        const double rt = st.audio_s / std::max(st.total_ms / 1000.0, 1e-6);
        std::printf("[TEST 1] Dry speech preservation: corr=%.4f, speed=%.1fx RT (%.2f ms for %.1fs)\n",
                    corr, rt, st.total_ms, st.audio_s);
        CHECK(corr >= 0.96, "dry speech must stay intact (corr >= 0.96)");
        CHECK(rt >= 80.0, "dereverberator must exceed 80x RT on CPU");
    }

    // 2. Heavy reverberant room (RT60 = 0.70 s, DRR = -3 dB): must suppress late tail & improve dry correlation!
    {
        const auto rir = make_room_rir(kSr, 0.70f, -3.0f);
        const auto rev = convolve_same(dry, rir);

        DereverbConfig cfg;
        cfg.sample_rate      = kSr;
        cfg.estimated_rt60_s = 0.65f;
        cfg.strength         = 0.90f;
        cfg.late_suppress    = 0.55f;
        OnlineDereverberator dr(cfg);
        DereverbStats st{};
        auto clean = dr.process_offline(rev, &st);

        const double tail_before = gap_tail_energy(rev, kSr, 1.4f);
        const double tail_after  = gap_tail_energy(clean, kSr, 1.4f);
        const double tail_drop_db = 10.0 * std::log10(std::max(tail_before, 1e-15) / std::max(tail_after, 1e-15));
        const double corr_before = correlation(dry, rev, static_cast<size_t>(1.4f * kSr));
        const double corr_after  = correlation(dry, clean, static_cast<size_t>(1.4f * kSr));
        std::printf("[TEST 2] RT60=0.70s far-field room: late-tail drop=%.2f dB, dry_corr %.4f -> %.4f (%.2f ms)\n",
                    tail_drop_db, corr_before, corr_after, st.total_ms);
        CHECK(tail_drop_db >= 6.0, "must suppress late reverb tail by >= 6.0 dB");
        CHECK(corr_after > corr_before + 0.04, "dereverberation must meaningfully improve dry speech correlation");
    }

    // 3. Streaming chunk-by-chunk parity (20 ms = 320-sample Wyoming chunks) vs single-call streaming
    {
        const auto rir = make_room_rir(kSr, 0.55f, 0.0f);
        const auto rev = convolve_same(dry, rir);

        DereverbConfig cfg;
        cfg.sample_rate = kSr;
        OnlineDereverberator dr_batch(cfg);
        auto out_batch = dr_batch.process(rev);

        OnlineDereverberator dr_stream(cfg);
        std::vector<float> out_stream;
        for (size_t off = 0; off < rev.size(); off += 320) {
            const size_t n = std::min<size_t>(320, rev.size() - off);
            auto y = dr_stream.process(std::span<const float>(rev.data() + off, n));
            out_stream.insert(out_stream.end(), y.begin(), y.end());
        }
        CHECK(out_batch.size() == out_stream.size(), "streaming vs batch output length must match");
        float max_diff = 0.0f;
        for (size_t i = 0; i < out_batch.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(out_batch[i] - out_stream[i]));
        }
        std::printf("[TEST 3] Streaming 20ms chunk parity: max_abs_diff=%.2e (%zu samples)\n",
                    max_diff, out_stream.size());
        CHECK(max_diff < 1e-5f, "20ms streaming chunks must match single-pass output bit-closely");
    }

    // 4. 24/7 idle silence + sudden loud speech stability (zero P_f divergence / zero blowup!)
    {
        DereverbConfig cfg;
        cfg.sample_rate = kSr;
        OnlineDereverberator dr(cfg);
        std::vector<float> sil(static_cast<size_t>(kSr * 20), 0.0f); // 20 seconds of pure silence
        auto s_out = dr.process(sil);
        float max_sil = 0.0f;
        for (float v : s_out) max_sil = std::max(max_sil, std::fabs(v));
        auto sp_out = dr.process(dry);
        float max_sp = 0.0f;
        for (float v : sp_out) max_sp = std::max(max_sp, std::fabs(v));
        std::printf("[TEST 4] 20s pure silence -> sudden speech stability: max_sil=%.2e, max_sp=%.4f\n",
                    max_sil, max_sp);
        CHECK(max_sil < 1e-6f, "silence output must stay silent");
        CHECK(max_sp > 0.05f && max_sp < 2.0f, "post-silence speech must stay bounded and healthy");
    }

    // 5. Strength = 0.0 bypass identity check
    {
        DereverbConfig cfg;
        cfg.sample_rate = kSr;
        cfg.strength    = 0.0f;
        OnlineDereverberator dr(cfg);
        auto out = dr.process_offline(dry);
        const double corr = correlation(dry, out, 0);
        std::printf("[TEST 5] Bypass (strength=0.0): corr=%.6f\n", corr);
        CHECK(corr > 0.9999, "strength=0.0 must be WOLA identity");
    }

    // 6. Long-duration active speech stability (25 seconds continuous speech -> zero RLS P-matrix NaN blowup!)
    {
        std::vector<float> long_sp;
        long_sp.reserve(dry.size() * 10);
        for (int rep = 0; rep < 10; ++rep) {
            long_sp.insert(long_sp.end(), dry.begin(), dry.end());
        }
        DereverbConfig cfg;
        cfg.sample_rate = kSr;
        OnlineDereverberator dr(cfg);
        DereverbStats st{};
        auto out = dr.process_offline(long_sp, &st);
        CHECK(out.size() == long_sp.size(), "25s output size mismatch");
        bool all_finite = true;
        for (float v : out) {
            if (!std::isfinite(v)) { all_finite = false; break; }
        }
        CHECK(all_finite, "25s dereverb output must remain 100% finite (zero RLS NaN blowup)");
        // Verify final 2.5 s tail still carries healthy speech energy and correlation (not collapsed to 0!)
        const size_t tail_off = long_sp.size() - dry.size();
        std::vector<float> tail_ref(long_sp.begin() + static_cast<ptrdiff_t>(tail_off), long_sp.end());
        std::vector<float> tail_out(out.begin() + static_cast<ptrdiff_t>(tail_off), out.end());
        const double tail_corr = correlation(tail_ref, tail_out, 0);
        double tail_rms = 0.0;
        for (float v : tail_out) tail_rms += static_cast<double>(v) * v;
        tail_rms = std::sqrt(tail_rms / static_cast<double>(tail_out.size()));
        std::printf("[TEST 6] 25s active speech stability: finite=%d, tail_rms=%.4f, tail_corr=%.4f, avg_gain=%.2f dB\n",
                    all_finite ? 1 : 0, tail_rms, tail_corr, st.avg_gain_db);
        CHECK(tail_rms > 0.02, "25s active speech tail must never collapse to silence");
        CHECK(tail_corr > 0.85, "25s dry active speech tail must preserve high correlation");
        CHECK(st.avg_gain_db > -4.5, "dry active speech must not suffer heavy gain attenuation");
    }

    std::printf("ALL 6 test_dereverb CHECKS PASSED!\n");
    return 0;
}
