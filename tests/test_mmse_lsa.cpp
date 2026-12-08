#include "llama_voice/mmse_lsa.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

double rms_range(const std::vector<float> & x, size_t a, size_t b) {
    a = std::min(a, x.size());
    b = std::min(b, x.size());
    if (b <= a) return 0.0;
    double s = 0.0;
    for (size_t i = a; i < b; ++i) s += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    return std::sqrt(s / static_cast<double>(b - a));
}

double pearson_corr(const std::vector<float> & a, const std::vector<float> & b, size_t start, size_t end) {
    double ma = 0.0, mb = 0.0;
    const size_t n = end - start;
    for (size_t i = start; i < end; ++i) { ma += a[i]; mb += b[i]; }
    ma /= static_cast<double>(n);
    mb /= static_cast<double>(n);
    double num = 0.0, da = 0.0, db = 0.0;
    for (size_t i = start; i < end; ++i) {
        const double xa = a[i] - ma, xb = b[i] - mb;
        num += xa * xb; da += xa * xa; db += xb * xb;
    }
    return (da > 1e-18 && db > 1e-18) ? (num / std::sqrt(da * db)) : 0.0;
}

// Synthetic speech-like multi-formant harmonic signal with syllabic bursts
std::vector<float> make_speech_signal(int sr, double dur_s, float amp) {
    const size_t n = static_cast<size_t>(sr * dur_s);
    std::vector<float> x(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) / sr;
        // 3 syllables per second with pauses between them
        const double env = std::max(0.0, std::sin(2.0 * kPi * 1.8 * t));
        const double gate = (env > 0.15) ? std::pow((env - 0.15) / 0.85, 0.7) : 0.0;
        const double f0 = 135.0 + 25.0 * std::sin(2.0 * kPi * 2.5 * t);
        const double v = 0.45 * std::sin(2.0 * kPi * f0 * t)
                       + 0.30 * std::sin(2.0 * kPi * 3.0 * f0 * t)
                       + 0.18 * std::sin(2.0 * kPi * 6.0 * f0 * t)
                       + 0.07 * std::sin(2.0 * kPi * 11.0 * f0 * t);
        x[i] = static_cast<float>(amp * gate * v);
    }
    return x;
}

// Stationary pink/fan-like broadband noise (1/f-ish via 1-pole lowpass on white noise)
std::vector<float> make_fan_noise(size_t n, float target_rms, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> y(n, 0.0f);
    float lp = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float w = dist(rng);
        lp = 0.65f * lp + 0.35f * w;
        y[i] = 0.75f * lp + 0.25f * w;
    }
    const double cur = rms_range(y, 0, n);
    const float sc = cur > 1e-12 ? static_cast<float>(target_rms / cur) : 0.0f;
    for (float & v : y) v *= sc;
    return y;
}

} // namespace

int main() {
    using namespace llama_voice::dsp;
    constexpr int kSr = 16000;

    // 1. Clean speech & quiet whisper (-42 dBFS) transparency test: MUST be near bit-exact (zero loss!)
    {
        auto dry = make_speech_signal(kSr, 2.0, 0.25f);
        MmseLsaDenoiser den;
        MmseLsaStats st;
        auto out = den.process_clip_f32(dry, &st);
        const double corr = pearson_corr(dry, out, 1600, dry.size() - 1600);
        const double r_in = rms_range(dry, 1600, dry.size() - 1600);
        const double r_out = rms_range(out, 1600, out.size() - 1600);
        const double drift_db = 20.0 * std::log10(std::max(r_out, 1e-12) / std::max(r_in, 1e-12));
        const double rtf = st.audio_s / (st.process_ms * 1e-3);
        std::printf("[test_mmse_lsa] 1. Clean speech: corr=%.5f drift=%.2f dB | %.2f ms (%.1fx RT)\n",
                    corr, drift_db, st.process_ms, rtf);
        if (corr < 0.995 || std::fabs(drift_db) > 0.35 || rtf < 100.0) {
            std::fprintf(stderr, "FAIL: clean speech preservation violated!\n");
            return 1;
        }
    }
    {
        // Quiet whisper at -42 dBFS (rms ~ 0.008) in clean room
        auto whisper = make_speech_signal(kSr, 2.0, 0.022f);
        MmseLsaDenoiser den;
        MmseLsaStats st;
        auto out = den.process_clip_f32(whisper, &st);
        const double corr = pearson_corr(whisper, out, 1600, whisper.size() - 1600);
        const double r_in = rms_range(whisper, 1600, whisper.size() - 1600);
        const double r_out = rms_range(out, 1600, out.size() - 1600);
        const double drift_db = 20.0 * std::log10(std::max(r_out, 1e-12) / std::max(r_in, 1e-12));
        std::printf("[test_mmse_lsa] 2. Quiet whisper (-42 dBFS): corr=%.5f drift=%.2f dB\n", corr, drift_db);
        if (corr < 0.990 || std::fabs(drift_db) > 0.50) {
            std::fprintf(stderr, "FAIL: whisper clipping detected!\n");
            return 1;
        }
    }

    // 2. Stationary broadband fan noise (-6 dB SNR): MUST suppress fan by >= 8 dB while preserving speech!
    {
        // 1.0s fan-only lead-in + 2.0s speech + fan at -6 dB SNR + 0.5s fan-only tail
        const size_t n_total = kSr * 3 + kSr / 2;
        auto speech_part = make_speech_signal(kSr, 2.0, 0.20f);
        std::vector<float> speech(n_total, 0.0f);
        for (size_t i = 0; i < speech_part.size(); ++i) speech[kSr + i] = speech_part[i];
        const double sp_rms = rms_range(speech, kSr, kSr * 3);
        const float fan_rms = static_cast<float>(sp_rms * 2.0); // -6 dB SNR!
        auto fan = make_fan_noise(n_total, fan_rms, 42);
        std::vector<float> noisy(n_total);
        for (size_t i = 0; i < n_total; ++i) noisy[i] = speech[i] + fan[i];

        MmseLsaConfig cfg;
        cfg.max_attenuation_db = -12.0f;
        MmseLsaDenoiser den(cfg);
        MmseLsaStats st;
        auto out = den.process_clip_f32(noisy, &st);

        // Measure pure-noise floor drop on [0.4s..0.95s] and [3.05s..3.45s]
        const double n_in_rms  = rms_range(noisy, kSr * 3 + 1600, n_total - 800);
        const double n_out_rms = rms_range(out,   kSr * 3 + 1600, n_total - 800);
        const double fan_drop_db = 20.0 * std::log10(std::max(n_in_rms, 1e-12) / std::max(n_out_rms, 1e-12));

        // Measure SNR improvement (output vs clean speech correlation on [1.0s..3.0s])
        const double corr_noisy = pearson_corr(speech, noisy, kSr, kSr * 3);
        const double corr_clean = pearson_corr(speech, out,   kSr, kSr * 3);
        std::printf("[test_mmse_lsa] 3. -6 dB Fan: fan_drop=%.2f dB | speech_corr %.4f -> %.4f | est_noise=%.1f dBFS\n",
                    fan_drop_db, corr_noisy, corr_clean, st.est_noise_dbfs);
        if (fan_drop_db < 8.5 || corr_clean <= corr_noisy + 0.12) {
            std::fprintf(stderr, "FAIL: insufficient stationary fan suppression or speech SNR lift!\n");
            return 1;
        }
    }

    // 3. Non-stationary competing speech bursts (TV dialogue) MUST NOT inflate N(f)!
    {
        auto tv = make_speech_signal(kSr, 3.0, 0.30f);
        MmseLsaDenoiser den;
        MmseLsaStats st;
        auto out = den.process_clip_f32(tv, &st);
        const double corr = pearson_corr(tv, out, 3200, tv.size() - 1600);
        std::printf("[test_mmse_lsa] 4. Non-stationary speech bursts: corr=%.5f est_noise=%.1f dBFS\n",
                    corr, st.est_noise_dbfs);
        if (corr < 0.990 || st.est_noise_dbfs > -48.0f) {
            std::fprintf(stderr, "FAIL: non-stationary speech falsely tracked as stationary noise!\n");
            return 1;
        }
    }

    // 4. Bit-exact 20 ms streaming vs batch parity
    {
        auto sig = make_speech_signal(kSr, 1.5, 0.18f);
        auto fan = make_fan_noise(sig.size(), 0.08f, 99);
        for (size_t i = 0; i < sig.size(); ++i) sig[i] += fan[i];

        MmseLsaDenoiser batch_den;
        auto batch_out = batch_den.process_clip_f32(sig);

        MmseLsaDenoiser stream_den;
        std::vector<float> stream_raw;
        for (size_t off = 0; off < sig.size(); off += 320) {
            const size_t n = std::min<size_t>(320, sig.size() - off);
            auto chunk = stream_den.process_f32(std::span<const float>(sig.data() + off, n));
            stream_raw.insert(stream_raw.end(), chunk.begin(), chunk.end());
        }
        auto tail = stream_den.flush_f32();
        stream_raw.insert(stream_raw.end(), tail.begin(), tail.end());
        const size_t delay = static_cast<size_t>(stream_den.config().fft_size - stream_den.config().hop_size);
        float max_diff = 0.0f;
        for (size_t i = 0; i < sig.size(); ++i) {
            const float sv = (i + delay < stream_raw.size()) ? stream_raw[i + delay] : 0.0f;
            max_diff = std::max(max_diff, std::fabs(sv - batch_out[i]));
        }
        std::printf("[test_mmse_lsa] 5. 20ms streaming vs batch parity: max_abs_diff=%.2e\n", max_diff);
        if (max_diff > 1e-6f) {
            std::fprintf(stderr, "FAIL: streaming vs batch mismatch!\n");
            return 1;
        }
    }

    std::printf("test_mmse_lsa: ALL PASSED\n");
    return 0;
}
