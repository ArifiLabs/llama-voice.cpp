#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string>
#include <vector>

namespace llama_voice {

// Zero-VRAM acoustic prosody & speaking-rate analyzer (< 0.5 ms per utterance).
// Extracts live vocal cues (RMS loudness, syllable rate, fundamental pitch F0,
// pitch variance, and vocal energy/urgency tier) so upstream LLMs can adapt tone,
// brevity, and thinking depth via X-Voice-Prosody headers or system context.
struct ProsodyFeatures {
    float       duration_s       = 0.0f;
    float       active_rms_db    = -60.0f;
    float       pitch_hz_mean    = 0.0f;
    float       pitch_hz_std     = 0.0f;
    float       syllables_per_s  = 0.0f;
    std::string pace             = "normal"; // "slow", "normal", "fast"
    std::string energy           = "normal"; // "quiet", "normal", "energetic"
    std::string mood_hint        = "calm";   // "calm", "engaged", "urgent"

    std::string header_value() const {
        char buf[192];
        std::snprintf(buf, sizeof(buf),
                      "pace=%s;sps=%.1f;rms_db=%.1f;f0_hz=%.0f;f0_std=%.0f;energy=%s;tone=%s",
                      pace.c_str(), syllables_per_s, active_rms_db,
                      pitch_hz_mean, pitch_hz_std, energy.c_str(), mood_hint.c_str());
        return std::string(buf);
    }

    std::string system_hint(const std::string & speaker_name = "") const {
        std::string s = "[Voice context: ";
        if (!speaker_name.empty()) {
            s += "speaker=" + speaker_name + ", ";
        }
        s += "pace=" + pace + ", energy=" + energy + ", tone=" + mood_hint + "]";
        return s;
    }
};

class ProsodyAnalyzer {
public:
    static ProsodyFeatures analyze(std::span<const float> pcm, uint32_t sample_rate = 16000) {
        ProsodyFeatures out;
        if (pcm.empty() || sample_rate < 8000) return out;

        out.duration_s = static_cast<float>(pcm.size()) / static_cast<float>(sample_rate);

        // 1. 20 ms frame RMS envelope for active loudness & syllable-nucleus peak counting
        const size_t hop = static_cast<size_t>(sample_rate / 50u); // 20 ms
        const size_t n_frames = pcm.size() / hop;
        if (n_frames < 3) return out;

        std::vector<float> env(n_frames, 0.0f);
        double active_sum2 = 0.0;
        size_t active_n    = 0;
        float  max_env     = 0.0f;
        for (size_t f = 0; f < n_frames; ++f) {
            double s2 = 0.0;
            const float * p = pcm.data() + f * hop;
            for (size_t i = 0; i < hop; ++i) s2 += static_cast<double>(p[i]) * static_cast<double>(p[i]);
            const float r = static_cast<float>(std::sqrt(s2 / static_cast<double>(hop)));
            env[f] = r;
            if (r > max_env) max_env = r;
            if (r > 0.012f) {
                active_sum2 += s2;
                active_n    += hop;
            }
        }
        const float active_rms = (active_n > 0)
            ? static_cast<float>(std::sqrt(active_sum2 / static_cast<double>(active_n)))
            : 1e-6f;
        out.active_rms_db = 20.0f * std::log10(std::max(active_rms, 1e-6f));

        // Smooth 3-tap envelope & count syllable peaks separated by >= 120 ms (6 frames)
        const float peak_thr = std::max(0.015f, max_env * 0.22f);
        int peaks = 0;
        int last_peak = -10;
        for (size_t f = 1; f + 1 < n_frames; ++f) {
            const float sm = 0.25f * env[f - 1] + 0.50f * env[f] + 0.25f * env[f + 1];
            const float sl = 0.25f * (f >= 2 ? env[f - 2] : env[f - 1]) + 0.50f * env[f - 1] + 0.25f * env[f];
            const float sr = 0.25f * env[f] + 0.50f * env[f + 1] + 0.25f * (f + 2 < n_frames ? env[f + 2] : env[f + 1]);
            if (sm >= peak_thr && sm >= sl && sm > sr && static_cast<int>(f) - last_peak >= 6) {
                ++peaks;
                last_peak = static_cast<int>(f);
            }
        }
        const float active_dur_s = std::max(0.25f, static_cast<float>(active_n) / static_cast<float>(sample_rate));
        out.syllables_per_s = static_cast<float>(peaks) / active_dur_s;

        // 2. Fast autocorrelation pitch F0 estimation (75 Hz - 380 Hz) on voiced frames
        const size_t min_lag = static_cast<size_t>(sample_rate / 380u);
        const size_t max_lag = static_cast<size_t>(sample_rate / 75u);
        const size_t win_len = max_lag * 2u;
        std::vector<float> f0s;
        if (pcm.size() >= win_len) {
            const size_t step = std::max<size_t>(hop * 2u, 1u); // 40 ms stride
            for (size_t pos = 0; pos + win_len <= pcm.size(); pos += step) {
                const float * x = pcm.data() + pos;
                double e0 = 0.0;
                for (size_t i = 0; i < max_lag; ++i) e0 += static_cast<double>(x[i]) * static_cast<double>(x[i]);
                if (e0 < 0.0005 * static_cast<double>(max_lag)) continue;
                double best_r = 0.0;
                size_t best_lag = 0;
                for (size_t lag = min_lag; lag <= max_lag; ++lag) {
                    double dot = 0.0, e1 = 0.0;
                    for (size_t i = 0; i < max_lag; ++i) {
                        dot += static_cast<double>(x[i]) * static_cast<double>(x[i + lag]);
                        e1  += static_cast<double>(x[i + lag]) * static_cast<double>(x[i + lag]);
                    }
                    const double denom = std::sqrt(e0 * e1) + 1e-12;
                    const double r = dot / denom;
                    if (r > best_r) {
                        best_r = r;
                        best_lag = lag;
                    }
                }
                if (best_r > 0.55 && best_lag > 0) {
                    f0s.push_back(static_cast<float>(sample_rate) / static_cast<float>(best_lag));
                }
            }
        }
        if (!f0s.empty()) {
            double sum = 0.0;
            for (float v : f0s) sum += v;
            const float mean = static_cast<float>(sum / static_cast<double>(f0s.size()));
            double vsum = 0.0;
            for (float v : f0s) { const double d = v - mean; vsum += d * d; }
            out.pitch_hz_mean = mean;
            out.pitch_hz_std  = static_cast<float>(std::sqrt(vsum / static_cast<double>(f0s.size())));
        }

        // 3. Classify human-readable pace, energy, and vocal urgency cues
        if (out.syllables_per_s >= 4.8f) out.pace = "fast";
        else if (out.syllables_per_s <= 2.4f) out.pace = "slow";
        else out.pace = "normal";

        if (out.active_rms_db >= -16.0f) out.energy = "energetic";
        else if (out.active_rms_db <= -30.0f) out.energy = "quiet";
        else out.energy = "normal";

        if ((out.pace == "fast" && out.energy == "energetic") || out.pitch_hz_std >= 48.0f) {
            out.mood_hint = "urgent";
        } else if (out.energy == "energetic" || out.pitch_hz_std >= 28.0f) {
            out.mood_hint = "engaged";
        } else {
            out.mood_hint = "calm";
        }
        return out;
    }
};

} // namespace llama_voice
