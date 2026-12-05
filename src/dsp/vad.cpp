#include "llama_voice/vad.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace llama_voice::dsp {

std::vector<float> resample_sinc(std::span<const float> in, uint32_t src_rate, uint32_t dst_rate, int half_taps) {
    if (in.empty() || src_rate == 0 || dst_rate == 0) return {};
    if (src_rate == dst_rate) return std::vector<float>(in.begin(), in.end());

    const double ratio  = static_cast<double>(src_rate) / static_cast<double>(dst_rate);
    const size_t n_out  = static_cast<size_t>(std::llround(static_cast<double>(in.size()) / ratio));
    const double cutoff = std::min(1.0, static_cast<double>(dst_rate) / static_cast<double>(src_rate)) * 0.95;
    const double pi     = std::numbers::pi_v<double>;

    std::vector<float> out(n_out, 0.0f);
    const int64_t n_in = static_cast<int64_t>(in.size());

    for (size_t i = 0; i < n_out; ++i) {
        const double center = static_cast<double>(i) * ratio;
        const int64_t k0    = static_cast<int64_t>(std::floor(center)) - half_taps + 1;
        const int64_t k1    = static_cast<int64_t>(std::floor(center)) + half_taps;
        double acc = 0.0;
        double wsum = 0.0;
        for (int64_t k = k0; k <= k1; ++k) {
            if (k < 0 || k >= n_in) continue;
            const double dx = center - static_cast<double>(k);
            const double u  = dx / static_cast<double>(half_taps);
            if (std::fabs(u) >= 1.0) continue;
            // Hann-windowed sinc
            const double win  = 0.5 * (1.0 + std::cos(pi * u));
            const double arg  = pi * cutoff * dx;
            const double sinc = (std::fabs(arg) < 1e-12) ? 1.0 : (std::sin(arg) / arg);
            const double w    = win * sinc * cutoff;
            acc  += static_cast<double>(in[static_cast<size_t>(k)]) * w;
            wsum += w;
        }
        out[i] = (wsum > 1e-12) ? static_cast<float>(acc / wsum) : 0.0f;
    }
    return out;
}

VoiceActivityDetector::VoiceActivityDetector(VadConfig cfg) : cfg_(cfg) {
    reset();
}

void VoiceActivityDetector::reset() noexcept {
    noise_floor_db_ = -60.0f;
    in_speech_      = false;
    speech_run_     = 0;
    silence_run_    = 0;
}

bool VoiceActivityDetector::process_frame(std::span<const float> frame) noexcept {
    if (frame.empty()) return in_speech_;

    double sq = 0.0;
    size_t zc = 0;
    float prev = frame[0];
    for (size_t i = 0; i < frame.size(); ++i) {
        const float v = frame[i];
        sq += static_cast<double>(v) * static_cast<double>(v);
        if ((v >= 0.0f) != (prev >= 0.0f)) ++zc;
        prev = v;
    }
    const double rms = std::sqrt(sq / static_cast<double>(frame.size()));
    const float  db  = static_cast<float>(20.0 * std::log10(rms + 1e-10));
    const float  zcr = static_cast<float>(zc) / static_cast<float>(frame.size());

    // Speech typically has moderate ZCR (< 0.45) and energy above both absolute and adaptive floor
    const float thresh = std::max(cfg_.energy_thresh_dbfs, noise_floor_db_ + cfg_.noise_floor_margin);
    const bool voiced  = (db > thresh) && (zcr < 0.45f);

    if (!voiced) {
        // Slowly adapt noise floor downward/upward during non-speech
        noise_floor_db_ = 0.95f * noise_floor_db_ + 0.05f * std::clamp(db, -75.0f, -30.0f);
    }

    if (voiced) {
        ++speech_run_;
        silence_run_ = 0;
        if (!in_speech_ && speech_run_ >= cfg_.min_speech_frames) {
            in_speech_ = true;
        }
    } else {
        ++silence_run_;
        speech_run_ = 0;
        if (in_speech_ && silence_run_ >= cfg_.min_silence_frames) {
            in_speech_ = false;
        }
    }
    return in_speech_;
}

std::vector<VadSegment> VoiceActivityDetector::detect_segments(std::span<const float> audio) {
    reset();
    std::vector<VadSegment> segs;
    const size_t flen = frame_samples();
    if (flen == 0 || audio.size() < flen) return segs;

    bool active = false;
    size_t start_s = 0;
    const size_t n_frames = audio.size() / flen;
    for (size_t f = 0; f < n_frames; ++f) {
        const bool now = process_frame(audio.subspan(f * flen, flen));
        if (now && !active) {
            // Backtrack by min_speech_frames + 2 frames margin for crisp word onsets
            const size_t back = (cfg_.min_speech_frames + 2) * flen;
            start_s = (f * flen > back) ? (f * flen - back) : 0;
            active  = true;
        } else if (!now && active) {
            segs.push_back({start_s, (f + 1) * flen});
            active = false;
        }
    }
    if (active) {
        segs.push_back({start_s, audio.size()});
    }
    return segs;
}

} // namespace llama_voice::dsp
