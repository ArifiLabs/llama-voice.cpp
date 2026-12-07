#include "llama_voice/agc.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace llama_voice::dsp {

namespace {

inline float db_to_lin(float db) noexcept {
    return std::pow(10.0f, db * 0.05f);
}

inline float lin_to_db(float lin) noexcept {
    return 20.0f * std::log10(std::max(lin, 1e-7f));
}

inline float soft_limit(float x, float knee) noexcept {
    const float ax = std::fabs(x);
    if (ax <= knee) return x;
    const float headroom = std::max(0.02f, 0.98f - knee);
    const float excess   = (ax - knee) / headroom;
    const float limited  = knee + headroom * std::tanh(excess);
    return (x >= 0.0f) ? limited : -limited;
}

} // namespace

SpeechGatedAgc::SpeechGatedAgc(AgcConfig cfg) {
    set_config(cfg);
}

void SpeechGatedAgc::set_config(AgcConfig cfg) {
    cfg_             = cfg;
    cfg_.sample_rate = std::max(8000, cfg_.sample_rate);
    cfg_.min_gain_db = std::clamp(cfg_.min_gain_db, -18.0f, 0.0f);
    cfg_.max_gain_db = std::clamp(cfg_.max_gain_db, 0.0f, 24.0f);
    cfg_.limiter_knee = std::clamp(cfg_.limiter_knee, 0.70f, 0.95f);

    frame_samples_   = std::max<size_t>(80, static_cast<size_t>(cfg_.sample_rate / 100)); // 10 ms
    const float f_ms = (1000.0f * static_cast<float>(frame_samples_)) / static_cast<float>(cfg_.sample_rate);
    hold_frames_max_ = std::max(1, static_cast<int>(std::lround(cfg_.hold_ms / f_ms)));
    min_gain_lin_    = db_to_lin(cfg_.min_gain_db);
    max_gain_lin_    = db_to_lin(cfg_.max_gain_db);

    alpha_attack_    = 1.0f - std::exp(-f_ms / std::max(1.0f, cfg_.attack_ms));
    alpha_fast_atk_  = 1.0f - std::exp(-f_ms / std::max(1.0f, cfg_.fast_attack_ms));
    alpha_release_   = 1.0f - std::exp(-f_ms / std::max(10.0f, cfg_.release_ms));

    reset();
}

void SpeechGatedAgc::reset() {
    hold_left_       = 0;
    target_gain_db_  = 0.0f;
    current_gain_db_ = 0.0f;
    current_gain_    = 1.0f;
    noise_floor_db_  = -60.0f;
    last_rms_db_     = -96.0f;
    speech_active_   = false;
}

AgcStats SpeechGatedAgc::stats() const noexcept {
    AgcStats st;
    st.current_gain_db = current_gain_db_;
    st.noise_floor_db  = noise_floor_db_;
    st.last_rms_db     = last_rms_db_;
    st.speech_active   = speech_active_;
    return st;
}

void SpeechGatedAgc::process_frame_inplace(float * data, size_t n) noexcept {
    if (n == 0) return;

    double sum_sq = 0.0;
    float  peak   = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float v = data[i];
        sum_sq += static_cast<double>(v) * static_cast<double>(v);
        const float av = std::fabs(v);
        if (av > peak) peak = av;
    }
    const float rms    = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(n)));
    const float rms_db = lin_to_db(rms);
    last_rms_db_       = rms_db;

    // Adaptive denoised noise floor tracker: fast fall, very slow rise capped well below speech.
    if (rms_db < noise_floor_db_) {
        noise_floor_db_ = 0.85f * noise_floor_db_ + 0.15f * std::max(rms_db, -72.0f);
    } else if (rms_db < cfg_.max_noise_floor_db) {
        noise_floor_db_ = std::min(cfg_.max_noise_floor_db, 0.998f * noise_floor_db_ + 0.002f * rms_db);
    }

    const bool frame_speech =
        (rms_db >= cfg_.min_speech_db) &&
        (rms_db >= noise_floor_db_ + cfg_.speech_margin_db);

    if (frame_speech) {
        speech_active_ = true;
        hold_left_     = hold_frames_max_;
        float desired_db = std::clamp(cfg_.target_rms_db - rms_db, cfg_.min_gain_db, cfg_.max_gain_db);
        // Prevent peak overshoot before soft limiter if a sharp transient hits
        if (peak > 1e-5f) {
            const float peak_cap_db = lin_to_db(cfg_.limiter_knee / peak);
            if (desired_db > peak_cap_db) {
                desired_db = std::max(cfg_.min_gain_db, peak_cap_db);
            }
        }
        target_gain_db_ = std::clamp(desired_db, cfg_.min_gain_db, cfg_.max_gain_db);
    } else if (hold_left_ > 0) {
        // Hold gain steady across short inter-syllable consonant gaps (do NOT chase the dip upward!).
        --hold_left_;
        speech_active_ = true;
    } else {
        speech_active_  = false;
        target_gain_db_ = 0.0f; // Smoothly relax back to unity (0 dB); NEVER boost room silence!
    }

    // Perceptually smooth exponential dB-domain gain envelope
    const float prev_db = current_gain_db_;
    float next_db = prev_db;
    if (target_gain_db_ < prev_db) {
        const float alpha = frame_speech ? alpha_fast_atk_ : alpha_release_;
        next_db = prev_db + alpha * (target_gain_db_ - prev_db);
    } else if (target_gain_db_ > prev_db) {
        next_db = prev_db + alpha_attack_ * (target_gain_db_ - prev_db);
    }
    next_db = std::clamp(next_db, cfg_.min_gain_db, cfg_.max_gain_db);
    current_gain_db_ = next_db;

    const float prev_g = current_gain_;
    const float next_g = std::clamp(db_to_lin(next_db), min_gain_lin_, max_gain_lin_);

    // Linearly ramp gain across samples in this 10 ms frame for click-free continuity + soft-knee limiter.
    const float dg = (next_g - prev_g) / static_cast<float>(n);
    float g = prev_g;
    const float knee = cfg_.limiter_knee;
    for (size_t i = 0; i < n; ++i) {
        g += dg;
        data[i] = soft_limit(data[i] * g, knee);
    }
    current_gain_ = next_g;
}

void SpeechGatedAgc::process_inplace(std::span<float> samples) noexcept {
    size_t off = 0;
    while (off < samples.size()) {
        const size_t step = std::min(frame_samples_, samples.size() - off);
        process_frame_inplace(samples.data() + off, step);
        off += step;
    }
}

void SpeechGatedAgc::process(std::span<const float> in, std::span<float> out) noexcept {
    const size_t n = std::min(in.size(), out.size());
    if (n == 0) return;
    if (in.data() != out.data()) {
        std::memcpy(out.data(), in.data(), n * sizeof(float));
    }
    process_inplace(out.first(n));
}

} // namespace llama_voice::dsp
