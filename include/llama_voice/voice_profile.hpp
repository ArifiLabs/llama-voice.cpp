#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace llama_voice {

// Optional per-voice expressiveness calibration. Zero/negative fields inherit engine defaults,
// so existing voices (such as theatrical Joker) remain 100% unchanged unless explicitly calibrated.
struct VoiceExpressivenessConfig {
    float steady_pos_temp     = 0.0f; // <= 0 inherits global steady (3.5)
    float balanced_pos_temp   = 0.0f; // <= 0 inherits voice default (5.0)
    float expressive_pos_temp = 0.0f; // <= 0 inherits global expressive (5.6 / 6.2)
    float expressive_speed_min = 0.0f; // <= 0 inherits global clamp (0.80)
    float expressive_speed_max = 0.0f; // <= 0 inherits global clamp (1.25)
    bool  has_override() const noexcept {
        return steady_pos_temp > 0.0f || balanced_pos_temp > 0.0f ||
               expressive_pos_temp > 0.0f || expressive_speed_min > 0.0f ||
               expressive_speed_max > 0.0f;
    }
};

// Voice-agnostic reference speaker prompt (codec codes [8, n_frames] + prepared transcript).
// Supports Reverb preset .json files and compact binary .voice files (plus optional .expr.json sidecar).
struct VoiceProfile {
    std::string               name;
    std::string               transcript;
    std::string               language      = "en";
    int                       n_codebooks   = 8;
    int                       n_frames      = 0;
    int                       speech_frames = 0; // <= 0 means use n_frames
    std::vector<int32_t>      codes;             // row-major [n_codebooks * n_frames]
    VoiceExpressivenessConfig expr_cfg;

    int pace_frames() const noexcept {
        if (speech_frames <= 0) return n_frames;
        return speech_frames < n_frames ? speech_frames : n_frames;
    }

    bool load_json(const std::string & path, std::string * err = nullptr);
    bool load_binary(const std::string & path, std::string * err = nullptr);
    bool save_binary(const std::string & path, std::string * err = nullptr) const;
    bool load_auto(const std::string & path, std::string * err = nullptr);
    bool load_expr_sidecar(const std::string & voice_path);
};

} // namespace llama_voice
