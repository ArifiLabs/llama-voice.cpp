#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace llama_voice {

// Voice-agnostic reference speaker prompt (codec codes [8, n_frames] + prepared transcript).
// Supports Reverb preset .json files and compact binary .voice files.
struct VoiceProfile {
    std::string          name;
    std::string          transcript;
    std::string          language      = "en";
    int                  n_codebooks   = 8;
    int                  n_frames      = 0;
    int                  speech_frames = 0; // <= 0 means use n_frames
    std::vector<int32_t> codes;             // row-major [n_codebooks * n_frames]

    int pace_frames() const noexcept {
        if (speech_frames <= 0) return n_frames;
        return speech_frames < n_frames ? speech_frames : n_frames;
    }

    bool load_json(const std::string & path, std::string * err = nullptr);
    bool load_binary(const std::string & path, std::string * err = nullptr);
    bool save_binary(const std::string & path, std::string * err = nullptr) const;
    bool load_auto(const std::string & path, std::string * err = nullptr);
};

} // namespace llama_voice
