#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace llama_voice {

// Pure C++20/SIMD native Silero VAD v5 (16 kHz, 512-sample / 32 ms window, 0 VRAM, < 0.15 ms/chunk).
// Thread-safety: load() once, then create lightweight per-session State instances via make_state()
// so multiple concurrent /v1/realtime WebSocket or Wyoming streams share one read-only weight set!
class SileroVadModel {
public:
    static constexpr int kSampleRate     = 16000;
    static constexpr int kWindowSamples  = 512;
    static constexpr int kContextSamples = 64;
    static constexpr int kHiddenSize     = 128;

    struct State {
        std::array<float, kContextSamples> context{};
        std::array<float, kHiddenSize>     h{};
        std::array<float, kHiddenSize>     c{};

        void reset() noexcept {
            context.fill(0.0f);
            h.fill(0.0f);
            c.fill(0.0f);
        }
    };

    SileroVadModel();
    ~SileroVadModel();

    SileroVadModel(const SileroVadModel &) = delete;
    SileroVadModel & operator=(const SileroVadModel &) = delete;
    SileroVadModel(SileroVadModel &&) noexcept;
    SileroVadModel & operator=(SileroVadModel &&) noexcept;

    bool load(const std::string & gguf_path, std::string * err = nullptr);
    void unload();
    bool is_loaded() const noexcept;

    State make_state() const noexcept { return State{}; }

    // Evaluate one 512-sample (32 ms) 16 kHz float32 chunk in [-1, 1], updating `state` in place.
    // Returns speech probability in [0.0, 1.0].
    float process_chunk(std::span<const float> chunk_512, State & state) const;

    // Convenience: evaluate arbitrary-length 16 kHz audio stream into per-32ms probabilities.
    std::vector<float> process_stream(std::span<const float> audio_16k, State & state) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llama_voice
