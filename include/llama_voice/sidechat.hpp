#pragma once

#include <memory>
#include <string>
#include <vector>

namespace llama_voice {

struct SidechatAgent {
    std::string              name    = "Assistant";
    std::vector<std::string> aliases = {"hey assistant", "assistant"};
    std::string              role    = "local smart home voice assistant";
};

struct SidechatTurn {
    std::string speaker;          // Speaker label/name (empty = unknown / agent)
    std::string text;             // Spoken text of the turn
    bool        is_agent = false; // True when spoken by the assistant itself
};

struct SidechatResult {
    std::string decision = "respond"; // "respond", "wait", or "ignore"
    float       respond  = 1.0f;
    float       open     = 0.0f;
    float       direct   = 1.0f;
    float       unclear  = 0.0f;
    double      total_ms = 0.0;
};

// Pure C++20 / ggml-cpu Two-Tower Sidechat chatter-gate (ModernBERT/ettin-32m + cross-attn).
// Zero Python, zero ONNX Runtime, 0 VRAM; caches agent context once at startup.
class SidechatModel {
public:
    SidechatModel();
    ~SidechatModel();

    SidechatModel(const SidechatModel &) = delete;
    SidechatModel & operator=(const SidechatModel &) = delete;
    SidechatModel(SidechatModel &&) noexcept;
    SidechatModel & operator=(SidechatModel &&) noexcept;

    bool load(const std::string & gguf_path, int cpu_threads = 4, std::string * err = nullptr);
    void unload();
    bool is_loaded() const noexcept;

    // Pre-encode & cache the static agent card context (0-turn conversation start).
    void set_agent(const SidechatAgent & agent);

    // Evaluate a single spoken transcript line against the cached agent context (0-turn).
    SidechatResult evaluate(const std::string & text, const std::string & speaker = "Speaker 1") const;

    // Multi-turn conversational evaluation matching sidechat-tt-0.1 exact two-tower format.
    // Automatically caches Context Tower K/V/pool keyed on rendered history so repeated calls
    // against the same conversation state run in ~10-12 ms on CPU with 0 VRAM.
    SidechatResult evaluate(
        const std::string &               text,
        const std::string &               speaker,
        const std::vector<SidechatTurn> & history,
        int                               over_agent = -1) const;

    // Check if an utterance should be dropped under conservative thresholds.
    // Returns {kept_text_or_empty, human_readable_log_note}.
    std::pair<std::string, std::string> gate_transcript(
        const std::string & text,
        float               drop_below = 0.15f,
        float               open_below = 0.15f) const;

    std::pair<std::string, std::string> gate_transcript(
        const std::string &               text,
        float                             drop_below,
        float                             open_below,
        const std::vector<SidechatTurn> & history,
        const std::string &               speaker    = "Speaker 1",
        int                               over_agent = -1) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llama_voice
