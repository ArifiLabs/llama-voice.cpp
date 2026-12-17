#pragma once

#include "llama_voice/qwen3_tts.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace llama_voice {

// Native C++20/ggml engine for EdgeIn-Omni-2B (full-duplex multimodal omni model):
//   1. EdgeInAudioEncoder: RunningWhisper causal 128-bin mel + 24L Qwen3OmniMoeAudioEncoder + align MLP
//   2. EdgeInThinker:      24L Qwen3.5-2B (18 Gated DeltaNet + 6 gated GQA full-attention) with layer taps
//   3. EdgeInDuplexHeads:  2L 256-dim StateHead (6 acoustic states + backchannel/en) + calibrated DecisionHead
//   4. EdgeInTalker:       12L Qwen3 Talker + read_head + 2L 5-group parallel ResidualPredictor
//   5. CodecStream:        Shared Qwen3TtsDecoder12Hz::StreamState (zero-recompute 12.5 Hz -> 24 kHz)
//
// Zero Python, zero PyTorch, zero CUDA required: runs natively on Vulkan (AMD/Intel/NVIDIA) and CPU.

struct EdgeInLoadOptions {
    bool   use_vulkan     = true;
    int    gpu_device     = 0;
    int    cpu_threads    = 6;
    int    max_seq_len    = 2048; // KV capacity for Thinker's 6 full-attention layers (18 GDN layers are O(1))
    void * shared_backend = nullptr;
    void * shared_allocr  = nullptr;
};

struct EdgeInStateReading {
    // Softmax over 6 acoustic states:
    //   0=silence, 1=speaking, 2=end_of_turn, 3=backchannel, 4=interrupt, 5=noise_echo
    float probs[6]         = {0, 0, 0, 0, 0, 0};
    float backchannel_prob = 0.0f; // sigmoid aux head 0
    float english_prob     = 0.0f; // sigmoid aux head 1
    int   top_state        = 0;
    double encode_ms       = 0.0;
    double llm8_ms         = 0.0;
    double head_ms         = 0.0;

    static const char * state_name(int idx) noexcept {
        static constexpr const char * kNames[6] = {
            "silence", "speaking", "end_of_turn", "backchannel", "interrupt", "noise_echo"
        };
        return (idx >= 0 && idx < 6) ? kNames[idx] : "unknown";
    }
};

struct EdgeInDecisionResult {
    // At rest (playing=false):  probs = [answer, listen, ignore]
    // During playback (true):   probs = [yield, continue, ignore]
    float       probs[3] = {0, 0, 0};
    std::string action; // "answer"|"listen"|"ignore" or "yield"|"continue"|"ignore"
    double      head_ms = 0.0;
};

struct EdgeInGenOptions {
    int         max_new_tokens    = 128;
    float       temperature       = 0.0f; // 0 = greedy
    int         top_k             = 40;
    uint32_t    seed              = 42;
    bool        synthesize_speech     = false; // If true, streams Thinker [0,16,24] taps -> Talker -> 24 kHz PCM
    bool        normalize_spoken_text = true;  // Expand English digits/symbols ("21" -> "twenty-one") before Talker so bilingual ZH/EN Talker never reads digits in Mandarin
    int         talker_max_frames     = 300;   // 300 @ 12.5 Hz = 24 s max
    int         stream_chunk_f    = 4;     // Stateful CodecStream emit granularity (1=80ms, 4=320ms)
    std::string system_prompt;             // Empty => default concise voice assistant prompt
};

struct EdgeInGenResult {
    std::string        text;
    std::vector<int32_t> token_ids;
    std::vector<float> audio;             // 24 kHz mono float32 PCM (when synthesize_speech=true)
    uint32_t           sample_rate = 24000;
    int                n_audio_frames = 0;
    double             audio_enc_ms   = 0.0;
    double             prefill_ms     = 0.0;
    double             decode_ms      = 0.0;
    double             talker_ms      = 0.0;
    double             rp_ms          = 0.0;
    double             codec_ms       = 0.0;
    double             ttfa_ms        = 0.0;
    double             total_ms       = 0.0;
};

class EdgeInOmniModel {
public:
    EdgeInOmniModel();
    ~EdgeInOmniModel();
    EdgeInOmniModel(const EdgeInOmniModel &) = delete;
    EdgeInOmniModel & operator=(const EdgeInOmniModel &) = delete;

    // Load all 4 GGUF components (audio_path, duplex_path, decoder_path may be empty for text-only load).
    bool load(const std::string & thinker_gguf,
              const std::string & audio_gguf   = "",
              const std::string & duplex_gguf  = "",
              const std::string & decoder_gguf = "",
              EdgeInLoadOptions   opts         = {},
              std::string *       err          = nullptr);

    void unload();
    bool is_loaded() const noexcept;
    bool has_audio_encoder() const noexcept;
    bool has_duplex_heads() const noexcept;
    bool has_talker() const noexcept;
    bool has_decoder() const noexcept;
    const std::string & backend_name() const noexcept;
    size_t weight_bytes() const noexcept;

    // 1. Causal RunningWhisper 128-bin log-mel extractor (16 kHz mono PCM -> [128, n_frames] row-major).
    static std::vector<float> extract_running_whisper_mel(std::span<const float> pcm_16k, int & out_frames);
    static int mel_token_count(int mel_frames) noexcept;

    // 2. Encode 16 kHz mono PCM into Thinker-aligned [n_tokens * 2048] audio embeddings.
    std::vector<float> encode_audio(std::span<const float> pcm_16k,
                                    int &                  out_tokens,
                                    double *               enc_ms_out = nullptr) const;

    // 3. Single-turn text QA (optionally spoken via Talker + 5-group RP + Stateful CodecStream).
    EdgeInGenResult generate_text(const std::string &    user_text,
                                  const EdgeInGenOptions & opts = {},
                                  const std::function<bool(std::span<const float>, bool)> & on_audio_chunk = {});

    // 4. Audio-in understanding / ASR / Speech-to-Speech (16 kHz mono PCM + prompt -> text + optional 24 kHz speech).
    EdgeInGenResult generate_from_audio(std::span<const float> pcm_16k,
                                        const std::string &    user_prompt = "",
                                        const EdgeInGenOptions & opts      = {},
                                        const std::function<bool(std::span<const float>, bool)> & on_audio_chunk = {});

    // 5. Full-duplex acoustic StateHead on a 3.84 s (or shorter, left-zero-padded) 16 kHz mic window:
    //    Runs AudioEncoder -> Thinker layers 1..8 (+ lm.norm) -> 2-layer 256-dim StateHead.
    EdgeInStateReading classify_duplex_state(std::span<const float> pcm_16k,
                                             bool                   assistant_playing = false,
                                             int                    since_stop_frames = 0,
                                             int                    since_bc_frames   = 0) const;

    // 6. Full-duplex calibrated DecisionHead on a 16 kHz user audio clip + acoustic state reading.
    EdgeInDecisionResult evaluate_duplex_decision(std::span<const float>     pcm_16k,
                                                  const EdgeInStateReading & acoustic,
                                                  bool                       assistant_playing = false,
                                                  int                        silence_frames    = 0,
                                                  int                        since_play_frames = 50) const;

    // 7. Speak arbitrary text directly through Thinker feature prefill -> Talker -> Stateful CodecStream
    //    (e.g. voicing replies generated by an external LLM like Qwen4-35B at ~70 ms TTFA / 7x RT).
    EdgeInGenResult speak_text(const std::string &    assistant_text,
                               const EdgeInGenOptions & opts = {},
                               const std::function<bool(std::span<const float>, bool)> & on_audio_chunk = {}) const;

    // 8. Direct Talker + 5-group ResidualPredictor + Stateful 12.5 Hz CodecStream from precomputed
    //    Thinker [n_tokens * 6144] RMS-normalized layer-[0,16,24] feature rows.
    std::vector<float> synthesize_from_features(const std::vector<float> & features_6144,
                                                int                        n_tokens,
                                                const EdgeInGenOptions &   opts,
                                                double *                   talker_ms_out = nullptr,
                                                double *                   rp_ms_out     = nullptr,
                                                double *                   codec_ms_out  = nullptr,
                                                double *                   ttfa_ms_out   = nullptr,
                                                int *                      frames_out    = nullptr,
                                                const std::function<bool(std::span<const float>, bool)> & on_chunk = {}) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llama_voice
