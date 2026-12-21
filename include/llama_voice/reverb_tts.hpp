#pragma once

#include "llama_voice/bpe_tokenizer.hpp"
#include "llama_voice/higgs_dac.hpp"
#include "llama_voice/studio_fx.hpp"
#include "llama_voice/voice_profile.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace llama_voice {

struct ReverbModelConfig {
    uint32_t n_layers     = 24;
    uint32_t n_embd       = 1024;
    uint32_t embd_rank    = 256;
    uint32_t n_ff         = 2048;
    uint32_t n_head       = 12;
    uint32_t n_head_kv    = 6;
    uint32_t head_dim     = 128;
    float    rms_eps      = 1e-6f;
    float    rope_theta   = 1000000.0f;
    uint32_t vocab_size   = 62035;
    uint32_t n_codebooks  = 8;
    uint32_t audio_vocab  = 1025;
    uint32_t audio_mask   = 1024;
    bool     is_omnivoice = false;
};

struct ReverbSamplerConfig {
    int         steps                = 8;
    bool        remasking            = true;
    float       remask_ratio         = 0.25f;
    float       t_shift              = 0.1f;
    float       codebook_penalty     = 5.0f;
    float       position_temperature = 5.0f;
    float       polish_bias          = 0.8f;
    float       polish_guidance      = 0.3f;
    float       guidance_scale       = 2.0f; // OmniVoice CFG guidance scale (ignored by Reverb-TTS)
    float       speed                = 1.04f;
    int         seed                 = 42;
    std::string instruct;                    // Optional OmniVoice voice-design instruction ("None" if empty)
};

struct ReverbLoadOptions {
    bool   use_vulkan        = true;
    int    gpu_device        = 0;
    int    cpu_threads       = 8;
    void * shared_backend    = nullptr; // optional non-owning ggml_backend_t shared across server engines
    void * shared_allocr     = nullptr; // optional non-owning ggml_gallocr_t shared across serialized GPU engines
    bool   vocoder_force_cpu = false;   // keep HiggsDAC vocoder on CPU (0 MiB VRAM, zero GPU contention)
};

// Lifecycle helpers for one shared Vulkan/Metal/CPU ggml_backend_t & ggml_gallocr_t owned by ServerState
// so individual GPU engines can lazy-load, idle-sleep, and share compute scratch VRAM cleanly.
void * create_shared_gpu_backend(bool use_gpu, int gpu_device, int cpu_threads, std::string * name_out = nullptr);
void   free_shared_gpu_backend(void * backend);
void * create_shared_gpu_allocr(void * backend);
void   free_shared_gpu_allocr(void * allocr);
size_t shared_gpu_allocr_bytes(void * allocr);
bool   shared_gpu_backend_memory(void * backend, uint64_t * free_bytes, uint64_t * total_bytes);
// Microscopic active-turn GPU keep-alive pulse (<0.1 ms, 256-float add) to prevent aggressive
// auto-DPM / Apple Metal frequency drop during 100-800 ms wake->STT->LLM->TTS inter-stage gaps.
bool   pulse_shared_gpu_keepalive(void * backend);

struct ReverbGenStats {
    double tokenize_ms   = 0.0;
    double prefill_ms    = 0.0;
    double main_steps_ms = 0.0;
    double polish_ms     = 0.0;
    double sampler_ms    = 0.0;
    double total_ms      = 0.0;
    int    prefix_tokens = 0;
    int    target_frames = 0;
    int    steps         = 0;
};

// End-to-end synthesis result & options
struct SynthesisResult {
    std::vector<float>   audio_f32;
    std::vector<int16_t> audio_pcm16;
    uint32_t             sample_rate = 24000;
    ReverbGenStats       llm_stats{};
    HiggsDacDecodeStats  dac_stats{};
    double               dsp_ms   = 0.0;
    double               total_ms = 0.0;
};

struct SynthesisOptions {
    ReverbSamplerConfig sampler{};
    bool                trim_silence = true;
    bool                studio_fx    = true;
    dsp::StudioFxConfig fx_config{};
    float               end_cut_s    = 0.2f;
    std::string         language;    // optional target language override ("" = auto-detect -> voice.language)
};

class ReverbTtsModel {
public:
    ReverbTtsModel();
    ~ReverbTtsModel();

    ReverbTtsModel(const ReverbTtsModel &) = delete;
    ReverbTtsModel & operator=(const ReverbTtsModel &) = delete;
    ReverbTtsModel(ReverbTtsModel &&) noexcept;
    ReverbTtsModel & operator=(ReverbTtsModel &&) noexcept;

    bool load(const std::string & gguf_path, ReverbLoadOptions opts = {}, std::string * err = nullptr);
    void unload();
    bool is_loaded() const noexcept;

    const ReverbModelConfig & config() const noexcept;
    bool is_omnivoice() const noexcept { return config().is_omnivoice; }
    const BpeTokenizer & tokenizer() const noexcept;
    const std::string & backend_name() const noexcept;
    void * raw_backend() const noexcept; // non-owning ggml_backend_t for sharing with vocoder
    void * raw_allocr() const noexcept;  // non-owning ggml_gallocr_t for sharing scratch VRAM with vocoder
    void   set_shared_allocr(void * allocr) noexcept;

    // Generate [8, n_frames] codec tokens (row-major: out[c * n_frames + f]) from explicit token IDs + reference voice.
    std::vector<int32_t> generate_codes_from_ids(
        std::span<const int32_t> text_ids,
        const VoiceProfile &     voice,
        int                      target_frames,
        const ReverbSamplerConfig & cfg,
        ReverbGenStats *         stats = nullptr);

    // Full text -> [8, n_frames] codec tokens (single chunk).
    // language_override optionally overrides voice.language for target text normalization and
    // <|lang_start|>XX<|lang_end|> conditioning while keeping voice.transcript untouched.
    std::vector<int32_t> generate_codes(
        const std::string &      text,
        const VoiceProfile &     voice,
        const ReverbSamplerConfig & cfg,
        int *                    out_frames        = nullptr,
        ReverbGenStats *         stats             = nullptr,
        const std::string &      language_override = "");

    // Shared end-to-end synthesis helper pairing any loaded ReverbTtsModel (Reverb-TTS or OmniVoice)
    // with any shared HiggsDacDecoder (0 extra vocoder VRAM!).
    static SynthesisResult synthesize_with_dac(
        ReverbTtsModel &         model,
        HiggsDacDecoder &        dac,
        const std::string &      text,
        const VoiceProfile &     voice,
        const SynthesisOptions & opts = {});

    static bool synthesize_streaming_with_dac(
        ReverbTtsModel &                                              model,
        HiggsDacDecoder &                                             dac,
        const std::string &                                           text,
        const VoiceProfile &                                          voice,
        const SynthesisOptions &                                      opts,
        const std::function<bool(std::span<const int16_t>, uint32_t)> & on_pcm_chunk,
        SynthesisResult *                                             out_stats = nullptr);

    // Parity hook: run prefix prefill + one single pass on given [8, F] tokens, returning
    // FP32 log-probabilities [2, F, 1024] (cb01) for direct comparison against PyTorch FP32 reference.
    std::vector<float> eval_cb01_log_probs(
        std::span<const int32_t> text_ids,
        const VoiceProfile &     voice,
        std::span<const int32_t> tokens_8xF,
        int                      n_frames);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class ReverbPipeline {
public:
    bool load(const std::string & reverb_gguf,
              const std::string & dac_gguf,
              ReverbLoadOptions   opts = {},
              std::string *       err  = nullptr);
    bool load_dac_only(const std::string & dac_gguf,
                       ReverbLoadOptions   opts = {},
                       std::string *       err  = nullptr);
    bool load_model_only(const std::string & reverb_gguf,
                         ReverbLoadOptions   opts = {},
                         std::string *       err  = nullptr);
    void unload_model_only();
    void unload();
    bool is_loaded() const noexcept;
    bool is_model_loaded() const noexcept { return reverb_.is_loaded(); }
    bool is_dac_loaded() const noexcept   { return dac_.is_loaded(); }

    const ReverbTtsModel & acoustic_model() const noexcept { return reverb_; }
    ReverbTtsModel & acoustic_model_mut() noexcept { return reverb_; }
    const HiggsDacDecoder & vocoder() const noexcept { return dac_; }
    HiggsDacDecoder & vocoder_mut() noexcept { return dac_; }
    void set_shared_allocr(void * allocr) noexcept {
        reverb_.set_shared_allocr(allocr);
        if (dac_.is_loaded() && dac_.backend_name() != "CPU") {
            dac_.set_shared_allocr(allocr);
        }
    }

    SynthesisResult synthesize(const std::string &      text,
                               const VoiceProfile &     voice,
                               const SynthesisOptions & opts = {});

    // Streaming synthesis: emits PCM16 chunks as soon as each FIR-halo HiggsDAC chunk decodes
    // (cuts TTFA by ~100-140 ms on long single-clause utterances with > 100 dB exact waveform parity!).
    bool synthesize_streaming(
        const std::string &                                       text,
        const VoiceProfile &                                      voice,
        const SynthesisOptions &                                  opts,
        const std::function<bool(std::span<const int16_t>, uint32_t)> & on_pcm_chunk,
        SynthesisResult *                                         out_stats = nullptr);

private:
    ReverbTtsModel  reverb_;
    HiggsDacDecoder dac_;
};

} // namespace llama_voice
