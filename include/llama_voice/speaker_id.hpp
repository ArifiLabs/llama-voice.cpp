#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace llama_voice {

struct SpeakerIdLoadOptions {
    bool   use_vulkan     = true;
    int    gpu_device     = 0;
    int    cpu_threads    = 8;
    void * shared_backend = nullptr;
    void * shared_allocr  = nullptr;
};

struct SpeakerEmbedResult {
    std::vector<float> embedding;     // L2-normalized 256-dim unit vector
    std::vector<float> raw_embedding; // Raw model output before L2 norm (for exact ONNX parity)
    double             audio_s   = 0.0;
    double             fbank_ms  = 0.0;
    double             infer_ms  = 0.0;
    double             total_ms  = 0.0;
};

struct SpeakerMatch {
    std::string name;
    float       score           = -1.0f;
    float       margin          = 1.0f;  // score - runner_up_score (for impostor rejection)
    std::string runner_up;
    float       runner_up_score = -1.0f;
};

struct SpeakerPersonCard {
    std::string display_name;       // Optional friendly display name (defaults to profile name if empty)
    std::string relationship;       // e.g. "owner", "sister", "guest", "partner"
    std::string notes;              // Freeform context for the LLM (e.g. "Speaks French and English, prefers brief answers")
    std::string preferred_voice;    // Optional voice override (e.g. "jarvis_studio", "joker_studio")
    std::string preferred_language; // Optional language hint (e.g. "en", "fr", "bs")

    bool empty() const noexcept {
        return display_name.empty() && relationship.empty() && notes.empty() &&
               preferred_voice.empty() && preferred_language.empty();
    }

    // Compact single-line header value safe for HTTP X-Voice-Speaker-Info forwarding
    std::string header_summary(const std::string & fallback_name) const {
        auto clean = [](const std::string & in) {
            std::string out;
            out.reserve(in.size());
            for (unsigned char c : in) {
                if (c == '\r' || c == '\n' || c == '\t') out.push_back(' ');
                else if (c >= 0x20) out.push_back(static_cast<char>(c));
            }
            return out;
        };
        std::string s = clean(display_name.empty() ? fallback_name : display_name);
        if (!relationship.empty()) s += " (" + clean(relationship) + ")";
        if (!notes.empty())        s += ": " + clean(notes);
        if (!preferred_language.empty()) s += " [lang=" + clean(preferred_language) + "]";
        if (!preferred_voice.empty())    s += " [voice=" + clean(preferred_voice) + "]";
        return s;
    }
};

struct SpeakerProfile {
    std::string                     name;
    std::vector<float>              centroid;               // L2-normalized 256-dim centroid (clean anchors + bounded adapted pool)
    std::vector<float>              anchor_centroid;        // Pure L2-normalized centroid of clean enrollment anchors only (drift guard)
    std::vector<std::vector<float>> exemplars;              // Quality-verified clean enrollment anchor embeddings (up to 12)
    std::vector<std::vector<float>> adapted_exemplars;      // Outlier-guarded multi-room adapted exemplars (up to 12, kept separate from anchors)
    float                           mean_intra_cos = 1.0f;  // Mean cosine similarity across enrollment takes
    float                           min_intra_cos  = 1.0f;  // Minimum pairwise/centroid cosine across takes
    float                           threshold      = 0.42f; // Auto-calibrated per-speaker threshold
    SpeakerPersonCard               card;                   // Optional human context card persisted in .speaker JSON
};

struct SpeakerAdaptOptions {
    double speech_s        = 2.0;    // Active VAD speech duration in seconds
    float  rms_dbfs        = -20.0f; // Clip RMS loudness in dBFS
    float  clipping_pct    = 0.0f;   // Percentage of clipped samples
    float  anchor_min_cos  = 0.55f;  // Minimum cosine vs pure enrollment anchor centroid (prevents drift)
    float  min_margin      = 0.12f;  // Minimum gap above best other speaker in gallery
    float  max_dup_cos     = 0.92f;  // Skip near-duplicates so pool covers diverse rooms/mic distances
    size_t max_adapted     = 12;     // Cap adapted pool size (FIFO replacement when full)
};

struct SpeakerAdaptResult {
    bool        accepted       = false;
    std::string reason;              // "ok" | "not_found" | "too_short" | "too_quiet" | "clipping" | "low_anchor_cos" | "low_margin" | "duplicate"
    float       anchor_cos     = 0.0f;
    float       margin         = 1.0f;
    size_t      adapted_count  = 0;
};

struct GuestProfile {
    std::string                     id;                // Auto-assigned "guest_001", "guest_002", ...
    std::vector<float>              centroid;          // L2-normalized 256-dim centroid
    std::vector<std::vector<float>> exemplars;         // Up to 8 diverse exemplars
    int                             sample_count   = 0;
    int64_t                         first_seen_ms  = 0;
    int64_t                         last_seen_ms   = 0;
    std::string                     last_room;
    std::string                     last_transcript;   // Short preview snippet (<= 160 chars) for WebUI claim UX
};

struct GuestObserveOptions {
    double      speech_s       = 2.0;    // Active speech duration of this turn
    float       rms_dbfs       = -20.0f; // Clip RMS loudness
    float       clipping_pct   = 0.0f;
    double      min_speech_s   = 2.0;    // Require >= 2.0s clean speech to spawn/update guest
    float       unknown_below  = 0.30f;  // Must be clearly distant (< 0.30) from all enrolled members
    float       cluster_cos    = 0.52f;  // Cosine threshold to cluster into an existing guest_NNN
    int64_t     timestamp_ms   = 0;      // Wall clock ms (0 = auto current epoch ms)
    std::string room;
    std::string transcript;
};

struct GuestObserveResult {
    bool        matched_or_created = false;
    bool        created            = false;
    std::string guest_id;
    std::string reason;                  // "created" | "updated" | "too_short" | "too_quiet" | "clipping" | "too_close_to_enrolled"
    float       score              = 0.0f;
    float       best_known_score   = -1.0f;
    int         sample_count       = 0;
};

struct SpeakerSampleQuality {
    bool               accepted      = false;
    double             raw_s         = 0.0;
    double             speech_s      = 0.0;
    float              rms_dbfs      = -96.0f;
    float              clipping_pct  = 0.0f;
    float              vad_ratio     = 0.0f;
    std::vector<float> active_16k;   // VAD-trimmed 16 kHz mono speech ready for embedding
    std::string        tip;          // Plain-English coaching message
};

struct EnrollmentPrompt {
    int         step;
    std::string title;
    std::string style;
    std::string text;
};

class SileroVadModel;

struct DiarizedSegment {
    double      start_s = 0.0;
    double      end_s   = 0.0;
    std::string speaker;
    float       score   = 0.0f;
    std::string text;
};

// Pure C++20/ggml Speaker Verification & Diarization engine (Wespeaker ResNet34-LM, 256-dim embedding, ~13 MiB F16 GGUF).
class SpeakerIdModel {
public:
    SpeakerIdModel();
    ~SpeakerIdModel();
    SpeakerIdModel(const SpeakerIdModel &) = delete;
    SpeakerIdModel & operator=(const SpeakerIdModel &) = delete;
    SpeakerIdModel(SpeakerIdModel &&) noexcept;
    SpeakerIdModel & operator=(SpeakerIdModel &&) noexcept;

    static bool is_speaker_id_gguf(const std::string & gguf_path);

    bool load(const std::string & gguf_path, SpeakerIdLoadOptions opts = {}, std::string * err = nullptr);
    void unload();
    bool is_loaded() const noexcept;

    uint32_t            emb_dim() const noexcept;
    const std::string & backend_name() const noexcept;
    void *              raw_backend() const noexcept;
    void                set_shared_allocr(void * allocr) noexcept;

    // Extract L2-normalized speaker embedding from mono float32 audio (auto-resamples to 16 kHz).
    SpeakerEmbedResult embed(std::span<const float> audio, uint32_t sample_rate = 16000);

    // Low-level inference from precomputed Kaldi 80-dim Fbank [T, 80] row-major (for exact ONNX numerical parity).
    SpeakerEmbedResult embed_fbank(std::span<const float> fbank_t_by_80, int n_frames);

    // Exact Kaldi 80-dim Fbank extractor (16 kHz, 25 ms Povey window, 10 ms hop, 0.97 pre-emph, utterance CMN).
    static std::vector<float> compute_kaldi_fbank80(std::span<const float> audio_16k, int & out_frames);

    // Cosine similarity between two L2-normalized (or raw) embeddings.
    static float cosine_similarity(std::span<const float> a, std::span<const float> b);

    // Enroll a speaker from an embedding (appends exemplar & updates centroid + consistency stats).
    void enroll(const std::string & name, std::span<const float> embedding);

    // Guided multi-sample enrollment with intra-speaker outlier rejection (rejects noisy/wrong-speaker takes).
    // Returns true if accepted; sets out_consistency to cosine similarity vs existing profile centroid (1.0 for 1st take).
    bool enroll_sample(
        const std::string &    name,
        std::span<const float> embedding,
        float *                out_consistency      = nullptr,
        float                  reject_outlier_below = 0.45f,
        bool                   reset_existing       = false);

    // Outlier-guarded continuous multi-room adaptation: adds verified clean real-world turns to
    // profile.adapted_exemplars without ever mutating clean enrollment anchors.
    SpeakerAdaptResult adapt_sample(
        const std::string &    name,
        std::span<const float> embedding,
        SpeakerAdaptOptions    opts = {});

    // Auto-guest discovery: clusters clean unrecognized speech into temporary guest_NNN profiles
    // only when clearly distant (< unknown_below) from all enrolled members.
    GuestObserveResult observe_unmatched_speech(
        std::span<const float> embedding,
        GuestObserveOptions    opts = {});

    // Retroactively promote a discovered guest_NNN into a new permanent member or merge into an existing member.
    bool bind_guest(
        const std::string &       guest_id,
        const std::string &       target_name,
        const SpeakerPersonCard * optional_card   = nullptr,
        bool                      merge_if_exists = true,
        std::string *             err             = nullptr);

    bool remove_guest(const std::string & guest_id);
    void clear_guests();
    const std::vector<GuestProfile> & guests() const noexcept;

    bool remove_speaker(const std::string & name);
    bool set_person_card(const std::string & name, const SpeakerPersonCard & card);
    bool get_person_card(const std::string & name, SpeakerPersonCard & out) const;
    void clear_gallery();
    size_t gallery_size() const noexcept;
    const std::vector<SpeakerProfile> & profiles() const noexcept;

    // Identify against enrolled gallery using hybrid (0.65 centroid + 0.35 best exemplar) scoring + impostor margin gate.
    SpeakerMatch identify(std::span<const float> embedding, float min_score = 0.35f, float min_margin = 0.06f) const;

    // Persist/restore portable JSON .speaker profiles in a directory (zero audio stored, ~5 KB/person).
    bool save_gallery_dir(const std::string & dir_path, std::string * err = nullptr) const;
    int  load_gallery_dir(const std::string & dir_path, std::string * err = nullptr);

    // VAD-trim silence & check audio capture quality (active duration, loudness, clipping) before enrollment/verification.
    static SpeakerSampleQuality prepare_speech_clip(
        std::span<const float> audio,
        uint32_t               sample_rate,
        const SileroVadModel * vad          = nullptr,
        float                  vad_thresh   = 0.45f,
        double                 min_speech_s = 0.80);

    // Standard 5-prompt guided voice training script (covering commands, phonetics, questions, soft/calm & natural voice).
    static std::vector<EnrollmentPrompt> guided_enrollment_prompts();

    // Diarize timed transcript segments: extracts per-segment embeddings, matches enrolled gallery
    // (if non-empty) or clusters unknown speakers via cosine linkage into "Speaker 1", "Speaker 2", ...
    std::vector<DiarizedSegment> diarize(
        std::span<const float>                           audio,
        uint32_t                                         sample_rate,
        const std::vector<std::tuple<double, double, std::string>> & segments,
        float                                            cluster_threshold = 0.50f);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llama_voice
