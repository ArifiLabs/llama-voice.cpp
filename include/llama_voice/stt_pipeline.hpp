#pragma once

#include "llama_voice/sidechat.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <regex>
#include <span>
#include <string>
#include <vector>

namespace llama_voice {

// Persistent fail-open POSIX child process bridge for streaming 16 kHz mono PCM16 voice isolators
// (protocol: write uint32 LE 0xFFFFFFFF to reset, [uint32 byte_len][pcm16] to stream, 0 to finish
// and read back exact byte_len filtered PCM16; blends via phase-preserving STFT magnitude mask).
class StreamingAudioFilter {
public:
    StreamingAudioFilter(std::vector<std::string> argv, float blend_strength = 0.35f, int finish_timeout_ms = 1000);
    ~StreamingAudioFilter();

    StreamingAudioFilter(const StreamingAudioFilter &) = delete;
    StreamingAudioFilter & operator=(const StreamingAudioFilter &) = delete;

    bool start();
    void stop();

    // Exclusive per-utterance streaming lifecycle (non-blocking fail-open if busy or recovering)
    bool acquire();
    bool feed(std::span<const int16_t> pcm16, size_t total_bytes);
    bool finish(std::span<const int16_t> original, std::vector<int16_t> & out_pcm16);
    void release();

    float blend_strength() const noexcept { return blend_strength_; }

private:
    bool spawn_locked();
    void kill_locked();
    bool write_all_timeout(int fd, const void * buf, size_t n, int timeout_ms);
    bool read_all_timeout(int fd, void * buf, size_t n, int timeout_ms);

    std::vector<std::string> argv_;
    float                    blend_strength_    = 0.35f;
    int                      finish_timeout_ms_ = 1000;
    int                      retry_cooldown_s_  = 30;

    std::mutex               mu_;
    int                      pid_       = -1;
    int                      fd_in_     = -1;
    int                      fd_out_    = -1;
    bool                     busy_      = false;
    std::chrono::steady_clock::time_point next_retry_{};
};

// Generic external JSON-configured post-STT transcript normalizer & pass-keyword list
// (zero domain/personal terms hardcoded in engine source).
struct TranscriptRule {
    std::regex  pattern;
    std::string replacement;
    bool        has_context = false;
    std::regex  context;
};

class TranscriptPostProcessor {
public:
    bool load_json(const std::string & path, std::string * err = nullptr);
    bool empty() const noexcept { return rules_.empty() && pass_keywords_.empty(); }

    std::string normalize(const std::string & text) const;
    bool matches_pass_keyword(const std::string & text) const;

private:
    std::vector<TranscriptRule> rules_;
    std::vector<std::regex>     pass_keywords_;
};

struct ChatterGateContext {
    bool                      has_wake_context      = false; // True when caller supplies live wake metadata
    float                     wake_peak             = 0.0f;  // Latest wake probability (0 if unknown / follow-up)
    bool                      wake_verified_owner   = false; // True if Speaker-ID matched an enrolled household speaker on the wake
    bool                      wake_stage2_confirmed = false; // True ONLY when Stage-2 literal STT / VAD-SPOTTER confirmed the wake phrase (single-use per direct wake)
    bool                      wake_during_playback  = false; // True if external speaker playback was active when the wake fired (pb=1)
    bool                      utt_owner_mismatch    = false; // True if enrolled Speaker-ID ran on the utterance and rejected owner match
    bool                      speaker_blocked       = false; // True if Speaker-ID matched a blocked self/TTS voice on the utterance
    bool                      asr_has_confidence    = false; // True when ASR confidence score is populated
    float                     asr_avg_logprob       = 0.0f;  // Mean token log-probability (closer to 0 = higher confidence)
    float                     audio_snr_db          = 20.0f; // Estimated waveform SNR (P90 - P10 dB)
    bool                      in_followup_window    = false; // True during zero-wake conversational follow-up window
    std::string               speaker;                       // Optional current speaker label for multi-turn rhythm
    int                       over_agent            = -1;    // -1=unknown, 0=false, 1=true (barge-in over assistant)
    std::vector<SidechatTurn> history;                       // Recent conversation turns for two-tower Sidechat context
};

// Returns true ONLY when a Stage-2 wake verification reason represents explicit literal STT
// wake-phrase confirmation (e.g. stt_confirm_clean, nearmiss_stt_rescue_clean, cascade2_stt,
// vad_stt_spotter, vad_stt_prefix, stage1_floor15_stt). Never matches unverified wakes,
// stt_error_* fallbacks, follow-up wakes, playback bypasses, or fuzzy LLR-only hits.
inline bool is_stage2_stt_wake_confirmed_reason(const std::string & reason) noexcept {
    if (reason.empty()) return false;
    if (reason.find("stt_error") != std::string::npos) return false;
    if (reason.find("followup") != std::string::npos) return false;
    if (reason.find("playback") != std::string::npos) return false;
    if (reason.find("stt_confirm") != std::string::npos) return true;
    if (reason.find("nearmiss_stt_") != std::string::npos) return true;
    if (reason.find("cascade2_stt") != std::string::npos) return true;
    if (reason.find("vad_stt_") != std::string::npos) return true;
    if (reason.size() >= 4 && reason.compare(reason.size() - 4, 4, "_stt") == 0) return true;
    return false;
}

struct AdaptiveFilterRescueDecision {
    bool         run_12db_floor = false;
    bool         run_raw_rescue = false;
    const char * skip_reason    = nullptr;
};

// Decide whether post-Pass-1 adaptive filter rescue should run (100% domain/language agnostic).
// When per-frame adaptive DPDFNet is active, clean pass-through turns (local_snr_db >= 18 dB OR
// mean_applied_attn_db < 1.2 dB) already sent clean dry speech into Pass 1, so re-decoding raw
// audio against itself only rolls dice between OOV / proper-noun / foreign spellings on shifted
// VAD trim bounds. Keeps raw rescue active for empty transcripts, one-breath lost-wake recovery,
// legacy hard-wet DPDFNet, and genuinely attenuated far-field/noisy speech (5..18 dB, >= 1.2 dB attn).
inline AdaptiveFilterRescueDecision decide_adaptive_filter_rescue(
    bool  pass1_empty,
    bool  low_conf_for_rescue,
    float pass1_avg_logprob,
    bool  one_breath_lost_wake,
    float local_snr_db,
    bool  per_frame_adaptive_active,
    float dpdf_mean_attn_db,
    bool  clean_gate_enabled = true) noexcept {
    AdaptiveFilterRescueDecision d;
    if (!pass1_empty && !low_conf_for_rescue && !one_breath_lost_wake) {
        d.skip_reason = "high_conf";
        return d;
    }
    if (local_snr_db < 5.0f && (pass1_empty || pass1_avg_logprob < -0.50f)) {
        d.run_12db_floor = true;
        return d;
    }
    if (pass1_empty || one_breath_lost_wake) {
        d.run_raw_rescue = true;
        return d;
    }
    if (local_snr_db < 5.0f) {
        d.skip_reason = "harsh_noise";
        return d;
    }
    if (clean_gate_enabled && per_frame_adaptive_active) {
        if (local_snr_db >= 18.0f) {
            d.skip_reason = "clean_room_passthrough";
            return d;
        }
        if (dpdf_mean_attn_db < 1.2f) {
            d.skip_reason = "near_zero_dpdf_attn";
            return d;
        }
    }
    d.run_raw_rescue = true;
    return d;
}

struct VoxLockOverrideInput {
    bool  always_mode          = false;
    bool  stt_is_whisper       = false;
    bool  orig_empty           = false;
    bool  vl_empty             = false;
    bool  speaker_blocked      = false;
    bool  vl_speaker_blocked   = false;
    bool  same_verified_owner  = false;
    bool  vl_owner_ok          = false;
    bool  spk_mismatch         = false;
    bool  overlap_head_rescued = false;
    bool  eos_is_max_dur       = false;
    float mix_wake_cos         = -1.0f;
    float vl_wake_cos          = -1.0f;
    float orig_avg_logprob     = 0.0f;
    float vl_avg_logprob       = 0.0f;
    float local_snr_db         = 20.0f;
    bool  lp_guard_enabled     = true; // GGML_ARIFI_VOXLOCK_LP_GUARD=0 reverts to legacy behavior
};

struct VoxLockOverrideDecision {
    bool         accept = false;
    const char * reason = "keep_orig";
};

// Decide whether post-Pass-1 VoxLock Target-Speaker Extraction should overwrite Pass 1 (100% agnostic).
// Preserves full INC-050 competing-voice / overlap / non-owner overrides while preventing a modest
// cosine wiggle (e.g. 0.37 -> 0.45) on an already verified clean-room owner turn from overwriting a
// confident Pass 1 transcript when isolated ASR suffers a large logprob collapse (e.g. -0.24 -> -1.33).
inline VoxLockOverrideDecision decide_voxlock_override(const VoxLockOverrideInput & in) noexcept {
    if (in.vl_empty) return {false, "vl_empty"};
    if (in.always_mode) return {true, "always"};
    if (in.orig_empty) return {true, "orig_empty"};
    if (in.speaker_blocked && !in.vl_speaker_blocked) return {true, "unblock"};

    const bool competing_or_overlap =
        !in.same_verified_owner || in.spk_mismatch || in.overlap_head_rescued ||
        in.eos_is_max_dur || in.local_snr_db < 10.0f;
    const float lp_drop = in.orig_avg_logprob - in.vl_avg_logprob;

    if (in.lp_guard_enabled && !in.stt_is_whisper) {
        if (!competing_or_overlap && in.vl_avg_logprob < in.orig_avg_logprob - 0.18f) {
            return {false, "lp_drop"};
        }
        const bool clean_non_overlap =
            !in.spk_mismatch && !in.overlap_head_rescued && !in.eos_is_max_dur &&
            in.local_snr_db >= 12.0f && in.mix_wake_cos >= 0.30f;
        if (clean_non_overlap && lp_drop > 0.45f && in.vl_avg_logprob < -0.75f) {
            return {false, "lp_collapse"};
        }
    }

    const bool allow_strong_bio = (!in.lp_guard_enabled) || competing_or_overlap;
    const bool strong_bio_win = allow_strong_bio && (
        (in.vl_owner_ok && !in.same_verified_owner) ||
        (in.mix_wake_cos >= -0.5f && in.vl_wake_cos >= std::max(0.28f, in.mix_wake_cos + 0.08f)));
    if (strong_bio_win) return {true, "strong_bio"};

    const bool biometric_win =
        in.mix_wake_cos >= 0.0f &&
        in.vl_wake_cos >= in.mix_wake_cos + (in.stt_is_whisper ? 0.12f : 0.08f) &&
        (in.stt_is_whisper || in.vl_avg_logprob >= in.orig_avg_logprob - 0.18f);
    if (biometric_win) return {true, "biometric"};

    const bool conf_win = !in.stt_is_whisper && (in.vl_avg_logprob > in.orig_avg_logprob + 0.05f);
    if (conf_win) return {true, "conf"};

    return {false, "keep_orig"};
}

// Returns true ONLY when an enrolled owner wake may skip Stage-2 phonetic STT/LLR confirmation:
// - Strong Stage-1 wake (wake_prob >= strong_thresh, e.g. 0.62), OR
// - Active external playback barge-in (playback_on), OR
// - No fast phonetic STT backend is available (fail-open to speaker verification).
// Weak non-playback owner wakes (< strong_thresh) AND any custom --wake-extra model when STT is
// available MUST run Stage-2 phonetic confirmation so room homophones / synthetic KWS heads cannot
// bypass STT verification.
inline bool allow_owner_wake_without_phonetic_confirm(
    float wake_prob,
    float strong_thresh,
    bool  owner_ok,
    bool  playback_on,
    bool  has_phonetic_stt,
    bool  is_wake_extra = false) noexcept {
    if (!owner_ok) return false;
    if (!has_phonetic_stt) return true;
    if (is_wake_extra) return false;
    if (playback_on) return true;
    return wake_prob >= strong_thresh;
}

struct StrongWakeVerifyInput {
    bool  stt_is_wake     = false;
    bool  stt_empty       = false;
    int   stt_word_count  = 0;
    float stt_avg_logprob = -10.0f;
    bool  owner_ok        = false;
    bool  has_llr         = false;
    float llr_avg_logprob = -100.0f;
    float llr_key_logprob = -100.0f;
};

// Count words while keeping contractions/possessives ("Driver's", "I'll") as a single word.
inline int count_wake_transcript_words(const std::string & s) noexcept {
    int n = 0;
    bool in_w = false;
    for (unsigned char c : s) {
        if (std::isalnum(c)) {
            if (!in_w) { ++n; in_w = true; }
        } else if (c == '\'' && in_w) {
            // keep inside contraction/possessive
        } else {
            in_w = false;
        }
    }
    return n;
}

// Product-agnostic Stage-2 sanity veto for strong unverified Stage-1 hits (--wake-verify-strong).
// Returns "" if accepted, or a non-empty veto reason ("strong_empty_stt_veto" / "strong_homophone_veto"):
//  1) Literal STT wake match ALWAYS passes (including guests / setups with no enrolled owner).
//  2) Empty STT with an unverified speaker (!owner_ok) is rejected unless acoustic LLR clearly
//     supports the wake phrase (blocks empty-room thumps/clicks with stt="" and llr_avg=-7.05).
//  3) Fluent multi-word non-wake dialogue (>= 4 words, confident STT, weak LLR) from a non-owner is rejected.
//  4) Confident non-wake transcript or absent wake keyword in acoustic LLR (< -5.20) is rejected.
inline const char * evaluate_strong_verified_wake_veto(const StrongWakeVerifyInput & in) noexcept {
    if (in.stt_is_wake) return "";
    const bool has_valid_llr = in.has_llr && in.llr_avg_logprob > -99.0f;
    if (in.stt_empty && !in.owner_ok) {
        if (!has_valid_llr || in.llr_avg_logprob < -4.20f || in.llr_key_logprob < -4.50f) {
            return "strong_empty_stt_veto";
        }
    }
    const bool fluent_non_wake = !in.owner_ok && !in.stt_empty && in.stt_word_count >= 4 &&
                                 in.stt_avg_logprob >= -0.75f &&
                                 (!has_valid_llr || in.llr_avg_logprob < -1.80f);
    const bool conf_non_wake = !in.stt_empty && in.stt_avg_logprob >= -1.10f &&
                               (!has_valid_llr || in.llr_key_logprob < -4.20f);
    const bool absent_keyword = has_valid_llr &&
                                (in.llr_key_logprob < -5.20f || in.llr_avg_logprob < -5.20f);
    if (fluent_non_wake || conf_non_wake || absent_keyword) {
        return "strong_homophone_veto";
    }
    return "";
}

// Language- and wake-phrase-agnostic normalized phonetic/character similarity in [0, 1] between a
// greedy non-wake STT transcript and the distinctive keyword of `target_phrase` (zero word blocklists).
// Combines normalized character edit similarity with coarse articulatory consonant-skeleton similarity
// across single words and adjacent 2-word joins (to catch split mishearings like "jar vis" / "our bus").
inline float wake_transcript_phonetic_similarity(
    const std::string & transcript,
    const std::string & target_phrase) {
    auto tokenize_lower = [](const std::string & s) {
        std::vector<std::string> out;
        std::string cur;
        for (unsigned char c : s) {
            if (std::isalnum(c)) {
                cur.push_back(static_cast<char>(std::tolower(c)));
            } else if (c == '\'') {
                continue;
            } else if (!cur.empty()) {
                out.push_back(std::move(cur));
                cur.clear();
            }
        }
        if (!cur.empty()) out.push_back(std::move(cur));
        return out;
    };

    auto to_consonant_skeleton = [](const std::string & w) {
        std::string sk;
        sk.reserve(w.size());
        auto map_ch = [](char c) -> char {
            switch (c) {
                case 'a': case 'e': case 'i': case 'o': case 'u': case 'y': case 'h': case 'w': return 0;
                case 'b': case 'p': return 'B';
                case 'f': case 'v': return 'F';
                case 'c': case 'k': case 'q': case 'g': case 'x': return 'K';
                case 'd': case 't': return 'T';
                case 'j': return 'J';
                case 'l': case 'r': return 'R';
                case 'm': case 'n': return 'N';
                case 's': case 'z': return 'S';
                default: return c;
            }
        };
        for (char c : w) {
            const char m = map_ch(c);
            if (m != 0 && (sk.empty() || sk.back() != m)) sk.push_back(m);
        }
        return sk;
    };

    auto norm_lev_sim = [](const std::string & a, const std::string & b) -> float {
        if (a.empty() || b.empty()) return 0.0f;
        const size_t n = a.size(), m = b.size();
        std::vector<size_t> prev(m + 1), cur(m + 1);
        for (size_t j = 0; j <= m; ++j) prev[j] = j;
        for (size_t i = 1; i <= n; ++i) {
            cur[0] = i;
            for (size_t j = 1; j <= m; ++j) {
                const size_t cost = (a[i - 1] == b[j - 1]) ? 0u : 1u;
                cur[j] = std::min({prev[j] + 1u, cur[j - 1] + 1u, prev[j - 1] + cost});
            }
            std::swap(prev, cur);
        }
        const size_t mx = std::max(n, m);
        return std::max(0.0f, 1.0f - static_cast<float>(prev[m]) / static_cast<float>(mx));
    };

    const auto tgt_toks = tokenize_lower(target_phrase);
    const auto stt_toks = tokenize_lower(transcript);
    if (tgt_toks.empty() || stt_toks.empty()) return 0.0f;

    // Pick the most distinctive target keyword token (longest token after any short greeting prefix).
    std::string kw = tgt_toks.back();
    for (size_t i = (tgt_toks.size() > 1 ? 1u : 0u); i < tgt_toks.size(); ++i) {
        if (tgt_toks[i].size() >= kw.size()) kw = tgt_toks[i];
    }
    const std::string kw_sk = to_consonant_skeleton(kw);

    float best = 0.0f;
    auto eval_cand = [&](const std::string & cand) {
        if (cand.empty()) return;
        const float cs = norm_lev_sim(cand, kw);
        float s = cs;
        const std::string csk = to_consonant_skeleton(cand);
        if (kw_sk.size() >= 2 && csk.size() >= 2) {
            const float ss = norm_lev_sim(csk, kw_sk);
            // Weight consonant-skeleton higher than raw vowels (accents/denoisers shift vowels far more than consonants)
            s = std::max(cs, 0.25f * cs + 0.75f * ss);
        }
        if (s > best) best = s;
    };

    for (size_t i = 0; i < stt_toks.size(); ++i) {
        eval_cand(stt_toks[i]);
        if (i + 1 < stt_toks.size()) {
            eval_cand(stt_toks[i] + stt_toks[i + 1]);
        }
    }
    return best;
}

struct WakeLlrRescueGateInput {
    bool        has_household_profiles = false; // true iff >= 1 non-blocked owner profile is enrolled
    bool        owner_ok               = false; // true iff owner_cos >= wake_owner_min_cos
    bool        stt_empty              = false;
    bool        has_stt_logprob        = true;
    float       stt_avg_logprob        = -10.0f;
    std::string stt_text;
    std::string target_phrase;
    float       llr_avg_logprob        = -100.0f;
    float       llr_key_logprob        = -100.0f;
};

// Product-agnostic gate for acoustic LLR-only wake rescues (when greedy STT did NOT match the wake phrase):
//  1) Owner gate (with graceful degradation): when household speaker profile(s) are enrolled, LLR-only
//     guesses require an enrolled owner match (literal STT wake matches remain speaker-agnostic for guests).
//     When no owner profile is enrolled, degrades gracefully instead of blocking wakes.
//  2) General confidence-gap & phonetic-similarity gate (zero hardcoded word blocklists): blocks confident
//     unrelated greedy transcripts whose acoustic likelihood strongly beats the forced wake phrase.
inline bool allow_wake_llr_only_rescue(const WakeLlrRescueGateInput & in) {
    if (in.has_household_profiles && !in.owner_ok) {
        return false;
    }
    if (in.stt_empty) {
        return true;
    }

    const int n_words = count_wake_transcript_words(in.stt_text);

    const float sim = wake_transcript_phonetic_similarity(in.stt_text, in.target_phrase);
    const float gap = in.has_stt_logprob ? (in.stt_avg_logprob - in.llr_avg_logprob) : 0.0f;

    // Fluent multi-word unrelated sentence
    if (n_words >= 4 && (!in.has_stt_logprob || in.stt_avg_logprob >= -0.75f) && sim < 0.65f) {
        return false;
    }

    if (in.has_stt_logprob) {
        // Confident non-wake transcript beating the forced wake phrase by a large log-likelihood margin
        // (allow slightly wider gap when transcript is phonetically close to the wake keyword, e.g. accent/denoiser).
        const float max_gap = (sim >= 0.50f) ? 2.35f : 2.10f;
        if (in.stt_avg_logprob >= -0.55f && gap >= max_gap) {
            return false;
        }
        // Confident phonetically unrelated non-wake transcript (e.g. unrelated TV/guest words).
        if (in.stt_avg_logprob >= -0.60f && sim < 0.50f) {
            const bool overwhelming_llr = (in.llr_avg_logprob >= -1.65f && in.llr_key_logprob >= -1.75f && gap < 1.55f);
            if (!overwhelming_llr) {
                return false;
            }
        }
        // Without enrolled owner profiles, require tighter agreement on confident non-wake transcripts.
        if (!in.has_household_profiles && in.stt_avg_logprob >= -0.60f && sim < 0.60f && gap >= 1.00f) {
            return false;
        }
    }
    return true;
}

struct ContFollowupGateInput {
    float audio_dur_s          = 0.0f;
    float snr_db               = 0.0f;
    bool  has_asr_logprob      = false;
    float asr_avg_logprob      = -10.0f;
    int   word_count           = 0;
    bool  short_margin_enabled = true;
};

// Duration-aware speaker-cosine floor for no-wake conversational follow-ups (cont=1):
// Standard turns enforce 0.28 (INC-050 TV/recitation wall protection). Ultra-short (<= 1.60 s),
// clean high-SNR (>= 15 dB), high-confidence (lp >= -0.55), concise (1..4 words, e.g. "Yes.",
// "The TV.") utterances naturally exhibit slightly higher ResNet34 embedding variance and receive
// a small margin down to 0.20 (Sidechat-GGUF still verifies contextual relevance afterward).
inline float cont_followup_min_wake_cos(const ContFollowupGateInput & in) noexcept {
    constexpr float kDefaultMinCos = 0.28f;
    constexpr float kShortCleanCos = 0.20f;
    if (!in.short_margin_enabled) return kDefaultMinCos;
    if (in.audio_dur_s > 0.0f && in.audio_dur_s <= 1.60f &&
        in.snr_db >= 15.0f &&
        in.word_count >= 1 && in.word_count <= 4 &&
        (!in.has_asr_logprob || in.asr_avg_logprob >= -0.55f)) {
        return kShortCleanCos;
    }
    return kDefaultMinCos;
}

// Strip a leading wake phrase ("Hey Jarvis, ...", "Jarvis, ...", "Okay Jarvis ...") from a transcript
// ONLY when actual command words follow it. Returns empty string if the text is ONLY a wake phrase,
// or returns the original text unchanged if it does not begin with the wake phrase.
// Enables lossless one-breath wake-to-ASR handoff (pass full audio -> strip leading wake word cleanly
// instead of guessing exact millisecond boundaries and clipping "turn on").
inline std::string strip_leading_wake_phrase(
    const std::string &              text,
    const std::string &              model_name,
    const std::vector<std::string> & custom_phrases = {},
    bool                             from_wake_preroll = false) {
    if (text.empty()) return text;

    auto split_words_spans = [](const std::string & s) {
        struct WS { std::string low; size_t start; size_t end; };
        std::vector<WS> out;
        size_t i = 0;
        while (i < s.size()) {
            while (i < s.size() && !std::isalnum(static_cast<unsigned char>(s[i]))) ++i;
            if (i >= s.size()) break;
            const size_t a = i;
            while (i < s.size() && (std::isalnum(static_cast<unsigned char>(s[i])) || s[i] == '\'')) ++i;
            std::string w;
            for (size_t k = a; k < i; ++k) {
                if (std::isalnum(static_cast<unsigned char>(s[k]))) {
                    w.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(s[k]))));
                }
            }
            if (!w.empty()) out.push_back({std::move(w), a, i});
        }
        return out;
    };

    const auto words = split_words_spans(text);
    if (words.empty()) return text;

    // Build candidate leading wake token sequences from model_name (e.g. "hey_jarvis" -> ["hey","jarvis"], ["jarvis"], ["ok","jarvis"], ["okay","jarvis"])
    // plus any caller-supplied custom wake phrases.
    std::vector<std::vector<std::string>> patterns;
    auto add_phrase_tokens = [&](const std::string & ph) {
        std::vector<std::string> toks;
        std::string cur;
        for (unsigned char c : ph) {
            if (std::isalnum(c)) {
                cur.push_back(static_cast<char>(std::tolower(c)));
            } else if (!cur.empty()) {
                toks.push_back(std::move(cur));
                cur.clear();
            }
        }
        if (!cur.empty()) toks.push_back(std::move(cur));
        if (!toks.empty()) {
            patterns.push_back(toks);
            if (toks.size() >= 2 && (toks[0] == "hey" || toks[0] == "ok" || toks[0] == "okay" || toks[0] == "hi")) {
                std::vector<std::string> tail(toks.begin() + 1, toks.end());
                patterns.push_back(tail);
                for (const char * pfx : {"hey", "ok", "okay", "hi"}) {
                    std::vector<std::string> alt = {pfx};
                    alt.insert(alt.end(), tail.begin(), tail.end());
                    patterns.push_back(std::move(alt));
                }
            }
        }
    };
    if (!model_name.empty()) add_phrase_tokens(model_name);
    for (const auto & cp : custom_phrases) add_phrase_tokens(cp);

    auto wake_token_matches = [&](const std::string & word, const std::string & target, bool is_greeting, size_t word_idx) -> bool {
        if (word == target) return true;
        if (is_greeting || target.size() < 5 || word.size() < 4) return false;
        if (target == "jarvis") {
            static const char * const kJarvisPhonetic[] = {
                "jervis", "jarves", "jarvas", "jarvus", "charvis", "darvis",
                "garvis", "arvis", "hrvis", "jarviss", "jarvish", "javis",
            };
            for (const char * v : kJarvisPhonetic) {
                if (word == v) return true;
            }
            // Only when ASR audio literally begins with a prepended wake-word pre-roll
            // (and at least 2 command words follow), strip common distant-mic vocative mishears of "Jarvis".
            if (from_wake_preroll && word_idx + 2 < words.size()) {
                static const char * const kJarvisPrerollVocative[] = {
                    "jerry", "jeremy", "travis", "driver", "drivers",
                };
                for (const char * v : kJarvisPrerollVocative) {
                    if (word == v) return true;
                }
            }
        }
        // Wake-word-agnostic edit-distance <= 1 guard for phonetic STT variants (e.g. "jervis", "alixa"),
        // rejecting common English command/room/function words so real commands are never stripped.
        const size_t wl = word.size();
        const size_t tl = target.size();
        if (wl + 1 < tl || wl > tl + 1) return false;
        static const char * const kCommonNonWake[] = {
            "turn", "open", "close", "stop", "start", "play", "pause", "check", "please",
            "thank", "thanks", "where", "what", "when", "which", "there", "their", "about",
            "could", "would", "should", "light", "lights", "music", "timer", "alarm",
            "kitchen", "bedroom", "bathroom", "living", "office", "garage", "hallway",
            "closet", "service", "never", "every", "after", "before", "under", "above",
            "water", "power", "clean", "house", "smart",
        };
        for (const char * cw : kCommonNonWake) {
            if (word == cw) return false;
        }
        // Require matching first letter OR matching 4-char suffix to avoid unrelated 1-edit coincidences.
        const bool anchor_ok = (word.front() == target.front()) ||
                               (wl >= 4 && tl >= 4 && word.compare(wl - 4, 4, target, tl - 4, 4) == 0);
        if (!anchor_ok) return false;
        // Fast Levenshtein <= 1 check
        size_t i = 0, j = 0, edits = 0;
        while (i < wl && j < tl) {
            if (word[i] == target[j]) {
                ++i; ++j;
            } else {
                if (++edits > 1) return false;
                if (wl > tl) ++i;
                else if (tl > wl) ++j;
                else { ++i; ++j; }
            }
        }
        edits += (wl - i) + (tl - j);
        return edits <= 1;
    };

    // Match longest leading wake pattern (up to 2 repeated wake prefixes, e.g. "Hey Jarvis, Jarvis, turn on...")
    size_t consumed_words = 0;
    for (int rep = 0; rep < 2; ++rep) {
        size_t best_len = 0;
        for (const auto & pat : patterns) {
            if (consumed_words + pat.size() > words.size()) continue;
            bool ok = true;
            for (size_t k = 0; k < pat.size(); ++k) {
                const bool is_greet = (k == 0 && pat.size() >= 2 &&
                    (pat[0] == "hey" || pat[0] == "ok" || pat[0] == "okay" || pat[0] == "hi"));
                if (!wake_token_matches(words[consumed_words + k].low, pat[k], is_greet, consumed_words + k)) { ok = false; break; }
            }
            if (ok && pat.size() > best_len) best_len = pat.size();
        }
        if (best_len == 0) break;
        consumed_words += best_len;
    }

    if (consumed_words == 0) return text;
    if (consumed_words >= words.size()) return std::string{}; // Pure wake word with no trailing command

    size_t pos = words[consumed_words].start;
    std::string rem = text.substr(pos);
    while (!rem.empty() && std::isspace(static_cast<unsigned char>(rem.front()))) rem.erase(rem.begin());
    if (!rem.empty() && std::islower(static_cast<unsigned char>(rem.front()))) {
        rem.front() = static_cast<char>(std::toupper(static_cast<unsigned char>(rem.front())));
    }
    return rem;
}

// Compute the exact PCM16 handoff slice to seed into Wyoming ASR after a wake detection so one-breath
// commands ("Jarvis, turn on the kitchen") are NEVER dropped or clipped:
// - If wake STT already captured command words after the wake phrase (both VAD-SPOTTER and openWakeWord),
//   preserve the ENTIRE utterance from active speech onset (up to 3.0 s) and let Wyoming ASR strip the
//   leading wake phrase cleanly after transcription.
// - Otherwise (pure wake word, or garbled weak/LLR wake), preserve post-peak audio covering settle_delay_ms
//   plus extra margin on weak/nearmiss hits (where Stage-2 verification took 100-200 ms).
inline std::vector<int16_t> extract_one_breath_wake_handoff(
    std::span<const int16_t>         full_pcm16,
    const std::string &              wake_stt_text,
    const std::string &              model_name,
    int64_t                          settle_delay_ms,
    int                              wake_preroll_ms,
    bool                             is_vad_spotter,
    bool                             is_weak_or_nearmiss,
    const std::vector<std::string> & custom_phrases    = {},
    bool *                           out_includes_wake = nullptr) {
    if (out_includes_wake) *out_includes_wake = false;
    if (full_pcm16.empty() || wake_preroll_ms <= 0) return {};

    auto count_alnum_words = [](const std::string & s) -> int {
        int n = 0;
        bool in_w = false;
        for (unsigned char c : s) {
            if (std::isalnum(c)) {
                if (!in_w) { ++n; in_w = true; }
            } else {
                in_w = false;
            }
        }
        return n;
    };

    const std::string post_wake_cmd = strip_leading_wake_phrase(wake_stt_text, model_name, custom_phrases, /*from_wake_preroll=*/true);
    const int wake_word_cnt = count_alnum_words(wake_stt_text);
    // Treat as a one-breath wake+command when either:
    //  1) Leading wake phrase (exact or phonetic variant like "Jervis" / "Driver's") was stripped leaving command words, OR
    //  2) VAD-SPOTTER accepted via LLR/opening-prefix on a multi-word burst (>= 4 words, or >= 3 words over >= 1.25 s)
    //     that is NOT a pure wake phrase (pure wake phrases return empty post_wake_cmd).
    const bool has_post_wake_words =
        (!wake_stt_text.empty() && !post_wake_cmd.empty() && post_wake_cmd != wake_stt_text) ||
        (is_vad_spotter && !post_wake_cmd.empty() &&
         (wake_word_cnt >= 4 || (wake_word_cnt >= 3 && full_pcm16.size() >= 20000u)));

    if (has_post_wake_words) {
        // VAD-SPOTTER buffers (`vs_speech_raw`) are ALREADY cropped to speech onset by Silero VAD,
        // so preserve from `start_floor` directly without chopping soft initial consonants ("Jarvis").
        // For longer rolling openWakeWord ring buffers, keep 350 ms lead-in before -42 dBFS onset.
        constexpr size_t kMaxSamp = 64000; // 4.0 s @ 16 kHz
        const size_t start_floor = (full_pcm16.size() > kMaxSamp) ? (full_pcm16.size() - kMaxSamp) : 0;
        size_t speech_start = start_floor;
        if (!is_vad_spotter) {
            constexpr size_t kWin = 320; // 20 ms
            for (size_t i = start_floor; i + kWin <= full_pcm16.size(); i += kWin) {
                double e = 0.0;
                for (size_t j = 0; j < kWin; ++j) {
                    const double v = static_cast<double>(full_pcm16[i + j]) / 32768.0;
                    e += v * v;
                }
                if (e / static_cast<double>(kWin) >= 0.000063) { // ~ -42 dBFS
                    speech_start = (i > start_floor + 5600) ? (i - 5600) : start_floor; // keep 350 ms lead-in
                    break;
                }
            }
        }
        if (out_includes_wake) *out_includes_wake = true;
        return std::vector<int16_t>(
            full_pcm16.begin() + static_cast<std::ptrdiff_t>(speech_start),
            full_pcm16.end());
    }

    if (is_vad_spotter) {
        // VAD-SPOTTER detected a pure wake phrase (no trailing command words yet).
        // Keep only a short trailing margin if speech was still active at the end.
        return {};
    }

    // Active-tail one-breath guard for fast openWakeWord triggers (e.g. strong+owner prob=0.93 with
    // settle=0 ms that bypass Stage-2 STT): openWakeWord fires ~160-240 ms after "Jarvis" ends, so
    // on a continuous one-breath command ("Jarvis, turn on the lamp") the opening syllable "tur..."
    // is ALREADY in the final 150-200 ms of full_pcm16!
    // Slicing mid-wake (350-500 ms back) cuts "...vis, turn" into "Let's turn"; returning 0 ms chops
    // "turn" into "on the lamp". Instead, when active speech continues right to the end of full_pcm16
    // (tail150 >= 0.030 & tail150/peak50 >= 0.25 vs 0.07-0.11 when paused), preserve cleanly from the
    // wake-burst onset (~1.0-1.5 s) so ASR decodes "Jarvis, turn on the lamp." intact and strips "Jarvis,".
    const bool confirmed_pure_wake = !wake_stt_text.empty() && post_wake_cmd.empty();
    if ((wake_stt_text.empty() || (is_weak_or_nearmiss && !confirmed_pure_wake)) && full_pcm16.size() >= 8000u) {
        const size_t scan_n     = std::min<size_t>(full_pcm16.size(), 40000u); // last 2.5 s
        const size_t scan_start = full_pcm16.size() - scan_n;
        double peak50 = 0.0;
        for (size_t i = scan_start; i + 800u <= full_pcm16.size(); i += 800u) {
            double e = 0.0;
            for (size_t j = 0; j < 800u; ++j) {
                const double v = static_cast<double>(full_pcm16[i + j]) / 32768.0;
                e += v * v;
            }
            const double r = std::sqrt(e / 800.0);
            if (r > peak50) peak50 = r;
        }
        const size_t tail_n = std::min<size_t>(full_pcm16.size(), 2400u); // final 150 ms
        double tail_e = 0.0;
        for (size_t i = full_pcm16.size() - tail_n; i < full_pcm16.size(); ++i) {
            const double v = static_cast<double>(full_pcm16[i]) / 32768.0;
            tail_e += v * v;
        }
        const double tail150 = std::sqrt(tail_e / static_cast<double>(tail_n));
        if (tail150 >= 0.030 && peak50 >= 0.045 && tail150 >= 0.25 * peak50) {
            const size_t win_n     = std::min<size_t>(full_pcm16.size(), 24000u); // up to 1.50 s back
            const size_t win_start = full_pcm16.size() - win_n;
            const double onset_thr = std::max(0.025, 0.22 * peak50);
            size_t speech_start    = win_start;
            constexpr size_t kWin  = 320u; // 20 ms
            for (size_t i = win_start; i + kWin <= full_pcm16.size(); i += kWin) {
                double e = 0.0;
                for (size_t j = 0; j < kWin; ++j) {
                    const double v = static_cast<double>(full_pcm16[i + j]) / 32768.0;
                    e += v * v;
                }
                if (std::sqrt(e / static_cast<double>(kWin)) >= onset_thr) {
                    speech_start = (i > win_start + 4000u) ? (i - 4000u) : win_start; // 250 ms lead-in
                    break;
                }
            }
            if (out_includes_wake) *out_includes_wake = true;
            return std::vector<int16_t>(
                full_pcm16.begin() + static_cast<std::ptrdiff_t>(speech_start),
                full_pcm16.end());
        }
    }

    // Normal openWakeWord detection: preserve post-peak settle audio plus extra margin on weak/nearmiss
    // hits (whose Stage-2 verification runs 100-180 ms while the user may already be saying "turn on").
    int64_t keep_ms = std::max<int64_t>(0, settle_delay_ms);
    if (is_weak_or_nearmiss) {
        keep_ms = std::max<int64_t>(keep_ms + 260, 380);
    }
    if (keep_ms <= 0) return {};
    const int64_t cap_ms = std::max<int64_t>(wake_preroll_ms, 600);
    const size_t tail_samp = std::min(
        full_pcm16.size(),
        static_cast<size_t>(std::min(keep_ms, cap_ms)) * 16u);
    return std::vector<int16_t>(
        full_pcm16.end() - static_cast<std::ptrdiff_t>(tail_samp),
        full_pcm16.end());
}

// Speech-preserving Silero VAD trim bounds for 16 kHz ASR clips (INC-038).
// Uses Schmitt-trigger continuation hysteresis (start_thresh = vad_threshold,
// cont_thresh = max(0.15, 0.60 * start_thresh)) so soft far-field onsets/tails are
// never clipped while leading/trailing dead room noise and wake-gap bumps are removed.
struct VadSpeechTrimBounds {
    bool   no_speech    = false; // true when max_prob < silence_floor
    bool   trimmed      = false; // true when [start_sample, end_sample) saves >= min_trim_samples
    size_t start_sample = 0;
    size_t end_sample   = 0;
    float  max_prob     = 0.0f;
};

inline VadSpeechTrimBounds compute_vad_speech_trim_bounds(
    const std::vector<float> & probs,
    size_t                     total_samples,
    float                      start_thresh          = 0.45f,
    size_t                     frame_samples         = 512,
    size_t                     min_clip_samples      = 19200, // 1.2 s @ 16 kHz
    size_t                     pre_pad_samples       = 5120,  // 320 ms @ 16 kHz
    size_t                     post_pad_samples      = 8192,  // 512 ms @ 16 kHz
    size_t                     min_lead_trim_samples = 4000,  // 250 ms minimum leading noise to trim
    float                      silence_floor         = 0.20f,
    bool                       allow_trim_start      = true,
    size_t                     hangover_gap_frames   = 16,    // 512 ms max gap for soft tail continuation
    size_t                     min_tail_trim_samples = 32000) // 2.0 s dead silence beyond post_pad (never trims normal smart-eos tails!)
{
    VadSpeechTrimBounds out;
    out.start_sample = 0;
    out.end_sample   = total_samples;
    if (probs.empty() || total_samples == 0 || frame_samples == 0) {
        return out;
    }

    int first_sp = -1;
    int last_sp  = -1;
    for (size_t fi = 0; fi < probs.size(); ++fi) {
        if (probs[fi] > out.max_prob) out.max_prob = probs[fi];
        if (probs[fi] >= start_thresh) {
            if (first_sp < 0) first_sp = static_cast<int>(fi);
            last_sp = static_cast<int>(fi);
        }
    }

    if (first_sp < 0) {
        out.no_speech = (out.max_prob < silence_floor);
        return out;
    }

    const float cont_thresh = std::max(0.15f, start_thresh * 0.60f);
    // Walk onset backward through contiguous >= cont_thresh lead-in frames.
    while (first_sp > 0 && probs[static_cast<size_t>(first_sp - 1)] >= cont_thresh) {
        --first_sp;
    }
    // Walk tail forward through soft >= cont_thresh frames separated by <= hangover_gap_frames.
    size_t gap = 0;
    for (size_t fi = static_cast<size_t>(last_sp + 1); fi < probs.size(); ++fi) {
        if (probs[fi] >= cont_thresh) {
            last_sp = static_cast<int>(fi);
            gap = 0;
        } else {
            ++gap;
            if (gap > hangover_gap_frames) break;
        }
    }

    if (total_samples < min_clip_samples) {
        return out;
    }

    const size_t raw_start = static_cast<size_t>(first_sp) * frame_samples;
    const size_t cand_s0 = allow_trim_start
        ? ((raw_start > pre_pad_samples) ? (raw_start - pre_pad_samples) : 0)
        : 0;
    const size_t s0 = (cand_s0 >= min_lead_trim_samples) ? cand_s0 : 0;

    const size_t cand_s1 = std::min(total_samples,
                                    static_cast<size_t>(last_sp + 1) * frame_samples + post_pad_samples);
    const size_t s1 = (total_samples > cand_s1 && (total_samples - cand_s1) >= min_tail_trim_samples)
        ? cand_s1
        : total_samples;

    if (s1 > s0 && (s0 > 0 || s1 < total_samples)) {
        out.trimmed      = true;
        out.start_sample = s0;
        out.end_sample   = s1;
    }
    return out;
}

// Speaker-aware End-of-Speech & background-dialogue tail trimmer (INC-039).
// Detects when the waking speaker finishes their command while a TV / YouTube video
// or another person keeps talking on the microphone (which keeps speaker-blind VAD
// open for 10+ seconds and causes Sidechat to drop the concatenated transcript).
// 100% speaker-agnostic: compares trailing active-speech 1.5 s windows against the
// waking speaker's embedding (plus enrolled gallery profile when available).
struct SpeakerLeaveConfig {
    size_t window_samples          = 24000; // 1.5 s @ 16 kHz
    size_t step_samples            = 8000;  // 0.5 s stride between checks
    size_t min_arm_samples         = 56000; // 3.5 s minimum clip before first check (0 ms cost on 1-3 s commands)
    size_t head_samples            = 40000; // 2.5 s opening command window to confirm wake speaker actually spoke
    size_t tail_keep_pad_samples   = 8000;  // 0.5 s cushion past first non-speaker window start to keep final syllable
    size_t min_trim_end_samples    = 24000; // Never trim below 1.5 s
    size_t min_trim_savings        = 16000; // Require >= 1.0 s removed to trim
    float  min_window_rms          = 0.008f; // Ignore quiet/silent pauses (never mistake silence for speaker change)
    float  min_head_cos            = 0.30f; // Opening command must genuinely match the waking speaker
    float  leave_cos_thresh        = 0.20f; // Active window below this counts as non-wake speaker (TV / other talker)
    float  rejoin_cos_thresh       = 0.26f; // Active window at/above this resets consecutive non-speaker count
    int    required_consec_non_spk = 2;     // Require 2 consecutive active non-speaker windows (2.0 s continuous)
    // Simultaneous-overlap / unconfirmed-head pinned-VAD guard (INC-050):
    // When continuous competing speech (TV/music/second talker) overlaps the opening command so raw head_cos
    // falls below min_head_cos, prevent background audio from pinning Silero VAD open until the 30s max-dur wall.
    size_t unconfirmed_min_samples = 80000; // 5.0 s minimum before closing an unconfirmed-head non-target stream
    int    unconfirmed_consec      = 3;     // 3 consecutive active non-speaker windows (3.0 s continuous)
};

class SpeakerLeaveTracker {
public:
    explicit SpeakerLeaveTracker(SpeakerLeaveConfig cfg = {}) : cfg_(cfg) {}

    void reset() {
        head_checked_      = false;
        head_confirmed_    = false;
        head_cos_          = -1.0f;
        consec_non_spk_    = 0;
        first_bad_start_   = 0;
        triggered_         = false;
        unconfirmed_trig_  = false;
        trim_end_sample_   = 0;
        last_cos_          = -1.0f;
    }

    const SpeakerLeaveConfig & config() const noexcept { return cfg_; }
    bool   head_checked() const noexcept { return head_checked_; }
    bool   head_confirmed() const noexcept { return head_confirmed_; }
    float  head_cos() const noexcept { return head_cos_; }
    float  last_cos() const noexcept { return last_cos_; }
    bool   triggered() const noexcept { return triggered_; }
    bool   unconfirmed_triggered() const noexcept { return unconfirmed_trig_; }
    size_t trim_end_sample() const noexcept { return trim_end_sample_; }

    // True when raw opening speech failed target-speaker confirmation or a trailing non-target window appeared,
    // signaling that simultaneous competing speech may be pinning raw VAD open (trigger for live VoxLock stream).
    bool overlap_suspected() const noexcept {
        return head_checked_ && (!head_confirmed_ || consec_non_spk_ >= 1);
    }

    // Record the opening [0..head_samples] similarity to the waking speaker.
    void set_head_cos(float cos_sim) {
        head_checked_   = true;
        head_cos_       = cos_sim;
        head_confirmed_ = (cos_sim >= cfg_.min_head_cos);
    }

    // Observe one trailing [window_start, window_start + window_samples) audio window.
    // Returns true on the transition that confirms the waking speaker has left (or when an unconfirmed-head
    // stream stays strictly non-target past unconfirmed_min_samples, INC-050).
    bool observe_window(size_t window_start, size_t total_samples, float window_rms, float cos_sim) {
        if (triggered_ || !head_checked_) return false;
        if (window_rms < cfg_.min_window_rms) {
            return false; // Quiet pause: do not count as another speaker
        }
        last_cos_ = cos_sim;
        if (cos_sim < cfg_.leave_cos_thresh) {
            if (consec_non_spk_ == 0) {
                first_bad_start_ = window_start;
            }
            ++consec_non_spk_;
            if (head_confirmed_) {
                if (consec_non_spk_ >= cfg_.required_consec_non_spk) {
                    const size_t cand_end = std::max(cfg_.min_trim_end_samples,
                                                     std::min(total_samples, first_bad_start_ + cfg_.tail_keep_pad_samples));
                    if (total_samples > cand_end && (total_samples - cand_end) >= cfg_.min_trim_savings) {
                        triggered_       = true;
                        trim_end_sample_ = cand_end;
                        return true;
                    }
                }
            } else if (total_samples >= cfg_.unconfirmed_min_samples &&
                       consec_non_spk_ >= cfg_.unconfirmed_consec) {
                // Continuous competing audio kept raw head_cos low AND stayed non-target for 3+ windows:
                // close early instead of letting background audio pin VAD to 30s, keeping the opening window
                // up to first_bad_start + pad so post-EOS VoxLock can still extract any overlapped opening command.
                const size_t cand_end = std::max(cfg_.min_trim_end_samples,
                                                 std::min(total_samples, first_bad_start_ + cfg_.tail_keep_pad_samples));
                triggered_        = true;
                unconfirmed_trig_ = true;
                trim_end_sample_  = cand_end;
                return true;
            }
        } else if (cos_sim >= cfg_.rejoin_cos_thresh) {
            consec_non_spk_  = 0;
            first_bad_start_ = 0;
            // If the target speaker clearly appeared in a later window after noisy opening overlap, confirm head!
            if (!head_confirmed_ && cos_sim >= cfg_.min_head_cos) {
                head_confirmed_ = true;
            }
        }
        return false;
    }

private:
    SpeakerLeaveConfig cfg_;
    bool               head_checked_     = false;
    bool               head_confirmed_   = false;
    float              head_cos_         = -1.0f;
    int                consec_non_spk_   = 0;
    size_t             first_bad_start_  = 0;
    bool               triggered_        = false;
    bool               unconfirmed_trig_ = false;
    size_t             trim_end_sample_  = 0;
    float              last_cos_         = -1.0f;
};

// Fail-open post-STT chatter gate (e.g. TV/room background speech filter) speaking JSONL over stdin/stdout:
//   stdin:  {"text":"..."}\n
//   stdout: {"decision":"ignore|respond","respond":0.05,"open":0.02,"ms":4.2}\n
class ChatterGate {
public:
    struct Config {
        std::string              native_model_path; // Optional native C++20 Sidechat GGUF (zero Python!)
        SidechatAgent            agent;
        int                      cpu_threads              = 4;
        std::vector<std::string> argv;              // Optional external JSONL worker fallback
        float                    drop_below               = 0.15f;
        float                    open_below               = 0.15f;
        float                    weak_wake_drop_below     = 0.35f; // Stricter bar on weak unverified wakes
        float                    weak_wake_min_logprob    = -0.95f; // Drop garbled low-conf ASR on weak unverified wakes
        size_t                   max_keyword_bypass_words = 10;    // Never keyword-bypass long monologues
        int                      timeout_ms               = 500;
        std::string              wake_events_path;
        float                    strong_wake_peak              = 0.62f;
        double                   wake_window_s                 = 15.0;
        bool                     bypass_stage2_confirmed_owner = true;   // Bypass Sidechat drop on Stage-2 literal-confirmed clean owner wakes (INC-054)
        float                    stage2_owner_min_snr_db       = 10.0f;  // Min utterance SNR (dB) for Stage-2 owner bypass
        float                    stage2_owner_min_logprob      = -0.60f; // Min ASR avg logprob for Stage-2 owner bypass
    };

    explicit ChatterGate(Config cfg);
    ~ChatterGate();

    ChatterGate(const ChatterGate &) = delete;
    ChatterGate & operator=(const ChatterGate &) = delete;

    bool start();
    void stop();

    // Returns (kept_text_or_empty, short_log_note). Always fails open to input text on any error/timeout.
    std::pair<std::string, std::string> check(
        const std::string &             text,
        const TranscriptPostProcessor * rules = nullptr,
        const ChatterGateContext &      ctx   = {});

private:
    bool spawn_locked();
    void kill_locked();
    bool check_recent_strong_wake(float & out_peak) const;

    Config                         cfg_;
    std::unique_ptr<SidechatModel> native_model_;
    std::mutex                     mu_;
    int                            pid_    = -1;
    int        fd_in_  = -1;
    int        fd_out_ = -1;
    std::chrono::steady_clock::time_point next_retry_{};
};

// ============================================================================
// Continuous-Audio Custom Wake Spotting Helpers (100% phrase & speaker agnostic)
// ============================================================================

inline bool decide_vad_spotter_barge_in(
    bool    has_custom_phrases,
    bool    continuous_enabled,
    int64_t now_ms,
    int64_t cooldown_until_ms,
    float   frame_rms,
    float   bg_rms_ema,
    bool    has_enrolled_speakers = false) noexcept {
    if (now_ms < cooldown_until_ms || bg_rms_ema <= 2.0e-3f) return false;
    if (has_custom_phrases && continuous_enabled) {
        if (has_enrolled_speakers) {
            // When enrolled speakers are loaded, normal-volume continuous-audio wakes (-2 to +4 dB)
            // are handled by the 384 ms CPU WeSpeaker sliding probe with 0 ms STT on steady TV/YouTube.
            // Keep mid-stream barge-in capture reserved for loud foreground onsets / clipped yells.
            return (frame_rms >= bg_rms_ema * 1.65f && frame_rms >= 0.048f) || (frame_rms >= 0.110f);
        }
        // Speaker-agnostic fallback (no enrolled speakers): lower barge-in onset for conversational speech.
        return (frame_rms >= bg_rms_ema * 1.38f && frame_rms >= 0.026f) || (frame_rms >= 0.075f);
    }
    return (frame_rms >= bg_rms_ema * 1.60f && frame_rms >= 0.045f);
}

inline int64_t compute_vad_spotter_miss_cooldown_ms(
    bool  non_speech_blip,
    bool  has_custom_phrases,
    float configured_cooldown_s,
    bool  continuous_enabled) noexcept {
    if (non_speech_blip) return 400;
    if (has_custom_phrases && continuous_enabled) {
        // Keep custom-wake spotting responsive during continuous TV/music instead of a 2.0 s blind lockout.
        const int64_t cfg_ms = static_cast<int64_t>(std::max(0.2f, configured_cooldown_s) * 1000.0f);
        return std::min<int64_t>(550, cfg_ms);
    }
    return static_cast<int64_t>(std::max(0.2f, configured_cooldown_s) * 1000.0f);
}

struct PeakSpeechWindow {
    size_t start            = 0;
    size_t len              = 0;
    float  peak_rms         = 0.0f;
    float  floor_rms        = 0.0f;
    float  prominence_ratio = 1.0f;
};

// Locate the highest-energy 400 ms foreground burst inside a clip and return a centered
// `window_samples` (default 1.00 s @ 16 kHz) span around it, plus peak-to-floor prominence.
// Isolates a mid-clip or tail custom wake word spoken over continuous TV/media dialogue.
inline PeakSpeechWindow analyze_peak_speech_window(
    std::span<const float> audio,
    size_t                 window_samples = 16000,
    size_t                 burst_samples  = 6400) {
    PeakSpeechWindow out;
    if (audio.empty()) return out;
    const size_t n = audio.size();
    const size_t b_len = std::min(n, std::max<size_t>(1600, burst_samples));
    const size_t hop   = 1280; // 80 ms @ 16 kHz

    std::vector<float> block_rms;
    size_t best_off = 0;
    float  best_rms = 0.0f;
    for (size_t off = 0; off + b_len <= n; off += hop) {
        double s2 = 0.0;
        for (size_t k = 0; k < b_len; ++k) {
            const float v = audio[off + k];
            s2 += static_cast<double>(v) * static_cast<double>(v);
        }
        const float rms = static_cast<float>(std::sqrt(s2 / static_cast<double>(b_len)));
        block_rms.push_back(rms);
        if (rms > best_rms) {
            best_rms = rms;
            best_off = off;
        }
    }
    if (block_rms.empty()) {
        double s2 = 0.0;
        for (float v : audio) s2 += static_cast<double>(v) * static_cast<double>(v);
        best_rms = static_cast<float>(std::sqrt(s2 / static_cast<double>(n)));
        out.start = 0;
        out.len = n;
        out.peak_rms = best_rms;
        out.floor_rms = best_rms;
        out.prominence_ratio = 1.0f;
        return out;
    }

    std::sort(block_rms.begin(), block_rms.end());
    const float p25 = block_rms[block_rms.size() / 4];
    const size_t w_len = std::min(n, std::max(b_len, window_samples));
    const size_t peak_center = best_off + b_len / 2;
    size_t w_start = (peak_center > w_len / 2) ? (peak_center - w_len / 2) : 0;
    if (w_start + w_len > n) w_start = n - w_len;

    out.start            = w_start;
    out.len              = w_len;
    out.peak_rms         = best_rms;
    out.floor_rms        = p25;
    out.prominence_ratio = best_rms / std::max(p25, 1.0e-4f);
    return out;
}

struct ContinuousWakeSlideDecision {
    bool         run_stt       = false;
    bool         use_peak_crop = false;
    const char * reason        = "skip";
};

// Decide whether a sliding-window probe during continuous background audio should invoke
// Stage-2 wake STT verification. Uses fast CPU Speaker-ID when speakers are enrolled so
// continuous TV/YouTube speech consumes 0 ms GPU STT and 0 false wakes while normal-volume
// household speech wakes immediately without silence gaps or yells.
inline ContinuousWakeSlideDecision decide_continuous_wake_slide(
    bool  has_enrolled_speakers,
    bool  speaker_blocked,
    float full_owner_cos,
    float peak_owner_cos,
    float peak_rms,
    float prominence_ratio) noexcept {
    if (speaker_blocked) {
        return {false, false, "self_blocked"};
    }
    if (has_enrolled_speakers) {
        const float best_cos = std::max(full_owner_cos, peak_owner_cos);
        if (best_cos >= 0.22f) {
            const bool prefer_peak = (peak_owner_cos > full_owner_cos + 0.05f);
            return {true, prefer_peak, prefer_peak ? "peak_owner_probe" : "owner_probe"};
        }
        // Fallback for clipped yells (which lower cosine) or un-enrolled guests speaking clearly above TV:
        if (prominence_ratio >= 1.75f && peak_rms >= 0.048f) {
            return {true, true, "foreground_prominence"};
        }
        return {false, false, "non_owner_background"};
    }
    // Speaker-agnostic mode (no enrolled speakers):
    if (prominence_ratio >= 1.32f && peak_rms >= 0.020f) {
        return {true, true, "agnostic_prominence"};
    }
    if (peak_rms >= 0.014f) {
        return {true, false, "agnostic_periodic"};
    }
    return {false, false, "quiet_floor"};
}

} // namespace llama_voice
