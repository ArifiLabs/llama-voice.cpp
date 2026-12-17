#pragma once

// Live speaker-attributed streaming transcription (header-only, pure C++20, zero new deps).
//
// Fuses two independent streaming engines onto ONE absolute millisecond time base:
//   * Cohere Transcribe AlignAtt streaming STT: every committed token carries the 80 ms encoder
//     frame it attended to, relative to the CURRENT sliding window, so
//       abs_ms = stt_offset_ms + dropped_samples * 1000 / sample_rate + frame_idx * 80
//   * Nemotron-3-Diarization (Sortformer v3) AOSC streaming: per-frame speaker activity
//     probabilities for up to 8 overlapping arrival-ordered speaker slots at a native 10 ms step
//     (NemotronDiarStream::seconds_per_frame()).
//
// Committed words wait in a small pending queue until the diarizer timeline covers them, are then
// attributed to the dominant speaker slot (with simultaneous-overlap detection), merged into
// speaker turns (segments), and emitted as incremental LiveDiarizeDelta upserts keyed by
// segment_id. Speaker identities (enrolled names via WeSpeaker, guest_NNN, UI claims) bind to slots
// and retroactively relabel every past segment.
//
// Not thread-safe: one LiveDiarizeSession per live stream, calls serialized by the caller.

#include "llama_voice/cohere_asr.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace llama_voice {

inline constexpr int kLiveDiarizeMaxSlots = 8;

struct LiveDiarizeConfig {
    int    sample_rate               = 16000;
    int    max_speakers              = 8;      // clamped to [1, kLiveDiarizeMaxSlots]
    float  overlap_threshold         = 0.45f;  // >= 2 slots above this over a word => simultaneous overlap
    float  active_threshold          = 0.45f;  // slot counts as speaking (timeline mask, roster, solo gating)
    double min_turn_switch_ms        = 160.0;  // shorter words cannot steal the turn while the current speaker is active
    float  we_speaker_window_s       = 1.6f;   // min solo speech needed before a WeSpeaker probe
    float  we_speaker_min_interval_s = 1.5f;   // min spacing between probes of the same slot
    float  we_speaker_max_window_s   = 4.0f;   // max solo audio handed to WeSpeaker per probe
    float  probe_lookback_s          = 8.0f;   // solo speech must lie within this recent window
    float  probe_lock_score          = 0.62f;  // enrolled (non-guest) binding at/above this score => slow re-probing
    float  probe_relock_interval_s   = 30.0f;  // re-probe interval for locked slots
    double probe_min_run_ms          = 200.0;  // ignore solo runs shorter than this
    double probe_edge_trim_ms        = 20.0;   // trim each solo run edge to avoid turn-boundary bleed
    double timeline_step_ms          = 80.0;   // UI timeline decimation step (<= native step => pass-through)
    double history_ms                = 60000.0;// bounded rolling diarizer history
    double max_pending_ms            = 3000.0; // force-attribute words the diarizer has not covered after this (STT clock)
    double max_segment_gap_ms        = 1500.0; // same-speaker pause longer than this starts a new segment
    double max_segment_ms            = 15000.0;// cap segment length (subtitle friendly)
    double attrib_pad_ms             = 40.0;   // widen each word window by this on both sides
    double attrib_widen_ms           = 240.0;  // retry window widening when a word window is silent
    float  min_speaker_prob          = 0.15f;  // below this the word inherits the current speaker
    double stt_frame_ms              = 80.0;   // Cohere encoder frame (hop 160 * subsampling 8 @ 16 kHz)
    size_t max_segments              = 20000;  // bounded transcript (oldest dropped)
    bool   wait_for_diarizer         = true;   // false when no diarizer is loaded => words attribute immediately
};

struct LiveDiarizeWord {
    std::string      text;
    double           start_ms     = 0.0;
    double           end_ms       = 0.0;
    int              speaker_slot = -1;
    bool             is_overlap   = false;
    std::vector<int> overlapping_speakers;   // other slots simultaneously active (excludes speaker_slot)
    bool             space_before = true;    // false for CJK / continuation joins
    float            confidence   = 0.0f;    // mean diarizer probability of speaker_slot over the word
};

struct LiveDiarizeSegment {
    int64_t          segment_id   = 0;
    int              speaker_slot = 0;       // 0..7 (Nemotron arrival-order slot)
    std::string      speaker_label;          // "Speaker N" | enrolled name | "guest_NNN"
    std::string      display_name;           // friendly name (defaults to speaker_label)
    bool             is_guest     = false;
    bool             is_overlap   = false;
    std::vector<int> overlapping_speakers;   // OTHER slots active during overlapping words (sorted, unique)
    double           start_ms     = 0.0;
    double           end_ms       = 0.0;
    std::string      text;
    bool             is_final     = false;
    std::vector<LiveDiarizeWord> words;
};

struct LiveDiarizeTimelineFrame {
    double                                   time_ms     = 0.0;
    uint8_t                                  active_mask = 0;  // bit s set => slot s >= active_threshold
    std::array<float, kLiveDiarizeMaxSlots>  probs{};
};

struct LiveDiarizeSpeaker {
    int         slot           = 0;
    std::string label;                // "Speaker N" until bound
    std::string display_name;
    bool        is_guest       = false;
    bool        bound          = false; // identity bound by WeSpeaker / UI claim
    bool        pinned         = false; // user-claimed: automatic (probe) binds are ignored, no more probing
    float       score          = 0.0f;
    int         color_idx      = 0;
    double      first_seen_ms  = 0.0;
    double      last_active_ms = 0.0;
    double      speech_ms      = 0.0;
};

struct LiveDiarizeDelta {
    std::vector<LiveDiarizeSegment>       new_segments;      // created during this call (current state)
    std::vector<LiveDiarizeSegment>       updated_segments;  // pre-existing segments that changed
    std::vector<LiveDiarizeTimelineFrame> timeline_frames;   // decimated diarizer frames added by this call
    std::vector<int>                      active_speakers;   // slots active at the latest diarizer frame
    std::vector<LiveDiarizeSpeaker>       speaker_roster;    // every seen slot
    bool                                  roster_changed = false;
    double                                stt_time_ms    = 0.0;
    double                                diar_time_ms   = 0.0; // diarizer coverage end

    bool empty() const noexcept {
        return new_segments.empty() && updated_segments.empty() && timeline_frames.empty() && !roster_changed;
    }
    bool has_segments() const noexcept { return !new_segments.empty() || !updated_segments.empty(); }
};

// Deterministic word input (tests, or any STT engine with word timings).
struct LiveTimedWord {
    std::string text;
    double      start_ms           = 0.0;
    double      end_ms             = 0.0;
    bool        space_before       = true;
    bool        continues_previous = false; // subword piece glued to the previous word (no space)
};

struct LiveDiarizeExportOptions {
    bool include_speaker = true;
    bool finals_only     = false;
    bool mark_overlap    = false;  // appends " [overlap]" after the speaker name
};

namespace live_diarize_detail {

inline bool is_space_byte(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

inline std::string trim_ws(const std::string & s) {
    size_t a = 0;
    size_t b = s.size();
    while (a < b && is_space_byte(s[a])) ++a;
    while (b > a && is_space_byte(s[b - 1])) --b;
    return s.substr(a, b - a);
}

inline std::vector<std::string> split_ws(const std::string & s) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        if (is_space_byte(c)) {
            if (!cur.empty()) { out.push_back(cur); cur.clear(); }
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

inline std::string strip_all_ws(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) if (!is_space_byte(c)) out.push_back(c);
    return out;
}

// Decode one UTF-8 code point at s[i]; returns byte length (0 if invalid/incomplete).
inline size_t utf8_decode(const std::string & s, size_t i, uint32_t & cp) noexcept {
    const auto b0 = static_cast<unsigned char>(s[i]);
    size_t len = 0;
    if (b0 < 0x80)                { cp = b0; return 1; }
    else if ((b0 & 0xE0) == 0xC0) { cp = b0 & 0x1Fu; len = 2; }
    else if ((b0 & 0xF0) == 0xE0) { cp = b0 & 0x0Fu; len = 3; }
    else if ((b0 & 0xF8) == 0xF0) { cp = b0 & 0x07u; len = 4; }
    else return 0;
    if (i + len > s.size()) return 0;
    for (size_t k = 1; k < len; ++k) {
        const auto b = static_cast<unsigned char>(s[i + k]);
        if ((b & 0xC0) != 0x80) return 0;
        cp = (cp << 6) | (b & 0x3Fu);
    }
    if ((len == 2 && cp < 0x80) || (len == 3 && cp < 0x800) || (len == 4 && (cp < 0x10000 || cp > 0x10FFFF)) ||
        (cp >= 0xD800 && cp <= 0xDFFF)) {
        return 0;
    }
    return len;
}

inline uint32_t first_codepoint(const std::string & s) noexcept {
    for (size_t i = 0; i < s.size(); ++i) {
        if (is_space_byte(s[i])) continue;
        uint32_t cp = 0;
        return utf8_decode(s, i, cp) ? cp : 0u;
    }
    return 0u;
}

inline uint32_t last_codepoint(const std::string & s) noexcept {
    size_t end = s.size();
    while (end > 0 && is_space_byte(s[end - 1])) --end;
    if (end == 0) return 0u;
    size_t i = end - 1;
    for (int back = 0; back < 3 && i > 0 && (static_cast<unsigned char>(s[i]) & 0xC0) == 0x80; ++back) --i;
    uint32_t cp = 0;
    const size_t len = utf8_decode(s, i, cp);
    return (len != 0 && i + len == end) ? cp : 0u;
}

// Scripts written without inter-word spaces (each piece becomes its own attribution unit).
inline bool is_unspaced_script(uint32_t cp) noexcept {
    return (cp >= 0x2E80 && cp <= 0x9FFF) ||   // CJK radicals, kana, CJK ideographs
           (cp >= 0xAC00 && cp <= 0xD7AF) ||   // Hangul syllables (spaced, but pieces stay safe)
           (cp >= 0xF900 && cp <= 0xFAFF) ||   // CJK compatibility ideographs
           (cp >= 0xFF00 && cp <= 0xFFEF) ||   // full-width forms
           (cp >= 0x20000 && cp <= 0x2FFFF);   // CJK extension planes
}

inline std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (size_t i = 0; i < s.size();) {
        const auto c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\n': out += "\\n";  break;
                case '\r': out += "\\r";  break;
                case '\t': out += "\\t";  break;
                case '\b': out += "\\b";  break;
                case '\f': out += "\\f";  break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
            }
            ++i;
            continue;
        }
        uint32_t cp = 0;
        const size_t len = utf8_decode(s, i, cp);
        if (len == 0) { ++i; continue; } // drop invalid / incomplete UTF-8 bytes (always valid JSON)
        out.append(s, i, len);
        i += len;
    }
    return out;
}

// Fixed decimals with trailing zeros trimmed ("0.5", "0", "12.25").
inline std::string fmt_num(double v, int decimals = 3) {
    if (!std::isfinite(v)) return "0";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", decimals, v);
    std::string s(buf);
    if (s.find('.') != std::string::npos) {
        while (!s.empty() && s.back() == '0') s.pop_back();
        if (!s.empty() && s.back() == '.') s.pop_back();
    }
    if (s == "-0") s = "0";
    return s;
}

inline long long round_ms(double ms) noexcept {
    if (!std::isfinite(ms) || ms < 0.0) return 0;
    return std::llround(ms);
}

inline std::string fmt_timestamp(double ms, char frac_sep) {
    const long long t  = round_ms(ms);
    const long long h  = t / 3600000;
    const long long m  = (t / 60000) % 60;
    const long long s  = (t / 1000) % 60;
    const long long ms3 = t % 1000;
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%02lld:%02lld:%02lld%c%03lld", h, m, s, frac_sep, ms3);
    return buf;
}

inline std::string vtt_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '&')      out += "&amp;";
        else if (c == '<') out += "&lt;";
        else if (c == '>') out += "&gt;";
        else if (c == '\n' || c == '\r') out.push_back(' ');
        else out.push_back(c);
    }
    return out;
}

inline std::string int_list_json(const std::vector<int> & v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) out.push_back(',');
        out += std::to_string(v[i]);
    }
    out.push_back(']');
    return out;
}

} // namespace live_diarize_detail

class LiveDiarizeSession {
public:
    using DecodeFn = std::function<std::string(std::span<const int32_t>)>;
    using Probs    = std::array<float, kLiveDiarizeMaxSlots>;

    explicit LiveDiarizeSession(LiveDiarizeConfig cfg = {}) : cfg_(cfg) {
        cfg_.max_speakers = std::clamp(cfg_.max_speakers, 1, kLiveDiarizeMaxSlots);
        if (cfg_.sample_rate <= 0) cfg_.sample_rate = 16000;
        if (cfg_.stt_frame_ms <= 0.0) cfg_.stt_frame_ms = 80.0;
        reset();
    }

    void reset() {
        hist_.clear();
        have_diar_          = false;
        diar_covered_ms_    = 0.0;
        diar_consumed_      = 0;
        latest_p_.fill(0.0f);
        bucket_idx_         = std::numeric_limits<int64_t>::min();
        bucket_sum_.fill(0.0);
        bucket_n_           = 0;
        for (int s = 0; s < kLiveDiarizeMaxSlots; ++s) {
            SlotState & st = slots_[static_cast<size_t>(s)];
            st = SlotState{};
            st.spk.slot         = s;
            st.spk.label        = default_label(s);
            st.spk.display_name = st.spk.label;
            st.spk.color_idx    = s;
        }
        segs_.clear();
        next_seg_id_        = 1;
        pending_.clear();
        last_word_end_ms_   = 0.0;
        stt_now_ms_         = 0.0;
        last_stt_text_.clear();
        touched_.clear();
        call_first_new_id_  = 1;
        roster_changed_     = false;
    }

    const LiveDiarizeConfig & config() const noexcept { return cfg_; }

    // Switch to transcript-only attribution at runtime (e.g. diarizer failed mid-stream):
    // pending words are attributed on the next call instead of waiting max_pending_ms.
    void set_wait_for_diarizer(bool wait) noexcept { cfg_.wait_for_diarizer = wait; }

    static std::string default_label(int slot) { return "Speaker " + std::to_string(slot + 1); }

    // ------------------------------------------------------------------ diarizer input

    // Append [num_frames x num_speakers] frame-major probabilities starting at start_time_ms.
    // Frames older than the current coverage are ignored (idempotent re-feeds are safe).
    LiveDiarizeDelta ingest_diarizer_frames(
        double                 start_time_ms,
        double                 frame_step_ms,
        int                    num_frames,
        int                    num_speakers,
        std::span<const float> probs_flat) {
        begin_call();
        LiveDiarizeDelta d;
        if (frame_step_ms > 0.0 && num_frames > 0 && num_speakers > 0) {
            const size_t ns   = static_cast<size_t>(num_speakers);
            const size_t nfit = probs_flat.size() / ns;
            const size_t nf   = std::min(static_cast<size_t>(num_frames), nfit);
            const int    use  = std::min(num_speakers, cfg_.max_speakers);
            for (size_t f = 0; f < nf; ++f) {
                const double t = start_time_ms + static_cast<double>(f) * frame_step_ms;
                if (have_diar_ && t < diar_covered_ms_ - 0.5 * frame_step_ms) continue;
                RawFrame rf;
                rf.t_ms    = t;
                rf.step_ms = frame_step_ms;
                rf.p.fill(0.0f);
                for (int s = 0; s < use; ++s) {
                    float v = probs_flat[f * ns + static_cast<size_t>(s)];
                    if (!std::isfinite(v)) v = 0.0f;
                    rf.p[static_cast<size_t>(s)] = std::clamp(v, 0.0f, 1.0f);
                }
                hist_.push_back(rf);
                have_diar_       = true;
                diar_covered_ms_ = t + frame_step_ms;
                latest_p_        = rf.p;
                for (int s = 0; s < use; ++s) {
                    if (rf.p[static_cast<size_t>(s)] >= cfg_.active_threshold) {
                        ensure_seen(s, t);
                        SlotState & st = slots_[static_cast<size_t>(s)];
                        st.spk.speech_ms      += frame_step_ms;
                        st.spk.last_active_ms  = t + frame_step_ms;
                    }
                }
                push_timeline(rf, d.timeline_frames);
            }
            trim_history();
        }
        process_pending(false);
        end_call(d);
        return d;
    }

    // Convenience for NemotronDiarStream: pass the FULL growing frame_probs() vector every time;
    // only frames not yet consumed are ingested. A shrinking vector (stream reset) restarts the
    // consumed index; pass the new stream's absolute start as time_offset_ms in that case.
    LiveDiarizeDelta sync_diarizer_probs(
        const std::vector<float> & all_frame_probs,
        int                        num_speakers,
        double                     frame_step_ms,
        double                     time_offset_ms = 0.0) {
        if (num_speakers <= 0) {
            begin_call();
            LiveDiarizeDelta d;
            end_call(d);
            return d;
        }
        const int64_t total = static_cast<int64_t>(all_frame_probs.size() / static_cast<size_t>(num_speakers));
        if (total < diar_consumed_) diar_consumed_ = 0;
        const int64_t n0 = diar_consumed_;
        const int64_t n  = total - n0;
        diar_consumed_   = total;
        const size_t off = static_cast<size_t>(n0) * static_cast<size_t>(num_speakers);
        return ingest_diarizer_frames(
            time_offset_ms + static_cast<double>(n0) * frame_step_ms, frame_step_ms, static_cast<int>(n), num_speakers,
            std::span<const float>(all_frame_probs.data() + off, all_frame_probs.size() - off));
    }

    // ------------------------------------------------------------------ STT input

    // One Cohere AlignAtt update. prev_toks / prev_frames = copies of st.committed_toks /
    // st.committed_frames taken right BEFORE the stream_push()/stream_finish() that produced `upd`.
    // decode_fn = [&](std::span<const int32_t> t){ return cohere.decode_tokens(t); }.
    LiveDiarizeDelta ingest_stt_update(
        const CohereAsrStreamUpdate &  upd,
        const CohereAsrStreamState &   st,
        const std::vector<int32_t> &   prev_toks,
        const std::vector<int> &       prev_frames,
        const DecodeFn &               decode_fn,
        double                         stt_offset_ms = 0.0) {
        return ingest_stt_core(upd.new_tokens, upd.new_text, upd.text, upd.audio_time_s, upd.is_final, st,
                               prev_toks, prev_frames, decode_fn, stt_offset_ms);
    }

    // Whole stream_push() result in one call (recommended: call once per stream_push()).
    LiveDiarizeDelta ingest_stt_updates(
        const std::vector<CohereAsrStreamUpdate> & ups,
        const CohereAsrStreamState &               st,
        const std::vector<int32_t> &               prev_toks,
        const std::vector<int> &                   prev_frames,
        const DecodeFn &                           decode_fn,
        double                                     stt_offset_ms = 0.0) {
        int         n_new = 0;
        std::string new_text;
        std::string text;
        double      t_s      = 0.0;
        bool        is_final = false;
        for (const auto & u : ups) {
            n_new    += std::max(0, u.new_tokens);
            new_text += u.new_text;
            text      = u.text;
            t_s       = std::max(t_s, u.audio_time_s);
            is_final  = is_final || u.is_final;
        }
        if (ups.empty()) t_s = std::max(0.0, (stt_now_ms_ - stt_offset_ms) / 1000.0);
        return ingest_stt_core(n_new, new_text, text, t_s, is_final, st, prev_toks, prev_frames, decode_fn,
                               stt_offset_ms);
    }

    // Deterministic word-level input: words must be chronological; stt_now_ms = STT clock.
    LiveDiarizeDelta ingest_timed_words(const std::vector<LiveTimedWord> & words, double stt_now_ms, bool is_final = false) {
        begin_call();
        LiveDiarizeDelta d;
        add_words(words, stt_now_ms);
        process_pending(is_final);
        if (is_final) finalize_open_segment();
        end_call(d);
        return d;
    }

    // End of stream: attribute every pending word, close the open segment, flush the partial
    // timeline bucket.
    LiveDiarizeDelta finalize() {
        begin_call();
        LiveDiarizeDelta d;
        process_pending(true);
        finalize_open_segment();
        flush_bucket(d.timeline_frames);
        end_call(d);
        return d;
    }

    // ------------------------------------------------------------------ identity binding

    // Bind an identity to a slot and retroactively relabel all of its segments.
    // Empty label => revert to the anonymous "Speaker N".
    // pin = true for user claims (UI rename): the slot becomes pinned, later automatic binds
    // (pin = false, e.g. WeSpeaker probes) are ignored and the slot is no longer probed.
    // pin = true with an empty label unpins and reverts the slot.
    LiveDiarizeDelta bind_speaker_slot(int slot, const std::string & label, const std::string & display_name,
                                       bool is_guest, float score, bool pin = false) {
        begin_call();
        LiveDiarizeDelta d;
        if (slot >= 0 && slot < kLiveDiarizeMaxSlots && slot < cfg_.max_speakers &&
            (pin || !slots_[static_cast<size_t>(slot)].spk.pinned)) {
            apply_binding(slot, label, display_name, is_guest, score, !label.empty());
            if (pin) slots_[static_cast<size_t>(slot)].spk.pinned = !label.empty();
        }
        end_call(d);
        return d;
    }

    // Rename an identity everywhere (e.g. UI claims guest_001 as "Sara"): every slot bound to
    // old_label is rebound to new_label (score kept), with retroactive relabel.
    LiveDiarizeDelta rebind_label(const std::string & old_label, const std::string & new_label,
                                  const std::string & display_name, bool is_guest, bool pin = false) {
        begin_call();
        LiveDiarizeDelta d;
        if (!old_label.empty()) {
            for (int s = 0; s < cfg_.max_speakers; ++s) {
                const SlotState & st = slots_[static_cast<size_t>(s)];
                if (st.seen && st.spk.label == old_label) {
                    apply_binding(s, new_label, display_name, is_guest, st.spk.score, !new_label.empty());
                    SlotState & mst = slots_[static_cast<size_t>(s)];
                    if (pin) mst.spk.pinned = !new_label.empty();
                    else if (new_label.empty()) mst.spk.pinned = false;
                }
            }
        }
        end_call(d);
        return d;
    }

    // ------------------------------------------------------------------ WeSpeaker probing

    // True when `slot` has >= we_speaker_window_s of solo (non-overlapping) speech in the last
    // probe_lookback_s and was not probed too recently (locked enrolled slots re-probe slowly).
    bool should_probe_speaker_slot(int slot, double now_ms) const {
        if (slot < 0 || slot >= kLiveDiarizeMaxSlots || slot >= cfg_.max_speakers) return false;
        const SlotState & st = slots_[static_cast<size_t>(slot)];
        if (!st.seen || st.spk.pinned) return false;
        if (st.probed) {
            const double since = now_ms - st.last_probe_ms;
            const bool   locked = st.spk.bound && !st.spk.is_guest && st.spk.score >= cfg_.probe_lock_score;
            const double need = 1000.0 * static_cast<double>(locked ? cfg_.probe_relock_interval_s
                                                                    : cfg_.we_speaker_min_interval_s);
            if (since < need) return false;
        }
        const double t0 = now_ms - 1000.0 * static_cast<double>(cfg_.probe_lookback_s);
        double solo = 0.0;
        for (const auto & r : solo_runs(slot, t0, now_ms)) solo += r.second - r.first;
        return solo + 1e-6 >= 1000.0 * static_cast<double>(cfg_.we_speaker_window_s);
    }

    std::vector<int> probe_candidates(double now_ms) const {
        std::vector<int> out;
        for (int s = 0; s < cfg_.max_speakers; ++s) {
            if (should_probe_speaker_slot(s, now_ms)) out.push_back(s);
        }
        std::stable_sort(out.begin(), out.end(), [this](int a, int b) {
            return slots_[static_cast<size_t>(a)].spk.last_active_ms > slots_[static_cast<size_t>(b)].spk.last_active_ms;
        });
        return out;
    }

    void mark_slot_probed(int slot, double now_ms) {
        if (slot < 0 || slot >= kLiveDiarizeMaxSlots) return;
        SlotState & st   = slots_[static_cast<size_t>(slot)];
        st.probed        = true;
        st.last_probe_ms = now_ms;
    }

    // Concatenate the most recent solo speech of `slot` (up to max_s seconds, chronological order)
    // from a caller-held rolling 16 kHz buffer whose first sample is at audio_start_ms.
    std::vector<float> extract_clean_slot_audio(int slot, std::span<const float> audio, double audio_start_ms,
                                                double max_s = 0.0) const {
        std::vector<float> out;
        if (slot < 0 || slot >= kLiveDiarizeMaxSlots || slot >= cfg_.max_speakers || audio.empty()) return out;
        const double sr       = static_cast<double>(cfg_.sample_rate);
        const double audio_end = audio_start_ms + static_cast<double>(audio.size()) * 1000.0 / sr;
        const double target   = 1000.0 * (max_s > 0.0 ? max_s : static_cast<double>(cfg_.we_speaker_max_window_s));
        const auto   runs     = solo_runs(slot, audio_start_ms, audio_end);
        std::vector<std::pair<size_t, size_t>> picks;
        double got = 0.0;
        for (auto it = runs.rbegin(); it != runs.rend() && got < target; ++it) {
            double a = it->first;
            double b = it->second;
            if (b - a > target - got) a = b - (target - got);
            const size_t i0 = to_sample(a, audio_start_ms, audio.size());
            const size_t i1 = to_sample(b, audio_start_ms, audio.size());
            if (i1 <= i0) continue;
            picks.emplace_back(i0, i1);
            got += b - a;
        }
        std::reverse(picks.begin(), picks.end());
        size_t total = 0;
        for (const auto & p : picks) total += p.second - p.first;
        out.reserve(total);
        for (const auto & p : picks) {
            out.insert(out.end(), audio.begin() + static_cast<std::ptrdiff_t>(p.first),
                       audio.begin() + static_cast<std::ptrdiff_t>(p.second));
        }
        return out;
    }

    // Solo (non-overlapping) speech runs of `slot` within [t0_ms, t1_ms], edge-trimmed and
    // filtered by probe_min_run_ms.
    std::vector<std::pair<double, double>> solo_runs(int slot, double t0_ms, double t1_ms) const {
        std::vector<std::pair<double, double>> raw;
        if (slot < 0 || slot >= kLiveDiarizeMaxSlots || slot >= cfg_.max_speakers || hist_.empty() || t1_ms <= t0_ms) return raw;
        auto it = std::partition_point(hist_.begin(), hist_.end(),
                                       [t0_ms](const RawFrame & f) { return f.t_ms + f.step_ms <= t0_ms; });
        for (; it != hist_.end() && it->t_ms < t1_ms; ++it) {
            if (!is_solo(it->p, slot)) continue;
            const double a = std::max(it->t_ms, t0_ms);
            const double b = std::min(it->t_ms + it->step_ms, t1_ms);
            if (b <= a) continue;
            if (!raw.empty() && std::fabs(raw.back().second - a) < 0.5 * it->step_ms) {
                raw.back().second = b;
            } else {
                raw.emplace_back(a, b);
            }
        }
        std::vector<std::pair<double, double>> out;
        for (auto r : raw) {
            r.first  += cfg_.probe_edge_trim_ms;
            r.second -= cfg_.probe_edge_trim_ms;
            if (r.second - r.first >= cfg_.probe_min_run_ms) out.push_back(r);
        }
        return out;
    }

    // ------------------------------------------------------------------ accessors

    const std::deque<LiveDiarizeSegment> & segments() const noexcept { return segs_; }
    std::vector<LiveDiarizeSegment> all_segments() const { return {segs_.begin(), segs_.end()}; }
    size_t pending_words() const noexcept { return pending_.size(); }
    double diar_covered_ms() const noexcept { return have_diar_ ? diar_covered_ms_ : 0.0; }
    double stt_time_ms() const noexcept { return stt_now_ms_; }
    size_t history_frames() const noexcept { return hist_.size(); }

    std::vector<LiveDiarizeSpeaker> roster() const {
        std::vector<LiveDiarizeSpeaker> out;
        for (int s = 0; s < cfg_.max_speakers; ++s) {
            const SlotState & st = slots_[static_cast<size_t>(s)];
            if (st.seen) out.push_back(st.spk);
        }
        return out;
    }

    const LiveDiarizeSpeaker & speaker(int slot) const {
        return slots_[static_cast<size_t>(std::clamp(slot, 0, kLiveDiarizeMaxSlots - 1))].spk;
    }

    std::vector<int> active_speakers() const {
        std::vector<int> out;
        if (!have_diar_) return out;
        for (int s = 0; s < cfg_.max_speakers; ++s) {
            if (latest_p_[static_cast<size_t>(s)] >= cfg_.active_threshold) out.push_back(s);
        }
        return out;
    }

    // Duration-weighted mean probabilities over [t0_ms, t1_ms); returns covered duration (ms).
    double mean_probs(double t0_ms, double t1_ms, Probs & out) const {
        out.fill(0.0f);
        if (hist_.empty() || t1_ms <= t0_ms) return 0.0;
        std::array<double, kLiveDiarizeMaxSlots> acc{};
        double wsum = 0.0;
        auto it = std::partition_point(hist_.begin(), hist_.end(),
                                       [t0_ms](const RawFrame & f) { return f.t_ms + f.step_ms <= t0_ms; });
        for (; it != hist_.end() && it->t_ms < t1_ms; ++it) {
            const double w = std::min(it->t_ms + it->step_ms, t1_ms) - std::max(it->t_ms, t0_ms);
            if (w <= 0.0) continue;
            for (size_t s = 0; s < acc.size(); ++s) acc[s] += w * static_cast<double>(it->p[s]);
            wsum += w;
        }
        if (wsum > 0.0) {
            for (size_t s = 0; s < acc.size(); ++s) out[s] = static_cast<float>(acc[s] / wsum);
        }
        return wsum;
    }

    // ------------------------------------------------------------------ formatters

    static std::string speaker_name(const LiveDiarizeSegment & seg) {
        return seg.display_name.empty() ? seg.speaker_label : seg.display_name;
    }

    static std::string format_srt(const std::vector<LiveDiarizeSegment> & segs, const LiveDiarizeExportOptions & o = {}) {
        using namespace live_diarize_detail;
        std::string out;
        int idx = 0;
        for (const auto & s : segs) {
            if (s.text.empty() || (o.finals_only && !s.is_final)) continue;
            const double end = std::max(s.end_ms, s.start_ms + 50.0);
            out += std::to_string(++idx);
            out += '\n';
            out += fmt_timestamp(s.start_ms, ',') + " --> " + fmt_timestamp(end, ',') + '\n';
            out += cue_prefix(s, o) + one_line(s.text) + "\n\n";
        }
        return out;
    }

    static std::string format_vtt(const std::vector<LiveDiarizeSegment> & segs, const LiveDiarizeExportOptions & o = {}) {
        using namespace live_diarize_detail;
        std::string out = "WEBVTT\n\n";
        for (const auto & s : segs) {
            if (s.text.empty() || (o.finals_only && !s.is_final)) continue;
            const double end = std::max(s.end_ms, s.start_ms + 50.0);
            out += fmt_timestamp(s.start_ms, '.') + " --> " + fmt_timestamp(end, '.') + '\n';
            if (o.include_speaker) {
                std::string name = vtt_escape(speaker_name(s));
                if (o.mark_overlap && s.is_overlap) name += " [overlap]";
                out += "<v " + name + ">";
            }
            out += vtt_escape(s.text) + "\n\n";
        }
        return out;
    }

    // "[HH:MM:SS] Name: text" lines.
    static std::string format_text(const std::vector<LiveDiarizeSegment> & segs, const LiveDiarizeExportOptions & o = {}) {
        using namespace live_diarize_detail;
        std::string out;
        for (const auto & s : segs) {
            if (s.text.empty() || (o.finals_only && !s.is_final)) continue;
            out += "[" + fmt_timestamp(s.start_ms, ',').substr(0, 8) + "] " + cue_prefix(s, o) + one_line(s.text) + '\n';
        }
        return out;
    }

    static std::string word_to_json(const LiveDiarizeWord & w) {
        using namespace live_diarize_detail;
        std::string j = "{\"text\":\"" + json_escape(w.text) + "\"";
        j += ",\"start_ms\":" + std::to_string(round_ms(w.start_ms));
        j += ",\"end_ms\":" + std::to_string(round_ms(w.end_ms));
        j += ",\"speaker_slot\":" + std::to_string(w.speaker_slot);
        j += std::string(",\"is_overlap\":") + (w.is_overlap ? "true" : "false");
        j += ",\"overlapping_speakers\":" + int_list_json(w.overlapping_speakers);
        j += ",\"confidence\":" + fmt_num(w.confidence, 3) + "}";
        return j;
    }

    static std::string segment_to_json(const LiveDiarizeSegment & s, bool include_words = false) {
        using namespace live_diarize_detail;
        std::string j = "{\"segment_id\":" + std::to_string(s.segment_id);
        j += ",\"speaker_slot\":" + std::to_string(s.speaker_slot);
        j += ",\"speaker_label\":\"" + json_escape(s.speaker_label) + "\"";
        j += ",\"display_name\":\"" + json_escape(speaker_name(s)) + "\"";
        j += std::string(",\"is_guest\":") + (s.is_guest ? "true" : "false");
        j += std::string(",\"is_overlap\":") + (s.is_overlap ? "true" : "false");
        j += ",\"overlapping_speakers\":" + int_list_json(s.overlapping_speakers);
        j += ",\"start_ms\":" + std::to_string(round_ms(s.start_ms));
        j += ",\"end_ms\":" + std::to_string(round_ms(s.end_ms));
        j += ",\"text\":\"" + json_escape(s.text) + "\"";
        j += std::string(",\"is_final\":") + (s.is_final ? "true" : "false");
        if (include_words) {
            j += ",\"words\":[";
            for (size_t i = 0; i < s.words.size(); ++i) {
                if (i) j.push_back(',');
                j += word_to_json(s.words[i]);
            }
            j.push_back(']');
        }
        j.push_back('}');
        return j;
    }

    static std::string speaker_to_json(const LiveDiarizeSpeaker & sp) {
        using namespace live_diarize_detail;
        std::string j = "{\"slot\":" + std::to_string(sp.slot);
        j += ",\"label\":\"" + json_escape(sp.label) + "\"";
        j += ",\"display_name\":\"" + json_escape(sp.display_name.empty() ? sp.label : sp.display_name) + "\"";
        j += std::string(",\"is_guest\":") + (sp.is_guest ? "true" : "false");
        j += std::string(",\"bound\":") + (sp.bound ? "true" : "false");
        j += std::string(",\"pinned\":") + (sp.pinned ? "true" : "false");
        j += ",\"score\":" + fmt_num(sp.score, 3);
        j += ",\"color_idx\":" + std::to_string(sp.color_idx);
        j += ",\"first_seen_ms\":" + std::to_string(round_ms(sp.first_seen_ms));
        j += ",\"last_active_ms\":" + std::to_string(round_ms(sp.last_active_ms));
        j += ",\"speech_ms\":" + std::to_string(round_ms(sp.speech_ms)) + "}";
        return j;
    }

    // {"t":1234,"mask":3,"p":[0.91,0.02,0,0,0,0,0,0]}
    static std::string timeline_frame_to_json(const LiveDiarizeTimelineFrame & f) {
        using namespace live_diarize_detail;
        std::string j = "{\"t\":" + std::to_string(round_ms(f.time_ms));
        j += ",\"mask\":" + std::to_string(static_cast<unsigned>(f.active_mask));
        j += ",\"p\":[";
        for (size_t s = 0; s < f.probs.size(); ++s) {
            if (s) j.push_back(',');
            j += fmt_num(static_cast<double>(f.probs[s]), 3);
        }
        j += "]}";
        return j;
    }

    static std::string segments_to_json(const std::vector<LiveDiarizeSegment> & segs, bool include_words = false) {
        std::string j = "[";
        for (size_t i = 0; i < segs.size(); ++i) {
            if (i) j.push_back(',');
            j += segment_to_json(segs[i], include_words);
        }
        j.push_back(']');
        return j;
    }

    static std::string roster_to_json(const std::vector<LiveDiarizeSpeaker> & r) {
        std::string j = "[";
        for (size_t i = 0; i < r.size(); ++i) {
            if (i) j.push_back(',');
            j += speaker_to_json(r[i]);
        }
        j.push_back(']');
        return j;
    }

    static std::string timeline_to_json(const std::vector<LiveDiarizeTimelineFrame> & frames) {
        std::string j = "[";
        for (size_t i = 0; i < frames.size(); ++i) {
            if (i) j.push_back(',');
            j += timeline_frame_to_json(frames[i]);
        }
        j.push_back(']');
        return j;
    }

    // new_segments followed by updated_segments, as one upsert array.
    static std::string delta_segments_to_json(const LiveDiarizeDelta & d, bool include_words = false) {
        std::vector<LiveDiarizeSegment> all;
        all.reserve(d.new_segments.size() + d.updated_segments.size());
        all.insert(all.end(), d.new_segments.begin(), d.new_segments.end());
        all.insert(all.end(), d.updated_segments.begin(), d.updated_segments.end());
        return segments_to_json(all, include_words);
    }

private:
    struct RawFrame {
        double t_ms    = 0.0;
        double step_ms = 10.0;
        Probs  p{};
    };

    struct SlotState {
        bool               seen          = false;
        bool               probed        = false;
        double             last_probe_ms = 0.0;
        LiveDiarizeSpeaker spk;
    };

    LiveDiarizeConfig                        cfg_;
    std::deque<RawFrame>                     hist_;
    bool                                     have_diar_        = false;
    double                                   diar_covered_ms_  = 0.0;
    int64_t                                  diar_consumed_    = 0;
    Probs                                    latest_p_{};
    int64_t                                  bucket_idx_       = 0;
    std::array<double, kLiveDiarizeMaxSlots> bucket_sum_{};
    int                                      bucket_n_         = 0;
    std::array<SlotState, kLiveDiarizeMaxSlots> slots_{};
    std::deque<LiveDiarizeSegment>           segs_;
    int64_t                                  next_seg_id_      = 1;
    std::deque<LiveDiarizeWord>              pending_;
    double                                   last_word_end_ms_ = 0.0;
    double                                   stt_now_ms_       = 0.0;
    std::string                              last_stt_text_;
    std::vector<int64_t>                     touched_;
    int64_t                                  call_first_new_id_ = 1;
    bool                                     roster_changed_   = false;

    // ---- export helpers

    static std::string one_line(const std::string & s) {
        std::string out = s;
        for (char & c : out) if (c == '\n' || c == '\r') c = ' ';
        return out;
    }

    static std::string cue_prefix(const LiveDiarizeSegment & s, const LiveDiarizeExportOptions & o) {
        if (!o.include_speaker) return {};
        std::string p = one_line(speaker_name(s));
        if (o.mark_overlap && s.is_overlap) p += " [overlap]";
        return p + ": ";
    }

    // ---- call bookkeeping

    void begin_call() {
        touched_.clear();
        call_first_new_id_ = next_seg_id_;
        roster_changed_    = false;
    }

    void touch(int64_t id) { touched_.push_back(id); }

    LiveDiarizeSegment * find_seg(int64_t id) {
        if (segs_.empty()) return nullptr;
        const int64_t idx = id - segs_.front().segment_id;
        if (idx < 0 || idx >= static_cast<int64_t>(segs_.size())) return nullptr;
        return &segs_[static_cast<size_t>(idx)];
    }

    void end_call(LiveDiarizeDelta & d) {
        std::sort(touched_.begin(), touched_.end());
        touched_.erase(std::unique(touched_.begin(), touched_.end()), touched_.end());
        for (int64_t id : touched_) {
            const LiveDiarizeSegment * s = find_seg(id);
            if (!s) continue;
            if (id >= call_first_new_id_) d.new_segments.push_back(*s);
            else                          d.updated_segments.push_back(*s);
        }
        touched_.clear();
        d.active_speakers = active_speakers();
        d.speaker_roster  = roster();
        d.roster_changed  = roster_changed_;
        d.stt_time_ms     = stt_now_ms_;
        d.diar_time_ms    = diar_covered_ms();
    }

    // ---- roster

    void ensure_seen(int slot, double t_ms) {
        SlotState & st = slots_[static_cast<size_t>(slot)];
        if (st.seen) return;
        st.seen              = true;
        st.spk.first_seen_ms = std::max(0.0, t_ms);
        roster_changed_      = true;
    }

    void apply_binding(int slot, const std::string & label, const std::string & display_name, bool is_guest,
                       float score, bool bound) {
        SlotState & st = slots_[static_cast<size_t>(slot)];
        if (!st.seen) {
            st.seen              = true;
            st.spk.first_seen_ms = 0.0;
        }
        if (bound) {
            st.spk.label        = label;
            st.spk.display_name = display_name.empty() ? label : display_name;
            st.spk.is_guest     = is_guest;
            st.spk.bound        = true;
            st.spk.score        = score;
        } else {
            st.spk.label        = default_label(slot);
            st.spk.display_name = st.spk.label;
            st.spk.is_guest     = false;
            st.spk.bound        = false;
            st.spk.score        = 0.0f;
        }
        roster_changed_ = true;
        for (auto & seg : segs_) {
            if (seg.speaker_slot != slot) continue;
            if (seg.speaker_label == st.spk.label && seg.display_name == st.spk.display_name &&
                seg.is_guest == st.spk.is_guest) {
                continue;
            }
            seg.speaker_label = st.spk.label;
            seg.display_name  = st.spk.display_name;
            seg.is_guest      = st.spk.is_guest;
            touch(seg.segment_id);
        }
    }

    bool is_solo(const Probs & p, int slot) const noexcept {
        if (p[static_cast<size_t>(slot)] < cfg_.active_threshold) return false;
        for (int j = 0; j < cfg_.max_speakers; ++j) {
            if (j != slot && p[static_cast<size_t>(j)] >= cfg_.overlap_threshold) return false;
        }
        return true;
    }

    size_t to_sample(double t_ms, double audio_start_ms, size_t n) const noexcept {
        const double x = (t_ms - audio_start_ms) * static_cast<double>(cfg_.sample_rate) / 1000.0;
        if (!(x > 0.0)) return 0;
        const auto i = static_cast<size_t>(std::llround(x));
        return std::min(i, n);
    }

    // ---- timeline

    LiveDiarizeTimelineFrame make_tl_frame(double t, const Probs & p) const {
        LiveDiarizeTimelineFrame f;
        f.time_ms = t;
        f.probs   = p;
        for (int s = 0; s < cfg_.max_speakers; ++s) {
            if (p[static_cast<size_t>(s)] >= cfg_.active_threshold) {
                f.active_mask = static_cast<uint8_t>(f.active_mask | (1u << s));
            }
        }
        return f;
    }

    void flush_bucket(std::vector<LiveDiarizeTimelineFrame> & out) {
        if (bucket_n_ <= 0) return;
        Probs p{};
        for (size_t s = 0; s < p.size(); ++s) p[s] = static_cast<float>(bucket_sum_[s] / static_cast<double>(bucket_n_));
        out.push_back(make_tl_frame(static_cast<double>(bucket_idx_) * cfg_.timeline_step_ms, p));
        bucket_sum_.fill(0.0);
        bucket_n_ = 0;
    }

    void push_timeline(const RawFrame & rf, std::vector<LiveDiarizeTimelineFrame> & out) {
        const double tl = cfg_.timeline_step_ms;
        if (!(tl > rf.step_ms + 1e-9)) {
            out.push_back(make_tl_frame(rf.t_ms, rf.p));
            return;
        }
        const auto b = static_cast<int64_t>(std::floor((rf.t_ms + 1e-6) / tl));
        if (bucket_n_ > 0 && b != bucket_idx_) flush_bucket(out);
        bucket_idx_ = b;
        for (size_t s = 0; s < bucket_sum_.size(); ++s) bucket_sum_[s] += static_cast<double>(rf.p[s]);
        ++bucket_n_;
        if (rf.t_ms + rf.step_ms >= static_cast<double>(b + 1) * tl - 1e-6) flush_bucket(out);
    }

    void trim_history() {
        const double keep_from = diar_covered_ms_ - std::max(cfg_.history_ms, 1000.0);
        while (!hist_.empty() && hist_.front().t_ms + hist_.front().step_ms < keep_from) hist_.pop_front();
    }

    // ---- words -> pending -> segments

    void add_words(const std::vector<LiveTimedWord> & words, double stt_now_ms) {
        using namespace live_diarize_detail;
        stt_now_ms_ = std::max(stt_now_ms_, stt_now_ms);
        for (const auto & w : words) {
            const double a = std::max(0.0, w.start_ms);
            const double b = std::max(a, w.end_ms);
            if (w.continues_previous) {
                if (w.text.empty() && b <= a) continue;
                if (!pending_.empty()) {
                    pending_.back().text  += w.text;
                    pending_.back().end_ms = std::max(pending_.back().end_ms, b);
                    last_word_end_ms_      = std::max(last_word_end_ms_, b);
                    continue;
                }
                if (!segs_.empty() && !segs_.back().words.empty()) {
                    LiveDiarizeSegment & seg = segs_.back();
                    seg.words.back().text  += w.text;
                    seg.words.back().end_ms = std::max(seg.words.back().end_ms, b);
                    seg.text               += w.text;
                    seg.end_ms              = std::max(seg.end_ms, b);
                    last_word_end_ms_       = std::max(last_word_end_ms_, b);
                    touch(seg.segment_id);
                    continue;
                }
            }
            const std::string t = trim_ws(w.text);
            if (t.empty()) continue;
            LiveDiarizeWord lw;
            lw.text         = t;
            lw.start_ms     = a;
            lw.end_ms       = b;
            lw.space_before = w.space_before;
            pending_.push_back(std::move(lw));
            last_word_end_ms_ = std::max(last_word_end_ms_, b);
        }
    }

    void process_pending(bool force_all) {
        while (!pending_.empty()) {
            const LiveDiarizeWord & w = pending_.front();
            const bool covered = have_diar_ && (w.end_ms + cfg_.attrib_pad_ms <= diar_covered_ms_ + 1e-6);
            const bool timeout = (stt_now_ms_ - w.end_ms) >= cfg_.max_pending_ms;
            if (!(force_all || covered || timeout || !cfg_.wait_for_diarizer)) break;
            LiveDiarizeWord word = std::move(pending_.front());
            pending_.pop_front();
            place_word(std::move(word));
        }
    }

    LiveDiarizeSegment * open_segment() {
        if (segs_.empty() || segs_.back().is_final) return nullptr;
        return &segs_.back();
    }

    int inherit_slot() const {
        if (!segs_.empty()) return segs_.back().speaker_slot;
        return 0;
    }

    void place_word(LiveDiarizeWord w) {
        Probs m{};
        double a = w.start_ms - cfg_.attrib_pad_ms;
        double b = std::max(w.end_ms, w.start_ms + 10.0) + cfg_.attrib_pad_ms;
        double cov = mean_probs(a, b, m);
        auto argmax = [this](const Probs & p) {
            int best = 0;
            for (int s = 1; s < cfg_.max_speakers; ++s) {
                if (p[static_cast<size_t>(s)] > p[static_cast<size_t>(best)]) best = s;
            }
            return best;
        };
        int dom = argmax(m);
        if (cov <= 0.0 || m[static_cast<size_t>(dom)] < cfg_.min_speaker_prob) {
            a -= cfg_.attrib_widen_ms;
            b += cfg_.attrib_widen_ms;
            cov = mean_probs(a, b, m);
            dom = argmax(m);
        }
        const bool known = cov > 0.0 && m[static_cast<size_t>(dom)] >= cfg_.min_speaker_prob;
        if (!known) {
            m.fill(0.0f);
            dom = inherit_slot();
        }
        w.speaker_slot = dom;
        w.confidence   = known ? m[static_cast<size_t>(dom)] : 0.0f;

        LiveDiarizeSegment * cur = open_segment();
        if (cur && cur->speaker_slot != dom && known) {
            const double dur = w.end_ms - w.start_ms;
            if (dur < cfg_.min_turn_switch_ms && m[static_cast<size_t>(cur->speaker_slot)] >= cfg_.active_threshold) {
                w.speaker_slot = cur->speaker_slot;  // short word cannot steal an active speaker's turn
                w.confidence   = m[static_cast<size_t>(cur->speaker_slot)];
            }
        }
        const int slot = w.speaker_slot;
        if (known) {
            int n_over = 0;
            for (int s = 0; s < cfg_.max_speakers; ++s) {
                if (m[static_cast<size_t>(s)] >= cfg_.overlap_threshold) ++n_over;
            }
            if (n_over >= 2) {
                w.is_overlap = true;
                for (int s = 0; s < cfg_.max_speakers; ++s) {
                    if (s != slot && m[static_cast<size_t>(s)] >= cfg_.overlap_threshold) w.overlapping_speakers.push_back(s);
                }
            }
        }
        ensure_seen(slot, w.start_ms);

        if (cur) {
            const bool same    = cur->speaker_slot == slot;
            const bool gap_ok  = (w.start_ms - cur->end_ms) <= cfg_.max_segment_gap_ms;
            const bool len_ok  = (w.end_ms - cur->start_ms) <= cfg_.max_segment_ms;
            if (same && gap_ok && len_ok) {
                append_word(*cur, std::move(w));
                return;
            }
            cur->is_final = true;
            touch(cur->segment_id);
        }
        LiveDiarizeSegment seg;
        seg.segment_id   = next_seg_id_++;
        seg.speaker_slot = slot;
        const LiveDiarizeSpeaker & sp = slots_[static_cast<size_t>(slot)].spk;
        seg.speaker_label = sp.label;
        seg.display_name  = sp.display_name;
        seg.is_guest      = sp.is_guest;
        seg.start_ms      = w.start_ms;
        seg.end_ms        = w.end_ms;
        append_word(seg, std::move(w));
        segs_.push_back(std::move(seg));
        touch(segs_.back().segment_id);
        while (segs_.size() > std::max<size_t>(1, cfg_.max_segments)) segs_.pop_front();
    }

    void append_word(LiveDiarizeSegment & seg, LiveDiarizeWord w) {
        if (!seg.text.empty() && w.space_before) seg.text.push_back(' ');
        seg.text  += w.text;
        seg.start_ms = std::min(seg.start_ms, w.start_ms);
        seg.end_ms   = std::max(seg.end_ms, w.end_ms);
        if (w.is_overlap) {
            seg.is_overlap = true;
            for (int s : w.overlapping_speakers) {
                if (s != seg.speaker_slot) seg.overlapping_speakers.push_back(s);
            }
            std::sort(seg.overlapping_speakers.begin(), seg.overlapping_speakers.end());
            seg.overlapping_speakers.erase(std::unique(seg.overlapping_speakers.begin(), seg.overlapping_speakers.end()),
                                           seg.overlapping_speakers.end());
        }
        touch(seg.segment_id);
        seg.words.push_back(std::move(w));
    }

    void finalize_open_segment() {
        if (LiveDiarizeSegment * cur = open_segment()) {
            cur->is_final = true;
            touch(cur->segment_id);
        }
    }

    // ---- Cohere token -> timed word mapping

    static size_t diff_new_count(const std::vector<int32_t> & prev, const std::vector<int> & prev_frames,
                                 const std::vector<int32_t> & cur, const std::vector<int> & cur_frames, size_t n) {
        // No slide: prev is an exact prefix (tokens and frames) of cur.
        if (prev.size() <= n && std::equal(prev.begin(), prev.end(), cur.begin())) {
            const size_t nf = std::min({prev_frames.size(), cur_frames.size(), prev.size()});
            if (std::equal(prev_frames.begin(), prev_frames.begin() + static_cast<std::ptrdiff_t>(nf), cur_frames.begin())) {
                return n - prev.size();
            }
        }
        // Window slide: a suffix of prev (kept from the last word start) is a prefix of cur.
        for (size_t k = 1; k <= prev.size(); ++k) {
            const size_t m = prev.size() - k;
            if (m <= n && std::equal(prev.begin() + static_cast<std::ptrdiff_t>(k), prev.end(), cur.begin())) return n - m;
        }
        return n;
    }

    LiveDiarizeDelta ingest_stt_core(
        int                            n_new_hint,
        const std::string &            new_text,
        const std::string &            full_text,
        double                         audio_time_s,
        bool                           is_final,
        const CohereAsrStreamState &   st,
        const std::vector<int32_t> &   prev_toks,
        const std::vector<int> &       prev_frames,
        const DecodeFn &               decode_fn,
        double                         stt_offset_ms) {
        using namespace live_diarize_detail;
        begin_call();
        LiveDiarizeDelta d;
        const double now_ms = stt_offset_ms + audio_time_s * 1000.0;

        // Effective new text (guards a revised/full final text, e.g. phonetic snap on finish).
        std::string eff_new = new_text;
        if (!last_stt_text_.empty() && !full_text.empty() && full_text.rfind(last_stt_text_, 0) != 0 &&
            trim_ws(new_text) == trim_ws(full_text)) {
            const auto old_w = split_ws(last_stt_text_);
            const auto all_w = split_ws(full_text);
            eff_new.clear();
            for (size_t i = old_w.size(); i < all_w.size(); ++i) eff_new += " " + all_w[i];
        }
        if (!full_text.empty()) last_stt_text_ = full_text;
        const std::string eff_trim = trim_ws(eff_new);

        // 1) Exact-timestamp words from newly committed tokens.
        std::vector<LiveTimedWord> words;
        const auto & C = st.committed_toks;
        const auto & F = st.committed_frames;
        const size_t n = std::min(C.size(), F.size());
        size_t n_new = std::min(static_cast<size_t>(std::max(0, n_new_hint)), n);
        if (n_new == 0 && !eff_trim.empty() && n > 0) n_new = diff_new_count(prev_toks, prev_frames, C, F, n);
        if (n_new > 0 && decode_fn) {
            const double base_ms = stt_offset_ms + static_cast<double>(st.dropped_samples) * 1000.0 /
                                                       static_cast<double>(cfg_.sample_rate);
            const size_t a0 = n - n_new;
            std::string prev_full = a0 > 0 ? decode_fn(std::span<const int32_t>(C.data(), a0)) : std::string();
            for (size_t i = a0; i < n; ++i) {
                const std::string full = decode_fn(std::span<const int32_t>(C.data(), i + 1));
                std::string piece;
                bool        starts_space = false;
                if (full.size() >= prev_full.size() && full.compare(0, prev_full.size(), prev_full) == 0) {
                    piece = full.substr(prev_full.size());
                    starts_space = !piece.empty() && is_space_byte(piece.front());
                } else {
                    piece = decode_fn(std::span<const int32_t>(C.data() + i, 1));
                    starts_space = true;
                }
                prev_full = full;
                const double t0 = base_ms + static_cast<double>(std::max(0, F[i])) * cfg_.stt_frame_ms;
                const double t1 = t0 + cfg_.stt_frame_ms;
                const std::string tp = trim_ws(piece);
                if (tp.empty()) {
                    if (!words.empty()) words.back().end_ms = std::max(words.back().end_ms, t1);
                    continue;
                }
                const uint32_t fcp       = first_codepoint(tp);
                const std::string & prev_txt = words.empty() ? last_tail_text() : words.back().text;
                const bool prev_unspaced = is_unspaced_script(last_codepoint(prev_txt));
                const bool cjk           = is_unspaced_script(fcp);
                const bool new_word      = (i == 0) || starts_space || cjk || prev_unspaced;
                if (new_word) {
                    LiveTimedWord w;
                    w.text         = tp;
                    w.start_ms     = t0;
                    w.end_ms       = t1;
                    w.space_before = starts_space || (i == 0 && !(cjk || prev_unspaced));
                    words.push_back(std::move(w));
                } else if (!words.empty()) {
                    words.back().text  += piece;
                    words.back().start_ms = std::min(words.back().start_ms, t0);
                    words.back().end_ms   = std::max(words.back().end_ms, t1);
                } else {
                    LiveTimedWord w;
                    w.text               = piece;
                    w.start_ms           = t0;
                    w.end_ms             = t1;
                    w.space_before       = false;
                    w.continues_previous = true;
                    words.push_back(std::move(w));
                }
            }
        }

        // 2) Text not explained by tokens (stream_finish reset / evicted tokens): spread evenly.
        std::string recovered;
        for (const auto & w : words) {
            if (!recovered.empty() && w.space_before) recovered.push_back(' ');
            recovered += w.text;
        }
        std::string head;
        {
            const std::string r_ns = strip_all_ws(recovered);
            const std::string e_ns = strip_all_ws(eff_trim);
            if (r_ns.empty()) {
                head = eff_trim;
            } else if (e_ns.size() > r_ns.size() && e_ns.compare(e_ns.size() - r_ns.size(), r_ns.size(), r_ns) == 0) {
                size_t need = r_ns.size();
                size_t cut  = eff_trim.size();
                while (cut > 0 && need > 0) {
                    --cut;
                    if (!is_space_byte(eff_trim[cut])) --need;
                }
                head = trim_ws(eff_trim.substr(0, cut));
            }
        }
        if (!head.empty()) {
            const auto hw = split_ws(head);
            const double t_a = std::max(last_word_end_ms_, stt_offset_ms);
            double t_b = words.empty() ? now_ms : words.front().start_ms;
            const double min_span = 80.0 * static_cast<double>(hw.size());
            if (t_b - t_a < min_span) t_b = t_a + min_span;
            const double step = (t_b - t_a) / static_cast<double>(hw.size());
            std::vector<LiveTimedWord> hv;
            for (size_t i = 0; i < hw.size(); ++i) {
                LiveTimedWord w;
                w.text     = hw[i];
                w.start_ms = t_a + step * static_cast<double>(i);
                w.end_ms   = t_a + step * static_cast<double>(i + 1);
                hv.push_back(std::move(w));
            }
            if (!words.empty() && words.front().continues_previous) words.front().continues_previous = false;
            words.insert(words.begin(), hv.begin(), hv.end());
        }

        add_words(words, now_ms);
        process_pending(is_final);
        if (is_final) {
            finalize_open_segment();
            last_stt_text_.clear();  // stream_finish resets the Cohere state; next utterance restarts text
        }
        end_call(d);
        return d;
    }

    const std::string & last_tail_text() const {
        static const std::string empty;
        if (!pending_.empty()) return pending_.back().text;
        if (!segs_.empty() && !segs_.back().words.empty()) return segs_.back().words.back().text;
        return empty;
    }
};

} // namespace llama_voice
