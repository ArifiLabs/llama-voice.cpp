#pragma once

#include "llama_voice/cohere_asr.hpp"
#include "llama_voice/speaker_id.hpp"

#include <algorithm>
#include <cmath>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace llama_voice {

// Group Cohere 10 ms word-level timestamps into natural utterance/speaker turns for
// diarization and multi-cue SRT/VTT subtitles.
inline std::vector<std::tuple<double, double, std::string>> group_cohere_words_into_turns(
    const std::vector<CohereAsrWord> & words,
    const std::string &                full_text,
    double                             audio_s,
    double                             pause_split_s = 0.35,
    double                             min_sent_s    = 0.85,
    double                             max_turn_s    = 10.0) {
    std::vector<std::tuple<double, double, std::string>> turns;
    if (words.empty()) {
        if (!full_text.empty()) {
            turns.emplace_back(0.0, std::max(0.0, audio_s), full_text);
        }
        return turns;
    }

    double cur_start = words[0].start_s;
    double cur_end   = words[0].end_s;
    std::string cur_txt = words[0].word;

    auto ends_sentence = [](const std::string & w) -> bool {
        if (w.empty()) return false;
        const char c = w.back();
        return c == '.' || c == '!' || c == '?';
    };

    for (size_t i = 1; i < words.size(); ++i) {
        const auto & w = words[i];
        const double gap = w.start_s - cur_end;
        const double dur = cur_end - cur_start;
        const bool prev_sent = ends_sentence(words[i - 1].word);
        const bool should_split =
            (gap >= pause_split_s) ||
            (prev_sent && dur >= min_sent_s) ||
            (dur >= max_turn_s);
        if (should_split && !cur_txt.empty()) {
            turns.emplace_back(cur_start, std::max(cur_end, cur_start + 0.05), cur_txt);
            cur_start = w.start_s;
            cur_end   = w.end_s;
            cur_txt   = w.word;
        } else {
            cur_end = std::max(cur_end, w.end_s);
            if (!cur_txt.empty()) cur_txt.push_back(' ');
            cur_txt += w.word;
        }
    }
    if (!cur_txt.empty()) {
        turns.emplace_back(cur_start, std::max(cur_end, cur_start + 0.05), cur_txt);
    }
    return turns;
}

// Lightweight RMS pause-based speech turn splitter used as a zero-VRAM fallback for
// multi-speaker diarization when Cohere is loaded with --stt-no-align.
inline std::vector<std::pair<size_t, size_t>> split_audio_speech_turns(
    std::span<const float> audio,
    uint32_t               sample_rate,
    double                 min_pause_s = 0.30,
    double                 min_turn_s  = 0.45,
    float                  rms_thresh  = 0.012f) {
    std::vector<std::pair<size_t, size_t>> turns;
    if (audio.empty() || sample_rate == 0) return turns;

    const size_t hop = std::max<size_t>(1, static_cast<size_t>(sample_rate) / 50); // 20 ms frames
    const size_t n_frames = (audio.size() + hop - 1) / hop;
    std::vector<uint8_t> voiced(n_frames, 0);
    for (size_t f = 0; f < n_frames; ++f) {
        const size_t a = f * hop;
        const size_t b = std::min(audio.size(), a + hop);
        double sum = 0.0;
        for (size_t i = a; i < b; ++i) sum += static_cast<double>(audio[i]) * audio[i];
        const float rms = static_cast<float>(std::sqrt(sum / static_cast<double>(std::max<size_t>(1, b - a))));
        if (rms >= rms_thresh) voiced[f] = 1;
    }

    const size_t min_pause_f = std::max<size_t>(1, static_cast<size_t>(std::lround(min_pause_s * 50.0)));
    const size_t min_turn_f  = std::max<size_t>(1, static_cast<size_t>(std::lround(min_turn_s * 50.0)));
    const size_t pad_samp    = static_cast<size_t>(0.08 * static_cast<double>(sample_rate));

    // Close tiny unvoiced gaps (< min_pause_f) inside the same turn
    size_t f = 0;
    while (f < n_frames) {
        if (voiced[f]) { ++f; continue; }
        size_t j = f;
        while (j < n_frames && !voiced[j]) ++j;
        if (f > 0 && j < n_frames && (j - f) < min_pause_f) {
            for (size_t k = f; k < j; ++k) voiced[k] = 1;
        }
        f = j;
    }

    f = 0;
    while (f < n_frames) {
        if (!voiced[f]) { ++f; continue; }
        size_t j = f;
        while (j < n_frames && voiced[j]) ++j;
        if (j - f >= min_turn_f) {
            const size_t s0 = f * hop;
            const size_t s1 = std::min(audio.size(), j * hop);
            const size_t a  = (s0 > pad_samp) ? (s0 - pad_samp) : 0;
            const size_t b  = std::min(audio.size(), s1 + pad_samp);
            turns.emplace_back(a, b);
        }
        f = j;
    }
    return turns;
}

// Merge adjacent diarized turns spoken by the same speaker across tiny pauses.
inline std::vector<DiarizedSegment> merge_adjacent_same_speaker(
    const std::vector<DiarizedSegment> & in,
    double                               max_gap_s = 0.65) {
    std::vector<DiarizedSegment> out;
    out.reserve(in.size());
    for (const auto & seg : in) {
        if (!out.empty() && out.back().speaker == seg.speaker &&
            (seg.start_s - out.back().end_s) <= max_gap_s) {
            const double d0 = std::max(0.1, out.back().end_s - out.back().start_s);
            const double d1 = std::max(0.1, seg.end_s - seg.start_s);
            out.back().score = static_cast<float>((out.back().score * d0 + seg.score * d1) / (d0 + d1));
            out.back().end_s = std::max(out.back().end_s, seg.end_s);
            if (!seg.text.empty()) {
                if (!out.back().text.empty()) out.back().text.push_back(' ');
                out.back().text += seg.text;
            }
        } else {
            out.push_back(seg);
        }
    }
    return out;
}

} // namespace llama_voice
