#pragma once

#include "llama_voice/voice_directives.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace llama_voice {

// ============================================================================
// Hybrid Cinema Actor Router & Breeze-TTS-2 / Qwen3-TTS persona helpers
// ============================================================================
struct BreezeActorRouter {
    static std::string to_lower(const std::string & s) {
        std::string out = s;
        for (char & c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return out;
    }

    static std::string trim(const std::string & s) {
        size_t b = 0, e = s.size();
        while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
        while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
        return s.substr(b, e - b);
    }

    static std::string strip_breeze_prefix(const std::string & voice) {
        const std::string low = to_lower(trim(voice));
        if (low.rfind("breeze:", 0) == 0) return trim(voice).substr(7);
        if (low == "breeze") return "S0";
        return trim(voice);
    }

    static std::string strip_preset_suffix(const std::string & voice) {
        std::string v = strip_breeze_prefix(voice);
        const std::string low = to_lower(v);
        static const char * kSuffixes[] = {"_fast", "_studio", "_brisk", "_mild"};
        for (const char * suf : kSuffixes) {
            const size_t sl = std::strlen(suf);
            if (low.size() > sl && low.compare(low.size() - sl, sl, suf) == 0) {
                return v.substr(0, v.size() - sl);
            }
        }
        return v;
    }

    static bool is_fast_preset(const std::string & voice) {
        const std::string low = to_lower(trim(voice));
        return low.size() > 5 && low.compare(low.size() - 5, 5, "_fast") == 0;
    }

    static bool is_breeze_speaker_slot(const std::string & voice) {
        const std::string v = to_lower(strip_breeze_prefix(voice));
        return v.size() == 2 && v[0] == 's' && v[1] >= '0' && v[1] <= '9';
    }

    static bool is_breeze_supported_lang(const std::string & lang) {
        const std::string l = to_lower(trim(lang));
        if (l.empty() || l == "auto") return true;
        if (l == "en" || l.rfind("en-", 0) == 0 || l.rfind("en_", 0) == 0 || l == "english") return true;
        if (l == "zh" || l.rfind("zh-", 0) == 0 || l == "chinese" || l == "mandarin") return true;
        // French, Arabic, BCS, Romanian, etc. are NOT natively supported by Breeze-TTS-2
        // (trained on EN/ZH) and must route to OmniVoice instead.
        return false;
    }

    // Detect native Breeze parenthetical vocal cues (e.g. "(laugh)", "(sigh)", "(clears throat)").
    // Bracketed cues like "[chuckle]" / "[laugh]" remain on Reverb/OmniVoice cue splicing unless
    // Breeze-TTS-2 is explicitly selected (via --breeze-voices, voice="breeze:*", or [instruct:...]).
    static bool has_inline_breeze_cue(const std::string & text) {
        const std::string low = to_lower(text);
        static const char * kParenCues[] = {
            "(laugh)", "(laughs)", "(chuckle)", "(chuckles)", "(sigh)", "(sighs)",
            "(clears throat)", "(gasp)", "(gasps)", "(snicker)", "(cough)", "(giggle)"
        };
        for (const char * c : kParenCues) {
            if (low.find(c) != std::string::npos) return true;
        }
        return false;
    }

    // Prepare text for Breeze-TTS-2:
    // - Strips [mood:...], [lang:...], [instruct:...], [pause:...] directives
    // - Converts bracketed vocal cues ([laugh], [sigh], [chuckle], [gasp]) to native Breeze cues ((laugh), (sigh), ...)
    // - Preserves existing parenthetical Breeze cues ((laugh), (sigh), (clears throat))
    static std::string prepare_breeze_text(const std::string & text, const VoiceDirectiveParseResult & parsed) {
        if (!parsed.had_directives) return text;
        std::string out;
        for (const auto & seg : parsed.segments) {
            if (seg.kind == VoiceSegment::Kind::Text && !seg.text.empty()) {
                if (!out.empty()) out.push_back(' ');
                out += seg.text;
            } else if (seg.kind == VoiceSegment::Kind::Cue) {
                const std::string c = to_lower(seg.text);
                std::string native_cue;
                if (c == "laugh" || c == "cackle" || c == "giggle") native_cue = "(laugh)";
                else if (c == "chuckle") native_cue = "(chuckle)";
                else if (c == "sigh") native_cue = "(sigh)";
                else if (c == "gasp") native_cue = "(gasp)";
                if (!native_cue.empty()) {
                    if (!out.empty()) out.push_back(' ');
                    out += native_cue;
                }
            }
        }
        return trim(out);
    }

    struct BreezeBeat {
        std::string text;
        std::string instruct;
        int         pause_before_ms = 0;
    };

    // Split a Breeze-TTS-2 script into acting beats ONLY when directives actually change
    // mood or instruct mid-utterance (or insert an explicit [pause:NNN]). Single-beat lines
    // collapse into 1 beat so normal replies pay zero extra prefill/stitching overhead.
    static std::vector<BreezeBeat> split_breeze_beats(
        const std::string &              raw_text,
        const VoiceDirectiveParseResult & parsed,
        const std::string &              voice_name        = {},
        const std::string &              explicit_instruct = {}) {
        std::vector<BreezeBeat> beats;
        if (!parsed.had_directives) {
            const std::string t = trim(raw_text);
            if (!t.empty()) beats.push_back({t, trim(explicit_instruct), 0});
            return beats;
        }
        auto resolve_seg_instruct = [&](const VoiceSegment & seg) -> std::string {
            if (!seg.instruct.empty()) return trim(seg.instruct);
            if (!seg.mood.empty()) return mood_to_breeze_instruct(seg.mood, voice_name);
            return trim(explicit_instruct);
        };
        int pending_pause_ms = 0;
        for (const auto & seg : parsed.segments) {
            if (seg.kind == VoiceSegment::Kind::Pause) {
                pending_pause_ms += std::clamp(seg.pause_ms, 0, 3000);
                continue;
            }
            std::string piece;
            if (seg.kind == VoiceSegment::Kind::Text) {
                piece = trim(seg.text);
            } else if (seg.kind == VoiceSegment::Kind::Cue) {
                const std::string c = to_lower(seg.text);
                if (c == "laugh" || c == "cackle" || c == "giggle") piece = "(laugh)";
                else if (c == "chuckle") piece = "(chuckle)";
                else if (c == "sigh") piece = "(sigh)";
                else if (c == "gasp") piece = "(gasp)";
                else if (c == "ahem" || c == "clears throat") piece = "(clears throat)";
            }
            if (piece.empty()) continue;
            const std::string seg_ins = resolve_seg_instruct(seg);
            if (!beats.empty() && pending_pause_ms == 0 &&
                (seg.kind == VoiceSegment::Kind::Cue || beats.back().instruct == seg_ins)) {
                beats.back().text += " " + piece;
            } else {
                beats.push_back({piece, seg_ins, pending_pause_ms});
                pending_pause_ms = 0;
            }
        }
        return beats;
    }

    // Map short [mood:...] tags to crisp Breeze-TTS-2 natural-language acting instructions.
    static std::string mood_to_breeze_instruct(const std::string & mood, const std::string & voice_name = "") {
        const std::string m = to_lower(trim(mood));
        const std::string root = to_lower(VoiceDirectives::split_voice_name(strip_preset_suffix(voice_name)).root_base);
        if (m.empty()) return {};
        if (root == "smith" || root == "agent_smith") {
            if (m == "whisper" || m == "hushed" || m == "quiet") {
                return "Speak in a cold, sinister, hushed whisper with clipped bureaucratic precision.";
            }
            if (m == "manic" || m == "unhinged" || m == "chaotic" || m == "angry") {
                return "Speak with cold, sneering amusement and obsessive theatrical intensity, clipped consonants, building into dark mocking contempt.";
            }
            if (m == "dark" || m == "gritty" || m == "brooding" || m == "ominous") {
                return "Speak in a low, menacing, icy baritone with slow deliberate pauses and cold simmering contempt.";
            }
            if (m == "amused" || m == "wry" || m == "dry" || m == "sarcastic") {
                return "Speak with clinical, icy deadpan superiority, clipped enunciation, and dry condescending amusement.";
            }
            if (m == "calm" || m == "composed" || m == "steady" || m == "cold" || m == "chilling") {
                return "Speak with cold, clipped, condescending bureaucratic precision, deliberate pauses, low menacing baritone, icy disdain.";
            }
        }
        if (root == "joker") {
            if (m == "manic" || m == "unhinged" || m == "chaotic" || m == "angry") {
                return "Speak with a gravelly, hoarse, raspy theatrical growl, creepy deliberate pauses, mocking cadence, and sinister unhinged amusement without shouting.";
            }
            if (m == "dark" || m == "gritty" || m == "brooding" || m == "ominous") {
                return "Speak in a low, gravelly, menacing rasp with unsettling pauses and dark mocking menace.";
            }
            if (m == "amused" || m == "wry" || m == "dry" || m == "sarcastic") {
                return "Speak with a raspy, teasing, darkly amused drawl and sharp mocking timing.";
            }
        }
        if (root == "jarvis") {
            if (m == "amused" || m == "wry" || m == "dry" || m == "sarcastic") {
                return "Speak with crisp British RP enunciation, poised aristocratic butler calm, and dry understated amusement.";
            }
            if (m == "calm" || m == "composed" || m == "steady" || m == "warm" || m == "friendly") {
                return "Speak with polished British RP diction, calm aristocratic poise, and attentive warmth.";
            }
            if (m == "whisper" || m == "hushed" || m == "quiet") {
                return "Speak in a hushed, discreet British RP whisper with calm composure.";
            }
        }
        if (root == "hal9000" || root == "hal") {
            if (m == "calm" || m == "composed" || m == "steady" || m == "cold" || m == "chilling" ||
                m == "dark" || m == "ominous" || m == "dry" || m == "amused") {
                return "Speak in an eerily calm, soft, polite, unhurried clinical monotone with quiet chilling precision.";
            }
        }
        if (root == "noir") {
            if (m == "dark" || m == "gritty" || m == "brooding" || m == "noir" || m == "dry" || m == "calm") {
                return "Speak in a low, gravelly, smoky, world-weary hardboiled detective deadpan with deliberate pauses.";
            }
        }
        if (root == "dimitri") {
            if (m == "whisper" || m == "hushed" || m == "quiet") {
                return "Speak in a hushed, conspiratorial French-accented baritone whisper with sly composure.";
            }
            if (m == "dark" || m == "gritty" || m == "brooding" || m == "ominous") {
                return "Speak in a deep, resonant, dramatic French-accented baritone with deliberate documentary pauses and sharp skeptical gravitas.";
            }
            if (m == "amused" || m == "wry" || m == "dry" || m == "sarc" || m == "sarcastic") {
                return "Speak with a dry, sharp, wry French baritone accent, deadpan Parisian wit, and crisp understated amusement.";
            }
            if (m == "calm" || m == "composed" || m == "steady" || m == "warm" || m == "friendly") {
                return "Speak in a calm, cultured, resonant French-accented baritone with composed warmth and measured pacing.";
            }
        }
        if (root == "atlas") {
            if (m == "whisper" || m == "hushed" || m == "quiet") {
                return "Speak softly like a deeply calming, soulful American storyteller in a warm low baritone whisper, gentle unhurried pauses, quiet reassuring intimacy, effortless natural human cadence.";
            }
            if (m == "dark" || m == "gritty" || m == "brooding" || m == "ominous") {
                return "Speak like a deeply calming, soulful American storyteller with a rich warm low baritone, quiet solemn gravity, unhurried thoughtful pauses, grounded steady wisdom, effortless natural human cadence.";
            }
            if (m == "amused" || m == "wry" || m == "dry" || m == "sarc" || m == "sarcastic") {
                return "Speak like a deeply calming, soulful American storyteller with a rich warm low baritone, gentle wry warmth and understated amusement, unhurried thoughtful pauses, effortless natural human cadence.";
            }
            if (m == "calm" || m == "composed" || m == "steady" || m == "warm" || m == "friendly") {
                return "Speak like a deeply calming, soulful American storyteller with a rich warm low baritone, unhurried thoughtful pauses, quiet reassuring wisdom, effortless natural human cadence, deeply soothing to listen to.";
            }
        }
        if (m == "whisper" || m == "hushed" || m == "quiet") {
            return "Speak in a hushed, intimate whisper.";
        }
        if (m == "manic" || m == "unhinged" || m == "chaotic") {
            return "Speak with erratic, raspy, theatrical manic energy and sharp comedic swings.";
        }
        if (m == "excited" || m == "urgent" || m == "energetic") {
            return "Speak with bright, urgent, excited energy and brisk pacing.";
        }
        if (m == "dark" || m == "gritty" || m == "brooding" || m == "noir") {
            return "Speak in a low, gritty, world-weary deadpan tone with deliberate pauses.";
        }
        if (m == "chilling" || m == "cold" || m == "ominous") {
            return "Speak with eerily calm, soft, unhurried precision.";
        }
        if (m == "amused" || m == "wry" || m == "dry" || m == "sarcastic") {
            return "Speak with dry, understated amusement and wry warmth.";
        }
        if (m == "warm" || m == "friendly" || m == "gentle") {
            return "Speak in a warm, relaxed, reassuring tone.";
        }
        if (m == "calm" || m == "composed" || m == "steady") {
            return "Speak in a calm, measured, composed tone.";
        }
        if (m == "sad" || m == "melancholy" || m == "tired") {
            return "Speak softly with quiet weariness and gentle restraint.";
        }
        if (m == "angry" || m == "firm" || m == "stern") {
            return "Speak with firm, sharp intensity and controlled authority.";
        }
        (void) voice_name;
        return "Speak with a " + m + " tone.";
    }

    // Optional persona default instruction when a voice is routed to Breeze-TTS-2 without an
    // explicit [mood:...] or [instruct:...] tag (keeps Dual-CFG timbre/pacing locked).
    static std::string default_breeze_instruct(const std::string & voice_name) {
        const std::string root = to_lower(VoiceDirectives::split_voice_name(strip_preset_suffix(voice_name)).root_base);
        if (root == "atlas") {
            return mood_to_breeze_instruct("calm", voice_name);
        }
        return {};
    }

    // Voices whose Breeze-TTS-2 delivery should run through LavaSR v2 (8.5 kHz -> 48 kHz)
    // and clean broadcast narrator EQ (de-mud 120/260 Hz, 2.6 kHz presence lift, smooth dynamics).
    // Raspy/breathy acting personas (Joker, Smith, HAL9000, Jarvis) stay raw 24 kHz BigVGAN.
    static bool uses_narrator_mastering(const std::string & voice_name) {
        const std::string root = to_lower(VoiceDirectives::split_voice_name(strip_preset_suffix(voice_name)).root_base);
        return root == "atlas";
    }

    // Resolve sibling <persona>-ref.wav and <persona>-ref.txt (auto-paired with <wav>.breeze.codes
    // inside BreezeTtsModel for 0 ms reference encoding without needing the Mimi encoder loaded).
    static bool resolve_persona_ref(
        const std::string &              voice_name,
        const std::vector<std::string> & search_dirs,
        const std::string &              fallback_ref_text,
        std::string &                    out_ref_wav,
        std::string &                    out_ref_text) {
        out_ref_wav.clear();
        out_ref_text.clear();
        if (voice_name.empty()) return false;
        const std::string stripped = strip_preset_suffix(voice_name);
        if (stripped.empty() || is_breeze_speaker_slot(stripped)) return false;
        if (stripped.find('/') != std::string::npos || stripped.find('\\') != std::string::npos ||
            stripped.find("..") != std::string::npos) {
            return false;
        }

        const auto split = VoiceDirectives::split_voice_name(stripped);
        std::vector<std::string> stems;
        stems.push_back(stripped);
        const std::string low_stripped = to_lower(stripped);
        if (low_stripped != stripped) stems.push_back(low_stripped);
        if (!split.root_base.empty() && split.root_base != stripped) {
            stems.push_back(split.root_base);
            const std::string low_root = to_lower(split.root_base);
            if (low_root != split.root_base) stems.push_back(low_root);
        }

        auto read_text_file = [](const std::filesystem::path & p) -> std::string {
            std::ifstream ifs(p);
            if (!ifs) return {};
            std::ostringstream ss;
            ss << ifs.rdbuf();
            return trim(ss.str());
        };

        // Pass 0 prefers a stem with a prebuilt <wav>.breeze.codes sidecar (0 ms ref_enc, works
        // without the Mimi encoder loaded on live servers); Pass 1 falls back to any matching WAV.
        // Optional <stem>-breeze-ref.wav overrides <stem>-ref.wav so non-English voices can pair
        // native non-English OmniVoice refs with a 2-stage English Breeze acting reference.
        std::error_code ec;
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto & dir : search_dirs) {
                if (dir.empty()) continue;
                const std::filesystem::path base_dir(dir);
                for (const auto & stem : stems) {
                    const std::pair<std::filesystem::path, std::filesystem::path> cands[] = {
                        { base_dir / (stem + "-breeze-ref.wav"), base_dir / (stem + "-breeze-ref.txt") },
                        { base_dir / (stem + "-ref.wav"),        base_dir / (stem + "-ref.txt") },
                        { base_dir / (stem + ".wav"),            base_dir / (stem + ".txt") },
                    };
                    for (const auto & [wav_cand, txt_cand] : cands) {
                        if (!std::filesystem::exists(wav_cand, ec) || ec) continue;
                        if (pass == 0) {
                            const auto codes_cand = std::filesystem::path(wav_cand.string() + ".breeze.codes");
                            if (!std::filesystem::exists(codes_cand, ec) || ec) continue;
                        }
                        out_ref_wav = wav_cand.string();
                        if (std::filesystem::exists(txt_cand, ec) && !ec) {
                            out_ref_text = read_text_file(txt_cand);
                        }
                        if (out_ref_text.empty()) {
                            out_ref_text = trim(fallback_ref_text);
                        }
                        return !out_ref_wav.empty();
                    }
                }
            }
        }
        return false;
    }

    // Apply ear-verified Dual-CFG defaults when both reference clone and direction prompt are active.
    static void apply_dual_cfg_defaults(
        float &             guidance_scale,
        float &             guidance_scale_ref,
        float &             guidance_scale_ins,
        bool                has_ref,
        bool                has_instruct,
        const std::string & voice_name = {}) {
        if (has_ref && has_instruct && guidance_scale_ref <= 0.0f && guidance_scale_ins <= 0.0f) {
            const std::string root = to_lower(VoiceDirectives::split_voice_name(strip_preset_suffix(voice_name)).root_base);
            if (root == "smith" || root == "agent_smith") {
                // Close-mic baritone refs over-saturate at ref=2.3; 1.9/1.6 boosts both WeSpeaker cosine and DNSMOS.
                guidance_scale_ref = 1.9f;
                guidance_scale_ins = 1.6f;
            } else if (root == "hal9000" || root == "hal") {
                // Steady clinical monotone across multi-sentence replies without mid-utterance delivery shift.
                guidance_scale_ref = 2.5f;
                guidance_scale_ins = 1.0f;
            } else if (root == "dimitri") {
                // 2-stage EN French-baritone bridge sweet spot (VOICE-PRODUCTION-PLAYBOOK.md).
                guidance_scale_ref = 2.1f;
                guidance_scale_ins = 1.6f;
            } else if (root == "atlas") {
                // Ear-verified calmbaritone soulful narrator Dual-CFG recipe (anchor_calm_baritone: ref=1.45, ins=2.40).
                guidance_scale_ref = 1.45f;
                guidance_scale_ins = 2.40f;
            } else {
                guidance_scale_ref = 2.3f;
                guidance_scale_ins = 1.5f;
            }
        }
        (void) guidance_scale;
    }

    static bool voice_matches_list(
        const std::string &              voice_name,
        bool                             all_flag,
        const std::vector<std::string> & list) {
        if (!all_flag && list.empty()) return false;
        if (is_fast_preset(voice_name)) return false;
        if (all_flag) return true;
        const std::string low  = to_lower(strip_breeze_prefix(voice_name));
        const std::string root = to_lower(VoiceDirectives::split_voice_name(strip_preset_suffix(voice_name)).root_base);
        for (const auto & v : list) {
            const std::string lv = to_lower(trim(v));
            if (!lv.empty() && (lv == low || lv == root)) return true;
        }
        return false;
    }

    static bool should_auto_route_breeze(
        const std::string &              text,
        const std::string &              voice_name,
        const std::string &              model_name,
        const std::string &              explicit_instruct,
        const std::string &              explicit_lang,
        bool                             breeze_voices_all,
        const std::vector<std::string> & breeze_voices_list,
        bool                             breeze_actor_auto,
        bool                             has_persona_ref) {
        const std::string vl = to_lower(trim(voice_name));
        const std::string ml = to_lower(trim(model_name));
        if (vl.rfind("breeze:", 0) == 0 || vl == "breeze") return true;
        if (ml.find("breeze") != std::string::npos) return true;

        const auto parsed = VoiceDirectives::parse_segments(text, "", "", explicit_lang, explicit_instruct);
        const std::string eff_lang = !explicit_lang.empty() ? explicit_lang : parsed.final_language;
        if (!is_breeze_supported_lang(eff_lang)) return false;

        if (voice_matches_list(voice_name, breeze_voices_all, breeze_voices_list) && has_persona_ref) {
            return true;
        }

        if (breeze_actor_auto && !is_fast_preset(voice_name)) {
            const bool has_cue  = has_inline_breeze_cue(text);
            const bool has_inst = !trim(explicit_instruct).empty() || !trim(parsed.final_instruct).empty();
            if ((has_cue || has_inst) && (has_persona_ref || is_breeze_speaker_slot(voice_name) || vl.empty())) {
                return true;
            }
        }
        return false;
    }
};

// ============================================================================
// Live Wake + Wyoming ASR Incident Diagnostics Ring Buffer (0 MiB VRAM, <16 KB)
// ============================================================================
struct WakeAsrTurnRecord {
    uint64_t    id             = 0;
    std::string time;
    std::string kind;          // "wake" | "asr"
    std::string model;         // wake model name or STT engine name
    std::string source;        // "dpdfnet", "room_filter", "raw", "vad_spotter", "followup", "wyoming-asr"
    bool        accepted       = true;
    std::string reason;        // stage2 reason or gate note
    float       peak           = 0.0f;
    std::string speaker;
    float       speaker_cos    = 0.0f;
    std::string wake_stt;
    int         handoff_ms     = 0;
    bool        has_cmd        = false;
    double      audio_s        = 0.0;
    double      stt_ms         = 0.0;
    double      total_ms       = 0.0;
    std::string eos_reason;
    float       avg_logprob    = 0.0f;
    float       snr_db         = 0.0f;
    std::string voxlock;       // "", "WIN(cos ...)", "skip", etc.
    std::string transcript;
    bool        custom_phrase  = false;
};

class WakeAsrTurnLog {
public:
    static constexpr size_t kMaxTurns = 32;

    static std::string esc_json(const std::string & s) {
        std::string out;
        out.reserve(s.size() + 8);
        for (unsigned char c : s) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\n': out += "\\n";  break;
                case '\r': out += "\\r";  break;
                case '\t': out += "\\t";  break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
                    break;
            }
        }
        return out;
    }

    void record(WakeAsrTurnRecord rec) {
        std::lock_guard<std::mutex> lk(mu_);
        rec.id = ++seq_;
        if (rec.kind == "wake") {
            if (rec.accepted) {
                ++wake_hits_;
                if (rec.source.find("vad_spotter") != std::string::npos) ++vad_spotter_hits_;
                if (rec.source.find("nearmiss") != std::string::npos) ++nearmiss_hits_;
                if (rec.custom_phrase) ++custom_phrase_hits_;
                if (rec.has_cmd) ++one_breath_handoffs_;
            } else {
                ++wake_rejects_;
            }
        } else if (rec.kind == "asr") {
            ++asr_turns_;
            if (rec.transcript.empty()) ++asr_empty_;
            if (rec.eos_reason.find("timeout") != std::string::npos) ++asr_timeouts_;
            if (rec.has_cmd) ++asr_one_breath_turns_;
            if (!rec.voxlock.empty()) {
                ++asr_voxlock_runs_;
                if (rec.voxlock.find("WIN") != std::string::npos) ++asr_voxlock_wins_;
            }
            if (rec.total_ms > 0.0) {
                asr_total_ms_sum_ += rec.total_ms;
                ++asr_total_ms_cnt_;
            }
        }
        ring_.push_back(std::move(rec));
        if (ring_.size() > kMaxTurns) ring_.pop_front();
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return ring_.size();
    }

    std::string build_recent_json(size_t limit = kMaxTurns, const std::string & kind_filter = "") const {
        if (limit == 0) limit = 1;
        if (limit > kMaxTurns) limit = kMaxTurns;
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<const WakeAsrTurnRecord *> matched;
        matched.reserve(ring_.size());
        for (auto it = ring_.rbegin(); it != ring_.rend() && matched.size() < limit; ++it) {
            if (!kind_filter.empty() && it->kind != kind_filter) continue;
            matched.push_back(&(*it));
        }
        std::ostringstream js;
        js << "{\"count\":" << matched.size()
           << ",\"capacity\":" << kMaxTurns
           << ",\"total_buffered\":" << ring_.size()
           << ",\"turns\":[";
        for (size_t i = 0; i < matched.size(); ++i) {
            const auto & r = *matched[i];
            if (i > 0) js << ",";
            js << "{\"id\":" << r.id
               << ",\"time\":\"" << esc_json(r.time) << "\""
               << ",\"kind\":\"" << esc_json(r.kind) << "\""
               << ",\"model\":\"" << esc_json(r.model) << "\""
               << ",\"source\":\"" << esc_json(r.source) << "\""
               << ",\"accepted\":" << (r.accepted ? "true" : "false")
               << ",\"reason\":\"" << esc_json(r.reason) << "\""
               << ",\"peak\":" << r.peak
               << ",\"speaker\":\"" << esc_json(r.speaker) << "\""
               << ",\"speaker_cos\":" << r.speaker_cos
               << ",\"wake_stt\":\"" << esc_json(r.wake_stt) << "\""
               << ",\"handoff_ms\":" << r.handoff_ms
               << ",\"has_cmd\":" << (r.has_cmd ? "true" : "false")
               << ",\"audio_s\":" << r.audio_s
               << ",\"stt_ms\":" << r.stt_ms
               << ",\"total_ms\":" << r.total_ms
               << ",\"eos_reason\":\"" << esc_json(r.eos_reason) << "\""
               << ",\"avg_logprob\":" << r.avg_logprob
               << ",\"snr_db\":" << r.snr_db
               << ",\"voxlock\":\"" << esc_json(r.voxlock) << "\""
               << ",\"transcript\":\"" << esc_json(r.transcript) << "\""
               << ",\"custom_phrase\":" << (r.custom_phrase ? "true" : "false")
               << "}";
        }
        js << "]}";
        return js.str();
    }

    std::string build_stats_json(
        const std::vector<std::string> & custom_phrases,
        const std::string &              wake_voxlock_mode,
        bool                             voxlock_loaded,
        uint64_t                         nearmiss_checked,
        uint64_t                         nearmiss_rescued,
        uint64_t                         vad_checked,
        uint64_t                         vad_rescued) const {
        std::lock_guard<std::mutex> lk(mu_);
        const double avg_asr_ms = (asr_total_ms_cnt_ > 0)
            ? (asr_total_ms_sum_ / static_cast<double>(asr_total_ms_cnt_))
            : 0.0;
        std::ostringstream js;
        js << "{\"buffered_turns\":" << ring_.size()
           << ",\"capacity\":" << kMaxTurns
           << ",\"wake_hits\":" << wake_hits_
           << ",\"wake_rejects\":" << wake_rejects_
           << ",\"vad_spotter_hits\":" << vad_spotter_hits_
           << ",\"nearmiss_hits\":" << nearmiss_hits_
           << ",\"nearmiss_checked\":" << nearmiss_checked
           << ",\"nearmiss_rescued\":" << nearmiss_rescued
           << ",\"vad_spotter_checked\":" << vad_checked
           << ",\"vad_spotter_rescued\":" << vad_rescued
           << ",\"custom_phrase_hits\":" << custom_phrase_hits_
           << ",\"one_breath_handoffs\":" << one_breath_handoffs_
           << ",\"asr_turns\":" << asr_turns_
           << ",\"asr_empty\":" << asr_empty_
           << ",\"asr_timeouts\":" << asr_timeouts_
           << ",\"asr_one_breath_turns\":" << asr_one_breath_turns_
           << ",\"asr_avg_total_ms\":" << avg_asr_ms
           << ",\"wake_voxlock_mode\":\"" << esc_json(wake_voxlock_mode) << "\""
           << ",\"voxlock_loaded\":" << (voxlock_loaded ? "true" : "false")
           << ",\"asr_voxlock_runs\":" << asr_voxlock_runs_
           << ",\"asr_voxlock_wins\":" << asr_voxlock_wins_
           << ",\"custom_phrases\":[";
        for (size_t i = 0; i < custom_phrases.size(); ++i) {
            if (i > 0) js << ",";
            js << "\"" << esc_json(BreezeActorRouter::trim(custom_phrases[i])) << "\"";
        }
        js << "]}";
        return js.str();
    }

private:
    mutable std::mutex            mu_;
    std::deque<WakeAsrTurnRecord> ring_;
    uint64_t                      seq_                  = 0;
    uint64_t                      wake_hits_            = 0;
    uint64_t                      wake_rejects_         = 0;
    uint64_t                      vad_spotter_hits_     = 0;
    uint64_t                      nearmiss_hits_        = 0;
    uint64_t                      custom_phrase_hits_   = 0;
    uint64_t                      one_breath_handoffs_  = 0;
    uint64_t                      asr_turns_            = 0;
    uint64_t                      asr_empty_            = 0;
    uint64_t                      asr_timeouts_         = 0;
    uint64_t                      asr_one_breath_turns_ = 0;
    uint64_t                      asr_voxlock_runs_     = 0;
    uint64_t                      asr_voxlock_wins_     = 0;
    double                        asr_total_ms_sum_     = 0.0;
    uint64_t                      asr_total_ms_cnt_     = 0;
};

} // namespace llama_voice
