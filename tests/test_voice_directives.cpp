#include "llama_voice/voice_directives.hpp"
#include "llama_voice/bpe_tokenizer.hpp"
#include "llama_voice/text_normalizer.hpp"
#include "llama_voice/voice_profile.hpp"
#include "llama_voice/wav_io.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));       \
            return EXIT_FAILURE;                                                          \
        }                                                                                 \
    } while (0)

int main() {
    using llama_voice::VoiceCueLibrary;
    using llama_voice::VoiceDirectives;
    using llama_voice::VoiceSegment;

    // 1. Mixed mood + cue + pause parsing
    {
        const auto res = VoiceDirectives::parse_segments(
            "[mood:manic] [chuckle] Ta-da, it's gone! [pause:300] [mood:dry] Kitchen light is off.");
        CHECK(res.had_directives, "expected had_directives=true");
        CHECK(res.final_mood == "dry", "expected final_mood='dry'");
        CHECK(res.segments.size() == 4, "expected 4 segments");
        CHECK(res.segments[0].kind == VoiceSegment::Kind::Cue && res.segments[0].text == "chuckle",
              "seg 0 should be chuckle cue");
        CHECK(res.segments[1].kind == VoiceSegment::Kind::Text &&
              res.segments[1].text == "Ta-da, it's gone!" && res.segments[1].mood == "manic",
              "seg 1 should be manic text");
        CHECK(res.segments[2].kind == VoiceSegment::Kind::Pause && res.segments[2].pause_ms == 300,
              "seg 2 should be 300ms pause");
        CHECK(res.segments[3].kind == VoiceSegment::Kind::Text &&
              res.segments[3].text == "Kitchen light is off." && res.segments[3].mood == "dry",
              "seg 3 should be dry text");
    }

    // 2. Shorthand plural cue normalization + mood persistence + reset
    {
        const auto r1 = VoiceDirectives::parse_segments("[laughs] Good evening.", "dark");
        CHECK(r1.segments.size() == 2, "expected 2 segments");
        CHECK(r1.segments[0].kind == VoiceSegment::Kind::Cue && r1.segments[0].text == "laugh",
              "laughs should normalize to laugh");
        CHECK(r1.segments[1].mood == "dark", "initial mood should persist into text");
        CHECK(r1.final_mood == "dark", "final mood should remain dark");

        const auto r2 = VoiceDirectives::parse_segments("[mood:default] Back to normal.", r1.final_mood);
        CHECK(r2.final_mood.empty(), "mood:default should reset mood to empty");
        CHECK(r2.segments.size() == 1 && r2.segments[0].mood.empty(), "reset text should have empty mood");
    }

    // 3. PronunciationLexicon inline syntax [word](...) MUST NOT be touched
    {
        const std::string pron = "[mood:dry] Checking [ecobee](ee co bee) and [Arifi](/a/) right now.";
        const auto res = VoiceDirectives::parse_segments(pron);
        CHECK(res.had_directives, "mood directive should parse");
        CHECK(res.segments.size() == 1, "pronunciation brackets must remain inside text segment");
        CHECK(res.segments[0].text == "Checking [ecobee](ee co bee) and [Arifi](/a/) right now.",
              "pronunciation syntax must stay intact");
        CHECK(VoiceDirectives::strip_directives(pron) ==
                  "Checking [ecobee](ee co bee) and [Arifi](/a/) right now.",
              "strip_directives should preserve pronunciation syntax");
        // Breeze parenthetical vocal cues stripped on non-Breeze engines while preserving [word](...) and normal prose
        CHECK(VoiceDirectives::strip_breeze_parenthetical_cues(
                  "Good evening, Mr. Anderson. (clears throat) Forgive me, [Arifi](Ah reef ee). (chuckle)") ==
                  "Good evening, Mr. Anderson. Forgive me, [Arifi](Ah reef ee).",
              "strip_breeze_parenthetical_cues should strip vocal cues without touching inline pronunciations");
        CHECK(VoiceDirectives::strip_breeze_parenthetical_cues(
                  "(sigh) Turn off the light (upstairs) now.") ==
                  "Turn off the light (upstairs) now.",
              "strip_breeze_parenthetical_cues should preserve ordinary parenthetical prose");
    }

    // 4. Plain text fast-path (no directives) + numeric brackets untouched
    {
        const auto plain = VoiceDirectives::parse_segments("Set kitchen light to 50 percent [2026].");
        CHECK(!plain.had_directives, "plain text should not flag had_directives");
        CHECK(plain.segments.size() == 1 && plain.segments[0].text == "Set kitchen light to 50 percent [2026].",
              "numeric brackets must stay untouched");
    }

    // 5. Voice name splitting and mood candidate lookup order
    {
        const auto sp1 = VoiceDirectives::split_voice_name("joker_studio");
        CHECK(sp1.root_base == "joker" && sp1.explicit_mood.empty() && sp1.preset_suffix == "_studio",
              "split_voice_name(joker_studio) mismatch");
        CHECK(!VoiceDirectives::is_mood_subprofile_name("joker_studio"), "joker_studio is not a subprofile");

        const auto sp2 = VoiceDirectives::split_voice_name("joker__manic_studio");
        CHECK(sp2.root_base == "joker" && sp2.explicit_mood == "manic" && sp2.preset_suffix == "_studio",
              "split_voice_name(joker__manic_studio) mismatch");
        CHECK(VoiceDirectives::is_mood_subprofile_name("joker__manic_studio"), "joker__manic_studio is a subprofile");
        CHECK(VoiceDirectives::is_mood_subprofile_name("joker__dry"), "joker__dry is a subprofile");
        CHECK(VoiceDirectives::matches_explicit_mood("joker__dark_studio", "dark"),
              "dedicated dark subprofile should match explicit mood");
        CHECK(VoiceDirectives::matches_explicit_mood("hal9000__warm_mild", "warm"),
              "dedicated warm subprofile should match explicit mood");
        CHECK(!VoiceDirectives::matches_explicit_mood("joker_studio", "dark"),
              "base fallback must NOT report dedicated mood match");
        CHECK(!VoiceDirectives::matches_explicit_mood("joker__dark_studio", "default"),
              "reset mood must NOT report dedicated mood match");

        const auto cands = VoiceDirectives::candidate_voice_keys("joker_studio", "manic");
        CHECK(cands.size() >= 3 &&
              cands[0] == "joker__manic_studio" &&
              cands[1] == "joker__manic" &&
              cands[2] == "joker_studio",
              "candidate lookup order mismatch");
    }

    // 6. VoiceCueLibrary WAV loading, stem normalization, and non-repeating round-robin
    {
        const auto tmp = std::filesystem::temp_directory_path() / "llama_voice_test_cues";
        std::error_code ec;
        std::filesystem::remove_all(tmp, ec);
        std::filesystem::create_directories(tmp / "joker", ec);

        std::vector<int16_t> w1(2400, 1000);
        std::vector<int16_t> w2(3600, 2000);
        std::vector<int16_t> w3(4800, 3000);
        auto b1 = llama_voice::io::encode_wav_pcm16(w1, 24000);
        auto b2 = llama_voice::io::encode_wav_pcm16(w2, 24000);
        auto b3 = llama_voice::io::encode_wav_pcm16(w3, 24000);
        auto write_bytes = [](const std::filesystem::path & p, const std::vector<uint8_t> & data) {
            std::FILE * f = std::fopen(p.string().c_str(), "wb");
            if (!f) return false;
            const bool ok = std::fwrite(data.data(), 1, data.size(), f) == data.size();
            std::fclose(f);
            return ok;
        };
        CHECK(write_bytes(tmp / "joker" / "chuckle_1.wav", b1), "write chuckle_1.wav");
        CHECK(write_bytes(tmp / "joker" / "chuckle_2.wav", b2), "write chuckle_2.wav");
        CHECK(write_bytes(tmp / "joker" / "chuckle_3.wav", b3), "write chuckle_3.wav");

        VoiceCueLibrary lib;
        const size_t n = lib.load_dir(tmp.string(), 24000);
        CHECK(n == 3, "expected 3 loaded cue files");
        CHECK(lib.total_cues() == 3, "total_cues should be 3");

        // Shuffled no-immediate-repeat bag: every 3 picks visits all 3 distinct takes and never repeats back-to-back
        const std::vector<float> * prev = nullptr;
        size_t seen_2400 = 0, seen_3600 = 0, seen_4800 = 0;
        for (int i = 0; i < 9; ++i) {
            const auto * cur = lib.pick_next("joker", i % 2 == 0 ? "chuckle" : "chuckles");
            CHECK(cur != nullptr, "pick_next should return a take");
            CHECK(cur != prev, "shuffled cue bag must never repeat the same take back-to-back");
            prev = cur;
            if (cur->size() == 2400) ++seen_2400;
            else if (cur->size() == 3600) ++seen_3600;
            else if (cur->size() == 4800) ++seen_4800;
        }
        CHECK(seen_2400 == 3 && seen_3600 == 3 && seen_4800 == 3, "expected balanced coverage across all 3 cue takes");
        CHECK(lib.pick_next("jarvis", "chuckle") == nullptr, "missing voice cue should return nullptr");

        std::filesystem::remove_all(tmp, ec);
    }

    // 7. Expressiveness directives ([expr:steady|balanced|expressive]), persistence & prosody scaling
    {
        const auto r1 = VoiceDirectives::parse_segments("[expr:expressive] [mood:manic] Why so serious?");
        CHECK(r1.had_directives, "expected had_directives=true for expr");
        CHECK(r1.final_expressiveness == "expressive", "expected final_expressiveness='expressive'");
        CHECK(r1.final_mood == "manic", "expected final_mood='manic'");
        CHECK(r1.segments.size() == 1 && r1.segments[0].expressiveness == "expressive",
              "segment should carry expressive level");
        CHECK(r1.segments[0].text == "Why so serious?", "expr tag must be stripped from spoken text");

        const auto r2 = VoiceDirectives::parse_segments("All part of the plan.", r1.final_mood, r1.final_expressiveness);
        CHECK(r2.final_expressiveness == "expressive" && r2.segments[0].expressiveness == "expressive",
              "expressiveness should persist across streaming chunks");

        const auto r3 = VoiceDirectives::parse_segments("[express:steady] Checking [ecobee](ee co bee) now.");
        CHECK(r3.final_expressiveness == "steady", "express:steady alias should normalize to steady");
        CHECK(r3.segments.size() == 1 && r3.segments[0].text == "Checking [ecobee](ee co bee) now.",
              "pronunciation tag must stay intact alongside expr directive");
        CHECK(VoiceDirectives::strip_directives("[expr:steady] [mood:dark] Good afternoon.") == "Good afternoon.",
              "strip_directives must remove expr tags");

        CHECK(VoiceDirectives::expressive_speed_scale("steady", "manic", true) == 1.00f,
              "steady speed scale must remain 1.00");
        CHECK(VoiceDirectives::expressive_speed_scale("expressive", "manic", true) > 1.02f,
              "expressive manic should gently boost pace");
        CHECK(VoiceDirectives::expressive_speed_scale("expressive", "dark", true) < 0.98f,
              "expressive dark should gently slow pace");
        CHECK(VoiceDirectives::expressive_position_temperature("steady", "calm", 5.0f) < 4.0f,
              "steady position_temperature should tighten");
        CHECK(VoiceDirectives::expressive_position_temperature("expressive", "manic", 5.0f) > 5.8f,
              "expressive manic position_temperature should widen");
    }

    // 8. Per-voice .expr.json sidecar calibration (poised Jarvis calibrated, Joker untouched)
    {
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path tmp = fs::temp_directory_path() / "llama_voice_expr_sidecar_test";
        fs::remove_all(tmp, ec);
        fs::create_directories(tmp, ec);

        llama_voice::VoiceProfile vp;
        vp.name = "jarvis__dry";
        vp.transcript = "Good evening, sir.";
        vp.language = "en";
        vp.n_codebooks = 8;
        vp.n_frames = 2;
        vp.speech_frames = 2;
        vp.codes.assign(16, 1);
        const std::string jarvis_bin = (tmp / "jarvis__dry.voice").string();
        const std::string joker_bin  = (tmp / "joker__manic.voice").string();
        CHECK(vp.save_binary(jarvis_bin), "save_binary jarvis__dry.voice should succeed");
        vp.name = "joker__manic";
        CHECK(vp.save_binary(joker_bin), "save_binary joker__manic.voice should succeed");

        {
            std::ofstream ef(tmp / "jarvis.expr.json");
            ef << "{\"steady_pos_temp\": 3.8, \"balanced_pos_temp\": 4.9, \"expressive_pos_temp\": 4.85, \"expressive_speed_min\": 0.96, \"expressive_speed_max\": 1.05}\n";
        }

        llama_voice::VoiceProfile loaded_jarvis, loaded_joker;
        CHECK(loaded_jarvis.load_auto(jarvis_bin), "load_auto jarvis__dry.voice should succeed");
        CHECK(loaded_jarvis.expr_cfg.has_override(), "jarvis__dry should inherit jarvis.expr.json sidecar");
        CHECK(std::abs(loaded_jarvis.expr_cfg.expressive_pos_temp - 4.85f) < 1e-4f, "jarvis expressive_pos_temp should be 4.85");
        CHECK(std::abs(loaded_jarvis.expr_cfg.expressive_speed_max - 1.05f) < 1e-4f, "jarvis expressive_speed_max should be 1.05");

        CHECK(loaded_joker.load_auto(joker_bin), "load_auto joker__manic.voice should succeed");
        CHECK(!loaded_joker.expr_cfg.has_override(), "joker without sidecar must remain 100% untouched");

        fs::remove_all(tmp, ec);
    }

    // 9. Multilingual [lang:XX] directives, 7-language auto-detection, and Romance number normalization
    {
        CHECK(VoiceDirectives::normalize_reverb_language("fr-FR") == "fr", "fr-FR should normalize to fr");
        CHECK(VoiceDirectives::normalize_reverb_language("Spanish") == "es", "Spanish should normalize to es");
        CHECK(VoiceDirectives::normalize_reverb_language("pt_BR") == "pt", "pt_BR should normalize to pt");
        CHECK(VoiceDirectives::normalize_reverb_language("auto").empty(), "auto should normalize to empty");

        const auto rl = VoiceDirectives::parse_segments(
            "[lang:fr] Bonjour! [pause:200] [lang:es] Hola amigo. [lang:auto] Back to auto.");
        CHECK(rl.had_directives, "lang directives should set had_directives");
        CHECK(rl.segments.size() == 4, "expected 4 segments with lang switches");
        CHECK(rl.segments[0].language == "fr" && rl.segments[0].text == "Bonjour!", "seg 0 must be fr");
        CHECK(rl.segments[2].language == "es" && rl.segments[2].text == "Hola amigo.", "seg 2 must be es");
        CHECK(rl.segments[3].language.empty() && rl.segments[3].text == "Back to auto.", "lang:auto must clear language");
        CHECK(rl.final_language.empty(), "final_language should be empty after lang:auto");

        const auto rp1 = VoiceDirectives::parse_segments("[lang:it] Buongiorno a tutti.");
        const auto rp2 = VoiceDirectives::parse_segments("Come stai oggi?", rp1.final_mood, rp1.final_expressiveness, rp1.final_language);
        CHECK(rp2.final_language == "it" && rp2.segments[0].language == "it", "lang must persist across streaming chunks");
        CHECK(VoiceDirectives::strip_directives("[lang:fr] Les dinosaures.") == "Les dinosaures.",
              "strip_directives must remove [lang:fr]");

        // 7-language auto-detector checks
        CHECK(VoiceDirectives::detect_reverb_language("Les dinosaures ont domin\xc3\xa9 la Terre pendant 165 millions d'ann\xc3\xa9""es.") == "fr",
              "French dinosaur sentence must detect as fr");
        CHECK(VoiceDirectives::detect_reverb_language("Los dinosaurios dominaron la Tierra durante 165 millones de a\xc3\xb1os.") == "es",
              "Spanish dinosaur sentence must detect as es");
        CHECK(VoiceDirectives::detect_reverb_language("I dinosauri hanno dominato la Terra per 165 milioni di anni.") == "it",
              "Italian dinosaur sentence must detect as it");
        CHECK(VoiceDirectives::detect_reverb_language("Die Dinosaurier beherrschten die Erde f\xc3\xbcr 165 Millionen Jahre.") == "de",
              "German dinosaur sentence must detect as de");
        CHECK(VoiceDirectives::detect_reverb_language("Dinozaury rz\xc4\x85""dzi\xc5\x82y Ziemi\xc4\x85 przez 165 milion\xc3\xb3w lat.") == "pl",
              "Polish dinosaur sentence must detect as pl");
        CHECK(VoiceDirectives::detect_reverb_language("Os dinossauros dominaram a Terra durante 165 milh\xc3\xb5""es de anos.") == "pt",
              "Portuguese dinosaur sentence must detect as pt");

        // Zero false triggers on English smart-home turns and English with loanwords
        CHECK(VoiceDirectives::detect_reverb_language("Turn on the caf\xc3\xa9 lights.") == "en",
              "English with cafe loanword must stay en");
        CHECK(VoiceDirectives::detect_reverb_language("Set a 5 minute timer for the kitchen.") == "en",
              "English smart-home command must stay en");
        CHECK(VoiceDirectives::detect_reverb_language("The r\xc3\xa9sum\xc3\xa9 for Jos\xc3\xa9 is ready.") == "en",
              "English with accented names must stay en");
        CHECK(VoiceDirectives::detect_reverb_language("Done.") == "en", "Short English ack must stay en");
        CHECK(VoiceDirectives::detect_reverb_language("Ready.") == "en", "Short English Ready must stay en");

        // Romance number normalization + prompt formatting keeps English ref transcript untouched
        const std::string fr_norm = llama_voice::TextNormalizer::normalize("165 millions", "fr");
        const std::string es_norm = llama_voice::TextNormalizer::normalize("165 millones", "es");
        const std::string it_norm = llama_voice::TextNormalizer::normalize("165 milioni", "it");
        CHECK(fr_norm.find("cent soixante-cinq") != std::string::npos, "French 165 must normalize to cent soixante-cinq");
        CHECK(es_norm.find("ciento sesenta y cinco") != std::string::npos, "Spanish 165 must normalize to ciento sesenta y cinco");
        CHECK(it_norm.find("centosessantacinque") != std::string::npos, "Italian 165 must normalize to centosessantacinque");

        const std::string prompt = llama_voice::BpeTokenizer::format_reverb_prompt(fr_norm, "Good evening, sir.", "fr");
        CHECK(prompt.find("<|lang_start|>fr<|lang_end|>") != std::string::npos, "prompt must emit <|lang_start|>fr<|lang_end|>");
        CHECK(prompt.find("Good evening, sir. " + fr_norm) != std::string::npos, "prompt must keep reference transcript intact");
    }

    // 10. Broad OmniVoice language detection (Arabic dialects + Romanian), [instruct:...], and duration weight
    {
        CHECK(VoiceDirectives::normalize_tts_language("ar") == "arb", "ar should normalize to OmniVoice arb");
        CHECK(VoiceDirectives::normalize_tts_language("ar-EG") == "arz", "ar-EG should normalize to Egyptian arz");
        CHECK(VoiceDirectives::normalize_tts_language("levantine") == "apc", "levantine should normalize to apc");
        CHECK(VoiceDirectives::normalize_tts_language("romanian") == "ro", "romanian should normalize to ro");
        CHECK(VoiceDirectives::is_reverb_native_language("fr"), "fr is Reverb native");
        CHECK(!VoiceDirectives::is_reverb_native_language("arb"), "arb routes to OmniVoice");
        CHECK(!VoiceDirectives::is_reverb_native_language("ro"), "ro routes to OmniVoice");

        CHECK(VoiceDirectives::detect_tts_language("\xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7\xd9\x8b \xd9\x8a\xd8\xa7 \xd8\xb3\xd9\x8a\xd8\xaf\xd9\x8a\xd8\x8c \xd8\xac\xd9\x85\xd9\x8a\xd8\xb9 \xd8\xa7\xd9\x84\xd8\xa3\xd9\x86\xd8\xb8\xd9\x85\xd8\xa9 \xd8\xaa\xd8\xb9\xd9\x85\xd9\x84 \xd8\xa8\xd8\xb4\xd9\x83\xd9\x84 \xd9\x85\xd9\x85\xd8\xaa\xd8\xa7\xd8\xb2.") == "arb",
              "Arabic sentence must detect as arb");
        CHECK(VoiceDirectives::detect_tts_language("Bun\xc4\x83 ziua, toate luminile din buc\xc4\x83t\xc4\x83rie sunt oprite \xc8\x99i temperatura este perfect\xc4\x83.") == "ro",
              "Romanian sentence with diacritics must detect as ro");
        CHECK(VoiceDirectives::detect_tts_language("Buna ziua, toate luminile din bucatarie sunt oprite si temperatura este perfecta.") == "ro",
              "ASCII-typed Romanian sentence must detect as ro");
        CHECK(VoiceDirectives::detect_tts_language("Turn off the kitchen lights and set a timer.") == "en",
              "English command must stay en in broad detector");

        const auto ro = VoiceDirectives::parse_segments("[lang:arz] [instruct:whisper] Ahlan ya sidi.");
        CHECK(ro.had_directives, "OmniVoice lang + instruct directives must parse");
        CHECK(ro.segments.size() == 1, "expected 1 text segment");
        CHECK(ro.segments[0].language == "arz", "Egyptian Arabic code arz must be preserved");
        CHECK(ro.segments[0].instruct == "whisper", "instruct directive must be preserved");
        CHECK(ro.final_instruct == "whisper", "final_instruct must persist");

        // Multi-word [instruct:...] directive stripping (regression test for direct synthesize_with_dac / CLI path)
        const auto ri = VoiceDirectives::parse_segments(
            "[instruct:whispering quietly] All systems are nominal.", "", "", "", "");
        CHECK(ri.had_directives, "multi-word instruct directive must parse");
        CHECK(ri.segments.size() == 1 && ri.segments[0].text == "All systems are nominal.",
              "multi-word instruct tag must be stripped cleanly from spoken text");
        CHECK(ri.final_instruct == "whispering quietly", "multi-word instruct text must be preserved");
        CHECK(VoiceDirectives::strip_directives("[instruct:excited and cheerful] Good morning, sir!") == "Good morning, sir!",
              "strip_directives must strip multi-word instruct tags");

        const std::string op = llama_voice::BpeTokenizer::format_omnivoice_prompt(
            "Ahlan", "Good evening, sir.", "arz", "None", true);
        CHECK(op.find("<|denoise|><|lang_start|>arz<|lang_end|><|instruct_start|>None<|instruct_end|>") == 0,
              "OmniVoice prompt format must match upstream");
        // Arabic char weight must be 1.5 (not punctuation 0.5), giving realistic multi-second frame estimate
        const int ar_frames = llama_voice::BpeTokenizer::estimate_frames(
            "\xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7 \xd9\x8a\xd8\xa7 \xd8\xb3\xd9\x8a\xd8\xaf\xd9\x8a \xd8\xac\xd9\x85\xd9\x8a\xd8\xb9 \xd8\xa7\xd9\x84\xd8\xa3\xd9\x86\xd8\xb8\xd9\x85\xd8\xa9 \xd8\xaa\xd8\xb9\xd9\x85\xd9\x84 \xd8\xa8\xd8\xb4\xd9\x83\xd9\x84 \xd9\x85\xd9\x85\xd8\xaa\xd8\xa7\xd8\xb2",
            "Good evening, sir. All systems are online.", 100, 1.0f);
        CHECK(ar_frames >= 75 && ar_frames <= 180, "Arabic frame estimate should be realistic (~3-7s)");
    }

    // 11. Bosnian, Croatian, and Serbian (Cyrillic + Latin) detection without breaking Polish/Russian/West-EU/English
    {
        CHECK(VoiceDirectives::normalize_tts_language("Bosnian") == "bs", "Bosnian should normalize to bs");
        CHECK(VoiceDirectives::normalize_tts_language("bosanski") == "bs", "bosanski should normalize to bs");
        CHECK(VoiceDirectives::normalize_tts_language("Croatian") == "hr", "Croatian should normalize to hr");
        CHECK(VoiceDirectives::normalize_tts_language("hrvatski") == "hr", "hrvatski should normalize to hr");
        CHECK(VoiceDirectives::normalize_tts_language("Serbian") == "sr", "Serbian should normalize to sr");
        CHECK(VoiceDirectives::normalize_tts_language("srpski") == "sr", "srpski should normalize to sr");
        CHECK(!VoiceDirectives::is_reverb_native_language("bs") &&
              !VoiceDirectives::is_reverb_native_language("hr") &&
              !VoiceDirectives::is_reverb_native_language("sr"),
              "bs, hr, and sr must route to OmniVoice");

        // Bosnian (with dialect markers & diacritics)
        CHECK(VoiceDirectives::detect_tts_language("Selam, kako si ba? Gdje si, ho\xc4\x87" "emo li na kahvu u Sarajevo?") == "bs",
              "Bosnian dialect sentence must detect as bs");
        CHECK(VoiceDirectives::detect_tts_language("Dobar dan! Kako si danas? Sve radi odli\xc4\x8dno, svjetla u kuhinji su uklju\xc4\x8d" "ena.") == "hr",
              "Shared Ijekavian BCS with diacritics must route to OmniVoice (hr/bs, not en/pl)");
        // Croatian (with Croatian markers & diacritics, incl. 'ć' which must NOT misfire as Polish!)
        CHECK(VoiceDirectives::detect_tts_language("Bok! Kako ste danas? Sve radi izvrsno, temperatura u dnevnom boravku je dvadeset dva stupnja.") == "hr",
              "Croatian sentence must detect as hr");
        CHECK(VoiceDirectives::detect_tts_language("Idemo ku\xc4\x87i vlakom, bit \xc4\x87" "e izvrsno.") == "hr",
              "Croatian with c-acute must detect as hr, not Polish");
        // ASCII-typed BCS
        CHECK(VoiceDirectives::detect_tts_language("Dobar dan, kako si danas? Sve radi odlicno, hvala puno.") == "hr",
              "ASCII-typed BCS sentence must detect as BCS (OmniVoice)");
        // Serbian Cyrillic (with unique ђ/ј/љ/њ/ћ/џ AND without unique letters)
        CHECK(VoiceDirectives::detect_tts_language("\xd0\x94\xd0\xbe\xd0\xb1\xd0\xb0\xd1\x80 \xd0\xb4\xd0\xb0\xd0\xbd! \xd0\x9a\xd0\xb0\xd0\xba\xd0\xbe \xd1\x81\xd1\x82\xd0\xb5 \xd0\xb4\xd0\xb0\xd0\xbd\xd0\xb0\xd1\x81? \xd0\xa1\xd0\xb2\xd0\xb5 \xd1\x80\xd0\xb0\xd0\xb4\xd0\xb8 \xd0\xbe\xd0\xb4\xd0\xbb\xd0\xb8\xd1\x87\xd0\xbd\xd0\xbe, \xd1\x81\xd0\xb2\xd0\xb5\xd1\x82\xd0\xbb\xd0\xb0 \xd1\x83 \xd0\xb4\xd0\xbd\xd0\xb5\xd0\xb2\xd0\xbd\xd0\xbe\xd1\x98 \xd1\x81\xd0\xbe\xd0\xb1\xd0\xb8 \xd1\x81\xd1\x83 \xd1\x83\xd0\xba\xd1\x99\xd1\x83\xd1\x87\xd0\xb5\xd0\xbd\xd0\xb0.") == "sr",
              "Serbian Cyrillic with unique letters must detect as sr, not ru");
        CHECK(VoiceDirectives::detect_tts_language("\xd0\x94\xd0\xbe\xd0\xb1\xd0\xb0\xd1\x80 \xd0\xb4\xd0\xb0\xd0\xbd, \xd0\xba\xd0\xb0\xd0\xba\xd0\xbe \xd1\x81\xd1\x82\xd0\xb5 \xd0\xb4\xd0\xb0\xd0\xbd\xd0\xb0\xd1\x81? \xd0\xa5\xd0\xb2\xd0\xb0\xd0\xbb\xd0\xb0 \xd0\xbf\xd1\x83\xd0\xbd\xd0\xbe.") == "sr",
              "Serbian Cyrillic without unique letters must still detect as sr");
        // Serbian Latin (Ekavian)
        CHECK(VoiceDirectives::detect_tts_language("Zdravo! Kako ste danas? Sve radi odli\xc4\x8dno, svetla u dnevnoj sobi su uklju\xc4\x8d" "ena.") == "sr",
              "Serbian Ekavian Latin must detect as sr");
        // Russian & Ukrainian Cyrillic must remain unaffected
        CHECK(VoiceDirectives::detect_tts_language("\xd0\x94\xd0\xbe\xd0\xb1\xd1\x80\xd1\x8b\xd0\xb9 \xd0\xb4\xd0\xb5\xd0\xbd\xd1\x8c! \xd0\x9a\xd0\xb0\xd0\xba \xd0\xb4\xd0\xb5\xd0\xbb\xd0\xb0 \xd1\x81\xd0\xb5\xd0\xb3\xd0\xbe\xd0\xb4\xd0\xbd\xd1\x8f?") == "ru",
              "Russian Cyrillic must still detect as ru");
        CHECK(VoiceDirectives::detect_tts_language("\xd0\x94\xd0\xbe\xd0\xb1\xd1\x80\xd0\xb8\xd0\xb9 \xd0\xb4\xd0\xb5\xd0\xbd\xd1\x8c! \xd0\xaf\xd0\xba \xd1\x81\xd0\xbf\xd1\x80\xd0\xb0\xd0\xb2\xd0\xb8 \xd1\x81\xd1\x8c\xd0\xbe\xd0\xb3\xd0\xbe\xd0\xb4\xd0\xbd\xd1\x96?") == "uk",
              "Ukrainian Cyrillic must detect as uk");
        // Polish with c-acute + Polish-only letters must still detect as pl
        CHECK(VoiceDirectives::detect_tts_language("Dzi\xc4\x99kuj\xc4\x99 bardzo, \xc5\x9bwiat\xc5\x82o mo\xc5\xbc" "e by\xc4\x87 w\xc5\x82\xc4\x85" "czone.") == "pl",
              "Polish with c-acute and Polish-only diacritics must stay pl");
        // Standard 7 European languages must stay routed to Reverb-TTS cleanly
        CHECK(VoiceDirectives::detect_tts_language("Bonjour, toutes les lumi\xc3\xa8res sont allum\xc3\xa9" "es.") == "fr", "French stays fr");
        CHECK(VoiceDirectives::detect_tts_language("Buenas tardes, las luces de la cocina est\xc3\xa1n encendidas.") == "es", "Spanish stays es");
        CHECK(VoiceDirectives::detect_tts_language("Buongiorno, le luci della cucina sono accese.") == "it", "Italian stays it");
        CHECK(VoiceDirectives::detect_tts_language("Guten Tag, die Lichter in der K\xc3\xbc" "che sind eingeschaltet.") == "de", "German stays de");
        CHECK(VoiceDirectives::detect_tts_language("Bom dia, as luzes da cozinha est\xc3\xa3o acesas.") == "pt", "Portuguese stays pt");
        CHECK(VoiceDirectives::detect_tts_language("Set the chandelier to 100 percent and turn off the heat.") == "en", "English stays en");
        // Regression (L-068): English Noir reply with repeated "to"/"do" must NEVER misfire as Croatian (hr) or Romanian (ro)!
        CHECK(VoiceDirectives::detect_tts_language("\"Yes\" don't tell a soul what to do. Give me a name, a room, an order, and I'll get to work.") == "en",
              "English Noir reply with 'to do' and 'to work' must stay en, not hr");
        CHECK(VoiceDirectives::detect_tts_language("Go to bed, nothing to do, time to go to work.") == "en",
              "Repeated English 'to'/'do' must stay en");
        CHECK(VoiceDirectives::detect_tts_language("Take care, I don't care what they do.") == "en",
              "Repeated English 'care' must stay en, not ro");
        CHECK(VoiceDirectives::detect_tts_language("To je sve u redu, hvala lijepo.") == "hr",
              "Genuine BCS starting with 'To je' must still detect as hr");
    }

    // 12. OmniVoice Voice Design attribute validation + native inline non-verbal tag detection
    {
        CHECK(VoiceDirectives::normalize_omnivoice_instruct("whisper") == "whisper",
              "whisper attribute must validate");
        CHECK(VoiceDirectives::normalize_omnivoice_instruct("whispering") == "whisper",
              "whispering alias must map to whisper");
        CHECK(VoiceDirectives::normalize_omnivoice_instruct("male, low pitch, british accent, whisper") ==
              "male, low pitch, british accent, whisper",
              "multi-attribute Voice Design instruct must validate");
        CHECK(VoiceDirectives::normalize_omnivoice_instruct("female, young adult, high pitch, british") ==
              "female, young adult, high pitch, british accent",
              "british alias must expand to british accent");
        CHECK(VoiceDirectives::normalize_omnivoice_instruct("male, elderly, very low pitch, american accent") ==
              "male, elderly, very low pitch, american accent",
              "elderly Voice Design instruct must validate");
        // Free-form emotion strings are NOT supported by upstream OmniVoice instruct -> must return empty
        CHECK(VoiceDirectives::normalize_omnivoice_instruct("warm and friendly").empty(),
              "invalid free-form emotion prompt must return empty");
        CHECK(VoiceDirectives::normalize_omnivoice_instruct("excited and cheerful").empty(),
              "invalid free-form prompt must return empty");
        CHECK(VoiceDirectives::normalize_omnivoice_instruct("None").empty(),
              "None must return empty");

        // Native inline non-verbal tags
        CHECK(VoiceDirectives::is_omnivoice_native_nonverbal_tag("laughter"), "laughter is native");
        CHECK(VoiceDirectives::is_omnivoice_native_nonverbal_tag("sigh"), "sigh is native");
        CHECK(VoiceDirectives::is_omnivoice_native_nonverbal_tag("surprise-oh"), "surprise-oh is native");
        CHECK(VoiceDirectives::is_omnivoice_native_nonverbal_tag("confirmation-en"), "confirmation-en is native");
        CHECK(!VoiceDirectives::is_omnivoice_native_nonverbal_tag("chuckle"), "chuckle is not OmniVoice native");
        CHECK(!VoiceDirectives::is_omnivoice_native_nonverbal_tag("hmm"), "hmm is not OmniVoice native");
    }

    std::printf("PASS: test_voice_directives (all mood, cue, expr, lang, OmniVoice, per-voice sidecar, pronunciation-safety, and round-robin checks passed)\n");
    return EXIT_SUCCESS;
}
