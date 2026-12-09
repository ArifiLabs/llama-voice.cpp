#include "llama_voice/voice_directives.hpp"
#include "llama_voice/wav_io.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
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
        auto b1 = llama_voice::io::encode_wav_pcm16(w1, 24000);
        auto b2 = llama_voice::io::encode_wav_pcm16(w2, 24000);
        auto write_bytes = [](const std::filesystem::path & p, const std::vector<uint8_t> & data) {
            std::FILE * f = std::fopen(p.string().c_str(), "wb");
            if (!f) return false;
            const bool ok = std::fwrite(data.data(), 1, data.size(), f) == data.size();
            std::fclose(f);
            return ok;
        };
        CHECK(write_bytes(tmp / "joker" / "chuckle_1.wav", b1), "write chuckle_1.wav");
        CHECK(write_bytes(tmp / "joker" / "chuckle_2.wav", b2), "write chuckle_2.wav");

        VoiceCueLibrary lib;
        const size_t n = lib.load_dir(tmp.string(), 24000);
        CHECK(n == 2, "expected 2 loaded cue files");
        CHECK(lib.total_cues() == 2, "total_cues should be 2");

        const auto * t1 = lib.pick_next("joker", "chuckle");
        const auto * t2 = lib.pick_next("joker", "chuckles");
        const auto * t3 = lib.pick_next("joker", "chuckle");
        CHECK(t1 != nullptr && t1->size() == 2400, "first take should be 2400 samples");
        CHECK(t2 != nullptr && t2->size() == 3600, "second take should rotate to 3600 samples");
        CHECK(t3 != nullptr && t3->size() == 2400, "third take should wrap back to 2400 samples");
        CHECK(lib.pick_next("jarvis", "chuckle") == nullptr, "missing voice cue should return nullptr");

        std::filesystem::remove_all(tmp, ec);
    }

    std::printf("PASS: test_voice_directives (all mood, cue, pronunciation-safety, and round-robin checks passed)\n");
    return EXIT_SUCCESS;
}
