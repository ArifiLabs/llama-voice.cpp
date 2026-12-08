#include "llama_voice/wyoming_eos.hpp"

#include <cstdio>
#include <cstdlib>

using llama_voice::WyomingEosConfig;
using llama_voice::WyomingEosDecision;
using llama_voice::WyomingEosTracker;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

int main() {
    WyomingEosConfig cfg;
    cfg.hop_ms               = 32;
    cfg.start_threshold      = 0.45f;
    cfg.continue_threshold   = 0.27f;
    cfg.min_speech_ms        = 160;
    cfg.pre_reset_ms         = 320;
    cfg.min_command_ms       = 896;
    cfg.eos_silence_ms       = 800;
    cfg.no_speech_timeout_ms = 15000;
    cfg.max_command_ms       = 30000;

    // 1. Pure silence waits the full 15.0s (never cuts off at ~1.1s!)
    {
        WyomingEosTracker t(cfg);
        WyomingEosDecision d = WyomingEosDecision::kContinue;
        for (int i = 0; i < 600 && d == WyomingEosDecision::kContinue; ++i) {
            d = t.feed_prob(0.01f);
        }
        CHECK(d == WyomingEosDecision::kNoSpeechTimeout, "silence must end with timeout");
        CHECK(!t.in_command(), "silence must never enter in_command");
        CHECK(t.total_ms() >= 15000 && t.total_ms() <= 15040, "silence timeout must be ~15.0s");
        std::printf("[PASS] 1. Pure silence waits %.2fs -> %s\n", t.total_ms() / 1000.0, WyomingEosTracker::decision_name(d));
    }

    // 2. Moderate steady room noise (0.30..0.40) must NOT hit a dead-zone cutoff
    {
        WyomingEosTracker t(cfg);
        WyomingEosDecision d = WyomingEosDecision::kContinue;
        for (int i = 0; i < 600 && d == WyomingEosDecision::kContinue; ++i) {
            d = t.feed_prob((i % 2 == 0) ? 0.32f : 0.42f);
        }
        CHECK(d == WyomingEosDecision::kNoSpeechTimeout, "sub-threshold room noise must not false-start");
        CHECK(!t.in_command(), "room noise must never enter in_command");
        CHECK(t.total_ms() >= 15000, "room noise must wait full 15s");
        std::printf("[PASS] 2. Sub-threshold room noise (0.32-0.42) waits %.2fs (zero dead-zone cutoff)\n", t.total_ms() / 1000.0);
    }

    // 3. Brief wake-word tail / cough (128 ms = 4 frames) in pre-roll resets cleanly and waits for user
    {
        WyomingEosTracker t(cfg);
        WyomingEosDecision d = WyomingEosDecision::kContinue;
        // 4 frames (128 ms) of trailing wake syllable
        for (int i = 0; i < 4; ++i) d = t.feed_prob(0.95f);
        CHECK(!t.in_command() && d == WyomingEosDecision::kContinue, "128ms wake tail must not trigger in_command");
        // User waits 4.0s (125 frames) after chime before speaking
        for (int i = 0; i < 125; ++i) {
            d = t.feed_prob(0.03f);
            CHECK(d == WyomingEosDecision::kContinue, "must stay listening during 4s pause after wake tail");
        }
        CHECK(!t.in_command(), "in_command still false during 4s pause");
        // Now user speaks for 1.6s (50 frames)
        for (int i = 0; i < 50; ++i) {
            d = t.feed_prob(0.92f);
            CHECK(d == WyomingEosDecision::kContinue, "must keep listening during speech");
        }
        CHECK(t.in_command(), "in_command must be true while speaking");
        // User stops speaking -> EOS must fire after ~800ms (25 frames)
        int sil_frames = 0;
        while (d == WyomingEosDecision::kContinue && sil_frames < 50) {
            d = t.feed_prob(0.02f);
            ++sil_frames;
        }
        CHECK(d == WyomingEosDecision::kSpeechEnded, "must fire kSpeechEnded after 800ms silence");
        CHECK(sil_frames == 25, "EOS silence must be exact 25 frames (800 ms)");
        std::printf("[PASS] 3. 128ms wake-tail + 4.0s pause + 1.6s speech -> EOS in %d ms (total %.2fs)\n",
                    sil_frames * 32, t.total_ms() / 1000.0);
    }

    // 4. Short 1-word command ("Stop!", 192 ms = 6 frames) completes cleanly
    {
        WyomingEosTracker t(cfg);
        WyomingEosDecision d = WyomingEosDecision::kContinue;
        for (int i = 0; i < 6; ++i) d = t.feed_prob(0.88f);
        CHECK(t.in_command(), "192ms 'Stop!' must enter in_command");
        int sil_frames = 0;
        while (d == WyomingEosDecision::kContinue && sil_frames < 50) {
            d = t.feed_prob(0.01f);
            ++sil_frames;
        }
        CHECK(d == WyomingEosDecision::kSpeechEnded, "short 1-word command must finish cleanly");
        CHECK(sil_frames >= 25 && sil_frames <= 26, "short command finishes ~800ms after word");
        std::printf("[PASS] 4. Short 1-word command ('Stop!', 192ms) -> EOS at %.2fs\n", t.total_ms() / 1000.0);
    }

    // 5. Mid-sentence thinking pause (512 ms = 16 frames < 800 ms) + soft continuation (0.33 >= 0.27) does NOT cut off
    {
        WyomingEosTracker t(cfg);
        WyomingEosDecision d = WyomingEosDecision::kContinue;
        for (int i = 0; i < 20; ++i) d = t.feed_prob(0.90f); // "Turn on the..." (640 ms)
        for (int i = 0; i < 16; ++i) {
            d = t.feed_prob(0.02f); // 512 ms thinking pause
            CHECK(d == WyomingEosDecision::kContinue, "512ms thinking pause must not trigger EOS");
        }
        for (int i = 0; i < 25; ++i) {
            d = t.feed_prob(0.33f); // softer continuation "...kitchen light" (hysteresis >= 0.27)
            CHECK(d == WyomingEosDecision::kContinue, "softer continuation above continue_threshold must keep command alive");
        }
        int sil_frames = 0;
        while (d == WyomingEosDecision::kContinue && sil_frames < 40) {
            d = t.feed_prob(0.01f);
            ++sil_frames;
        }
        CHECK(d == WyomingEosDecision::kSpeechEnded && sil_frames == 25, "EOS fires cleanly 800ms after continuation");
        std::printf("[PASS] 5. Mid-sentence 512ms pause + soft continuation (0.33) -> EOS at %.2fs\n", t.total_ms() / 1000.0);
    }

    // 6. Isolated 32ms soft click (0.32) during trailing silence does NOT stall EOS
    {
        WyomingEosTracker t(cfg);
        WyomingEosDecision d = WyomingEosDecision::kContinue;
        for (int i = 0; i < 30; ++i) d = t.feed_prob(0.90f);
        for (int i = 0; i < 12; ++i) d = t.feed_prob(0.01f);
        d = t.feed_prob(0.32f); // single 32ms soft click
        CHECK(d == WyomingEosDecision::kContinue, "single click shouldn't end immediately");
        int rem = 0;
        while (d == WyomingEosDecision::kContinue && rem < 20) {
            d = t.feed_prob(0.01f);
            ++rem;
        }
        CHECK(d == WyomingEosDecision::kSpeechEnded && rem == 13, "isolated soft click must not reset EOS silence counter");
        std::printf("[PASS] 6. Isolated 32ms click ignored during trailing silence (rem=%d frames)\n", rem);
    }

    // 7. Continuous runaway speech hits 30.0s hard safety cap
    {
        WyomingEosTracker t(cfg);
        WyomingEosDecision d = WyomingEosDecision::kContinue;
        for (int i = 0; i < 1200 && d == WyomingEosDecision::kContinue; ++i) {
            d = t.feed_prob(0.95f);
        }
        CHECK(d == WyomingEosDecision::kMaxDuration, "runaway speech must hit kMaxDuration");
        CHECK(t.command_ms() >= 30000 && t.command_ms() <= 30040, "hard cap must be ~30.0s");
        std::printf("[PASS] 7. Runaway continuous speech capped cleanly at %.2fs -> %s\n",
                    t.command_ms() / 1000.0, WyomingEosTracker::decision_name(d));
    }

    // 8. Adaptive Smart-EOS closes crisp complete command at ~448 ms (saving ~352 ms vs 800 ms!)
    {
        WyomingEosConfig scfg = cfg;
        scfg.smart_eos_enabled     = true;
        scfg.smart_eos_peek_ms     = 420;  // 14 frames = 448 ms
        scfg.smart_eos_dangling_ms = 1100; // 35 frames = 1120 ms
        WyomingEosTracker t(scfg);
        WyomingEosDecision d = WyomingEosDecision::kContinue;
        for (int i = 0; i < 40; ++i) d = t.feed_prob(0.92f); // "Turn off the corner light." (1.28s)
        int sil = 0;
        while (d == WyomingEosDecision::kContinue && sil < 30) {
            d = t.feed_prob(0.01f);
            ++sil;
            if (t.ready_for_smart_peek()) {
                d = t.on_smart_peek_result(/*semantically_complete=*/true);
            }
        }
        CHECK(d == WyomingEosDecision::kSmartSpeechEnded, "complete command must fire kSmartSpeechEnded");
        CHECK(sil == 14, "Smart-EOS must fire at 14 frames (448 ms)");
        std::printf("[PASS] 8. Adaptive Smart-EOS complete command -> %s in %d ms (saved %d ms vs 800 ms)\n",
                    WyomingEosTracker::decision_name(d), sil * 32, 800 - sil * 32);
    }

    // 9. Adaptive Smart-EOS dangling mid-sentence pause ("Turn on the...") extends patience to 1120 ms,
    //    survives a 900 ms pause without cutting off, then closes early at 448 ms after completion!
    {
        WyomingEosConfig scfg = cfg;
        scfg.smart_eos_enabled     = true;
        scfg.smart_eos_peek_ms     = 420;
        scfg.smart_eos_dangling_ms = 1100;
        WyomingEosTracker t(scfg);
        WyomingEosDecision d = WyomingEosDecision::kContinue;
        for (int i = 0; i < 20; ++i) d = t.feed_prob(0.92f); // "Turn on the..."
        int peeks = 0;
        // 900 ms (28 frames) pause — LONGER than standard 800 ms EOS!
        for (int i = 0; i < 28; ++i) {
            d = t.feed_prob(0.01f);
            CHECK(d == WyomingEosDecision::kContinue, "dangling pause must NOT cut off at 800ms or 900ms!");
            if (t.ready_for_smart_peek()) {
                ++peeks;
                d = t.on_smart_peek_result(/*semantically_complete=*/false);
                CHECK(d == WyomingEosDecision::kContinue, "dangling peek must keep listening");
            }
        }
        CHECK(peeks == 1, "must peek at most ONCE per silence pause (zero GPU spam)");
        CHECK(t.active_eos_silence_ms() >= 1100, "dangling peek must extend patience to >= 1100 ms");
        // User resumes speaking "...corner lamp."
        for (int i = 0; i < 25; ++i) {
            d = t.feed_prob(0.90f);
            CHECK(d == WyomingEosDecision::kContinue, "resumed speech must keep listening");
        }
        // User stops -> second peek sees complete sentence and closes at 448 ms!
        int sil2 = 0;
        while (d == WyomingEosDecision::kContinue && sil2 < 30) {
            d = t.feed_prob(0.01f);
            ++sil2;
            if (t.ready_for_smart_peek()) {
                ++peeks;
                d = t.on_smart_peek_result(/*semantically_complete=*/true);
            }
        }
        CHECK(d == WyomingEosDecision::kSmartSpeechEnded && sil2 == 14 && peeks == 2,
              "resumed sentence must re-arm Smart-EOS and close at 448 ms");
        std::printf("[PASS] 9. Smart-EOS dangling 900ms pause survived (peeks=%d) then closed in %d ms -> %s\n",
                    peeks, sil2 * 32, WyomingEosTracker::decision_name(d));
    }

    // 10. Dangling pause that never resumes still closes cleanly at extended 1120 ms timeout
    {
        WyomingEosConfig scfg = cfg;
        scfg.smart_eos_enabled     = true;
        scfg.smart_eos_peek_ms     = 420;
        scfg.smart_eos_dangling_ms = 1100;
        WyomingEosTracker t(scfg);
        WyomingEosDecision d = WyomingEosDecision::kContinue;
        for (int i = 0; i < 20; ++i) d = t.feed_prob(0.92f);
        int sil = 0;
        while (d == WyomingEosDecision::kContinue && sil < 50) {
            d = t.feed_prob(0.01f);
            ++sil;
            if (t.ready_for_smart_peek()) {
                d = t.on_smart_peek_result(false);
            }
        }
        CHECK(d == WyomingEosDecision::kSpeechEnded && sil == 35,
              "abandoned dangling sentence must close cleanly at extended 1120 ms (35 frames)");
        std::printf("[PASS] 10. Abandoned dangling phrase closes cleanly at %d ms -> %s\n",
                    sil * 32, WyomingEosTracker::decision_name(d));
    }

    std::printf("ALL 10 test_wyoming_eos CHECKS PASSED!\n");
    return 0;
}
