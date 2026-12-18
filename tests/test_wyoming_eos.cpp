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

    // 11. Regression (L-068 / 11:30:28 bug): 510 ms short wake-tail pre-roll with speech inside it
    //     followed by a breath/chime pause must NEVER fire premature smart-eos or fallback eos!
    {
        WyomingEosConfig scfg = cfg;
        scfg.smart_eos_enabled     = true;
        scfg.smart_eos_peek_ms     = 420;
        scfg.smart_eos_dangling_ms = 1100;
        WyomingEosTracker t(scfg);
        t.set_wake_preroll_info(/*preroll_chunks=*/16, /*has_preroll_command=*/false); // 512 ms short wake-tail
        WyomingEosDecision d = WyomingEosDecision::kContinue;
        // 16 pre-roll frames: 10 frames of wake-word tail speech + 6 frames of silence
        for (int i = 0; i < 10; ++i) d = t.feed_prob(0.92f);
        for (int i = 0; i < 6; ++i)  d = t.feed_prob(0.02f);
        CHECK(!t.ready_for_smart_peek() && d == WyomingEosDecision::kContinue,
              "short wake-tail pre-roll must never trigger smart-eos");
        // 50 live frames (1.60 s) of breath/chime silence before user says their real command
        for (int i = 0; i < 50; ++i) {
            d = t.feed_prob(0.02f);
            CHECK(d == WyomingEosDecision::kContinue, "breath/chime pause after short wake pre-roll must never cut off ASR");
            CHECK(!t.ready_for_smart_peek(), "smart-eos must stay blocked while zero live speech has arrived");
        }
        CHECK(!t.in_command(), "false pre-roll in_command must disarm cleanly back to patient listening");
        // Now user speaks real command ("Turn on the kitchen.", 40 live frames) + 448 ms silence
        for (int i = 0; i < 40; ++i) {
            d = t.feed_prob(0.92f);
            CHECK(d == WyomingEosDecision::kContinue, "must keep listening during real command");
        }
        int sil = 0;
        while (d == WyomingEosDecision::kContinue && sil < 30) {
            d = t.feed_prob(0.01f);
            ++sil;
            if (t.ready_for_smart_peek()) {
                d = t.on_smart_peek_result(/*semantically_complete=*/true);
            }
        }
        CHECK(d == WyomingEosDecision::kSmartSpeechEnded && sil == 14,
              "real command after wake-tail pause must close cleanly via smart-eos at 448 ms");
        std::printf("[PASS] 11. Short 512ms wake-tail pre-roll + 1.60s pause survived, then real command -> %s in %d ms\n",
                    WyomingEosTracker::decision_name(d), sil * 32);
    }

    // 12. Continuous one-breath command across short pre-roll + live speech keeps zero-latency smart-eos
    {
        WyomingEosConfig scfg = cfg;
        scfg.smart_eos_enabled     = true;
        scfg.smart_eos_peek_ms     = 420;
        scfg.smart_eos_dangling_ms = 1100;
        WyomingEosTracker t(scfg);
        t.set_wake_preroll_info(/*preroll_chunks=*/16, /*has_preroll_command=*/false);
        WyomingEosDecision d = WyomingEosDecision::kContinue;
        for (int i = 0; i < 16; ++i) d = t.feed_prob(0.90f); // "Jarvis, turn" in pre-roll
        for (int i = 0; i < 20; ++i) d = t.feed_prob(0.90f); // "on the kitchen" live
        int sil = 0;
        while (d == WyomingEosDecision::kContinue && sil < 30) {
            d = t.feed_prob(0.01f);
            ++sil;
            if (t.ready_for_smart_peek()) {
                d = t.on_smart_peek_result(/*semantically_complete=*/true);
            }
        }
        CHECK(d == WyomingEosDecision::kSmartSpeechEnded && sil == 14,
              "continuous one-breath command across pre-roll must still close at 448 ms");
        std::printf("[PASS] 12. Continuous one-breath pre-roll + live speech -> %s in %d ms (zero latency regression)\n",
                    WyomingEosTracker::decision_name(d), sil * 32);
    }

    // 13. Completed one-breath command inside long pre-roll + wake-preroll filler text guard
    {
        WyomingEosConfig scfg = cfg;
        scfg.smart_eos_enabled     = true;
        scfg.smart_eos_peek_ms     = 420;
        scfg.smart_eos_dangling_ms = 1100;
        WyomingEosTracker t(scfg);
        t.set_wake_preroll_info(/*preroll_chunks=*/38, /*has_preroll_command=*/true); // 1.2s verified one-breath cmd
        WyomingEosDecision d = WyomingEosDecision::kContinue;
        for (int i = 0; i < 32; ++i) d = t.feed_prob(0.92f);
        for (int i = 0; i < 6; ++i)  d = t.feed_prob(0.02f);
        CHECK(!t.ready_for_smart_peek(), "completed pre-roll command must still wait for live silence confirmation");
        int live_sil = 0;
        while (d == WyomingEosDecision::kContinue && live_sil < 30) {
            d = t.feed_prob(0.01f);
            ++live_sil;
            if (t.ready_for_smart_peek()) {
                d = t.on_smart_peek_result(/*semantically_complete=*/true);
            }
        }
        CHECK(d == WyomingEosDecision::kSmartSpeechEnded && live_sil == 14,
              "completed one-breath pre-roll command must close after 448 ms live silence");

        CHECK(WyomingEosTracker::is_wake_preroll_filler_text(""), "empty text is filler");
        CHECK(WyomingEosTracker::is_wake_preroll_filler_text("Yes."), "'Yes.' is wake-preroll filler");
        CHECK(WyomingEosTracker::is_wake_preroll_filler_text("Okay!"), "'Okay!' is wake-preroll filler");
        CHECK(WyomingEosTracker::is_wake_preroll_filler_text("Yeah"), "'Yeah' is wake-preroll filler");
        CHECK(!WyomingEosTracker::is_wake_preroll_filler_text("Stop."), "'Stop.' is a real command, not filler");
        CHECK(!WyomingEosTracker::is_wake_preroll_filler_text("Turn on the kitchen."), "multi-word command is not filler");
        std::printf("[PASS] 13. Long verified pre-roll cmd closes after %d ms live silence + filler guards PASS\n",
                    live_sil * 32);
    }

    // 14. INC-033: Far-field / off-axis speech (3 peak frames >= 0.45 interleaved with >= 0.27 continuation frames)
    //     after 140 ms (4-frame) silent wake pre-roll must arm cleanly and close in ~2 s instead of 15 s timeout.
    {
        WyomingEosConfig scfg = cfg;
        scfg.smart_eos_enabled     = true;
        scfg.smart_eos_peek_ms     = 420;
        scfg.smart_eos_dangling_ms = 1100;
        WyomingEosTracker t(scfg);
        t.set_wake_preroll_info(/*preroll_chunks=*/4, /*has_preroll_command=*/false); // 140 ms wake pre-roll
        WyomingEosDecision d = WyomingEosDecision::kContinue;

        // 4 pre-roll frames (silent) + 23 live frames (0.74 s) of room noise before user speaks
        for (int i = 0; i < 27; ++i) d = t.feed_prob(0.05f);
        CHECK(!t.in_command(), "must not arm during initial room noise");

        // Recorded far-field speech envelope from 0.74..1.73 s ("turn off the closet."):
        // Only 3 frames >= 0.45 (0.490, 0.650, 0.669) mixed with 11 frames >= 0.27 (0.287..0.360).
        // Old tracker required 5 frames strictly >= 0.45 and reset mid-sentence!
        const float farfield_probs[] = {
            0.29f, 0.34f, 0.490f, 0.352f, 0.318f, 0.287f, 0.360f, 0.210f,
            0.312f, 0.650f, 0.669f, 0.348f, 0.301f, 0.295f, 0.180f, 0.330f,
            0.289f, 0.240f, 0.190f, 0.120f
        };
        for (float p : farfield_probs) {
            d = t.feed_prob(p);
            CHECK(d == WyomingEosDecision::kContinue, "must not finish mid-utterance");
        }
        CHECK(t.in_command(), "far-field speech with 3 peaks >= 0.45 + sustained >= 0.27 must arm in_command");

        int sil = 0;
        while (d == WyomingEosDecision::kContinue && sil < 40) {
            d = t.feed_prob(0.03f);
            ++sil;
            if (t.ready_for_smart_peek()) {
                d = t.on_smart_peek_result(/*semantically_complete=*/true);
            }
        }
        CHECK(d == WyomingEosDecision::kSmartSpeechEnded,
              "far-field command must close cleanly via smart-eos instead of timing out at 15 s");
        CHECK(t.total_ms() < 3000, "far-field command must finish in < 3 s");
        std::printf("[PASS] 14. INC-033 far-field speech (3 peaks >= 0.45 + >= 0.27 sustain) -> %s in %d ms total\n",
                    WyomingEosTracker::decision_name(d), t.total_ms());
    }

    // 15. INC-033 minimal quiet speech: 1 peak >= 0.45 followed by 5 frames >= 0.27 arms cleanly (L-068 safe)
    {
        WyomingEosTracker t(cfg);
        t.set_wake_preroll_info(/*preroll_chunks=*/4, /*has_preroll_command=*/false);
        WyomingEosDecision d = WyomingEosDecision::kContinue;
        for (int i = 0; i < 12; ++i) d = t.feed_prob(0.04f);
        const float quiet_probs[] = { 0.496f, 0.34f, 0.31f, 0.29f, 0.33f, 0.28f, 0.30f, 0.29f };
        for (float p : quiet_probs) d = t.feed_prob(p);
        CHECK(t.in_command(), "1 peak >= 0.45 + sustained >= 0.27 must arm in_command");
        int sil = 0;
        while (d == WyomingEosDecision::kContinue && sil < 60) {
            d = t.feed_prob(0.02f);
            ++sil;
        }
        CHECK(d == WyomingEosDecision::kSpeechEnded, "quiet far-field speech must end via kSpeechEnded");
        std::printf("[PASS] 15. INC-033 minimal quiet speech (1 peak >= 0.45 + sustain) -> %s in %d ms\n",
                    WyomingEosTracker::decision_name(d), t.total_ms());
    }

    // 16. Single-click immunity + steady sub-threshold (0.35..0.42) room noise must NEVER false-arm
    {
        WyomingEosTracker t(cfg);
        // Single sharp click (0.85) + pre_reset_ms (10 frames = 320 ms) silence must reset cleanly
        (void) t.feed_prob(0.85f);
        for (int i = 0; i < 10; ++i) (void) t.feed_prob(0.02f);
        CHECK(!t.in_command(), "isolated single click must not arm");

        // Short transient (1 peak + 3 soft = 4 < 5 min_speech_chunks) + 10 frames silence resets cleanly
        (void) t.feed_prob(0.85f);
        (void) t.feed_prob(0.35f);
        (void) t.feed_prob(0.33f);
        (void) t.feed_prob(0.30f);
        for (int i = 0; i < 10; ++i) (void) t.feed_prob(0.02f);
        CHECK(!t.in_command(), "4-frame transient (< 5 min_speech_chunks) must reset without arming");

        // Steady sub-threshold 0.38-0.42 fan/HVAC room noise for full 15 s must NEVER arm
        WyomingEosDecision d = WyomingEosDecision::kContinue;
        for (int i = 0; i < 500 && d == WyomingEosDecision::kContinue; ++i) {
            d = t.feed_prob((i % 2 == 0) ? 0.38f : 0.42f);
            CHECK(!t.in_command(), "steady sub-threshold room noise (0.38-0.42 < 0.45) must never arm");
        }
        CHECK(d == WyomingEosDecision::kNoSpeechTimeout, "steady sub-threshold noise must end with kNoSpeechTimeout");
        std::printf("[PASS] 16. Single-click + 4-frame transient + steady 0.38-0.42 room noise never false-arm\n");
    }

    // 17. Soft far-field lead-in before peak arms cleanly, while single click inside steady hum never false-arms
    {
        // Part A: soft onset frames (0.29..0.38) precede the >= 0.45 peak (matches pad=448/320 far-field onset)
        WyomingEosTracker t1(cfg);
        const float leadin_probs[] = { 0.29f, 0.34f, 0.38f, 0.534f, 0.31f, 0.29f };
        for (float p : leadin_probs) (void) t1.feed_prob(p);
        CHECK(t1.in_command(), "soft far-field lead-in + peak + continuation must arm in_command");

        // Part B: 5 s of steady sub-threshold 0.38 hum + 1 isolated 0.85 click + silence must NOT arm
        WyomingEosTracker t2(cfg);
        for (int i = 0; i < 150; ++i) (void) t2.feed_prob(0.38f);
        CHECK(!t2.in_command(), "5 s of steady 0.38 hum must not arm");
        (void) t2.feed_prob(0.85f); // isolated single click
        for (int i = 0; i < 12; ++i) (void) t2.feed_prob(0.02f);
        CHECK(!t2.in_command(), "single isolated click after steady 0.38 hum must not false-arm");
        std::printf("[PASS] 17. Soft far-field lead-in arms cleanly + single click in steady 0.38 hum rejected\n");
    }

    // 18. Srota-Turn Wyoming ASR fast prosodic+semantic EOT closes at 288 ms (saving ~560 ms vs 850 ms Smart-EOS!)
    {
        WyomingEosConfig scfg = cfg;
        scfg.smart_eos_enabled     = true;
        scfg.smart_eos_peek_ms     = 850;
        scfg.eos_silence_ms        = 1150;
        scfg.smart_eos_dangling_ms = 1800;
        WyomingEosTracker t(scfg);
        WyomingEosDecision d = WyomingEosDecision::kContinue;
        for (int i = 0; i < 45; ++i) d = t.feed_prob(0.92f); // "Turn off the kitchen and turn on the lamp."
        int sil = 0;
        while (d == WyomingEosDecision::kContinue && sil < 30) {
            d = t.feed_prob(0.01f);
            ++sil;
            if (t.ready_for_srota_eval(288, 480)) {
                d = t.on_srota_eot_result(/*p_eot=*/0.24f, /*semantic_checked=*/true, /*semantic_complete=*/true);
            }
        }
        CHECK(d == WyomingEosDecision::kSrotaSpeechEnded, "Srota-Turn prosody+semantics must fire kSrotaSpeechEnded");
        CHECK(sil == 9, "Srota-Turn EOS must close at 9 frames (288 ms), saving 562 ms vs 850 ms Smart-EOS");
        CHECK(std::string(WyomingEosTracker::decision_name(d)) == "server-vad:srota-eos", "decision_name must be server-vad:srota-eos");
        std::printf("[PASS] 18. Srota-Turn Wyoming ASR closes complete command in %d ms -> %s (saved %d ms vs 850 ms)\n",
                    sil * 32, WyomingEosTracker::decision_name(d), 850 - sil * 32);
    }

    // 19. Srota-Turn prosodic hold (p_eot < 0.10 on mid-sentence pause) extends fallback patience without premature cutoff
    {
        WyomingEosConfig scfg = cfg;
        scfg.smart_eos_enabled     = true;
        scfg.smart_eos_peek_ms     = 850;
        scfg.eos_silence_ms        = 1150;
        scfg.smart_eos_dangling_ms = 1800;
        WyomingEosTracker t(scfg);
        WyomingEosDecision d = WyomingEosDecision::kContinue;
        for (int i = 0; i < 25; ++i) d = t.feed_prob(0.90f); // "Turn off the kitchen and..."
        for (int i = 0; i < 22; ++i) {                       // 704 ms mid-sentence thinking pause
            d = t.feed_prob(0.01f);
            CHECK(d == WyomingEosDecision::kContinue, "704 ms pause must not cut off");
            if (t.ready_for_srota_eval(288, 480) && (t.trailing_silence_ms() == 288 || t.trailing_silence_ms() == 448)) {
                d = t.on_srota_eot_result(/*p_eot=*/0.03f, /*semantic_checked=*/false, false);
                CHECK(d == WyomingEosDecision::kContinue, "low p_eot (0.03) must hold patiently");
            }
        }
        CHECK(t.active_eos_silence_ms() >= 1800, "prosodic hold must extend fallback silence patience to >= 1800 ms");
        // User resumes "...turn on the lamp." and finishes -> Srota-Turn closes cleanly at 288 ms!
        for (int i = 0; i < 30; ++i) d = t.feed_prob(0.92f);
        int sil2 = 0;
        while (d == WyomingEosDecision::kContinue && sil2 < 20) {
            d = t.feed_prob(0.01f);
            ++sil2;
            if (t.ready_for_srota_eval(288, 480)) {
                d = t.on_srota_eot_result(/*p_eot=*/0.38f, /*semantic_checked=*/true, /*semantic_complete=*/true);
            }
        }
        CHECK(d == WyomingEosDecision::kSrotaSpeechEnded && sil2 == 9, "resumed command must close via srota-eos in 288 ms");
        std::printf("[PASS] 19. Srota-Turn prosodic hold survived 704 ms mid-sentence pause, then closed in %d ms\n", sil2 * 32);
    }

    // 20. Srota-Turn semantic veto (high p_eot but dangling phrase) + wake-only pre-roll safety guard
    {
        WyomingEosConfig scfg = cfg;
        scfg.smart_eos_enabled     = true;
        scfg.smart_eos_peek_ms     = 850;
        scfg.eos_silence_ms        = 1150;
        scfg.smart_eos_dangling_ms = 1800;
        WyomingEosTracker t(scfg);
        t.set_wake_preroll_info(/*preroll_chunks=*/30, /*has_preroll_command=*/false); // 960 ms wake-only pre-roll
        for (int i = 0; i < 20; ++i) (void) t.feed_prob(0.92f);
        for (int i = 0; i < 10; ++i) (void) t.feed_prob(0.01f);
        // Live silence right after wake-only pre-roll: Srota-Turn must NEVER arm/close prematurely!
        for (int i = 0; i < 20; ++i) {
            auto d = t.feed_prob(0.01f);
            CHECK(d == WyomingEosDecision::kContinue, "wake-only pre-roll pause must stay listening");
            CHECK(!t.ready_for_srota_eval(288, 480), "Srota-Turn must stay blocked on wake-only pre-roll");
        }
        CHECK(!t.in_command(), "wake-only pre-roll must disarm cleanly back to patient listening");

        // Now speak a dangling phrase where prosody peaked falsely -> semantic veto extends patience!
        for (int i = 0; i < 20; ++i) (void) t.feed_prob(0.90f);
        for (int i = 0; i < 9; ++i)  (void) t.feed_prob(0.01f);
        CHECK(t.ready_for_srota_eval(288, 480), "real speech + 288 ms silence must be ready for srota eval");
        auto dv = t.on_srota_eot_result(/*p_eot=*/0.55f, /*semantic_checked=*/true, /*semantic_complete=*/false);
        CHECK(dv == WyomingEosDecision::kContinue, "semantic veto must override prosody on dangling text");
        CHECK(t.active_eos_silence_ms() >= 1800, "semantic veto must extend patience to >= 1800 ms");
        CHECK(!t.ready_for_srota_eval(288, 480), "must not spam peeks within the same silence pause");
        std::printf("[PASS] 20. Srota-Turn wake-only pre-roll guard + semantic veto PASS\n");
    }

    // 21. Confident neural SAVA EOT wins cleanly without English word-list veto, while structural
    //     failures (single-word wake tail / continuation punctuation) still hard-veto, and uncertain-band
    //     soft holds upgrade cleanly when neural p_eot rises in the same silence pause.
    {
        WyomingEosConfig scfg = cfg;
        scfg.smart_eos_enabled     = true;
        scfg.smart_eos_peek_ms     = 850;
        scfg.eos_silence_ms        = 1150;
        scfg.smart_eos_dangling_ms = 1800;

        // (a) Confident SAVA (p_eot=0.67 >= 0.65) + structural_ok=true wins even if English heuristic says false!
        {
            WyomingEosTracker t(scfg);
            for (int i = 0; i < 20; ++i) (void) t.feed_prob(0.92f);
            for (int i = 0; i < 7; ++i)  (void) t.feed_prob(0.01f); // 224 ms silence
            CHECK(t.ready_for_srota_eval(200, 360), "SAVA must be ready at 224 ms silence");
            auto d = t.on_srota_eot_result(
                /*p_eot=*/0.67f, /*semantic_checked=*/true, /*semantic_complete=*/false,
                /*fire_thresh=*/0.55f, /*solo_fire_thresh=*/0.88f, /*hold_thresh=*/0.25f,
                /*structural_ok=*/true, /*neural_override_thresh=*/0.65f);
            CHECK(d == WyomingEosDecision::kSrotaSpeechEnded,
                  "confident neural SAVA (p_eot=0.67 >= 0.65) + structural_ok must close without English word-list veto");
        }

        // (b) Structural failure (e.g. lone wake-tail "Jobs." / "Absolutely." or trailing ",") MUST hold even at p_eot=0.89!
        {
            WyomingEosTracker t(scfg);
            for (int i = 0; i < 20; ++i) (void) t.feed_prob(0.92f);
            for (int i = 0; i < 7; ++i)  (void) t.feed_prob(0.01f);
            auto d = t.on_srota_eot_result(
                /*p_eot=*/0.89f, /*semantic_checked=*/true, /*semantic_complete=*/false,
                /*fire_thresh=*/0.55f, /*solo_fire_thresh=*/0.88f, /*hold_thresh=*/0.25f,
                /*structural_ok=*/false, /*neural_override_thresh=*/0.65f);
            CHECK(d == WyomingEosDecision::kContinue,
                  "structural failure (single-word tail / trailing comma) must hold even at p_eot=0.89");
            CHECK(t.active_eos_silence_ms() >= 1800, "structural hold must extend patience to >= 1800 ms");
            auto du = t.on_neural_eot_upgrade(/*p_eot=*/0.95f, /*structural_ok=*/false, /*neural_override_thresh=*/0.65f);
            CHECK(du == WyomingEosDecision::kContinue, "neural upgrade must stay blocked when structural_ok is false");
        }

        // (c) Uncertain band (0.55 <= p_eot < 0.65): soft English heuristic holds at 224 ms,
        //     then rising neural p_eot (0.70 >= 0.65) upgrades cleanly in the same pause!
        {
            WyomingEosTracker t(scfg);
            for (int i = 0; i < 20; ++i) (void) t.feed_prob(0.92f);
            for (int i = 0; i < 7; ++i)  (void) t.feed_prob(0.01f);
            auto d1 = t.on_srota_eot_result(
                /*p_eot=*/0.58f, /*semantic_checked=*/true, /*semantic_complete=*/false,
                /*fire_thresh=*/0.55f, /*solo_fire_thresh=*/0.88f, /*hold_thresh=*/0.25f,
                /*structural_ok=*/true, /*neural_override_thresh=*/0.65f);
            CHECK(d1 == WyomingEosDecision::kContinue, "uncertain-band p_eot=0.58 with soft hold must wait initially");
            // 96 ms later, user stays silent and neural SAVA climbs to 0.70 -> upgrade closes without re-peek!
            for (int i = 0; i < 3; ++i) (void) t.feed_prob(0.01f);
            auto d2 = t.on_neural_eot_upgrade(/*p_eot=*/0.70f, /*structural_ok=*/true, /*neural_override_thresh=*/0.65f);
            CHECK(d2 == WyomingEosDecision::kSrotaSpeechEnded,
                  "rising neural p_eot (0.70 >= 0.65) must upgrade soft hold and close immediately");
        }
        // (d) Multilingual UTF-8 commands must never be misclassified as empty wake-preroll filler
        CHECK(!WyomingEosTracker::is_wake_preroll_filler_text("\xD8\xA3\xD8\xB7\xD9\x81\xD8\xA6 \xD8\xA7\xD9\x84\xD9\x85\xD8\xB7\xD8\xA8\xD8\xAE."),
              "Arabic utterance must not be classified as wake-preroll filler");
        CHECK(!WyomingEosTracker::is_wake_preroll_filler_text("\xE5\x85\xB3\xE6\x8E\x89\xE5\x8E\xA8\xE6\x88\xBF\xE7\x81\xAF\xE3\x80\x82"),
              "Chinese utterance must not be classified as wake-preroll filler");
        std::printf("[PASS] 21. SAVA neural-first EOT override, structural guard & uncertain-band upgrade PASS\n");
    }

    std::printf("ALL 21 test_wyoming_eos CHECKS PASSED!\n");
    return 0;
}
