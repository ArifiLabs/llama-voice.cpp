#include "llama_voice/turn_controller.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace llama_voice;

int main() {
    // 1. TurnStyle parsing and preset monotonicity (Patient > Balanced > Assertive)
    {
        TurnStyle s = TurnStyle::Balanced;
        if (!parse_turn_style("patient", s) || s != TurnStyle::Patient) {
            std::fprintf(stderr, "FAIL: parse_turn_style(patient)\n");
            return EXIT_FAILURE;
        }
        if (!parse_turn_style("Assertive", s) || s != TurnStyle::Assertive) {
            std::fprintf(stderr, "FAIL: parse_turn_style(Assertive)\n");
            return EXIT_FAILURE;
        }
        if (parse_turn_style("bogus_mode", s)) {
            std::fprintf(stderr, "FAIL: parse_turn_style accepted invalid string\n");
            return EXIT_FAILURE;
        }
        const auto p = TurnControllerConfig::for_style(TurnStyle::Patient);
        const auto b = TurnControllerConfig::for_style(TurnStyle::Balanced);
        const auto a = TurnControllerConfig::for_style(TurnStyle::Assertive);
        if (!(p.silence_ms > b.silence_ms && b.silence_ms > a.silence_ms) ||
            !(p.min_user_speech_frames > b.min_user_speech_frames &&
              b.min_user_speech_frames > a.min_user_speech_frames)) {
            std::fprintf(stderr, "FAIL: turn style preset ordering broken\n");
            return EXIT_FAILURE;
        }
    }

    // 2. Brief cough / click / listener "mm-hmm" (3 frames = 96 ms) MUST NOT fire barge-in in Balanced mode
    {
        TurnController tc(TurnControllerConfig::for_style(TurnStyle::Balanced));
        tc.on_response_started();
        for (int i = 0; i < 3; ++i) {
            auto r = tc.advance_barge_in(0.92f, /*assistant_speaking=*/true, /*user_vad_active=*/true);
            if (r.fired || r.action != TurnAction::NA) {
                std::fprintf(stderr, "FAIL: brief backchannel/cough wrongly triggered barge-in at frame %d\n", i);
                return EXIT_FAILURE;
            }
        }
        // Silence resumes -> pending yield drops cleanly
        auto quiet = tc.advance_barge_in(0.05f, true, false);
        if (quiet.fired || quiet.holding || tc.yields_held() == 0) {
            std::fprintf(stderr, "FAIL: expected yields_held > 0 and clean reset after brief noise\n");
            return EXIT_FAILURE;
        }
    }

    // 3. Sustained user barge-in (7 frames = 224 ms @ Balanced) fires BI on exact confirmation frame
    {
        TurnController tc(TurnControllerConfig::for_style(TurnStyle::Balanced));
        tc.on_response_started();
        int fired_at = -1;
        for (int i = 0; i < 10; ++i) {
            auto r = tc.advance_barge_in(0.75f, true, true);
            if (r.fired) {
                if (r.action != TurnAction::BI) {
                    std::fprintf(stderr, "FAIL: fired action was not BI\n");
                    return EXIT_FAILURE;
                }
                fired_at = i;
                break;
            }
        }
        if (fired_at != 6) { // 0-indexed frame 6 == 7th consecutive speech frame (224 ms)
            std::fprintf(stderr, "FAIL: expected BI at frame 6, got %d\n", fired_at);
            return EXIT_FAILURE;
        }
        if (tc.barge_ins_fired() != 1) {
            std::fprintf(stderr, "FAIL: expected barge_ins_fired == 1\n");
            return EXIT_FAILURE;
        }
    }

    // 4. Grace frames: crisp confirmed word whose yield probability peaks 2 frames after VAD drops still fires BI
    {
        TurnControllerConfig cfg = TurnControllerConfig::for_style(TurnStyle::Assertive); // min=5, grace=6, thr=0.58
        TurnController tc(cfg);
        tc.on_response_started();
        // 5 frames of low-prob speech (confirmed acoustic run, noisy-OR still below 0.58)
        for (int i = 0; i < 5; ++i) {
            auto r = tc.advance_barge_in(0.15f, true, true);
            if (r.fired) {
                std::fprintf(stderr, "FAIL: unexpected early fire during low-prob speech\n");
                return EXIT_FAILURE;
            }
        }
        // User stops word, 2 frames later high score arrives within grace window -> must fire BI
        auto r1 = tc.advance_barge_in(0.05f, true, false);
        auto r2 = tc.advance_barge_in(0.80f, true, false);
        if (r1.fired || !r2.fired || r2.action != TurnAction::BI) {
            std::fprintf(stderr, "FAIL: speech grace window did not fire BI on delayed score peak\n");
            return EXIT_FAILURE;
        }
    }

    // 5. DeferredAudioQueue FIFO preservation + bounded cap (zero clipped opening syllables)
    {
        DeferredAudioQueue q(/*max_samples=*/6);
        std::vector<float> c1 = {1.0f, 2.0f, 3.0f};
        std::vector<float> c2 = {4.0f, 5.0f, 6.0f};
        std::vector<float> c3 = {7.0f, 8.0f};
        q.push(c1);
        q.push(c2);
        q.push(c3); // drops {1, 2}, retains {3, 4, 5, 6, 7, 8}
        std::vector<float> out;
        q.drain_into(out);
        if (out.size() != 6 || std::fabs(out[0] - 3.0f) > 1e-6f || std::fabs(out[5] - 8.0f) > 1e-6f || !q.empty()) {
            std::fprintf(stderr, "FAIL: DeferredAudioQueue FIFO cap/drain mismatch\n");
            return EXIT_FAILURE;
        }
        if (q.total_deferred_samples() != 8 || q.total_replayed_samples() != 6) {
            std::fprintf(stderr, "FAIL: DeferredAudioQueue counters mismatch\n");
            return EXIT_FAILURE;
        }
    }

    std::printf("PASS: test_turn_controller (5/5 suites: styles, backchannel filter, sustained BI, grace window, FIFO defer)\n");
    return EXIT_SUCCESS;
}
