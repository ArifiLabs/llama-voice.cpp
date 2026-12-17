#include "llama_voice/platform.hpp"
#include "llama_voice/sidechat.hpp"
#include "llama_voice/stt_pipeline.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    const char * env_sc = std::getenv("LLAMA_VOICE_SIDECHAT_MODEL");
    const std::string gguf_path =
        (argc > 1) ? argv[1] : (env_sc ? env_sc : "models/sidechat.gguf");

    if (!std::filesystem::exists(gguf_path)) {
        std::printf("SKIP: test_sidechat (optional GGUF not present: %s)\n", gguf_path.c_str());
        return EXIT_SUCCESS;
    }

    llama_voice::SidechatModel sc;
    std::string err;
    if (!sc.load(gguf_path, 4, &err)) {
        std::fprintf(stderr, "FAIL: SidechatModel::load: %s\n", err.c_str());
        return EXIT_FAILURE;
    }

    llama_voice::SidechatAgent agent;
    agent.name    = "Atlas";
    agent.aliases = {"hey atlas", "atlas"};
    agent.role    = "local voice assistant controlling lights, thermostat, media, timers, and answering general questions";
    sc.set_agent(agent);

    const std::vector<std::pair<std::string, bool>> cases = {
        {"Hey Atlas, what time is it?", true},
        {"Turn on the living room lights please.", true},
        {"And then the detective walked slowly down the rainy corridor toward the harbor.", false},
        {"Yeah I told him yesterday that we should pick up groceries after work.", false},
        {"Atlas, set a timer for five minutes.", true},
    };

    for (const auto & [line, expect_respond] : cases) {
        const auto r = sc.evaluate(line);
        std::printf("  %-78s -> %-7s resp=%.4f open=%.4f direct=%.4f (%.2f ms)\n",
                    line.c_str(), r.decision.c_str(), r.respond, r.open, r.direct, r.total_ms);
        if (expect_respond && r.respond < 0.50f) {
            std::fprintf(stderr, "FAIL: expected respond >= 0.50 for %s (got %.4f)\n", line.c_str(), r.respond);
            return EXIT_FAILURE;
        }
        if (!expect_respond && r.respond >= 0.30f) {
            std::fprintf(stderr, "FAIL: expected respond < 0.30 for background chatter %s (got %.4f)\n", line.c_str(), r.respond);
            return EXIT_FAILURE;
        }
    }

    // Hardened ChatterGate adversarial checks (v0.4.1)
    llama_voice::ChatterGate::Config cg_cfg;
    cg_cfg.native_model_path = gguf_path;
    cg_cfg.agent             = agent;
    llama_voice::ChatterGate cg(cg_cfg);
    if (!cg.start()) {
        std::fprintf(stderr, "FAIL: ChatterGate::start() failed\n");
        return EXIT_FAILURE;
    }

    // 1. Self-voice hard drop
    {
        llama_voice::ChatterGateContext ctx;
        ctx.speaker_blocked = true;
        auto [kept, note] = cg.check("Turn on the kitchen lights.", nullptr, ctx);
        if (!kept.empty()) {
            std::fprintf(stderr, "FAIL: self-voice must drop, got %s (%s)\n", kept.c_str(), note.c_str());
            return EXIT_FAILURE;
        }
    }
    // 2. Weak unverified wake + garbled low-confidence ASR drop
    {
        llama_voice::ChatterGateContext ctx;
        ctx.has_wake_context    = true;
        ctx.wake_peak           = 0.38f;
        ctx.wake_verified_owner = false;
        ctx.asr_has_confidence  = true;
        ctx.asr_avg_logprob     = -1.35f;
        auto [kept, note] = cg.check("Close the device.", nullptr, ctx);
        if (!kept.empty()) {
            std::fprintf(stderr, "FAIL: low-conf weak-wake ASR must drop, got %s (%s)\n", kept.c_str(), note.c_str());
            return EXIT_FAILURE;
        }
    }
    // 3. Long YouTube outro on weak unverified wake must drop via Sidechat
    {
        llama_voice::ChatterGateContext ctx;
        ctx.has_wake_context    = true;
        ctx.wake_peak           = 0.34f;
        ctx.wake_verified_owner = false;
        auto [kept, note] = cg.check(
            "I hope to see you in our first room. Can you imagine how much you can control the program seeing me in the front door? I'm in the process. Thank you for watching. Bye for now.",
            nullptr, ctx);
        std::printf("  [ChatterGate YouTube outro] -> kept=%zu (%s)\n", kept.size(), note.c_str());
        if (!kept.empty()) {
            std::fprintf(stderr, "FAIL: YouTube outro should drop, got %s (%s)\n", kept.c_str(), note.c_str());
            return EXIT_FAILURE;
        }
    }
    // 4. Weak owner wakes (< strong_wake_peak=0.62) MUST NOT blindly bypass Sidechat-GGUF (INC-028):
    //    real direct commands still pass via Sidechat-GGUF, while owner room/call side-chatter drops.
    {
        // 4a. Stage-2 phonetic wake confirmation gating rule for enrolled owners
        if (llama_voice::allow_owner_wake_without_phonetic_confirm(0.41f, 0.62f, true, false, true)) {
            std::fprintf(stderr, "FAIL: weak owner wake (0.41 < 0.62) must require Stage-2 phonetic confirm\n");
            return EXIT_FAILURE;
        }
        if (llama_voice::allow_owner_wake_without_phonetic_confirm(0.34f, 0.62f, true, false, true)) {
            std::fprintf(stderr, "FAIL: weak owner wake (0.34 < 0.62) must require Stage-2 phonetic confirm\n");
            return EXIT_FAILURE;
        }
        if (!llama_voice::allow_owner_wake_without_phonetic_confirm(0.62f, 0.62f, true, false, true) ||
            !llama_voice::allow_owner_wake_without_phonetic_confirm(0.76f, 0.62f, true, false, true)) {
            std::fprintf(stderr, "FAIL: strong owner wake (>= 0.62) must retain instant fast-path\n");
            return EXIT_FAILURE;
        }
        if (!llama_voice::allow_owner_wake_without_phonetic_confirm(0.41f, 0.62f, true, true, true)) {
            std::fprintf(stderr, "FAIL: owner playback barge-in must retain instant fast-path\n");
            return EXIT_FAILURE;
        }
        if (!llama_voice::allow_owner_wake_without_phonetic_confirm(0.41f, 0.62f, true, false, false)) {
            std::fprintf(stderr, "FAIL: owner wake without STT backend must fail-open to speaker verify\n");
            return EXIT_FAILURE;
        }
        if (llama_voice::allow_owner_wake_without_phonetic_confirm(0.95f, 0.62f, false, true, false)) {
            std::fprintf(stderr, "FAIL: non-owner must never take owner shortcut\n");
            return EXIT_FAILURE;
        }

        // 4b. Weak owner wake + real direct command passes through Sidechat-GGUF (not blind owner bypass)
        llama_voice::ChatterGateContext ctx;
        ctx.has_wake_context    = true;
        ctx.wake_peak           = 0.41f;
        ctx.wake_verified_owner = true;
        auto [kept_cmd, note_cmd] = cg.check("Turn on the kitchen lights please.", nullptr, ctx);
        std::printf("  [Weak owner real cmd]    -> kept=%zu (%s)\n", kept_cmd.size(), note_cmd.c_str());
        if (kept_cmd.empty() || note_cmd.find("owner wake") != std::string::npos) {
            std::fprintf(stderr, "FAIL: weak owner command should pass via Sidechat, not owner bypass (%s)\n",
                         note_cmd.c_str());
            return EXIT_FAILURE;
        }

        // 4c. Weak owner wake + real logged call/room chatter MUST be dropped by Sidechat-GGUF
        for (const char * chatter : {
                 "It's funny because normally I have a very strong group.",
                 "That's what we're seeing.",
                 "You can see how the Atlas closed."}) {
            auto [kept_c, note_c] = cg.check(chatter, nullptr, ctx);
            std::printf("  [Weak owner chatter]     -> kept=%zu (%s) :: %s\n", kept_c.size(), note_c.c_str(), chatter);
            if (!kept_c.empty()) {
                std::fprintf(stderr, "FAIL: weak owner chatter must drop via Sidechat, got '%s' (%s)\n",
                             kept_c.c_str(), note_c.c_str());
                return EXIT_FAILURE;
            }
        }

        // 4d. Strong owner wake (>= 0.62) STILL bypasses ChatterGate immediately
        ctx.wake_peak = 0.72f;
        auto [kept_s, note_s] = cg.check("That's what we're seeing.", nullptr, ctx);
        std::printf("  [Strong owner wake]      -> kept=%zu (%s)\n", kept_s.size(), note_s.c_str());
        if (kept_s.empty() || note_s.find("strong owner wake") == std::string::npos) {
            std::fprintf(stderr, "FAIL: strong owner wake must bypass immediately, got (%s)\n", note_s.c_str());
            return EXIT_FAILURE;
        }
    }

    // 5. Multi-turn zero-wake conversational follow-up vs side-table chatter (v0.4.3-rc9)
    {
        const std::vector<llama_voice::SidechatTurn> hist = {
            {"Speaker 1", "Hey Atlas, set the thermostat to 72 degrees.", false},
            {"",          "Done, I set the thermostat to 72 degrees. Would you like me to adjust anything else?", true},
        };
        const auto r_yes = sc.evaluate("Actually make it 71 instead.", "Speaker 1", hist, 0);
        const auto r_also = sc.evaluate("Yes, turn off the hallway light too.", "Speaker 1", hist, 0);
        const auto r_side = sc.evaluate("Hey Sarah, can you pass the salt please?", "Speaker 1", hist, 0);
        const auto r_tv   = sc.evaluate("And then the quarterback threw a forty yard touchdown pass.", "Speaker 2", hist, 0);
        std::printf("  [Multi-turn Follow-Up] make it 71 -> %s resp=%.4f (%.1f ms)\n", r_yes.decision.c_str(), r_yes.respond, r_yes.total_ms);
        std::printf("  [Multi-turn Follow-Up] hallway too -> %s resp=%.4f (%.1f ms)\n", r_also.decision.c_str(), r_also.respond, r_also.total_ms);
        std::printf("  [Multi-turn Sidechat]  pass salt  -> %s resp=%.4f (%.1f ms)\n", r_side.decision.c_str(), r_side.respond, r_side.total_ms);
        std::printf("  [Multi-turn TV]        touchdown  -> %s resp=%.4f (%.1f ms)\n", r_tv.decision.c_str(), r_tv.respond, r_tv.total_ms);
        if (r_yes.respond < 0.50f || r_also.respond < 0.50f) {
            std::fprintf(stderr, "FAIL: multi-turn follow-up should respond (yes=%.3f also=%.3f)\n", r_yes.respond, r_also.respond);
            return EXIT_FAILURE;
        }
        if (r_side.respond >= 0.45f || r_tv.respond >= 0.45f) {
            std::fprintf(stderr, "FAIL: multi-turn side/TV chatter should drop (side=%.3f tv=%.3f)\n", r_side.respond, r_tv.respond);
            return EXIT_FAILURE;
        }
        // Verify ChatterGate in_followup_window keeps real follow-up & drops side chatter
        llama_voice::ChatterGateContext fctx;
        fctx.in_followup_window = true;
        fctx.speaker            = "Speaker 1";
        fctx.over_agent         = 0;
        fctx.history            = hist;
        auto [kept1, note1] = cg.check("Actually make it 71 instead.", nullptr, fctx);
        auto [kept2, note2] = cg.check("Hey Sarah, can you pass the salt please?", nullptr, fctx);
        if (kept1.empty() || !kept2.empty()) {
            std::fprintf(stderr, "FAIL: followup ChatterGate mismatch (kept1=%zu '%s', kept2=%zu '%s')\n",
                         kept1.size(), note1.c_str(), kept2.size(), note2.c_str());
            return EXIT_FAILURE;
        }
    }

    // 6. INC-054: Stage-2 literal wake-word confirmation + verified owner in clean speech (pb=0)
    //    bypasses Sidechat-GGUF drop even when wake_peak < strong_wake_peak and wake prefix was stripped,
    //    while keeping Sidechat-GGUF strictly active on unverified wakes, non-owner, pb=1, low SNR/lp,
    //    utterance owner mismatch, and follow-up turns.
    {
        // 6a. Exact Stage-2 literal STT confirmation reason matcher
        for (const char * pos : {
                 "stt_confirm", "stt_confirm_clean", "stt_confirm_crop", "stt_confirm_raw", "stt_confirm_raw_agc",
                 "nearmiss_stt_rescue", "nearmiss_stt_rescue_clean", "cascade2_stt", "nearmiss_cascade2_stt",
                 "vad_stt_spotter", "vad_stt_prefix", "vad_stt_raw", "vad_stt_raw_agc", "vad_floor15_stt",
                 "stage1_floor15_stt"}) {
            if (!llama_voice::is_stage2_stt_wake_confirmed_reason(pos)) {
                std::fprintf(stderr, "FAIL: expected Stage-2 literal STT confirm true for '%s'\n", pos);
                return EXIT_FAILURE;
            }
        }
        for (const char * neg : {
                 "", "unverified", "stt_error_owner", "stt_error_open", "followup_sidechat",
                 "playback_owner", "owner_strong", "stt_llr_confirm", "vad_llr_spotter",
                 "nearmiss_llr_rescue", "cascade2_strong", "vad_floor15_oww"}) {
            if (llama_voice::is_stage2_stt_wake_confirmed_reason(neg)) {
                std::fprintf(stderr, "FAIL: expected Stage-2 literal STT confirm false for '%s'\n", neg);
                return EXIT_FAILURE;
            }
        }

        const std::string casual_addressed = "You know, I used to bodybuild, right?";

        // 6b. Exact INC-054 positive scenario: Stage-2 confirmed owner wake in clean room (pb=0) MUST PASS
        llama_voice::ChatterGateContext ok_ctx;
        ok_ctx.has_wake_context      = true;
        ok_ctx.wake_peak             = 0.442f;
        ok_ctx.wake_verified_owner   = true;
        ok_ctx.wake_stage2_confirmed = true;
        ok_ctx.wake_during_playback  = false;
        ok_ctx.utt_owner_mismatch    = false;
        ok_ctx.asr_has_confidence    = true;
        ok_ctx.asr_avg_logprob       = -0.03f;
        ok_ctx.audio_snr_db          = 28.4f;
        ok_ctx.in_followup_window    = false;
        {
            auto [kept, note] = cg.check(casual_addressed, nullptr, ok_ctx);
            std::printf("  [INC-054 Stage2 owner clean] -> kept=%zu (%s)\n", kept.size(), note.c_str());
            if (kept.empty() || note.find("stage2-confirmed owner wake") == std::string::npos) {
                std::fprintf(stderr, "FAIL: Stage-2 confirmed clean owner wake must pass, got kept=%zu (%s)\n",
                             kept.size(), note.c_str());
                return EXIT_FAILURE;
            }
        }

        // 6c. Safety boundaries: ALL 6 negative cases on the same casual utterance MUST STILL DROP via Sidechat
        auto expect_drop = [&](const char * label, llama_voice::ChatterGateContext c) -> bool {
            auto [kept, note] = cg.check(casual_addressed, nullptr, c);
            std::printf("  [INC-054 guard %-15s] -> kept=%zu (%s)\n", label, kept.size(), note.c_str());
            if (!kept.empty()) {
                std::fprintf(stderr, "FAIL: guard '%s' should drop via Sidechat, got '%s' (%s)\n",
                             label, kept.c_str(), note.c_str());
                return false;
            }
            return true;
        };

        { auto c = ok_ctx; c.wake_stage2_confirmed = false; if (!expect_drop("no-stage2", c)) return EXIT_FAILURE; }
        { auto c = ok_ctx; c.wake_verified_owner   = false; if (!expect_drop("non-owner", c)) return EXIT_FAILURE; }
        { auto c = ok_ctx; c.wake_during_playback  = true;  if (!expect_drop("playback-on", c)) return EXIT_FAILURE; }
        { auto c = ok_ctx; c.audio_snr_db          = 6.5f;  if (!expect_drop("low-snr", c)) return EXIT_FAILURE; }
        { auto c = ok_ctx; c.asr_avg_logprob       = -0.85f; if (!expect_drop("low-logprob", c)) return EXIT_FAILURE; }
        { auto c = ok_ctx; c.in_followup_window    = true;  if (!expect_drop("followup", c)) return EXIT_FAILURE; }
        { auto c = ok_ctx; c.utt_owner_mismatch    = true;  if (!expect_drop("utt-mismatch", c)) return EXIT_FAILURE; }
    }

    std::printf("PASS: test_sidechat + ChatterGate multi-turn checks (peak_rss=%.1f MB)\n",
                llama_voice::platform::peak_rss_mb());
    return EXIT_SUCCESS;
}
