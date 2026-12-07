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
    // 4. Owner-verified weak wake passes immediately
    {
        llama_voice::ChatterGateContext ctx;
        ctx.has_wake_context    = true;
        ctx.wake_peak           = 0.35f;
        ctx.wake_verified_owner = true;
        auto [kept, note] = cg.check("Turn on the kitchen.", nullptr, ctx);
        if (kept.empty()) {
            std::fprintf(stderr, "FAIL: owner-verified wake must pass (%s)\n", note.c_str());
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

    std::printf("PASS: test_sidechat + ChatterGate multi-turn checks (peak_rss=%.1f MB)\n",
                llama_voice::platform::peak_rss_mb());
    return EXIT_SUCCESS;
}
