#include "llama_voice/platform.hpp"
#include "llama_voice/sidechat.hpp"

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

    std::printf("PASS: test_sidechat (peak_rss=%.1f MB)\n", llama_voice::platform::peak_rss_mb());
    return EXIT_SUCCESS;
}
