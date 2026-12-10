#include "llama_voice/npu_backend.hpp"
#include "llama_voice/prosody_analyzer.hpp"
#include "llama_voice/streaming_stt_stabilizer.hpp"
#include "llama_voice/llm_client.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
            return EXIT_FAILURE;                                                   \
        }                                                                          \
    } while (0)

int main() {
    // 1. NPU capability probe must succeed safely on any OS/CPU (zero hard dep, graceful fallback on SER7)
    {
        auto caps = llama_voice::NpuSidecarBackend::probe();
        CHECK(!caps.fallback_backend.empty(), "fallback_backend must be populated");

        llama_voice::NpuSidecarBackend npu;
        llama_voice::NpuOffloadPolicy pol;
        pol.enabled = false;
        std::string msg;
        CHECK(!npu.init(pol, &msg), "disabled policy must not activate NPU");
        CHECK(!npu.is_ready(), "disabled NPU must not report ready");
        CHECK(npu.route_stage("vad", true) == "cpu", "disabled NPU should fall back to cpu when prefer_cpu=true");
        CHECK(npu.route_stage("stt_encoder", false) == "gpu", "disabled NPU should fall back to gpu when prefer_cpu=false");
        const std::string hj = npu.health_json();
        CHECK(hj.find("\"fallback\":\"cpu-avx512\"") != std::string::npos, "health_json must include fallback");
        std::printf("  [NPU probe] platform=%s ready=%d detail=%s\n",
                    caps.platform.c_str(), caps.ready ? 1 : 0, caps.detail.c_str());
    }

    // 2. StreamingSttStabilizer (LocalAgreement-2 monotonic partial prefix + speculative prefill trigger)
    {
        llama_voice::StreamingSttStabilizer stab(3);
        auto u1 = stab.update("Turn on the kitchen");
        CHECK(u1.confirmed_text.empty() && !u1.ready_for_prefill, "first hop must hold words tentative");
        auto u2 = stab.update("Turn on the kitchen lights");
        CHECK(u2.confirmed_text == "Turn on the kitchen", "agreeing 4-word prefix must confirm");
        CHECK(u2.newly_confirmed == "Turn on the kitchen", "newly_confirmed must contain delta");
        CHECK(u2.tentative_tail == "lights", "trailing new word stays tentative");
        CHECK(u2.ready_for_prefill, "4 confirmed words should trigger speculative prefill");
        auto u3 = stab.update("Turn on the kitchen lights please");
        CHECK(u3.confirmed_text == "Turn on the kitchen lights", "5th word confirms on hop 3");
        CHECK(u3.newly_confirmed == "lights", "delta should be single newly confirmed word");
        CHECK(!u3.ready_for_prefill, "prefill should throttle until +2 more confirmed words");
    }

    // 3. ProsodyAnalyzer (zero-VRAM F0 pitch + RMS + syllable rate + header formatting)
    {
        constexpr uint32_t SR = 16000;
        std::vector<float> sig(SR * 2, 0.0f);
        // 8 voiced syllable bursts at 150 Hz fundamental (4 syllables/sec)
        for (size_t i = 0; i < sig.size(); ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(SR);
            const float env = 0.5f * (1.0f - std::cos(2.0f * 3.14159265f * 4.0f * t));
            sig[i] = 0.20f * env * std::sin(2.0f * 3.14159265f * 150.0f * t);
        }
        auto p = llama_voice::ProsodyAnalyzer::analyze(sig, SR);
        CHECK(p.pitch_hz_mean > 130.0f && p.pitch_hz_mean < 170.0f, "F0 estimate should track ~150 Hz");
        CHECK(p.syllables_per_s > 2.5f && p.syllables_per_s < 5.5f, "syllable rate should track ~4 sps");
        CHECK(p.header_value().find("f0_hz=") != std::string::npos, "header_value must format cleanly");
        CHECK(p.system_hint("Ahmed").find("speaker=Ahmed") != std::string::npos, "system_hint must carry speaker");
    }

    // 4. Adaptive reasoning complexity classifier & Sophon bridge phrase picker
    {
        CHECK(!llama_voice::voice_query_needs_reasoning("Turn off the kitchen lights."), "simple command skips thinking");
        CHECK(!llama_voice::voice_query_needs_reasoning("What time is it?"), "simple status skips thinking");
        CHECK(llama_voice::voice_query_needs_reasoning("Explain why Vulkan prefill slowed down and compare the tradeoffs."),
              "analytical query triggers deep thinking");
        const std::string b1 = llama_voice::select_thinking_bridge_phrase("Check the weather in Montreal", true, 0);
        const std::string b2 = llama_voice::select_thinking_bridge_phrase("Explain quantum tunneling", false, 1);
        CHECK(!b1.empty() && !b2.empty() && b1 != b2, "bridge phrases must vary by tool vs thinking context");
    }

    std::printf("PASS: test_npu_and_duplex_helpers (NPU probe, LocalAgreement-2, ProsodyAnalyzer, ReasoningAuto & Sophon bridge)\n");
    return EXIT_SUCCESS;
}
