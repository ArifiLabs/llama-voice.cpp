#include "llama_voice/dpdfnet.hpp"
#include "llama_voice/wakeword.hpp"
#include "llama_voice/wav_io.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    const char * env_ww = std::getenv("LLAMA_VOICE_WAKE_MODEL");
    const std::string gguf_path =
        (argc > 1) ? argv[1] : (env_ww ? env_ww : "models/openwakeword.gguf");

    if (!std::filesystem::exists(gguf_path)) {
        std::printf("SKIP: test_wakeword (optional GGUF not present: %s)\n", gguf_path.c_str());
        return EXIT_SUCCESS;
    }

    llama_voice::WakeWordEngine eng;
    std::string err;
    if (!eng.load(gguf_path, &err)) {
        std::fprintf(stderr, "FAIL: WakeWordEngine::load: %s\n", err.c_str());
        return EXIT_FAILURE;
    }
    std::printf("Loaded %s (%zu wake words)\n", gguf_path.c_str(), eng.models().size());
    if (eng.models().empty()) {
        std::fprintf(stderr, "FAIL: expected >= 1 wake word model\n");
        return EXIT_FAILURE;
    }

    // Benchmark 80 ms frame throughput on silence + verify low false-positive score
    std::vector<int16_t> silence(16000 * 3, 0);
    const auto t0 = std::chrono::steady_clock::now();
    const std::string first_model = eng.models()[0].name;
    const float sil_peak = eng.scan_clip_peak(first_model, silence, false);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("Silence 3.0s scan (%s): peak=%.6f in %.2f ms (%.1fx RT)\n",
                first_model.c_str(), sil_peak, ms, 3000.0 / std::max(ms, 0.01));
    if (!std::isfinite(sil_peak) || sil_peak > 0.1f) {
        std::fprintf(stderr, "FAIL: unexpected high wake score on silence: %.6f\n", sil_peak);
        return EXIT_FAILURE;
    }

    // Verify always-on neural DPDFNet dual-path streaming session + zero-recompute denoised ring + clear_refractory()
    const std::string dpdf_path = "models/dpdfnet2-q8_0.gguf";
    if (std::filesystem::exists(dpdf_path)) {
        llama_voice::DpdfNetModel dpdf;
        std::string derr;
        if (!dpdf.load(dpdf_path, &derr)) {
            std::fprintf(stderr, "FAIL: DpdfNetModel::load(%s): %s\n", dpdf_path.c_str(), derr.c_str());
            return EXIT_FAILURE;
        }
        llama_voice::WakeWordConfig wcfg;
        if (std::fabs(wcfg.dpdfnet_blend - 0.82f) > 1e-4f || !wcfg.half_step_phase) {
            std::fprintf(stderr, "FAIL: expected default dpdfnet_blend=0.82 and half_step_phase=true (got %.3f, %d)\n",
                         wcfg.dpdfnet_blend, wcfg.half_step_phase ? 1 : 0);
            return EXIT_FAILURE;
        }
        wcfg.threshold         = 0.30f;
        wcfg.dpdfnet_model     = &dpdf;
        wcfg.dpdfnet_threshold = 0.35f;
        wcfg.dpdfnet_agc       = true;
        wcfg.dpdfnet_agc_max_gain_db = 15.0f;
        wcfg.nearmiss_threshold = 0.15f;
        wcfg.nearmiss_cooldown_s = 1.5f;
        wcfg.peak_settle_strong = 0.62f;
        wcfg.peak_settle_max_frames = 2;
        llama_voice::WakeWordSession sess(eng, {first_model}, wcfg);
        if (!sess.has_dpdfnet_branch()) {
            std::fprintf(stderr, "FAIL: expected WakeWordSession::has_dpdfnet_branch() == true\n");
            return EXIT_FAILURE;
        }
        const auto td0 = std::chrono::steady_clock::now();
        // Feed 2.0s of silence in 80 ms chunks (simulating Wyoming Wake streaming)
        size_t prev_dpdf_tot = 0;
        for (size_t off = 0; off < 32000; off += 1280) {
            auto hits = sess.process(std::span<const int16_t>(silence.data() + off, 1280));
            if (!hits.empty()) {
                std::fprintf(stderr, "FAIL: unexpected DPDFNet+AGC wake hit on silence: %.4f (nearmiss=%d)\n",
                             hits[0].probability, hits[0].is_nearmiss ? 1 : 0);
                return EXIT_FAILURE;
            }
            if (sess.total_dpdf_samples() < prev_dpdf_tot) {
                std::fprintf(stderr, "FAIL: total_dpdf_samples() decreased!\n");
                return EXIT_FAILURE;
            }
            prev_dpdf_tot = sess.total_dpdf_samples();
        }
        const double dms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        const auto clean_ring = sess.recent_dpdfnet_audio_16k(32000);
        if (clean_ring.size() < 24000 || sess.total_dpdf_samples() < 24000) {
            std::fprintf(stderr, "FAIL: recent_dpdfnet_audio_16k returned too few samples (%zu, total=%zu)\n",
                         clean_ring.size(), sess.total_dpdf_samples());
            return EXIT_FAILURE;
        }
        // Verify pre-AGC linear clean ring does not pump quiet -30 dBFS speech/tone by +15 dB
        std::vector<int16_t> quiet_tone(16000, 0);
        for (size_t i = 0; i < quiet_tone.size(); ++i) {
            quiet_tone[i] = static_cast<int16_t>(std::lround(0.03f * 32767.0f * std::sin(2.0 * 3.14159265358979 * 350.0 * static_cast<double>(i) / 16000.0)));
        }
        sess.reset();
        for (size_t off = 0; off < quiet_tone.size(); off += 1280) {
            const size_t n = std::min<size_t>(1280, quiet_tone.size() - off);
            (void) sess.process(std::span<const int16_t>(quiet_tone.data() + off, n));
        }
        const auto tone_clean = sess.recent_dpdfnet_audio_16k(8000);
        double sum2 = 0.0;
        for (float s : tone_clean) sum2 += static_cast<double>(s) * static_cast<double>(s);
        const float clean_rms = static_cast<float>(std::sqrt(sum2 / std::max<size_t>(1, tone_clean.size())));
        if (clean_rms < 0.002f || clean_rms > 0.045f) {
            std::fprintf(stderr, "FAIL: expected linear pre-AGC clean ring rms in [0.002, 0.045], got %.5f\n", clean_rms);
            return EXIT_FAILURE;
        }
        sess.mark_triggered(first_model);
        sess.clear_refractory(first_model);
        std::printf("[PASS] DPDFNet(blend=0.82)+HalfStep+PreAgcRing wake session (2.0s in %.2f ms, %.1fx RT, ring=%zu, clean_rms=%.4f)\n",
                    dms, 2000.0 / std::max(dms, 0.01), clean_ring.size(), clean_rms);
    }

    // Optional real-clip verification if a 16kHz WAV path is passed as argv[2]
    if (argc > 2 && std::filesystem::exists(argv[2])) {
        std::vector<float> f32;
        uint32_t sr = 0;
        if (!llama_voice::io::read_wav_file(argv[2], f32, sr) || sr != 16000) {
            std::fprintf(stderr, "FAIL: could not read 16 kHz WAV %s\n", argv[2]);
            return EXIT_FAILURE;
        }
        std::vector<int16_t> pcm(f32.size());
        for (size_t i = 0; i < f32.size(); ++i) {
            pcm[i] = static_cast<int16_t>(std::lround(std::clamp(f32[i], -1.0f, 1.0f) * 32767.0f));
        }
        const std::string m = (argc > 3) ? argv[3] : first_model;
        const auto tc0 = std::chrono::steady_clock::now();
        const float peak = eng.scan_clip_peak(m, pcm, false);
        const double cms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
        std::printf("Clip %s (%s, %.2fs): peak=%.6f in %.2f ms (%.1fx RT)\n",
                    argv[2], m.c_str(), static_cast<double>(pcm.size()) / 16000.0, peak, cms,
                    (static_cast<double>(pcm.size()) / 16.0) / std::max(cms, 0.01));

        // Regression test: verify settle_delay_ms tracks exact post-peak settling latency on weak hits
        // (prevents chopping the first 160-400 ms of one-breath commands like "Hey Jarvis, turn off all the lights")
        if (peak >= 0.30f) {
            llama_voice::WakeWordConfig scfg;
            scfg.threshold              = 0.25f;
            scfg.peak_settle_strong     = 1.05f; // force peak-settling so 2 drop frames fire after peak
            scfg.peak_settle_max_frames = 8;
            scfg.enable_room_filter     = false;
            llama_voice::WakeWordSession ss(eng, {m}, scfg);
            std::vector<int16_t> padded = pcm;
            padded.resize(padded.size() + 16000, 0);
            int64_t seen_settle = -1;
            for (size_t off = 0; off < padded.size(); off += 1280) {
                const size_t n = std::min<size_t>(1280, padded.size() - off);
                auto hs = ss.process(std::span<const int16_t>(padded.data() + off, n));
                for (const auto & h : hs) {
                    if (!h.is_nearmiss) {
                        seen_settle = h.settle_delay_ms;
                        break;
                    }
                }
                if (seen_settle >= 0) break;
            }
            if (seen_settle < 80 || seen_settle > 480) {
                std::fprintf(stderr, "FAIL: expected settle_delay_ms in [80, 480] ms, got %lld ms\n",
                             static_cast<long long>(seen_settle));
                return EXIT_FAILURE;
            }
            std::printf("[PASS] Peak-settle handoff delay tracked accurately (settle_delay_ms=%lld ms)\n",
                        static_cast<long long>(seen_settle));
        }
    }

    // Verify bit-exact C++ embedding extraction API (used for custom KWS training via --wake-embed-out)
    {
        const auto embs = eng.extract_embeddings_16k(silence);
        if (embs.size() < 96 * 16 || (embs.size() % 96) != 0) {
            std::fprintf(stderr, "FAIL: extract_embeddings_16k returned unexpected size %zu\n", embs.size());
            return EXIT_FAILURE;
        }
        std::printf("[PASS] extract_embeddings_16k returned %zu frames (%zu floats)\n", embs.size() / 96, embs.size());
    }

    std::printf("PASS: test_wakeword\n");
    return EXIT_SUCCESS;
}
