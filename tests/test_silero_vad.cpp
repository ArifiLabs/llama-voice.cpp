#include "llama_voice/silero_vad.hpp"
#include "llama_voice/wav_io.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

int main(int argc, char ** argv) {
    std::string model_path = "models/silero-vad-v5.gguf";
    std::string wav_path;
    std::string ref_probs_path;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--wav" && i + 1 < argc) wav_path = argv[++i];
        else if (a == "--ref-probs" && i + 1 < argc) ref_probs_path = argv[++i];
    }

    if (!fs::exists(model_path)) {
        std::printf("[SKIP] Silero VAD v5 GGUF not found at %s\n", model_path.c_str());
        return 0;
    }

    llama_voice::SileroVadModel vad;
    std::string err;
    if (!vad.load(model_path, &err)) {
        std::fprintf(stderr, "FAIL: SileroVadModel::load: %s\n", err.c_str());
        return 1;
    }

    // 1. Silence & white noise rejection + speed benchmark (100 chunks = 3.2 s)
    {
        auto st = vad.make_state();
        std::vector<float> silence(512 * 20, 0.0f);
        auto ps = vad.process_stream(silence, st);
        float max_sil = 0.0f;
        for (float p : ps) max_sil = std::max(max_sil, p);

        st.reset();
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-0.08f, 0.08f);
        std::vector<float> noise(512 * 100);
        for (float & v : noise) v = dist(rng);

        const auto t0 = std::chrono::steady_clock::now();
        auto pn = vad.process_stream(noise, st);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        float max_noise = 0.0f;
        for (float p : pn) max_noise = std::max(max_noise, p);
        std::printf("[SileroVAD] silence_max=%.5f noise_max=%.5f | 100 chunks (3.20s) in %.2f ms (%.3f ms/chunk, %.0fx RT)\n",
                    max_sil, max_noise, ms, ms / 100.0, 3200.0 / (ms + 1e-6));
        if (max_sil > 0.10f || max_noise > 0.50f) {
            std::fprintf(stderr, "FAIL: unexpected high speech prob on silence/noise\n");
            return 1;
        }
    }

    // 2. Optional exact ORT reference parity check
    if (!wav_path.empty() && !ref_probs_path.empty()) {
        std::vector<float> audio;
        uint32_t sr = 0;
        if (!llama_voice::io::read_wav_file(wav_path, audio, sr) || sr != 16000) {
            std::fprintf(stderr, "FAIL: could not read 16 kHz WAV %s\n", wav_path.c_str());
            return 1;
        }
        std::ifstream rf(ref_probs_path, std::ios::binary | std::ios::ate);
        const auto sz = rf.tellg();
        rf.seekg(0);
        std::vector<float> ref(static_cast<size_t>(sz) / sizeof(float));
        rf.read(reinterpret_cast<char *>(ref.data()), sz);

        auto st = vad.make_state();
        auto got = vad.process_stream(audio, st);
        if (got.size() != ref.size()) {
            std::fprintf(stderr, "FAIL: chunk count mismatch (%zu vs %zu)\n", got.size(), ref.size());
            return 1;
        }
        float max_err = 0.0f, mean_err = 0.0f, max_p = 0.0f;
        for (size_t i = 0; i < got.size(); ++i) {
            const float e = std::fabs(got[i] - ref[i]);
            max_err = std::max(max_err, e);
            mean_err += e;
            max_p = std::max(max_p, got[i]);
        }
        mean_err /= std::max<size_t>(1, got.size());
        std::printf("[SileroVAD ORT PARITY] chunks=%zu speech_peak=%.5f max_abs_err=%.7f mean_abs_err=%.7f\n",
                    got.size(), max_p, max_err, mean_err);
        if (max_err > 1e-4f || max_p < 0.85f) {
            std::fprintf(stderr, "FAIL: Silero VAD ORT parity failed\n");
            return 1;
        }
    }

    std::printf("[PASS] test_silero_vad ALL PASSED\n");
    return 0;
}
