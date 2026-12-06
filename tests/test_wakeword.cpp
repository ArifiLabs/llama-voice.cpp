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
    }

    std::printf("PASS: test_wakeword\n");
    return EXIT_SUCCESS;
}
