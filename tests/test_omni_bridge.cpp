#include "llama_voice/omni_bridge.hpp"
#include "llama_voice/wav_io.hpp"

#include <sys/resource.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace {

double cosine_sim(const float * a, const float * b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na * nb) + 1e-18);
}

double peak_rss_mb() {
    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return static_cast<double>(ru.ru_maxrss) / 1024.0;
}

} // namespace

int main(int argc, char ** argv) {
    const char * env_omni = std::getenv("LLAMA_VOICE_OMNI_MODEL");
    const std::string mmproj =
        (argc > 1) ? argv[1] : (env_omni ? env_omni : "models/mmproj-LFM3-Omni-2B-Q8_0.gguf");
    const std::string wav_path =
        (argc > 2) ? argv[2] : "data/golden/native_studio_12step_short.wav";

    if (!std::filesystem::exists(mmproj) || !std::filesystem::exists(wav_path)) {
        std::printf("SKIP: test_omni_bridge (optional model/wav not present: %s)\n", mmproj.c_str());
        return EXIT_SUCCESS;
    }

    std::vector<float> samples;
    uint32_t sample_rate = 0;
    std::string err;
    if (!llama_voice::io::read_wav_file(wav_path, samples, sample_rate)) {
        std::fprintf(stderr, "FAIL: read_wav_file(%s)\n", wav_path.c_str());
        return EXIT_FAILURE;
    }

    // 1. Run on Vulkan0
    llama_voice::OmniAudioEncoder vk_enc;
    llama_voice::OmniLoadOptions vk_opts;
    vk_opts.use_vulkan = true;
    if (!vk_enc.load(mmproj, vk_opts, &err)) {
        std::fprintf(stderr, "FAIL: vk_enc.load: %s\n", err.c_str());
        return EXIT_FAILURE;
    }
    // Warmup + timed run
    (void) vk_enc.encode(samples, sample_rate);
    auto r_vk = vk_enc.encode(samples, sample_rate);
    std::printf("[Vulkan0] audio=%.2fs -> mel=%d frames -> [%d x %d] emb | mel=%.2fms enc=%.2fms TOTAL=%.2fms (%.1fx RT, peak_rss=%.1fMB)\n",
                r_vk.audio_s, r_vk.n_mel_frames, r_vk.n_tokens, r_vk.proj_dim,
                r_vk.mel_ms, r_vk.encode_ms, r_vk.total_ms,
                r_vk.audio_s / (r_vk.total_ms / 1000.0), peak_rss_mb());

    // Verify finite & non-zero embeddings
    double rms = 0.0;
    for (float x : r_vk.embeddings) {
        if (!std::isfinite(x)) {
            std::fprintf(stderr, "FAIL: non-finite value in Vulkan0 embeddings\n");
            return EXIT_FAILURE;
        }
        rms += static_cast<double>(x) * x;
    }
    rms = std::sqrt(rms / std::max<size_t>(1, r_vk.embeddings.size()));
    if (r_vk.n_tokens <= 0 || r_vk.proj_dim != 2048 || rms < 1e-3) {
        std::fprintf(stderr, "FAIL: bad Vulkan0 embedding shape/rms (%d x %d, rms=%.6f)\n",
                     r_vk.n_tokens, r_vk.proj_dim, rms);
        return EXIT_FAILURE;
    }

    // 2. Run on CPU and verify Vulkan0 vs CPU numerical parity!
    vk_enc.unload();
    llama_voice::OmniAudioEncoder cpu_enc;
    llama_voice::OmniLoadOptions cpu_opts;
    cpu_opts.use_vulkan = false;
    cpu_opts.cpu_threads = 8;
    if (!cpu_enc.load(mmproj, cpu_opts, &err)) {
        std::fprintf(stderr, "FAIL: cpu_enc.load: %s\n", err.c_str());
        return EXIT_FAILURE;
    }
    auto r_cpu = cpu_enc.encode(samples, sample_rate);
    std::printf("[CPU    ] audio=%.2fs -> mel=%d frames -> [%d x %d] emb | mel=%.2fms enc=%.2fms TOTAL=%.2fms (%.1fx RT)\n",
                r_cpu.audio_s, r_cpu.n_mel_frames, r_cpu.n_tokens, r_cpu.proj_dim,
                r_cpu.mel_ms, r_cpu.encode_ms, r_cpu.total_ms,
                r_cpu.audio_s / (r_cpu.total_ms / 1000.0));

    if (r_vk.embeddings.size() != r_cpu.embeddings.size()) {
        std::fprintf(stderr, "FAIL: Vulkan0 vs CPU embedding size mismatch\n");
        return EXIT_FAILURE;
    }
    const double cos = cosine_sim(r_vk.embeddings.data(), r_cpu.embeddings.data(), r_vk.embeddings.size());
    std::printf("  Vulkan0 vs CPU parity: cos=%.6f  rms=%.4f\n", cos, rms);
    if (cos < 0.9990) {
        std::fprintf(stderr, "FAIL: Vulkan0 vs CPU cos %.6f < 0.9990\n", cos);
        return EXIT_FAILURE;
    }

    std::printf("PASS: test_omni_bridge (LFM3-Omni audio encoder, selective 117 MiB load, cos=%.6f)\n", cos);
    return EXIT_SUCCESS;
}
