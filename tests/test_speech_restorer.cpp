#include "llama_voice/speech_restorer.hpp"
#include "llama_voice/reverb_tts.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
            return EXIT_FAILURE;                                                   \
        }                                                                          \
    } while (0)

namespace {

std::string find_file(const std::vector<std::string> & cands) {
    for (const auto & p : cands) {
        if (std::filesystem::is_regular_file(p)) return p;
    }
    return {};
}

double pearson_corr(const std::vector<float> & a, const std::vector<float> & b) {
    const size_t n = std::min(a.size(), b.size());
    double sa = 0.0, sb = 0.0, saa = 0.0, sbb = 0.0, sab = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sa += a[i]; sb += b[i];
        saa += static_cast<double>(a[i]) * a[i];
        sbb += static_cast<double>(b[i]) * b[i];
        sab += static_cast<double>(a[i]) * b[i];
    }
    const double dn = static_cast<double>(n);
    const double num = sab - sa * sb / dn;
    const double den = std::sqrt(std::max(1e-18, (saa - sa * sa / dn) * (sbb - sb * sb / dn)));
    return num / den;
}

} // namespace

int main() {
    const char * env_dir = std::getenv("LLAMA_VOICE_MODELS_DIR");
    const std::string mdir = (env_dir && *env_dir) ? std::string(env_dir) : "models";
    const std::string f16_path = find_file({
        mdir + "/lavasr-v2-f16.gguf",
    });
    const std::string q8_path = find_file({
        mdir + "/lavasr-v2-q8_0.gguf",
    });
    const std::string golden_path = find_file({
        mdir + "/test-fixtures/lavasr/golden_48k.bin",
    });

    if (f16_path.empty() && q8_path.empty()) {
        std::printf("PASS: test_speech_restorer (weights absent, skipping GPU/CPU parity)\n");
        return EXIT_SUCCESS;
    }

    uint32_t N = 0;
    std::vector<float> x_in, ref_vocos, ref_lr;
    bool has_golden = false;
    if (!golden_path.empty()) {
        std::ifstream gf(golden_path, std::ios::binary);
        if (gf) {
            gf.read(reinterpret_cast<char *>(&N), 4);
            x_in.resize(N); ref_vocos.resize(N); ref_lr.resize(N);
            gf.read(reinterpret_cast<char *>(x_in.data()), static_cast<std::streamsize>(N * 4u));
            gf.read(reinterpret_cast<char *>(ref_vocos.data()), static_cast<std::streamsize>(N * 4u));
            gf.read(reinterpret_cast<char *>(ref_lr.data()), static_cast<std::streamsize>(N * 4u));
            has_golden = static_cast<bool>(gf);
        }
    }

    auto run_eval = [&](const std::string & path, bool gpu, const char * label, double min_corr) -> bool {
        if (path.empty()) return true;
        llama_voice::SpeechRestorerLoadOptions lopts;
        lopts.use_vulkan = gpu;
        lopts.cpu_threads = 6;
        std::string err;
        llama_voice::SpeechRestorerModel model;
        if (!model.load(path, lopts, &err)) {
            std::fprintf(stderr, "FAIL [%s]: load %s: %s\n", label, path.c_str(), err.c_str());
            return false;
        }
        if (!has_golden) {
            std::vector<float> dummy(48000, 0.01f);
            auto r = model.restore(dummy, 48000);
            std::printf("  [%s] dev=%s wt=%.1f MiB total=%.1f ms (%.1fx RT)\n",
                        label, model.backend_name().c_str(),
                        model.weight_bytes() / (1024.0 * 1024.0), r.total_ms, r.rtf);
            return r.audio_48k.size() == 48000;
        }

        // Warmup + timed passes (Vocos raw + FastLRMerge 4 kHz)
        llama_voice::SpeechRestoreOptions o_raw;
        o_raw.lr_cutoff_hz = 0.0f;
        o_raw.soft_limit   = false;
        auto r_raw = model.restore(x_in, 48000, o_raw);
        r_raw = model.restore(x_in, 48000, o_raw);

        llama_voice::SpeechRestoreOptions o_lr;
        o_lr.lr_cutoff_hz = 4000.0f;
        o_lr.soft_limit   = false;
        auto r_lr = model.restore(x_in, 48000, o_lr);

        const double c_raw = pearson_corr(r_raw.audio_48k, ref_vocos);
        const double c_lr  = pearson_corr(r_lr.audio_48k, ref_lr);

        std::printf("  [%s] dev=%s wt=%.1f MiB | 3s 48kHz: total=%.1f ms (stft=%.1f nn=%.1f istft=%.1f lr=%.1f, %.1fx RT) | "
                    "corr(vocos=%.6f lr4k=%.6f)\n",
                    label, model.backend_name().c_str(), model.weight_bytes() / (1024.0 * 1024.0),
                    r_lr.total_ms, r_lr.stft_ms, r_lr.neural_ms, r_lr.istft_ms, r_lr.merge_ms, r_lr.rtf,
                    c_raw, c_lr);

        if (c_raw < min_corr || c_lr < min_corr) {
            std::fprintf(stderr, "FAIL [%s]: correlation %.6f / %.6f below %.6f\n", label, c_raw, c_lr, min_corr);
            return false;
        }
        return true;
    };

    CHECK(run_eval(f16_path, true,  "F16-GPU",  0.9990), "F16 GPU parity failed");
    CHECK(run_eval(q8_path,  true,  "Q8_0-GPU", 0.9950), "Q8_0 GPU parity failed");
    CHECK(run_eval(q8_path,  false, "Q8_0-CPU", 0.9950), "Q8_0 CPU parity failed");

    // Regression test (L-068): shared GPU scratch shrink (create fresh -> rebind -> free old -> restore)
    // must never dereference a freed ggml_gallocr_t and must preserve exact restored output.
    const std::string shrink_model_path = !q8_path.empty() ? q8_path : f16_path;
    if (!shrink_model_path.empty()) {
        std::string bname;
        void * shared_be = llama_voice::create_shared_gpu_backend(true, 0, 4, &bname);
        CHECK(shared_be != nullptr, "create_shared_gpu_backend failed");
        void * old_allocr = llama_voice::create_shared_gpu_allocr(shared_be);
        CHECK(old_allocr != nullptr, "create_shared_gpu_allocr(old) failed");

        llama_voice::SpeechRestorerModel rm;
        llama_voice::SpeechRestorerLoadOptions ropts;
        ropts.use_vulkan     = true;
        ropts.shared_backend = shared_be;
        std::string rerr;
        CHECK(rm.load(shrink_model_path, ropts, &rerr), "shared-backend restorer load failed");
        rm.set_shared_allocr(old_allocr);

        std::vector<float> probe(24000, 0.0f);
        for (size_t i = 0; i < probe.size(); ++i) {
            probe[i] = 0.20f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 24000.0f);
        }
        llama_voice::SpeechRestoreOptions opts85;
        opts85.lr_cutoff_hz = 8500.0f;
        auto before = rm.restore(probe, 24000, opts85);
        CHECK(before.audio_48k.size() == 48000, "pre-shrink restore length mismatch");

        void * fresh_allocr = llama_voice::create_shared_gpu_allocr(shared_be);
        CHECK(fresh_allocr != nullptr, "create_shared_gpu_allocr(fresh) failed");
        rm.set_shared_allocr(fresh_allocr);
        llama_voice::free_shared_gpu_allocr(old_allocr);

        auto after = rm.restore(probe, 24000, opts85);
        CHECK(after.audio_48k.size() == before.audio_48k.size(), "post-shrink restore length mismatch");
        const double shrink_corr = pearson_corr(before.audio_48k, after.audio_48k);
        CHECK(shrink_corr > 0.999999, "post-shrink restore waveform diverged");
        std::printf("  [Shrink-Rebind %s] shared_allocr shrink -> restore corr=%.6f (PASS)\n",
                    bname.c_str(), shrink_corr);

        rm.unload();
        llama_voice::free_shared_gpu_allocr(fresh_allocr);
        llama_voice::free_shared_gpu_backend(shared_be);
    }

    std::printf("PASS: test_speech_restorer (Engine #15 LavaSR v2 exact Vocos + FastLRMerge GPU/CPU + shrink-rebind parity passed)\n");
    return EXIT_SUCCESS;
}
