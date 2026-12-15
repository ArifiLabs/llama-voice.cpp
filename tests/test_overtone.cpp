#include "llama_voice/overtone.hpp"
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
        if (!p.empty() && std::filesystem::is_regular_file(p)) return p;
    }
    return {};
}

std::string env_or_empty(const char * key) {
    const char * v = std::getenv(key);
    return v ? std::string(v) : std::string();
}

double pearson_corr(const std::vector<float> & a, const std::vector<float> & b) {
    const size_t n = std::min(a.size(), b.size());
    double sa = 0.0, sb = 0.0, saa = 0.0, sbb = 0.0, sab = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sa += a[i];
        sb += b[i];
        saa += static_cast<double>(a[i]) * a[i];
        sbb += static_cast<double>(b[i]) * b[i];
        sab += static_cast<double>(a[i]) * b[i];
    }
    const double dn  = static_cast<double>(n);
    const double num = sab - sa * sb / dn;
    const double den = std::sqrt(std::max(1e-18, (saa - sa * sa / dn) * (sbb - sb * sb / dn)));
    return num / den;
}

double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    const size_t n = std::min(a.size(), b.size());
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        m = std::max(m, std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return m;
}

struct GoldenFixture {
    uint32_t N = 0;
    uint32_t T = 0;
    std::vector<float> in_l;
    std::vector<float> in_r;
    std::vector<float> eps;
    std::vector<float> ref_l;
    std::vector<float> ref_r;

    bool load(const std::string & path) {
        if (path.empty()) return false;
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        f.read(reinterpret_cast<char *>(&N), 4);
        f.read(reinterpret_cast<char *>(&T), 4);
        if (!f || N == 0 || T == 0) return false;
        in_l.resize(N);
        in_r.resize(N);
        eps.resize(static_cast<size_t>(4) * 1024 * T);
        ref_l.resize(N);
        ref_r.resize(N);
        f.read(reinterpret_cast<char *>(in_l.data()), static_cast<std::streamsize>(N * sizeof(float)));
        f.read(reinterpret_cast<char *>(in_r.data()), static_cast<std::streamsize>(N * sizeof(float)));
        f.read(reinterpret_cast<char *>(eps.data()), static_cast<std::streamsize>(eps.size() * sizeof(float)));
        f.read(reinterpret_cast<char *>(ref_l.data()), static_cast<std::streamsize>(N * sizeof(float)));
        f.read(reinterpret_cast<char *>(ref_r.data()), static_cast<std::streamsize>(N * sizeof(float)));
        return static_cast<bool>(f);
    }
};

} // namespace

int main() {
    const std::string cache_dir = env_or_empty("LLAMA_VOICE_OVERTONE_DIR");
    const std::string models_env = env_or_empty("LLAMA_VOICE_MODELS_DIR");
    const std::string mdir = models_env.empty() ? "models" : models_env;
    auto cand = [&](const std::string & fname) {
        std::vector<std::string> v;
        if (!cache_dir.empty()) v.push_back(cache_dir + "/" + fname);
        v.push_back(mdir + "/" + fname);
        v.push_back(mdir + "/test-fixtures/overtone/" + fname);
        return v;
    };

    const std::string f16_path   = find_file(cand("overtone-base-f16.gguf"));
    const std::string q8_path    = find_file(cand("overtone-base-q8_0.gguf"));
    const std::string small_path = find_file(cand("overtone-small-f16.gguf"));
    const std::string gold_base  = find_file(cand("golden_base_48k.bin"));
    const std::string gold_small = find_file(cand("golden_small_48k.bin"));

    if (f16_path.empty() && q8_path.empty() && small_path.empty()) {
        std::printf("PASS: test_overtone (weights absent, skipping GPU/CPU parity)\n");
        return EXIT_SUCCESS;
    }

    GoldenFixture gf_base, gf_small;
    const bool has_gold_base  = gf_base.load(gold_base);
    const bool has_gold_small = gf_small.load(gold_small);

    auto run_eval = [&](const std::string & path, const GoldenFixture & gf, bool has_gold,
                        bool gpu, const char * label, double min_corr) -> bool {
        if (path.empty()) return true;
        llama_voice::OvertoneLoadOptions lopts;
        lopts.use_vulkan  = gpu;
        lopts.cpu_threads = 6;
        std::string err;
        llama_voice::OvertoneModel model;
        if (!model.load(path, lopts, &err)) {
            std::fprintf(stderr, "FAIL [%s]: load %s: %s\n", label, path.c_str(), err.c_str());
            return false;
        }
        if (has_gold) {
            // Warmup + timed exact-eps parity pass
            auto r0 = model.enhance_stereo_with_eps(gf.in_l, gf.in_r, gf.eps, 2, false);
            auto r1 = model.enhance_stereo_with_eps(gf.in_l, gf.in_r, gf.eps, 2, false);
            if (r1.left_48k.size() != gf.N || r1.right_48k.size() != gf.N) {
                std::fprintf(stderr, "FAIL [%s]: output len mismatch\n", label);
                return false;
            }
            const double cl = pearson_corr(r1.left_48k, gf.ref_l);
            const double cr = pearson_corr(r1.right_48k, gf.ref_r);
            const double dl = max_abs_diff(r1.left_48k, gf.ref_l);
            std::printf("  [%s] dev=%s wt=%.1f MiB | %.2fs 48kHz stereo: total=%.1f ms (stft=%.1f nn=%.1f istft=%.1f, %.2fx RT) | "
                        "corr(L=%.6f R=%.6f) max_diff=%.5f\n",
                        label, model.backend_name().c_str(), model.weight_bytes() / (1024.0 * 1024.0),
                        static_cast<double>(gf.N) / 48000.0,
                        r1.total_ms, r1.stft_ms, r1.neural_ms, r1.istft_ms, r1.rtf, cl, cr, dl);
            if (cl < min_corr || cr < min_corr) {
                std::fprintf(stderr, "FAIL [%s]: corr %.6f / %.6f < %.6f\n", label, cl, cr, min_corr);
                return false;
            }
        } else {
            std::vector<float> probe(24000, 0.0f);
            for (size_t i = 0; i < probe.size(); ++i) {
                probe[i] = 0.15f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 24000.0f);
            }
            auto r = model.enhance_mono(probe, 24000);
            std::printf("  [%s] dev=%s wt=%.1f MiB | 1.0s mono 24->48kHz: total=%.1f ms (%.2fx RT)\n",
                        label, model.backend_name().c_str(), model.weight_bytes() / (1024.0 * 1024.0),
                        r.total_ms, r.rtf);
            if (r.left_48k.size() != 48000) return false;
        }
        return true;
    };

    CHECK(run_eval(f16_path,   gf_base,  has_gold_base,  true, "Base-F16-GPU",  0.9990), "Base F16 GPU parity failed");
    CHECK(run_eval(q8_path,    gf_base,  has_gold_base,  true, "Base-Q8_0-GPU", 0.9950), "Base Q8_0 GPU parity failed");
    CHECK(run_eval(small_path, gf_small, has_gold_small, true, "Small-F16-GPU", 0.9990), "Small F16 GPU parity failed");

    // Multi-chunk mono + pause_gate + shared GPU scratch shrink-rebind regression check
    const std::string test_model = !q8_path.empty() ? q8_path : f16_path;
    if (!test_model.empty()) {
        std::string bname;
        void * shared_be = llama_voice::create_shared_gpu_backend(true, 0, 4, &bname);
        CHECK(shared_be != nullptr, "create_shared_gpu_backend failed");
        void * old_allocr = llama_voice::create_shared_gpu_allocr(shared_be);
        CHECK(old_allocr != nullptr, "create_shared_gpu_allocr(old) failed");

        llama_voice::OvertoneModel om;
        llama_voice::OvertoneLoadOptions lopts;
        lopts.use_vulkan     = true;
        lopts.shared_backend = shared_be;
        std::string oerr;
        CHECK(om.load(test_model, lopts, &oerr), "shared-backend overtone load failed");
        om.set_shared_allocr(old_allocr);

        // 3.5s 24 kHz mono probe -> forces 2-chunk Hann overlap-add at 48 kHz (168,000 samples)
        std::vector<float> probe(84000, 0.0f);
        for (size_t i = 0; i < probe.size(); ++i) {
            // Active tone on first 2.5s, near-silence pause on last 1.0s
            const float env = (i < 60000) ? 0.18f : 0.0005f;
            probe[i] = env * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 24000.0f);
        }
        llama_voice::OvertoneOptions oopts;
        oopts.steps      = 2;
        oopts.seed       = 42;
        oopts.pause_gate = true;

        auto before = om.enhance_mono(probe, 24000, oopts);
        CHECK(before.left_48k.size() == 168000, "multi-chunk 24->48k output length mismatch");
        CHECK(before.chunks >= 2, "expected >= 2 overlap-add chunks on 3.5s audio");

        void * fresh_allocr = llama_voice::create_shared_gpu_allocr(shared_be);
        CHECK(fresh_allocr != nullptr, "create_shared_gpu_allocr(fresh) failed");
        om.set_shared_allocr(fresh_allocr);
        llama_voice::free_shared_gpu_allocr(old_allocr);

        auto after = om.enhance_mono(probe, 24000, oopts);
        CHECK(after.left_48k.size() == before.left_48k.size(), "post-shrink length mismatch");
        const double sc = pearson_corr(before.left_48k, after.left_48k);
        CHECK(sc > 0.999999, "post-shrink overtone waveform diverged");
        std::printf("  [Multi-Chunk + Shrink-Rebind %s] 3.5s 24->48kHz (%d chunks): %.1f ms (%.2fx RT) | shrink corr=%.6f (PASS)\n",
                    bname.c_str(), after.chunks, after.total_ms, after.rtf, sc);

        om.unload();
        llama_voice::free_shared_gpu_allocr(fresh_allocr);
        llama_voice::free_shared_gpu_backend(shared_be);
    }

    std::printf("PASS: test_overtone (Engine #22 Overtone 48 kHz flow-matching GPU parity + multi-chunk + shrink-rebind passed)\n");
    return EXIT_SUCCESS;
}
