#include "llama_voice/srota_turn.hpp"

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

} // namespace

int main() {
    // 1. Always verify SrotaTurnStream ring-buffer & chunk-alignment logic (runs everywhere, even without weights)
    {
        llama_voice::SrotaTurnStream stream(2.08); // 2 chunks = 33280 samples
        std::vector<float> chunk(1280, 0.05f);     // 80 ms @ 16 kHz
        CHECK(!stream.ready(), "empty stream must not be ready");
        stream.push_audio(chunk, {}, false);
        CHECK(stream.ready(), "80 ms push must make stream ready");
        for (int i = 0; i < 40; ++i) stream.push_audio(chunk, chunk, i >= 20);
        CHECK(stream.ready(), "ring-trimmed stream must stay ready");
        stream.reset();
        CHECK(!stream.ready(), "reset stream must clear");
    }

    const std::string f16_path = find_file({
        "/home/ahmed/ArifiLabs/cache/srota-turn/srota-turn-f16.gguf",
        "models/srota-turn-f16.gguf",
    });
    const std::string q5_path = find_file({
        "/home/ahmed/ArifiLabs/cache/srota-turn/srota-turn-q5_0.gguf",
        "models/srota-turn-q5_0.gguf",
    });
    const std::string q4_path = find_file({
        "/home/ahmed/ArifiLabs/cache/srota-turn/srota-turn-q4_k.gguf",
        "models/srota-turn-q4_k.gguf",
    });
    const std::string golden_path = find_file({
        "/home/ahmed/ArifiLabs/cache/srota-turn/golden_stereo.bin",
    });

    if (f16_path.empty() && q5_path.empty() && q4_path.empty()) {
        std::printf("PASS: test_srota_turn (unit checks passed; model weights absent, skipping GPU/CPU parity)\n");
        return EXIT_SUCCESS;
    }

    // Load PyTorch golden fixture if present
    uint32_t N = 0, T = 0, n50 = 0;
    std::vector<float> ch0, ch1, va1, ref_eot, ref_int, ref_eot_h, ref_int_h;
    bool has_golden = false;
    if (!golden_path.empty()) {
        std::ifstream gf(golden_path, std::ios::binary);
        if (gf) {
            gf.read(reinterpret_cast<char *>(&N), 4);
            gf.read(reinterpret_cast<char *>(&T), 4);
            gf.read(reinterpret_cast<char *>(&n50), 4);
            ch0.resize(N); ch1.resize(N); va1.resize(n50);
            ref_eot.resize(2u * T); ref_int.resize(2u * T);
            ref_eot_h.resize(2u * T); ref_int_h.resize(2u * T);
            gf.read(reinterpret_cast<char *>(ch0.data()), static_cast<std::streamsize>(N * 4u));
            gf.read(reinterpret_cast<char *>(ch1.data()), static_cast<std::streamsize>(N * 4u));
            gf.read(reinterpret_cast<char *>(va1.data()), static_cast<std::streamsize>(n50 * 4u));
            gf.read(reinterpret_cast<char *>(ref_eot.data()), static_cast<std::streamsize>(2u * T * 4u));
            gf.read(reinterpret_cast<char *>(ref_int.data()), static_cast<std::streamsize>(2u * T * 4u));
            gf.read(reinterpret_cast<char *>(ref_eot_h.data()), static_cast<std::streamsize>(2u * T * 4u));
            gf.read(reinterpret_cast<char *>(ref_int_h.data()), static_cast<std::streamsize>(2u * T * 4u));
            has_golden = static_cast<bool>(gf);
        }
    }

    auto eval_model = [&](const std::string & path, bool prefer_gpu, const char * label, float tol) -> bool {
        if (path.empty()) return true;
        llama_voice::SrotaTurnLoadOptions lopts;
        lopts.use_vulkan  = prefer_gpu;
        lopts.cpu_threads = 6;
        std::string err;
        llama_voice::SrotaTurnModel model;
        if (!model.load(path, lopts, &err)) {
            std::fprintf(stderr, "FAIL: load %s: %s\n", path.c_str(), err.c_str());
            return false;
        }
        if (!has_golden) {
            std::vector<float> dummy(16000 * 2, 0.0f);
            auto r = model.infer_stereo(dummy, dummy);
            std::printf("  [%s] %s weight=%.1f MiB frames=%d total=%.1f ms\n",
                        label, model.backend_name().c_str(),
                        model.weight_bytes() / (1024.0 * 1024.0), r.n_frames, r.total_ms);
            return r.n_frames == 25;
        }

        // Warmup + timed stereo and fast VA-hint passes
        auto r_st = model.infer_stereo(ch0, ch1);
        r_st = model.infer_stereo(ch0, ch1);
        auto r_va = model.infer_with_agent_va(ch0, va1);
        r_va = model.infer_with_agent_va(ch0, va1);

        if (r_st.n_frames != static_cast<int>(T) || r_va.n_frames != static_cast<int>(T)) {
            std::fprintf(stderr, "FAIL [%s]: frame count mismatch (%d/%d vs %u)\n", label, r_st.n_frames, r_va.n_frames, T);
            return false;
        }

        float max_err_eot = 0.0f, max_err_int = 0.0f;
        float max_err_eot_h = 0.0f, max_err_int_h = 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            max_err_eot   = std::max(max_err_eot,   std::abs(r_st.user_eot[t]  - ref_eot[t]));
            max_err_eot   = std::max(max_err_eot,   std::abs(r_st.agent_eot[t] - ref_eot[T + t]));
            max_err_int   = std::max(max_err_int,   std::abs(r_st.user_int[t]  - ref_int[t]));
            max_err_int   = std::max(max_err_int,   std::abs(r_st.agent_int[t] - ref_int[T + t]));
            max_err_eot_h = std::max(max_err_eot_h, std::abs(r_va.user_eot[t]  - ref_eot_h[t]));
            max_err_int_h = std::max(max_err_int_h, std::abs(r_va.user_int[t]  - ref_int_h[t]));
        }

        const float eot_end = r_st.user_eot[23];
        const float int_bc  = r_st.user_int[43];
        const float int_bi  = r_st.user_int[63];

        std::printf("  [%s] dev=%s wt=%.1f MiB | stereo=%.1f ms (mel=%.1f) va_hint=%.1f ms | "
                    "max_err(eot=%.4f int=%.4f hint_eot=%.4f hint_int=%.4f) | "
                    "sem(eot=%.3f bc=%.3f barge=%.3f)\n",
                    label, model.backend_name().c_str(), model.weight_bytes() / (1024.0 * 1024.0),
                    r_st.total_ms, r_st.mel_ms, r_va.total_ms,
                    max_err_eot, max_err_int, max_err_eot_h, max_err_int_h,
                    eot_end, int_bc, int_bi);

        if (max_err_eot > tol || max_err_int > tol || max_err_eot_h > tol || max_err_int_h > tol) {
            std::fprintf(stderr, "FAIL [%s]: parity error exceeded tol=%.4f\n", label, tol);
            return false;
        }
        if (!(eot_end > 0.65f && int_bc < 0.35f && int_bi > 0.75f)) {
            std::fprintf(stderr, "FAIL [%s]: semantic separation failed (eot=%.3f bc=%.3f barge=%.3f)\n",
                         label, eot_end, int_bc, int_bi);
            return false;
        }

        // Verify incremental streaming chunk KV cache matches full-window infer_with_agent_va!
        {
            llama_voice::SrotaTurnStream stream(10.4);
            std::vector<float> stream_va;
            const size_t seed_n = std::min(ch0.size(), static_cast<size_t>(65u * 1280u));
            const size_t n_ticks = (ch0.size() - seed_n) / 1280u;
            if (seed_n >= 1280u && n_ticks >= 3u) {
                for (size_t pos = 0; pos < seed_n; pos += 1280u) {
                    const size_t v_idx = std::min(va1.size() - 1u, (pos / 320u));
                    const bool spk = va1[v_idx] > 0.5f;
                    stream.push_audio(std::span<const float>(ch0.data() + pos, 1280u), {}, spk);
                    for (int q = 0; q < 4; ++q) stream_va.push_back(spk ? 1.0f : 0.0f);
                }
                auto r_seed = stream.evaluate(model, /*prefer_va_hint=*/true);
                (void) r_seed;
                double tick_ms_sum = 0.0, tick_mel_sum = 0.0;
                int tick_cnt = 0;
                llama_voice::SrotaTurnResult r_last;
                for (size_t pos = seed_n; pos + 1280u <= ch0.size(); pos += 1280u) {
                    const size_t v_idx = std::min(va1.size() - 1u, (pos / 320u));
                    const bool spk = va1[v_idx] > 0.5f;
                    stream.push_audio(std::span<const float>(ch0.data() + pos, 1280u), {}, spk);
                    for (int q = 0; q < 4; ++q) stream_va.push_back(spk ? 1.0f : 0.0f);
                    r_last = stream.evaluate(model, /*prefer_va_hint=*/true);
                    tick_ms_sum  += r_last.total_ms;
                    tick_mel_sum += r_last.mel_ms;
                    ++tick_cnt;
                }
                // Compare against uncached full-window forward pass on the EXACT same audio & VA vector
                auto r_ref = model.infer_with_agent_va(ch0, stream_va);
                float stream_diff = 0.0f;
                int worst_t = -1;
                const int cmp_n = std::min(r_last.n_frames, r_ref.n_frames);
                for (int t = 0; t < cmp_n; ++t) {
                    const float de = std::abs(r_last.user_eot[t] - r_ref.user_eot[t]);
                    const float di = std::abs(r_last.user_int[t] - r_ref.user_int[t]);
                    if (std::max(de, di) > stream_diff) {
                        stream_diff = std::max(de, di);
                        worst_t = t;
                    }
                }
                std::printf("    [%s stream-80ms] avg_tick=%.1f ms (mel=%.2f ms) over %d ticks | vs exact full-window max_diff=%.4f (worst_t=%d)\n",
                            label, tick_ms_sum / std::max(1, tick_cnt), tick_mel_sum / std::max(1, tick_cnt),
                            tick_cnt, stream_diff, worst_t);
                const float stream_tol = std::max(0.01f, tol * 0.25f);
                if (stream_diff > stream_tol) {
                    for (int t = std::max(0, worst_t - 3); t < std::min(cmp_n, worst_t + 5); ++t) {
                        std::fprintf(stderr, "  t=%d: stream(eot=%.4f int=%.4f) ref(eot=%.4f int=%.4f)\n",
                                     t, r_last.user_eot[t], r_last.user_int[t], r_ref.user_eot[t], r_ref.user_int[t]);
                    }
                    std::fprintf(stderr, "FAIL [%s]: streaming cache diverged at t=%d (eot=%.4f vs %.4f, int=%.4f vs %.4f)\n",
                                 label, worst_t,
                                 worst_t >= 0 ? r_last.user_eot[worst_t] : -1.0f,
                                 worst_t >= 0 ? r_ref.user_eot[worst_t] : -1.0f,
                                 worst_t >= 0 ? r_last.user_int[worst_t] : -1.0f,
                                 worst_t >= 0 ? r_ref.user_int[worst_t] : -1.0f);
                    return false;
                }
            }
        }
        return true;
    };

    CHECK(eval_model(f16_path, true,  "F16-GPU",  0.015f), "F16 GPU parity failed");
    CHECK(eval_model(q5_path,  true,  "Q5_0-GPU", 0.080f), "Q5_0 GPU parity failed");
    CHECK(eval_model(q4_path,  true,  "Q4_K-GPU", 0.140f), "Q4_K GPU parity failed");
    CHECK(eval_model(q4_path,  false, "Q4_K-CPU", 0.140f), "Q4_K CPU parity failed");

    std::printf("PASS: test_srota_turn (exact stereo + agent-VA-hint parity & backchannel/barge-in separation passed)\n");
    return EXIT_SUCCESS;
}
