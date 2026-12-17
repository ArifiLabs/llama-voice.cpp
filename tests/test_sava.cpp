#include "llama_voice/sava.hpp"
#include "llama_voice/wav_io.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    } else {
        std::printf("PASS: %s\n", msg);
    }
}

void test_segmenter_policy() {
    llama_voice::SavaPolicy pol;
    llama_voice::SavaTurnSegmenter seg(pol, 3);

    // First 3 frames have judged_frame < 0 and must be skipped
    for (int i = 0; i < 3; ++i) {
        llama_voice::SavaFrameOut fr;
        fr.frame_index  = i;
        fr.judged_frame = i - 3;
        fr.speech       = 0.99f;
        llama_voice::SavaTurn t;
        check(!seg.feed(fr, t), "segmenter ignores lookahead warmup frames");
    }

    // Feed 30 silent frames, then 6 confident speech frames (240 ms >= 200 ms confident min), then 1 turn=0.95 silent frame
    llama_voice::SavaTurn closed;
    bool got = false;
    for (int f = 3; f < 33; ++f) {
        llama_voice::SavaFrameOut fr;
        fr.frame_index  = f;
        fr.judged_frame = f - 3;
        fr.speech       = 0.02f;
        fr.turn         = 0.10f;
        got = got || seg.feed(fr, closed);
    }
    check(!got && !seg.is_open(), "segmenter stays closed on silence");

    for (int f = 33; f < 39; ++f) {
        llama_voice::SavaFrameOut fr;
        fr.frame_index  = f;
        fr.judged_frame = f - 3;
        fr.speech       = 0.95f;
        fr.turn         = 0.05f;
        got = got || seg.feed(fr, closed);
    }
    check(!got && seg.is_open(), "segmenter opens on confident speech");

    // First non-speech frame with turn=0.95 closes immediately with reason="turn"
    {
        llama_voice::SavaFrameOut fr;
        fr.frame_index  = 39;
        fr.judged_frame = 36;
        fr.speech       = 0.10f;
        fr.turn         = 0.95f;
        got = seg.feed(fr, closed);
    }
    check(got && closed.reason == "turn" && closed.kept && closed.start_frame == 10 && closed.end_frame == 40 && closed.speech_ms == 240,
          "segmenter closes on turn=0.95 with 800 ms pre-roll and keeps 240 ms confident speech");

    // Short low-confidence blip (120 ms at 0.6) should close on silence timeout with kept=false
    seg.reset();
    for (int f = 3; f < 6; ++f) {
        llama_voice::SavaFrameOut fr;
        fr.frame_index  = f;
        fr.judged_frame = f - 3;
        fr.speech       = 0.60f;
        fr.turn         = 0.10f;
        (void) seg.feed(fr, closed);
    }
    got = false;
    for (int f = 6; f < 60 && !got; ++f) {
        llama_voice::SavaFrameOut fr;
        fr.frame_index  = f;
        fr.judged_frame = f - 3;
        fr.speech       = 0.01f;
        fr.turn         = 0.10f;
        got = seg.feed(fr, closed);
    }
    check(got && closed.reason == "silence" && !closed.kept,
          "segmenter drops short low-confidence blip on max_silence_ms");
}

std::string find_sava_model() {
    if (const char * env = std::getenv("LLAMA_VOICE_SAVA_MODEL")) {
        if (*env && std::filesystem::exists(env)) return env;
    }
    const char * cands[] = {
        "models/sava-q8_0.gguf",
        "models/sava-f16.gguf",
    };
    for (const char * p : cands) {
        if (std::filesystem::exists(p)) return p;
    }
    if (const char * dir = std::getenv("LLAMA_VOICE_MODELS_DIR")) {
        if (*dir) {
            std::string p = std::string(dir) + "/sava-q8_0.gguf";
            if (std::filesystem::exists(p)) return p;
        }
    }
    return {};
}

} // namespace

int main(int argc, char ** argv) {
    // Optional parity dump mode: test_sava <model.gguf> <wav_path>
    if (argc >= 3) {
        llama_voice::SavaModel m;
        if (!m.load(argv[1])) {
            std::fprintf(stderr, "Failed to load SAVA model: %s\n", argv[1]);
            return 1;
        }
        std::vector<float> pcm;
        uint32_t sr = 0;
        if (!llama_voice::io::read_wav_file(argv[2], pcm, sr)) {
            std::fprintf(stderr, "Failed to load WAV: %s\n", argv[2]);
            return 1;
        }
        if (sr != 16000 && !pcm.empty()) {
            const size_t n_out = static_cast<size_t>(std::llround(static_cast<double>(pcm.size()) * 16000.0 / static_cast<double>(sr)));
            std::vector<float> rs(n_out);
            for (size_t i = 0; i < n_out; ++i) {
                const double pos = (n_out > 1) ? static_cast<double>(i) * static_cast<double>(pcm.size() - 1) / static_cast<double>(n_out - 1) : 0.0;
                const size_t i0 = static_cast<size_t>(pos);
                const size_t i1 = std::min(i0 + 1, pcm.size() - 1);
                const float f = static_cast<float>(pos - static_cast<double>(i0));
                rs[i] = pcm[i0] * (1.0f - f) + pcm[i1] * f;
            }
            pcm = std::move(rs);
        }
        // Stream exactly like Python Session.push + flush
        auto st = m.create_state();
        std::vector<llama_voice::SavaFrameOut> all;
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < pcm.size(); i += 640) {
            const size_t n = std::min<size_t>(640, pcm.size() - i);
            auto f = m.push_samples(pcm.data() + i, n, st);
            all.insert(all.end(), f.begin(), f.end());
        }
        auto fl = m.flush(st);
        all.insert(all.end(), fl.begin(), fl.end());
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        std::printf("META backend=%s weight_mib=%.2f samples=%zu frames=%zu ms=%.2f ms_per_frame=%.3f rtf=%.1f\n",
                    m.backend_name().c_str(),
                    static_cast<double>(m.weight_bytes()) / (1024.0 * 1024.0),
                    pcm.size(), all.size(), ms,
                    all.empty() ? 0.0 : ms / static_cast<double>(all.size()),
                    ms > 0.0 ? (static_cast<double>(pcm.size()) / 16000.0) / (ms * 1e-3) : 0.0);
        for (const auto & fr : all) {
            std::printf("FRAME %lld %.6f %.6f %.6f %.6f %.6f %.6f\n",
                        static_cast<long long>(fr.frame_index),
                        fr.speech, fr.speech_ontime,
                        fr.turn_horizons[0], fr.turn_horizons[1],
                        fr.turn_horizons[2], fr.turn_horizons[3]);
        }
        return 0;
    }

    test_segmenter_policy();

    const std::string model_path = find_sava_model();
    if (model_path.empty()) {
        std::printf("SKIP: no local SAVA GGUF found (set LLAMA_VOICE_SAVA_MODEL to run model tests)\n");
        return g_fail ? 1 : 0;
    }

    llama_voice::SavaModel m;
    check(m.load(model_path), "load SAVA GGUF");
    if (!m.is_loaded()) return 1;
    std::printf("Loaded SAVA: backend=%s weights=%.2f MiB\n",
                m.backend_name().c_str(),
                static_cast<double>(m.weight_bytes()) / (1024.0 * 1024.0));

    // 1. Noise trap rejection (4 s each): silence, 60 Hz hum + harmonics, broadband noise
    {
        std::vector<float> silence(16000 * 4, 0.0f);
        auto r = m.analyze(silence.data(), silence.size());
        float mx = 0.0f;
        for (float v : r.speech) mx = std::max(mx, v);
        std::printf("  silence: max_speech=%.4f rtf=%.1fx (%.2f ms/frame)\n",
                    mx, r.rtf, r.total_ms / static_cast<double>(r.speech.size()));
        check(mx < 0.05f, "silence has 0 false triggers (max < 0.05)");
    }
    {
        std::vector<float> hum(16000 * 4, 0.0f);
        for (size_t i = 0; i < hum.size(); ++i) {
            const float t = static_cast<float>(i) / 16000.0f;
            hum[i] = 0.15f * std::sin(2.0f * 3.14159265f * 60.0f * t)
                   + 0.08f * std::sin(2.0f * 3.14159265f * 180.0f * t);
        }
        auto r = m.analyze(hum.data(), hum.size());
        float mx = 0.0f;
        for (float v : r.speech) mx = std::max(mx, v);
        std::printf("  60Hz hum: max_speech=%.4f\n", mx);
        check(mx < 0.05f, "60 Hz hum + harmonics has 0 false triggers");
    }

    // 2. Streaming chunk-size invariance (160-sample vs 640-sample vs 2000-sample chunks)
    {
        std::vector<float> sig(16000 * 2 + 123, 0.0f);
        uint32_t rng = 42u;
        for (size_t i = 0; i < sig.size(); ++i) {
            rng = rng * 1664525u + 1013904223u;
            const float u = static_cast<float>(static_cast<int32_t>(rng)) / 2147483648.0f;
            sig[i] = 0.05f * u + 0.10f * std::sin(2.0f * 3.14159265f * 220.0f * static_cast<float>(i) / 16000.0f);
        }
        auto run_chunked = [&](size_t chunk) {
            auto st = m.create_state();
            std::vector<llama_voice::SavaFrameOut> out;
            for (size_t i = 0; i < sig.size(); i += chunk) {
                auto v = m.push_samples(sig.data() + i, std::min(chunk, sig.size() - i), st);
                out.insert(out.end(), v.begin(), v.end());
            }
            auto fl = m.flush(st);
            out.insert(out.end(), fl.begin(), fl.end());
            return out;
        };
        auto a = run_chunked(160);
        auto b = run_chunked(512); // Wyoming 32 ms Silero hop (< 640-sample SAVA frame)
        auto c = run_chunked(640);
        auto d = run_chunked(2000);
        float max_diff = 0.0f;
        check(a.size() == b.size() && b.size() == c.size() && c.size() == d.size(),
              "streaming chunk sizes (160/512/640/2000) emit identical frame count");
        for (size_t i = 0; i < std::min({a.size(), b.size(), c.size(), d.size()}); ++i) {
            max_diff = std::max(max_diff, std::fabs(a[i].speech - b[i].speech));
            max_diff = std::max(max_diff, std::fabs(a[i].turn - b[i].turn));
            max_diff = std::max(max_diff, std::fabs(a[i].speech - c[i].speech));
            max_diff = std::max(max_diff, std::fabs(a[i].turn - c[i].turn));
            max_diff = std::max(max_diff, std::fabs(a[i].speech - d[i].speech));
            max_diff = std::max(max_diff, std::fabs(a[i].turn - d[i].turn));
        }
        check(max_diff < 1e-6f, "streaming chunk sizes (incl. 512-sample Wyoming hop) are bit-exact invariant");
    }

    // 3. Long-stream sliding-window ring wraparound (> 512 frames = 24 s / 600 frames)
    {
        auto st = m.create_state();
        std::vector<float> frame(640, 0.0f);
        bool all_ok = true;
        for (int f = 0; f < 600; ++f) {
            for (int i = 0; i < 640; ++i) {
                frame[static_cast<size_t>(i)] = 0.02f * std::sin(0.05f * static_cast<float>(f * 640 + i));
            }
            auto fr = m.step_frame(frame.data(), st);
            if (!std::isfinite(fr.speech) || !std::isfinite(fr.turn) ||
                fr.speech < 0.0f || fr.speech > 1.0f || fr.turn < 0.0f || fr.turn > 1.0f) {
                all_ok = false;
                break;
            }
        }
        check(all_ok && st.frames() == 600, "24 s (600-frame) sliding-window ring wraparound stays finite in [0,1]");
    }

    return g_fail ? 1 : 0;
}
