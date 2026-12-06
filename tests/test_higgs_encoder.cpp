#include "llama_voice/higgs_encoder.hpp"
#include "llama_voice/voice_profile.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

} // namespace

int main() {
    // 1. Test sinc resampler (24k -> 16k exact length & sine frequency preservation)
    {
        const int n24 = 24000;
        std::vector<float> s24(n24);
        for (int i = 0; i < n24; ++i) {
            s24[i] = std::sin(2.0f * 3.14159265358979323846f * 440.0f * i / 24000.0f);
        }
        auto s16 = llama_voice::HiggsCodecEncoder::resample_sinc(s24, 24000, 16000, false);
        check(s16.size() == 16000, "24k -> 16k exact length 16000");
        double max_err = 0.0;
        for (int i = 200; i < 15800; ++i) {
            const double ref = std::sin(2.0 * 3.14159265358979323846 * 440.0 * i / 16000.0);
            const double e   = std::abs(static_cast<double>(s16[i]) - ref);
            if (e > max_err) max_err = e;
        }
        check(max_err < 1e-3, "24k -> 16k 440Hz sine max error < 1e-3");

        auto s24_from_16 = llama_voice::HiggsCodecEncoder::resample_sinc(s16, 16000, 24000, true);
        check(s24_from_16.size() == 24000, "16k -> 24k Kaiser exact length 24000");
        double max_err2 = 0.0;
        for (int i = 400; i < 23600; ++i) {
            const double ref = std::sin(2.0 * 3.14159265358979323846 * 440.0 * i / 24000.0);
            const double e   = std::abs(static_cast<double>(s24_from_16[i]) - ref);
            if (e > max_err2) max_err2 = e;
        }
        check(max_err2 < 1e-3, "16k -> 24k Kaiser 440Hz sine max error < 1e-3");
    }

    // 2. Test raise_quiet
    {
        std::vector<float> quiet(2400, 0.001f); // -60 dBFS < -40 dBFS
        llama_voice::HiggsCodecEncoder::raise_quiet(quiet);
        check(std::abs(quiet[0] - 0.1f) < 1e-4f, "raise_quiet lifts -60 dBFS to -20 dBFS (0.1)");

        std::vector<float> normal(2400, 0.1f); // -20 dBFS >= -40 dBFS -> untouched
        llama_voice::HiggsCodecEncoder::raise_quiet(normal);
        check(std::abs(normal[0] - 0.1f) < 1e-6f, "raise_quiet leaves -20 dBFS untouched");
    }

    // 3. Test compute_speech_frames
    {
        // 0.5s silence + 1.0s tone + 0.5s silence at 24 kHz
        std::vector<float> x(48000, 0.0f);
        for (int i = 12000; i < 36000; ++i) {
            x[i] = 0.2f * std::sin(2.0f * 3.14159265358979323846f * 300.0f * i / 24000.0f);
        }
        const int sf = llama_voice::HiggsCodecEncoder::compute_speech_frames(x, 24000, 25);
        // 1.0s active + 0.1s lead + 0.2s trail = 1.3s * 25 = 32 or 33 frames
        check(sf >= 31 && sf <= 34, "compute_speech_frames trims edges and keeps 0.1s/0.2s margins");
    }

    // 4. Optional live model test if models/higgs-codec-encoder-f16.gguf exists
    const std::string model_path = "models/higgs-codec-encoder-f16.gguf";
    if (std::filesystem::exists(model_path)) {
        llama_voice::HiggsCodecEncoder enc;
        llama_voice::HiggsEncoderLoadOptions opts;
        opts.use_vulkan = true;
        std::string err;
        check(enc.load(model_path, opts, &err), "load models/higgs-codec-encoder-f16.gguf");
        if (enc.is_loaded()) {
            // Deterministic 2.0s signal matching Python probe (48000 samples @ 24 kHz = 50 frames)
            std::vector<float> wav(48000);
            for (int i = 0; i < 48000; ++i) {
                const double t = static_cast<double>(i) / 24000.0;
                wav[i] = static_cast<float>(
                    0.3 * std::sin(2.0 * 3.14159265358979323846 * 220.0 * t) +
                    0.15 * std::sin(2.0 * 3.14159265358979323846 * 440.0 * t * (1.0 + 0.5 * t)));
            }
            llama_voice::HiggsEncodeStats st;
            auto vp = enc.enroll(wav, 24000, "Hello world.", "test_voice", "en", true, &st);
            check(vp.n_codebooks == 8, "enrolled voice has 8 codebooks");
            check(vp.n_frames == 50, "enrolled 2.0s voice has 50 frames");
            check(vp.codes.size() == 8 * 50, "enrolled codes size == 400");
            for (int32_t c : vp.codes) {
                check(c >= 0 && c < 1024, "every code in [0, 1024)");
            }
            // Binary round-trip
            const std::string tmp_v = (std::filesystem::temp_directory_path() / "lv_test_clone.voice").string();
            check(vp.save_binary(tmp_v, &err), "save_binary .voice");
            llama_voice::VoiceProfile vp2;
            check(vp2.load_auto(tmp_v, &err), "load_auto .voice");
            check(vp2.n_frames == vp.n_frames && vp2.codes == vp.codes && vp2.transcript == vp.transcript,
                  ".voice binary round-trip exact match");
            std::filesystem::remove(tmp_v);
            std::printf("[test_higgs_encoder] backend=%s frames=%d speech=%d sem=%.1fms ac=%.1fms rvq=%.1fms total=%.1fms\n",
                        enc.backend_name().c_str(), st.n_frames, st.speech_frames,
                        st.semantic_ms, st.acoustic_ms, st.rvq_ms, st.total_ms);
        }
    } else {
        std::printf("[test_higgs_encoder] model not present (%s), ran offline DSP tests only.\n", model_path.c_str());
    }

    if (g_fail == 0) {
        std::printf("test_higgs_encoder: ALL PASSED\n");
        return 0;
    }
    return 1;
}
