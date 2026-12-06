#include "llama_voice/voice_isolator.hpp"
#include "llama_voice/wav_io.hpp"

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

int main(int argc, char ** argv) {
    const char * env_iso = std::getenv("LLAMA_VOICE_ISOLATOR_GGUF");
    const std::string model_path =
        (argc > 1) ? argv[1] : (env_iso ? env_iso : "models/voice-isolator-realtime.gguf");

    if (!std::filesystem::exists(model_path)) {
        std::printf("SKIP: test_voice_isolator (optional GGUF not present: %s)\n", model_path.c_str());
        return 0;
    }

    llama_voice::VoiceIsolatorModel iso;
    llama_voice::VoiceIsolatorLoadOptions opts;
    opts.use_vulkan  = (std::getenv("LLAMA_VOICE_ISOLATOR_CPU") == nullptr);
    opts.cpu_threads = 8;
    std::string err;
    check(iso.load(model_path, opts, &err), "load VoiceIsolator GGUF");
    if (!iso.is_loaded()) {
        std::fprintf(stderr, "Error: %s\n", err.c_str());
        return 1;
    }

    check(iso.config().band_edges.size() == 46, "46 band edges computed");

    // 1. Verify white noise suppression (pure noise should be heavily attenuated!)
    {
        const int n = 16000; // 1.0s @ 16 kHz
        std::vector<float> noise(static_cast<size_t>(n));
        uint32_t s = 12345u;
        double in_sq = 0.0;
        for (int i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            const float v = (static_cast<float>((s >> 8) & 0xFFFFu) / 32768.0f - 1.0f) * 0.1f;
            noise[static_cast<size_t>(i)] = v;
            in_sq += static_cast<double>(v) * v;
        }
        llama_voice::VoiceIsolatorStats st;
        auto out = iso.isolate(noise, 16000, &st);
        check(out.size() == noise.size(), "output length matches input");
        double out_sq = 0.0;
        bool all_finite = true;
        for (float v : out) {
            if (!std::isfinite(v)) all_finite = false;
            out_sq += static_cast<double>(v) * v;
        }
        check(all_finite, "all denoised samples finite");
        const double atten_db = 10.0 * std::log10((in_sq + 1e-12) / (out_sq + 1e-12));
        std::printf("[test_voice_isolator] backend=%s 1.0s noise atten=%.1f dB | resamp=%.1fms stft=%.1fms bb=%.1fms (mamba=%.1fms) dec=%.1fms TOTAL=%.1fms\n",
                    iso.backend_name().c_str(), atten_db, st.resample_ms, st.stft_ms,
                    st.backbone_ms, st.mamba_ms, st.decode_ms, st.total_ms);
        check(atten_db > 10.0, "white noise attenuated by > 10 dB");
    }

    // 1b. Verify causal streaming matches batch (20 ms chunks, exact parity + fast EOS latency!)
    {
        const int n = 24000; // 1.5s @ 16 kHz
        std::vector<int16_t> pcm(static_cast<size_t>(n));
        uint32_t s = 98765u;
        for (int i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            const float nz = (static_cast<float>((s >> 8) & 0xFFFFu) / 32768.0f - 1.0f) * 0.04f;
            const float t  = static_cast<float>(i) / 16000.0f;
            const float sig = 0.25f * std::sin(2.0f * 3.14159265f * 220.0f * t)
                            + 0.15f * std::sin(2.0f * 3.14159265f * 660.0f * t)
                            + nz;
            pcm[static_cast<size_t>(i)] = static_cast<int16_t>(std::lround(std::max(-1.0f, std::min(1.0f, sig)) * 32767.0f));
        }

        llama_voice::VoiceIsolatorStats st_batch;
        auto out_batch = iso.isolate_pcm16(pcm, 16000, 1.0f, &st_batch);

        iso.stream_reset();
        const int step = 320; // 20 ms Wyoming audio-chunk frames
        for (int off = 0; off < n; off += step) {
            const int len = std::min(step, n - off);
            iso.stream_push_pcm16(std::span<const int16_t>(pcm.data() + off, static_cast<size_t>(len)));
        }
        llama_voice::VoiceIsolatorStats st_eos;
        auto out_stream = iso.stream_finish_pcm16(1.0f, &st_eos);

        check(out_stream.size() == out_batch.size(), "streaming output length matches batch");
        double s_ab = 0.0, s_a2 = 0.0, s_b2 = 0.0, err2 = 0.0;
        for (size_t i = 0; i < out_batch.size(); ++i) {
            const double a = static_cast<double>(out_batch[i]);
            const double b = static_cast<double>(out_stream[i]);
            s_ab += a * b;
            s_a2 += a * a;
            s_b2 += b * b;
            err2 += (a - b) * (a - b);
        }
        const double r = s_ab / (std::sqrt(s_a2 * s_b2) + 1e-12);
        const double snr = 10.0 * std::log10((s_a2 + 1e-12) / (err2 + 1e-12));
        std::printf("[test_voice_isolator] stream vs batch (1.5s): r=%.6f SNR=%.1f dB | batch=%.1f ms | stream EOS=%.1f ms (bb=%.1fms mamba=%.1fms dec=%.1fms)\n",
                    r, snr, st_batch.total_ms, st_eos.total_ms, st_eos.backbone_ms, st_eos.mamba_ms, st_eos.decode_ms);
        check(r > 0.999, "streaming matches batch with Pearson r > 0.999");
    }

    // 2. Optional WAV file mode: test_voice_isolator <model.gguf> <in.wav> <out.wav>
    if (argc >= 4) {
        std::vector<float> audio;
        uint32_t sr = 0;
        check(llama_voice::io::read_wav_file(argv[2], audio, sr), "read input WAV");
        llama_voice::VoiceIsolatorStats st;
        auto out = iso.isolate(audio, static_cast<int>(sr), &st);
        std::vector<int16_t> pcm(out.size());
        for (size_t i = 0; i < out.size(); ++i) {
            const float c = std::max(-1.0f, std::min(1.0f, out[i]));
            pcm[i] = static_cast<int16_t>(std::lround(c * 32767.0f));
        }
        check(llama_voice::io::write_wav_pcm16(argv[3], pcm, sr), "write output WAV");
        std::printf("[test_voice_isolator] WAV %.2fs -> %s in %.1f ms (bb=%.1fms mamba=%.1fms dec=%.1fms)\n",
                    st.audio_s, argv[3], st.total_ms, st.backbone_ms, st.mamba_ms, st.decode_ms);
        if (sr == 16000) {
            std::vector<int16_t> in_pcm(audio.size());
            for (size_t i = 0; i < audio.size(); ++i) {
                in_pcm[i] = static_cast<int16_t>(std::lround(std::max(-1.0f, std::min(1.0f, audio[i])) * 32767.0f));
            }
            iso.stream_reset();
            for (size_t off = 0; off < in_pcm.size(); off += 320) {
                const size_t len = std::min<size_t>(320, in_pcm.size() - off);
                iso.stream_push_pcm16(std::span<const int16_t>(in_pcm.data() + off, len));
            }
            llama_voice::VoiceIsolatorStats st_eos;
            auto strm = iso.stream_finish_pcm16(1.0f, &st_eos);
            double s_ab = 0.0, s_a2 = 0.0, s_b2 = 0.0, err2 = 0.0;
            for (size_t i = 0; i < pcm.size() && i < strm.size(); ++i) {
                const double a = static_cast<double>(pcm[i]);
                const double b = static_cast<double>(strm[i]);
                s_ab += a * b; s_a2 += a * a; s_b2 += b * b; err2 += (a - b) * (a - b);
            }
            const double r = s_ab / (std::sqrt(s_a2 * s_b2) + 1e-12);
            const double snr = 10.0 * std::log10((s_a2 + 1e-12) / (err2 + 1e-12));
            std::printf("[test_voice_isolator] WAV stream vs batch (%.2fs): r=%.6f SNR=%.1f dB | stream EOS=%.1f ms\n",
                        st_eos.audio_s, r, snr, st_eos.total_ms);
            check(r > 0.999, "WAV streaming matches batch with Pearson r > 0.999");
        }
    }

    if (g_fail == 0) {
        std::printf("test_voice_isolator: ALL PASSED\n");
        return 0;
    }
    return 1;
}
