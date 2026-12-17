#include "llama_voice/qwen3_tts.hpp"
#include "llama_voice/wav_io.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace llama_voice;

namespace {

int g_fail = 0;

void check(bool cond, const std::string & msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_fail;
    }
}

void write_wav_pcm16_file(const std::string & path, const std::vector<float> & x, uint32_t sr) {
    std::vector<int16_t> pcm(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        pcm[i] = static_cast<int16_t>(std::lrintf(std::clamp(x[i], -1.0f, 1.0f) * 32767.0f));
    }
    auto bytes = io::encode_wav_pcm16(pcm, sr);
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

struct AudioStats {
    bool   finite = true;
    float  peak   = 0.0f;
    float  rms    = 0.0f;
    double dur_s  = 0.0;
};

AudioStats analyze_audio(const std::vector<float> & x, uint32_t sr) {
    AudioStats st;
    if (x.empty() || sr == 0) return st;
    st.dur_s = static_cast<double>(x.size()) / static_cast<double>(sr);
    double sum2 = 0.0;
    for (float v : x) {
        if (!std::isfinite(v)) {
            st.finite = false;
            continue;
        }
        st.peak = std::max(st.peak, std::fabs(v));
        sum2 += static_cast<double>(v) * static_cast<double>(v);
    }
    st.rms = static_cast<float>(std::sqrt(sum2 / static_cast<double>(x.size())));
    return st;
}

} // namespace

int main(int argc, char ** argv) {
    bool do_audition = false;
    bool use_cpu     = false;
    std::string custom_talker;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--audition") == 0) {
            do_audition = true;
        } else if (std::strcmp(argv[i], "--cpu") == 0) {
            use_cpu = true;
        } else if (std::strcmp(argv[i], "--talker") == 0 && i + 1 < argc) {
            custom_talker = argv[++i];
        }
    }

    // 1. Unit tests (always run, no weights required)
    check(Qwen3TtsModel::normalize_language("en") == "english", "normalize en -> english");
    check(Qwen3TtsModel::normalize_language("en-US") == "english", "normalize en-US -> english");
    check(Qwen3TtsModel::normalize_language("fr-FR") == "french", "normalize fr-FR -> french");
    check(Qwen3TtsModel::normalize_language("de") == "german", "normalize de -> german");
    check(Qwen3TtsModel::normalize_language("es") == "spanish", "normalize es -> spanish");
    check(Qwen3TtsModel::normalize_language("it") == "italian", "normalize it -> italian");
    check(Qwen3TtsModel::normalize_language("pt-BR") == "portuguese", "normalize pt-BR -> portuguese");
    check(Qwen3TtsModel::normalize_language("zh") == "chinese", "normalize zh -> chinese");
    check(Qwen3TtsModel::normalize_language("ja") == "japanese", "normalize ja -> japanese");
    check(Qwen3TtsModel::normalize_language("ko") == "korean", "normalize ko -> korean");
    check(Qwen3TtsModel::normalize_language("ru") == "russian", "normalize ru -> russian");
    check(Qwen3TtsModel::normalize_language("auto") == "auto", "normalize auto -> auto");
    check(Qwen3TtsModel::normalize_language("") == "auto", "normalize empty -> auto");
    check(!Qwen3TtsModel::is_qwen3_tts_gguf("/nonexistent/file.gguf"), "missing gguf returns false");

    const char * env_dir      = std::getenv("LLAMA_VOICE_MODELS_DIR");
    const std::string mdir    = (env_dir && *env_dir) ? std::string(env_dir) : "models";
    const std::string q5cp_p  = mdir + "/qwen3-tts-1b7-customvoice-q5_0-cp4k.gguf";
    const std::string q4_path = mdir + "/qwen3-tts-1b7-customvoice-q4_k.gguf";
    const std::string q8_path = mdir + "/qwen3-tts-1b7-customvoice-q8_0.gguf";
    const std::string talker_path = !custom_talker.empty()
                                        ? custom_talker
                                        : (fs::exists(q5cp_p) ? q5cp_p
                                           : (fs::exists(q4_path) ? q4_path : q8_path));
    const std::string dec_q8  = mdir + "/qwen3-tts-decoder-12hz-q8_0.gguf";
    const std::string dec_f16 = mdir + "/qwen3-tts-decoder-12hz-f16.gguf";
    const std::string dec_path = fs::exists(dec_q8) ? dec_q8 : dec_f16;

    if (!fs::exists(talker_path) || !fs::exists(dec_path)) {
        std::cout << "[SKIP] Qwen3-TTS weights not found in " << mdir
                  << " (unit checks passed)\n";
        return g_fail == 0 ? 0 : 1;
    }

    // 2. Metadata & speaker peek
    check(Qwen3TtsModel::is_qwen3_tts_gguf(talker_path), "is_qwen3_tts_gguf detects talker");
    check(!Qwen3TtsModel::is_qwen3_tts_gguf(dec_path), "is_qwen3_tts_gguf rejects decoder");
    auto peeked = Qwen3TtsModel::peek_speakers(talker_path);
    std::cout << "[INFO] Peeked " << peeked.size() << " speakers:";
    for (const auto & s : peeked) std::cout << " " << s;
    std::cout << "\n";
    check(custom_talker.empty() ? (peeked.size() == 9) : (!peeked.empty()),
          "expected valid CustomVoice speakers");

    // 3. Load Talker + 12 Hz Decoder
    Qwen3TtsModel model;
    Qwen3TtsLoadOptions lopts;
    lopts.use_vulkan  = !use_cpu;
    lopts.gpu_device  = 0;
    lopts.cpu_threads = 6;
    std::string err;
    const bool loaded = model.load(talker_path, dec_path, lopts, &err);
    if (!loaded) {
        std::cerr << "[FAIL] model.load failed: " << err << "\n";
        return 1;
    }
    std::cout << "[INFO] Loaded Qwen3-TTS (" << model.config().model_size << " "
              << model.config().model_type << ", quant=" << model.config().quant
              << ") on " << model.backend_name()
              << " (" << (model.weight_bytes() / (1024.0 * 1024.0)) << " MiB weights)\n";

    const std::string out_dir = (fs::temp_directory_path() / "llama_voice_test_qwen3_tts").string();
    fs::create_directories(out_dir);

    struct Case {
        const char * filename;
        const char * speaker;
        const char * language;
        const char * instruct;
        const char * text;
        uint32_t     seed;
    };

    const std::vector<Case> smoke_cases = {
        {
            "01_ryan_calm.wav",
            "ryan",
            "english",
            "Speak warmly, calmly, and naturally like a helpful assistant.",
            "Good morning. All lights in the living room are now on, and the temperature is set to twenty-one degrees.",
            42
        }
    };

    const std::vector<Case> audition_cases = {
        {
            "01_ryan_calm.wav",
            "ryan",
            "english",
            "Speak warmly, calmly, and naturally like a helpful assistant.",
            "Good morning. All lights in the living room are now on, and the temperature is set to twenty-one degrees.",
            42
        },
        {
            "02_ryan_whisper.wav",
            "ryan",
            "english",
            "Speak in a very soft, hushed, secretive whisper.",
            "Keep your voice down, everyone else in the house is still asleep.",
            43
        },
        {
            "03_serena_laugh.wav",
            "serena",
            "english",
            "Speak with genuine amusement, warmth, and a light natural laugh.",
            "Oh, I cannot believe that actually worked on the very first try!",
            44
        },
        {
            "04_ryan_excited.wav",
            "ryan",
            "english",
            "Speak with high energy, urgency, and genuine excitement.",
            "We just broke our speed record! Every single test passed with zero errors!",
            45
        },
        {
            "05_serena_french.wav",
            "serena",
            "french",
            "Speak warmly and naturally with an authentic Parisian French accent.",
            "Bonjour ! Les lumières du salon sont allumées et la température est réglée sur vingt et un degrés.",
            46
        }
    };

    const auto & cases = do_audition ? audition_cases : smoke_cases;
    for (const auto & c : cases) {
        Qwen3TtsSynthOptions sopts;
        sopts.speaker        = c.speaker;
        sopts.language       = c.language;
        sopts.instruct       = c.instruct;
        sopts.seed           = c.seed;
        sopts.max_new_tokens = 250; // up to 20 s

        auto res = model.synthesize(c.text, sopts);
        auto st  = analyze_audio(res.audio, res.sample_rate);
        const double rtf = (res.total_ms > 0.0) ? (st.dur_s * 1000.0 / res.total_ms) : 0.0;
        std::printf("[CASE] %-22s frames=%3d dur=%.2fs peak=%.3f rms=%.3f "
                    "prefill=%.1fms talker=%.1fms cp=%.1fms dec=%.1fms total=%.1fms (%.2fx RT)\n",
                    c.filename, res.n_frames, st.dur_s, st.peak, st.rms,
                    res.prefill_ms, res.talker_ms, res.cp_ms, res.decode_ms, res.total_ms, rtf);
        std::fflush(stdout);

        check(st.finite, std::string(c.filename) + ": all samples finite");
        check(res.n_frames >= 8, std::string(c.filename) + ": generated >= 8 frames");
        check(st.dur_s >= 0.6 && st.dur_s <= 20.5, std::string(c.filename) + ": duration in bounds");
        check(st.peak > 0.05f && st.peak <= 1.0f, std::string(c.filename) + ": peak in (0.05, 1.0]");
        check(st.rms > 0.005f, std::string(c.filename) + ": rms > 0.005");

        const std::string out_path = out_dir + "/" + c.filename;
        write_wav_pcm16_file(out_path, res.audio, res.sample_rate);

        // Verify true causal streaming BigVGAN decode parity & sub-second TTFA on smoke case 0
        if (!do_audition && c.seed == 42 && res.n_frames >= 16) {
            std::vector<float> streamed;
            int n_chunks = 0;
            bool saw_final = false;
            auto sres = model.synthesize_stream(
                c.text, sopts,
                [&](std::span<const float> ch, bool is_final) -> bool {
                    if (!ch.empty()) {
                        streamed.insert(streamed.end(), ch.begin(), ch.end());
                        ++n_chunks;
                    }
                    if (is_final) saw_final = true;
                    return true;
                },
                /*first_chunk_frames=*/10, /*chunk_frames=*/16, /*left_halo_frames=*/25);
            const size_t n_cmp = std::min(res.audio.size(), streamed.size());
            double dot = 0.0, ea = 0.0, eb = 0.0;
            for (size_t i = 0; i < n_cmp; ++i) {
                dot += static_cast<double>(res.audio[i]) * static_cast<double>(streamed[i]);
                ea  += static_cast<double>(res.audio[i]) * static_cast<double>(res.audio[i]);
                eb  += static_cast<double>(streamed[i])  * static_cast<double>(streamed[i]);
            }
            const double corr = (ea > 0.0 && eb > 0.0) ? (dot / std::sqrt(ea * eb)) : 0.0;
            std::printf("[STREAM] chunks=%d ttfa=%.1fms (vs offline %.1fms) samples=%zu/%zu corr=%.6f\n",
                        n_chunks, sres.ttfa_ms, res.total_ms, streamed.size(), res.audio.size(), corr);
            check(saw_final, "streaming emitted final callback");
            check(n_chunks >= 2, "streaming emitted multiple chunks");
            check(streamed.size() == res.audio.size(), "streaming sample count matches offline exactly");
            const char * st_env = std::getenv("GGML_ARIFI_QWEN3_DEC_STATEFUL");
            const double min_corr = (st_env && st_env[0] == '0') ? 0.995 : 0.999;
            check(corr >= min_corr, "streaming causal BigVGAN waveform corr >= expected threshold vs offline");
            check(sres.ttfa_ms > 0.0 && sres.ttfa_ms < res.total_ms * 0.75, "streaming TTFA beats offline total");

            // Verify true bidirectional text-to-audio streaming (non_streaming_mode=false + Qwen3TtsTextFeed):
            // Producer thread drips incremental LLM-style text deltas every 35 ms while Qwen3-TTS generates
            // and emits first audio chunks BEFORE the full sentence even finishes arriving!
            {
                Qwen3TtsTextFeed feed;
                std::atomic<bool> producer_done{false};
                std::atomic<bool> got_first_audio{false};
                std::atomic<bool> audio_before_text_done{false};
                std::vector<float> tstreamed;
                int tchunks = 0;
                bool tsaw_final = false;

                const std::vector<std::string> deltas = {
                    "Good", " morning.", " All", " lights", " in", " the",
                    " living", " room", " are", " now", " on,", " and",
                    " the", " temperature", " is", " set", " to", " twenty", "-one", " degrees."
                };
                std::thread producer([&]() {
                    // Drip opening half of the sentence, then hold the remaining half until the
                    // first PCM audio chunk arrives (bounded by 2.5 s) so the test deterministically
                    // proves true text-streaming audio emission BEFORE feed.finish(), even under
                    // parallel ctest GPU contention.
                    const size_t half = deltas.size() / 2;
                    for (size_t i = 0; i < half; ++i) {
                        feed.push_text(deltas[i]);
                        std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    }
                    const auto wait_end = std::chrono::steady_clock::now() + std::chrono::milliseconds(2500);
                    while (!got_first_audio.load() && std::chrono::steady_clock::now() < wait_end) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(10));
                    }
                    for (size_t i = half; i < deltas.size(); ++i) {
                        feed.push_text(deltas[i]);
                        std::this_thread::sleep_for(std::chrono::milliseconds(15));
                    }
                    producer_done.store(true);
                    feed.finish();
                });

                auto tres = model.synthesize_text_stream(
                    feed, sopts,
                    [&](std::span<const float> ch, bool is_final) -> bool {
                        if (!ch.empty()) {
                            if (tchunks == 0 && !producer_done.load()) {
                                audio_before_text_done.store(true);
                            }
                            got_first_audio.store(true);
                            tstreamed.insert(tstreamed.end(), ch.begin(), ch.end());
                            ++tchunks;
                        }
                        if (is_final) tsaw_final = true;
                        return true;
                    },
                    /*first_chunk_frames=*/8, /*chunk_frames=*/10, /*left_halo_frames=*/25,
                    /*min_start_tokens=*/2, /*wait_token_ms=*/60);
                producer.join();

                auto tst = analyze_audio(tstreamed, tres.sample_rate);
                std::printf("[TEXT-STREAM] frames=%d dur=%.2fs chunks=%d ttfa=%.1fms total=%.1fms audio_before_text_done=%d\n",
                            tres.n_frames, tst.dur_s, tchunks, tres.ttfa_ms, tres.total_ms,
                            audio_before_text_done.load() ? 1 : 0);
                check(tsaw_final, "text-stream emitted final callback");
                check(tst.finite, "text-stream samples finite");
                check(tchunks >= 2, "text-stream emitted multiple chunks");
                check(tres.n_frames >= 25, "text-stream did not truncate early");
                check(tst.rms > 0.005f, "text-stream non-silent audio");
                check(audio_before_text_done.load(), "text-stream emitted first PCM chunk before LLM text finished");
                write_wav_pcm16_file(out_dir + "/01_ryan_text_stream.wav", tstreamed, tres.sample_rate);
            }
        }
    }

    // 3b. Direct Qwen3TtsDecoder12Hz stateful zero-recompute streaming parity & speedup check
    // Tests T = 1 (80 ms full-duplex), T = 4 (320 ms), T = 8 (640 ms), T = 16 (1280 ms) against offline decode().
    if (!do_audition) {
        Qwen3TtsDecoder12Hz dec;
        Qwen3TtsLoadOptions dopts;
        dopts.use_vulkan  = !use_cpu;
        dopts.gpu_device  = 0;
        dopts.cpu_threads = 6;
        std::string derr;
        check(dec.load(dec_path, dopts, &derr), "direct Qwen3TtsDecoder12Hz load: " + derr);
        if (dec.is_loaded()) {
            constexpr int kFrames = 64; // 5.12 s @ 12.5 Hz
            std::vector<int32_t> codes(static_cast<size_t>(kFrames) * 16u);
            uint32_t st_rng = 0x12345678u;
            for (auto & v : codes) {
                st_rng = st_rng * 1664525u + 1013904223u;
                v = static_cast<int32_t>((st_rng >> 16) % 2048u);
            }
            // Warmup once
            (void) dec.decode(codes.data(), 8);
            double off_ms = 0.0;
            auto ref = dec.decode(codes.data(), kFrames, &off_ms);
            std::printf("[DEC-PARITY] offline 64f (5.12s): %.1f ms (%.2fx RT) on %s\n",
                        off_ms, (5120.0 / std::max(0.01, off_ms)), dec.backend_name().c_str());

            auto stream = dec.create_stream();
            check(stream && stream->is_valid(), "create_stream valid");
            const int chunk_sizes[] = {1, 4, 8, 16};
            for (int cs : chunk_sizes) {
                // Legacy halo decode_window (left_halo=25)
                std::vector<float> halo_pcm;
                halo_pcm.reserve(ref.size());
                double halo_ms = 0.0;
                for (int p = 0; p < kFrames; p += cs) {
                    const int n = std::min(cs, kFrames - p);
                    double dms = 0.0;
                    auto ch = dec.decode_window(codes.data(), kFrames, p, n, 25, &dms);
                    halo_ms += dms;
                    halo_pcm.insert(halo_pcm.end(), ch.begin(), ch.end());
                }
                // New stateful decode_stream (zero left-context recompute)
                stream->reset();
                std::vector<float> st_pcm;
                st_pcm.reserve(ref.size());
                double st_ms = 0.0;
                for (int p = 0; p < kFrames; p += cs) {
                    const int n = std::min(cs, kFrames - p);
                    double dms = 0.0;
                    auto ch = dec.decode_stream(*stream, codes.data() + static_cast<size_t>(p) * 16u, n, &dms);
                    st_ms += dms;
                    st_pcm.insert(st_pcm.end(), ch.begin(), ch.end());
                }
                auto calc_stats = [&](const std::vector<float> & got) -> std::pair<double, float> {
                    double dot = 0.0, ea = 0.0, eb = 0.0;
                    float max_abs = 0.0f;
                    const size_t n = std::min(ref.size(), got.size());
                    for (size_t i = 0; i < n; ++i) {
                        dot += static_cast<double>(ref[i]) * static_cast<double>(got[i]);
                        ea  += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
                        eb  += static_cast<double>(got[i]) * static_cast<double>(got[i]);
                        max_abs = std::max(max_abs, std::fabs(ref[i] - got[i]));
                    }
                    return { (ea > 0.0 && eb > 0.0) ? (dot / std::sqrt(ea * eb)) : 0.0, max_abs };
                };
                auto [h_corr, h_max] = calc_stats(halo_pcm);
                auto [s_corr, s_max] = calc_stats(st_pcm);
                std::printf("[DEC-PARITY] chunk=%2df (%4dms): halo=%.1fms (corr=%.6f max=%.4f) | stateful=%.1fms (corr=%.6f max=%.4f) | speedup=%.2fx\n",
                            cs, cs * 80, halo_ms, h_corr, h_max, st_ms, s_corr, s_max, halo_ms / std::max(0.01, st_ms));
                check(st_pcm.size() == ref.size(), "stateful chunk=" + std::to_string(cs) + " exact sample count");
                check(stream->frames_decoded() == kFrames, "stateful chunk=" + std::to_string(cs) + " frames_decoded");
                check(s_corr >= 0.99, "stateful chunk=" + std::to_string(cs) + " corr >= 0.99 vs offline (got " + std::to_string(s_corr) + ")");
                check(s_corr > h_corr + 0.03, "stateful chunk=" + std::to_string(cs) + " strictly beats legacy halo parity");
            }
        }
    }

    if (g_fail == 0) {
        std::cout << "[PASS] test_qwen3_tts passed all checks!\n";
        return 0;
    }
    std::cerr << "[FAIL] test_qwen3_tts had " << g_fail << " failures.\n";
    return 1;
}
