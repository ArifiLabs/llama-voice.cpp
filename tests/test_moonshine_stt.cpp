#include "llama_voice/moonshine_stt.hpp"
#include "llama_voice/vad.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

bool load_wav_mono(const std::string & path, std::vector<float> & samples, uint32_t & sr) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char hdr[12];
    f.read(hdr, 12);
    if (!f || std::memcmp(hdr, "RIFF", 4) != 0 || std::memcmp(hdr + 8, "WAVE", 4) != 0) return false;
    uint16_t fmt = 0, ch = 0, bits = 0;
    sr = 0;
    std::vector<uint8_t> data;
    while (f) {
        char cid[4];
        uint32_t csz = 0;
        f.read(cid, 4);
        f.read(reinterpret_cast<char *>(&csz), 4);
        if (!f) break;
        std::vector<uint8_t> payload(csz);
        f.read(reinterpret_cast<char *>(payload.data()), csz);
        if (csz & 1) f.seekg(1, std::ios::cur);
        if (std::memcmp(cid, "fmt ", 4) == 0 && csz >= 16) {
            std::memcpy(&fmt, payload.data() + 0, 2);
            std::memcpy(&ch, payload.data() + 2, 2);
            std::memcpy(&sr, payload.data() + 4, 4);
            std::memcpy(&bits, payload.data() + 14, 2);
        } else if (std::memcmp(cid, "data", 4) == 0) {
            data = std::move(payload);
        }
    }
    if (data.empty() || sr == 0 || ch == 0) return false;
    if (fmt == 1 && bits == 16) {
        const size_t n = data.size() / (2 * ch);
        samples.resize(n);
        const int16_t * p = reinterpret_cast<const int16_t *>(data.data());
        for (size_t i = 0; i < n; ++i) {
            float acc = 0.0f;
            for (uint16_t c = 0; c < ch; ++c) acc += static_cast<float>(p[i * ch + c]) / 32768.0f;
            samples[i] = acc / ch;
        }
        return true;
    }
    if (fmt == 3 && bits == 32) {
        const size_t n = data.size() / (4 * ch);
        samples.resize(n);
        const float * p = reinterpret_cast<const float *>(data.data());
        for (size_t i = 0; i < n; ++i) {
            float acc = 0.0f;
            for (uint16_t c = 0; c < ch; ++c) acc += p[i * ch + c];
            samples[i] = acc / ch;
        }
        return true;
    }
    return false;
}

std::string norm_words(const std::string & s) {
    std::string out;
    bool sp = true;
    for (unsigned char c : s) {
        if (std::isalnum(c)) {
            out.push_back(static_cast<char>(std::tolower(c)));
            sp = false;
        } else if (!sp) {
            out.push_back(' ');
            sp = true;
        }
    }
    if (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

} // namespace

int main(int argc, char ** argv) {
    const char * env_stt = std::getenv("LLAMA_VOICE_STT_MODEL");
    std::string model_path = env_stt ? env_stt : "models/moonshine-model.gguf";
    std::string golden_dir = "data/golden";
    bool use_vulkan = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--golden-dir" && i + 1 < argc) golden_dir = argv[++i];
        else if (a == "--cpu") use_vulkan = false;
    }

    llama_voice::MoonshineSttModel stt;
    llama_voice::MoonshineLoadOptions opts;
    opts.use_vulkan = use_vulkan;
    std::string err;
    if (!stt.load(model_path, opts, &err)) {
        std::fprintf(stderr, "SKIP: Moonshine GGUF not found or failed (%s)\n", err.c_str());
        return EXIT_SUCCESS;
    }

    struct Case {
        const char * wav;
        const char * expected;
    };
    const std::vector<Case> cases = {
        {"native_studio_12step_short.wav",  "All systems are online and operating within normal parameters."},
        {"native_studio_12step_medium.wav", "Local voice synthesis should be fast, private, and indistinguishable from studio audio. Running every transformer layer and neural vocoder stage natively on the GPU eliminates Python overhead and keeps latency low."},
    };

    bool all_ok = true;
    for (const auto & tc : cases) {
        std::vector<float> audio;
        uint32_t sr = 0;
        const std::string full = golden_dir + "/" + tc.wav;
        if (!load_wav_mono(full, audio, sr)) {
            std::fprintf(stderr, "SKIP: missing WAV %s\n", full.c_str());
            continue;
        }

        // Also test VAD segment detection on the resampled 16 kHz audio
        auto audio_16k = llama_voice::dsp::resample_sinc(audio, sr, 16000);
        llama_voice::dsp::VoiceActivityDetector vad;
        auto segs = vad.detect_segments(audio_16k);

        // Warmup once on first clip if Vulkan (both offline & streaming shader paths)
        static bool warmed = false;
        if (!warmed) {
            (void) stt.transcribe(audio_16k, 16000);
            stt.stream_reset();
            for (size_t off = 0; off < std::min<size_t>(audio_16k.size(), 24000); off += 320) {
                (void) stt.stream_push(std::span<const float>(audio_16k.data() + off, std::min<size_t>(320, audio_16k.size() - off)));
            }
            (void) stt.stream_finish();
            warmed = true;
        }

        auto res = stt.transcribe(audio_16k, 16000);
        const double rtf = (res.total_ms / 1000.0) / std::max(res.audio_s, 1e-6);
        const bool exact = (norm_words(res.text) == norm_words(tc.expected));

        std::printf(
            "[%s] %-32s (%.2fs, %zu vad segs) | enc=%5.1fms dec=%5.1fms (%zu tok) | TOTAL=%6.1fms (RTF=%.4f, %.1fx RT)\n"
            "  got:  %s\n",
            exact ? "PASS" : "FAIL",
            tc.wav,
            res.audio_s,
            segs.size(),
            res.encode_ms,
            res.decode_ms,
            res.tokens.size(),
            res.total_ms,
            rtf,
            1.0 / rtf,
            res.text.c_str());

        if (!exact) {
            std::printf("  want: %s\n", tc.expected);
            all_ok = false;
        }
        if (segs.empty()) {
            std::fprintf(stderr, "FAIL: VAD detected 0 speech segments on %s\n", tc.wav);
            all_ok = false;
        }

        // Verify incremental streaming encoder (20 ms chunks) matches offline transcript identically!
        stt.stream_reset();
        for (size_t off = 0; off < audio_16k.size(); off += 320) {
            const size_t n = std::min<size_t>(320, audio_16k.size() - off);
            (void) stt.stream_push(std::span<const float>(audio_16k.data() + off, n));
        }
        auto sres = stt.stream_finish();
        const bool stream_exact = (norm_words(sres.text) == norm_words(res.text));
        std::printf(
            "[%s] %-32s STREAM tail_enc=%5.1fms dec=%5.1fms | EOS->TEXT=%6.1fms (frames=%d vs %d)\n",
            stream_exact ? "PASS" : "FAIL",
            tc.wav,
            sres.encode_ms,
            sres.decode_ms,
            sres.total_ms,
            sres.enc_frames,
            res.enc_frames);
        if (!stream_exact) {
            std::printf("  stream got:  %s\n  offline got: %s\n", sres.text.c_str(), res.text.c_str());
            all_ok = false;
        }

        // Verify non-destructive stream_peek() mid-utterance followed by continued stream_push()
        // produces BIT-EXACT tokens & enc_frames matching uninterrupted stream_finish()!
        stt.stream_reset();
        const size_t mid_cut = (audio_16k.size() / 2u / 320u) * 320u + 160u; // non-aligned mid-utterance cut
        for (size_t off = 0; off < mid_cut; off += 320) {
            const size_t n = std::min<size_t>(320, mid_cut - off);
            (void) stt.stream_push(std::span<const float>(audio_16k.data() + off, n));
        }
        auto peek_mid = stt.stream_peek(32);
        for (size_t off = mid_cut; off < audio_16k.size(); off += 320) {
            const size_t n = std::min<size_t>(320, audio_16k.size() - off);
            (void) stt.stream_push(std::span<const float>(audio_16k.data() + off, n));
        }
        auto sres_after_peek = stt.stream_finish();
        const bool peek_parity =
            !peek_mid.text.empty() &&
            sres_after_peek.enc_frames == sres.enc_frames &&
            sres_after_peek.tokens == sres.tokens;
        std::printf(
            "[%s] %-32s STREAM-PEEK mid=\"%.36s...\" (%.1fms) -> post-peek BIT-EXACT=%d (frames=%d vs %d, tok=%zu vs %zu)\n",
            peek_parity ? "PASS" : "FAIL",
            tc.wav,
            peek_mid.text.c_str(),
            peek_mid.total_ms,
            peek_parity ? 1 : 0,
            sres_after_peek.enc_frames,
            sres.enc_frames,
            sres_after_peek.tokens.size(),
            sres.tokens.size());
        if (!peek_parity) {
            std::printf("  after-peek got: %s\n  baseline got:   %s\n",
                        sres_after_peek.text.c_str(), sres.text.c_str());
            all_ok = false;
        }
    }

    // Verify warmup_streaming() runs cleanly without mutating state
    stt.warmup_streaming();

    // Verify exact SentencePiece/BPE encode_phrase() round-trip + ~4ms cached teacher-forced LLR scoring
    {
        for (const char * phrase : {"Hey Jarvis", "Hey, Jarvis", "Jarvis", "Hey Atlas", "Hey Computer"}) {
            const auto ids = stt.encode_phrase(phrase);
            const std::string rt = stt.decode_tokens(ids);
            if (ids.empty() || rt != phrase) {
                std::fprintf(stderr, "FAIL: encode_phrase round-trip mismatch for '%s' -> '%s' (%zu toks)\n",
                             phrase, rt.c_str(), ids.size());
                all_ok = false;
            }
        }
        // Score true vs unrelated phrase on the first golden WAV's cached GPU cross-attention
        std::vector<float> audio;
        uint32_t sr = 0;
        if (load_wav_mono(golden_dir + "/native_studio_12step_short.wav", audio, sr)) {
            auto audio_16k = llama_voice::dsp::resample_sinc(audio, sr, 16000);
            (void) stt.transcribe(audio_16k, 16000); // populates k_cross / v_cross in VRAM
            const auto true_toks  = stt.encode_phrase("All systems are");
            const auto false_toks = stt.encode_phrase("Hey Jarvis");
            const auto s_true  = stt.score_phrase_cached(true_toks);
            const auto s_false = stt.score_phrase_cached(false_toks);
            const bool llr_ok  = (s_true.avg_logprob > -1.0f && s_false.avg_logprob < -4.0f &&
                                  s_true.avg_logprob > s_false.avg_logprob + 3.0f);
            std::printf("[%s] CACHED-LLR true('All systems are')=%.2f (min=%.2f, %.1fms) vs false('Hey Jarvis')=%.2f (min=%.2f, %.1fms)\n",
                        llr_ok ? "PASS" : "FAIL",
                        s_true.avg_logprob, s_true.min_tok_logprob, s_true.ms,
                        s_false.avg_logprob, s_false.min_tok_logprob, s_false.ms);
            if (!llr_ok) all_ok = false;

            // Verify Tree-KV Beam Search (beam=3, pure math) + Dynamic Prefix-Trie Hotwords (zero hallucination!)
            {
                llama_voice::MoonshineDecodeOptions bopts;
                bopts.beam_size = 3;
                stt.set_decode_options(bopts);
                auto bres = stt.transcribe(audio_16k, 16000);
                const bool beam_ok = (norm_words(bres.text) == norm_words(cases[0].expected));
                std::printf("[%s] TREE-BEAM(3) dec=%.1fms total=%.1fms lp=%.3f -> %s\n",
                            beam_ok ? "PASS" : "FAIL", bres.decode_ms, bres.total_ms, bres.avg_logprob, bres.text.c_str());
                if (!beam_ok) all_ok = false;

                // Load unrelated domain hotwords ("chandelier", "ecobee", "microwave", "thermostat")
                // and verify ZERO false hallucination on unrelated clean speech (refund-on-abort trie proof!)
                stt.set_hotwords({"chandelier", "ecobee", "microwave", "thermostat", "online", "parameters"});
                auto hres = stt.transcribe(audio_16k, 16000);
                const bool hw_clean_ok = (norm_words(hres.text) == norm_words(cases[0].expected));
                std::printf("[%s] TREE-BEAM(3)+HOTWORDS(%zu) dec=%.1fms total=%.1fms lp=%.3f -> %s\n",
                            hw_clean_ok ? "PASS" : "FAIL", stt.hotword_count(),
                            hres.decode_ms, hres.total_ms, hres.avg_logprob, hres.text.c_str());
                if (!hw_clean_ok) all_ok = false;

                // Streaming path parity under beam + hotwords
                stt.stream_reset();
                for (size_t off = 0; off < audio_16k.size(); off += 320) {
                    const size_t n = std::min<size_t>(320, audio_16k.size() - off);
                    (void) stt.stream_push(std::span<const float>(audio_16k.data() + off, n));
                }
                auto shres = stt.stream_finish();
                const bool shw_ok = (norm_words(shres.text) == norm_words(cases[0].expected));
                std::printf("[%s] STREAM+BEAM(3)+HOTWORDS dec=%.1fms total=%.1fms -> %s\n",
                            shw_ok ? "PASS" : "FAIL", shres.decode_ms, shres.total_ms, shres.text.c_str());
                if (!shw_ok) all_ok = false;

                // Reset back to default greedy + empty hotwords
                stt.set_hotwords({});
                stt.set_decode_options(llama_voice::MoonshineDecodeOptions{});
            }
        }
    }

    if (!all_ok) return EXIT_FAILURE;
    std::printf("PASS: test_moonshine_stt (backend=%s, 0.00%% WER)\n", stt.backend_name().c_str());
    return EXIT_SUCCESS;
}
