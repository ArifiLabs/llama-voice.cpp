#include "llama_voice/kale_tts.hpp"
#include "llama_voice/whisper_stt.hpp"
#include "llama_voice/wav_io.hpp"

#include <algorithm>
#include <cctype>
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
    }
}

std::string norm_words(const std::string & s) {
    std::string out;
    bool prev_sp = true;
    for (unsigned char c : s) {
        if (std::isalnum(c)) {
            out.push_back(static_cast<char>(std::tolower(c)));
            prev_sp = false;
        } else if (!prev_sp) {
            out.push_back(' ');
            prev_sp = true;
        }
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

} // namespace

int main(int argc, char ** argv) {
    const char * env_w = std::getenv("LLAMA_VOICE_WHISPER_GGUF");
    const std::string model_path = (argc > 1) ? argv[1] : (env_w ? env_w : "models/whisper-tiny-f16.gguf");

    if (!std::filesystem::exists(model_path)) {
        std::printf("SKIP: test_whisper_stt (optional GGUF not present: %s)\n", model_path.c_str());
        return 0;
    }

    check(llama_voice::WhisperSttModel::is_whisper_gguf(model_path), "is_whisper_gguf returns true");

    llama_voice::WhisperSttModel whisper;
    llama_voice::WhisperLoadOptions opts;
    opts.use_vulkan  = (std::getenv("LLAMA_VOICE_WHISPER_CPU") == nullptr);
    opts.cpu_threads = 8;
    std::string err;
    check(whisper.load(model_path, opts, &err), "load Whisper GGUF");
    if (!whisper.is_loaded()) {
        std::fprintf(stderr, "Error: %s\n", err.c_str());
        return 1;
    }
    check(whisper.config().n_mels == 80 || whisper.config().n_mels == 128, "valid n_mels");
    check(whisper.config().lang_to_id.size() >= 90 || !whisper.config().is_multilingual, "multilingual lang map loaded");

    // 1. Optional WAV file argument
    if (argc >= 3) {
        std::vector<float> audio;
        uint32_t sr = 0;
        check(llama_voice::io::read_wav_file(argv[2], audio, sr), "read input WAV");
        llama_voice::WhisperTranscribeOptions topts;
        if (argc >= 4) topts.language = argv[3];
        auto res = whisper.transcribe(audio, sr, topts);
        std::printf("[test_whisper_stt] WAV (%s, %.2fs) mel=%.1fms enc=%.1fms dec=%.1fms TOTAL=%.1fms -> \"%s\"\n",
                    whisper.backend_name().c_str(), res.audio_s, res.mel_ms, res.encode_ms,
                    res.decode_ms, res.total_ms, res.text.c_str());
        check(!res.text.empty(), "non-empty WAV transcript");
    }

    // 2. Closed-loop Kale-TTS -> Whisper STT round-trip (if kale-nano.gguf exists)
    const std::string kale_path = "models/kale-nano.gguf";
    if (std::filesystem::exists(kale_path)) {
        llama_voice::KaleTtsModel kale;
        check(kale.load(kale_path, {}, &err), "load Kale-Nano for round-trip");
        if (kale.is_loaded()) {
            const std::string target = "Good evening. All systems are online and ready.";
            llama_voice::KaleSynthOptions kopts;
            kopts.voice = "owen";
            auto kres = kale.synthesize(target, kopts);

            // Warmup + timed run
            (void) whisper.transcribe(kres.audio, kres.sample_rate);
            auto res = whisper.transcribe(kres.audio, kres.sample_rate);
            const double rtf = (res.total_ms / 1000.0) / (res.audio_s > 1e-6 ? res.audio_s : 1e-6);
            std::printf("[test_whisper_stt] backend=%s roundtrip audio=%.2fs | mel=%.1fms enc=%.1fms dec=%.1fms TOTAL=%.1fms (RTF=%.4f, %.1fx RT)\n",
                        whisper.backend_name().c_str(), res.audio_s, res.mel_ms, res.encode_ms,
                        res.decode_ms, res.total_ms, rtf, 1.0 / (rtf + 1e-9));
            std::printf("  target: \"%s\"\n  output: \"%s\"\n", target.c_str(), res.text.c_str());
            check(norm_words(res.text) == norm_words(target), "Whisper round-trip exact 0% WER match");
        }
    }

    if (g_fail == 0) {
        std::printf("test_whisper_stt: ALL PASSED\n");
        return 0;
    }
    return 1;
}
