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

            // 2b. GPT-2 BPE round-trip + Tree-KV Beam Search (beam=3) + Refund-on-Abort Hotwords
            {
                auto bpe_toks = whisper.encode_phrase("ArifiLabs Ecobee", true);
                check(!bpe_toks.empty(), "Whisper encode_phrase non-empty");
                check(whisper.decode_tokens(bpe_toks) == "ArifiLabs Ecobee", "Whisper BPE encode/decode exact round-trip");

                whisper.set_hotwords({"ArifiLabs", "Ecobee", "Wojciech"});
                check(whisper.hotword_count() == 3, "Whisper hotword_count == 3");
                llama_voice::WhisperTranscribeOptions bopts;
                bopts.beam_size = 3;
                (void) whisper.transcribe(kres.audio, kres.sample_rate, bopts);
                auto bres = whisper.transcribe(kres.audio, kres.sample_rate, bopts);
                std::printf("[test_whisper_stt] tree-beam=3 + 3 hotwords: enc=%.1fms dec=%.1fms TOTAL=%.1fms -> \"%s\"\n",
                            bres.encode_ms, bres.decode_ms, bres.total_ms, bres.text.c_str());
                check(norm_words(bres.text) == norm_words(target), "Whisper tree-beam=3 exact 0% WER + 0 hallucinations");
                whisper.clear_hotwords();
            }

            // 3. Timestamp mode + SRT/VTT/verbose_json formatters
            llama_voice::WhisperTranscribeOptions ts_opts;
            ts_opts.timestamps = true;
            auto ts_res = whisper.transcribe(kres.audio, kres.sample_rate, ts_opts);
            std::printf("[test_whisper_stt] timestamps mode: %zu segs, text=\"%s\"\n",
                        ts_res.segments.size(), ts_res.text.c_str());
            check(!ts_res.segments.empty(), "timestamp mode emits >= 1 segment");
            check(norm_words(ts_res.text) == norm_words(target), "timestamp mode exact 0% WER match");
            if (!ts_res.segments.empty()) {
                check(ts_res.segments.front().start_s >= 0.0 && ts_res.segments.back().end_s <= ts_res.audio_s + 0.5,
                      "segment timestamps in audio bounds");
                check(ts_res.segments.front().end_s > ts_res.segments.front().start_s,
                      "segment end_s > start_s");
            }
            const std::string srt = llama_voice::WhisperSttModel::format_srt(ts_res.segments);
            const std::string vtt = llama_voice::WhisperSttModel::format_vtt(ts_res.segments);
            const std::string vj  = llama_voice::WhisperSttModel::format_verbose_json(ts_res, "en");
            check(srt.find("-->") != std::string::npos && srt.find("00:00:") != std::string::npos, "SRT formatted");
            check(vtt.rfind("WEBVTT", 0) == 0 && vtt.find("-->") != std::string::npos, "WebVTT formatted");
            check(vj.find("\"segments\":[{") != std::string::npos, "verbose_json formatted");

            // 4. Long-form (> 30s) VAD-segmented transcription test (36.5s stitched audio with clean pauses)
            const std::string s2 = "The temperature is seventy two degrees.";
            auto kres2 = kale.synthesize(s2, kopts);
            std::vector<float> long_wav;
            const size_t sr_k = kres.sample_rate;
            long_wav.insert(long_wav.end(), kres.audio.begin(), kres.audio.end());
            long_wav.insert(long_wav.end(), sr_k * 29, 0.0f); // silence pushing s2 cleanly past 30s!
            long_wav.insert(long_wav.end(), kres2.audio.begin(), kres2.audio.end());
            auto lres = whisper.transcribe(long_wav, kres.sample_rate, ts_opts);
            std::printf("[test_whisper_stt] long-form (%.1fs, %zu segs, %.1fms): \"%s\"\n",
                        lres.audio_s, lres.segments.size(), lres.total_ms, lres.text.c_str());
            check(lres.audio_s > 33.0, "long-form clip > 33s");
            check(lres.segments.size() >= 2, "long-form produced >= 2 segments");
            check(norm_words(lres.text).find("good evening") != std::string::npos, "long-form kept opening sentence");
            check(norm_words(lres.text).find("72 degrees") != std::string::npos ||
                  norm_words(lres.text).find("seventy two degrees") != std::string::npos,
                  "long-form kept post-30s sentence");
            if (lres.segments.size() >= 2) {
                std::printf("  long-form seg[0]=[%.2fs..%.2fs] seg[-1]=[%.2fs..%.2fs]\n",
                            lres.segments.front().start_s, lres.segments.front().end_s,
                            lres.segments.back().start_s, lres.segments.back().end_s);
                check(lres.segments.back().start_s >= 28.0, "post-30s segment timestamp shifted past 28s");
            }
        }
    }

    if (g_fail == 0) {
        std::printf("test_whisper_stt: ALL PASSED\n");
        return 0;
    }
    return 1;
}
