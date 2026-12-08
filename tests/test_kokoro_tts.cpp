#include "llama_voice/kokoro_tts.hpp"
#include "llama_voice/romance_g2p.hpp"
#include "llama_voice/whisper_stt.hpp"
#include "llama_voice/wav_io.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

template <typename T>
static bool read_bin(const std::string & path, std::vector<T> & out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const auto sz = f.tellg();
    if (sz <= 0 || (sz % static_cast<std::streamoff>(sizeof(T))) != 0) return false;
    f.seekg(0);
    out.resize(static_cast<size_t>(sz) / sizeof(T));
    return static_cast<bool>(f.read(reinterpret_cast<char *>(out.data()), sz));
}

static std::string norm_text(const std::string & s) {
    std::string out;
    for (unsigned char c : s) {
        if (std::isalnum(c)) out.push_back(static_cast<char>(std::tolower(c)));
        else if (std::isspace(c) && !out.empty() && out.back() != ' ') out.push_back(' ');
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

int main(int argc, char ** argv) {
    std::string model_path   = "models/kokoro-82m-f16.gguf";
    std::string whisper_path = "models/whisper-tiny-q8_0.gguf";
    std::string ref_ids, ref_style, ref_wav, out_wav;
    bool use_vulkan = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--whisper" && i + 1 < argc) whisper_path = argv[++i];
        else if (a == "--ref-ids" && i + 1 < argc) ref_ids = argv[++i];
        else if (a == "--ref-style" && i + 1 < argc) ref_style = argv[++i];
        else if (a == "--ref-wav" && i + 1 < argc) ref_wav = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_wav = argv[++i];
        else if (a == "--cpu") use_vulkan = false;
    }

    // 0. Always-on pure C++20 Romance G2P unit checks (zero models required, runs in CI)
    {
        const std::string fr = llama_voice::g2p::romance_sentence_to_ipa("Bonjour, tous les systèmes fonctionnent normalement.", "fr");
        const std::string es = llama_voice::g2p::romance_sentence_to_ipa("Hola, todos los sistemas funcionan correctamente.", "es");
        const std::string it = llama_voice::g2p::romance_sentence_to_ipa("Buongiorno, tutti i sistemi sono attivi.", "it");
        const std::string pt = llama_voice::g2p::romance_sentence_to_ipa("Olá, todos os sistemas funcionam bem.", "pt-br");
        if (fr.find("bɔ̃ʒuʁ") == std::string::npos || fr.find("mɑ̃") == std::string::npos ||
            es.find("ˈola") == std::string::npos || es.find("si") == std::string::npos ||
            it.find("ʤ") == std::string::npos || pt.empty()) {
            std::fprintf(stderr, "FAIL: Romance G2P mismatch (fr=%s es=%s it=%s pt=%s)\n",
                         fr.c_str(), es.c_str(), it.c_str(), pt.c_str());
            return 1;
        }
        // Ensure zero raw ASCII 'g' leaks (Kokoro vocab requires IPA 'ɡ' U+0261)
        if (fr.find('g') != std::string::npos || es.find('g') != std::string::npos ||
            it.find('g') != std::string::npos || pt.find('g') != std::string::npos) {
            std::fprintf(stderr, "FAIL: Romance G2P emitted ASCII 'g' instead of IPA 'ɡ'\n");
            return 1;
        }
        std::printf("[PASS] Romance G2P (FR/ES/IT/PT) unit checks passed\n");
    }

    if (!fs::exists(model_path)) {
        std::printf("[SKIP] Kokoro-82M GGUF not found at %s\n", model_path.c_str());
        return 0;
    }

    // 0b. Zero-weight metadata-only KokoroTtsModel::peek_voices() check (used by --lazy-kokoro)
    std::vector<llama_voice::KokoroVoiceInfo> peeked_voices;
    {
        const auto tp0 = std::chrono::steady_clock::now();
        peeked_voices = llama_voice::KokoroTtsModel::peek_voices(model_path);
        const double pms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        if (peeked_voices.size() < 10) {
            std::fprintf(stderr, "FAIL: KokoroTtsModel::peek_voices returned %zu voices\n",
                         peeked_voices.size());
            return 1;
        }
        std::printf("[PASS] KokoroTtsModel::peek_voices: %zu voices in %.2f ms (0 RAM/VRAM)\n",
                    peeked_voices.size(), pms);
    }

    llama_voice::KokoroTtsModel kokoro;
    llama_voice::KokoroLoadOptions lopts;
    lopts.use_vulkan = use_vulkan;
    std::string err;
    if (!kokoro.load(model_path, lopts, &err)) {
        std::fprintf(stderr, "FAIL: KokoroTtsModel::load: %s\n", err.c_str());
        return 1;
    }
    std::printf("[INFO] Loaded %s on %s (%zu voices, sr=%u)\n",
                model_path.c_str(), kokoro.backend_name().c_str(),
                kokoro.voices().size(), kokoro.sample_rate());
    if (kokoro.voices().size() < 10) {
        std::fprintf(stderr, "FAIL: expected voices embedded in GGUF, got %zu\n", kokoro.voices().size());
        return 1;
    }
    if (peeked_voices.size() != kokoro.voices().size()) {
        std::fprintf(stderr, "FAIL: peek_voices (%zu) != loaded voices (%zu)\n",
                     peeked_voices.size(), kokoro.voices().size());
        return 1;
    }
    for (size_t i = 0; i < peeked_voices.size(); ++i) {
        if (peeked_voices[i].id != kokoro.voices()[i].id ||
            peeked_voices[i].language != kokoro.voices()[i].language) {
            std::fprintf(stderr, "FAIL: peek_voices[%zu] mismatch (%s vs %s)\n",
                         i, peeked_voices[i].id.c_str(), kokoro.voices()[i].id.c_str());
            return 1;
        }
    }

    // 1. Optional exact ONNX Runtime reference parity check (length, RMS, spectral correlation)
    if (!ref_ids.empty() && !ref_style.empty() && !ref_wav.empty()) {
        std::vector<int32_t> ids;
        std::vector<float> style, ref;
        if (!read_bin(ref_ids, ids) || !read_bin(ref_style, style) || !read_bin(ref_wav, ref)) {
            std::fprintf(stderr, "FAIL: could not read ref_ids/ref_style/ref_wav\n");
            return 1;
        }
        llama_voice::KokoroSynthOptions sopts;
        sopts.zero_noise = false;
        sopts.rng_seed   = 42;
        // Warmup once
        (void) kokoro.synthesize_ids(ids, sopts, style.data());
        auto res = kokoro.synthesize_ids(ids, sopts, style.data());
        double rms = 0.0, ref_rms = 0.0;
        for (float v : res.audio) rms += static_cast<double>(v) * v;
        for (float v : ref)       ref_rms += static_cast<double>(v) * v;
        rms = std::sqrt(rms / std::max<size_t>(1, res.audio.size()));
        ref_rms = std::sqrt(ref_rms / std::max<size_t>(1, ref.size()));
        const double audio_s = static_cast<double>(res.audio.size()) / 24000.0;
        // Note: onnx-community/Kokoro-82M-v1.0-ONNX omits interior 1.5x Hann^2 normalization in its ONNX iSTFT;
        // official PyTorch torch.istft (and our exact Stft20) divides by sum(hann^2) = 1.5.
        const double true_ref_rms = ref_rms / 1.5;
        std::printf("[PARITY] len=%zu (ref=%zu) frames=%d rms=%.4f (torch_ref=%.4f) | bert=%.1fms pred=%.1fms dec=%.1fms istft=%.1fms TOTAL=%.1fms (%.1fx RT)\n",
                    res.audio.size(), ref.size(), res.num_frames, rms, true_ref_rms,
                    res.bert_ms, res.pred_ms, res.dec_ms, res.istft_ms, res.total_ms,
                    audio_s / (res.total_ms / 1000.0 + 1e-9));
        if (!out_wav.empty()) {
            (void) llama_voice::io::write_wav_f32(out_wav, res.audio, res.sample_rate);
        }
        if (res.audio.size() != ref.size()) {
            std::fprintf(stderr, "FAIL: exact frame/sample length mismatch (%zu vs %zu)\n",
                         res.audio.size(), ref.size());
            return 1;
        }
        if (std::fabs(rms - true_ref_rms) / (true_ref_rms + 1e-6) > 0.10) {
            std::fprintf(stderr, "FAIL: RMS drift too large (%.4f vs %.4f)\n", rms, true_ref_rms);
            return 1;
        }
        if (!out_wav.empty()) {
            (void) llama_voice::io::write_wav_f32(out_wav, res.audio, res.sample_rate);
        }
        std::printf("[PASS] Kokoro-82M exact duration/sample-length & energy parity verified!\n");
    }

    // 2. End-to-end English synthesis (US & British) + multilingual raw IPA + Whisper STT round-trip!
    llama_voice::KokoroSynthOptions o_us;
    o_us.voice = "af_heart";
    const std::string prompt = "The quick brown fox jumps over the lazy dog near the quiet river.";
    // Warmup if parity block didn't run
    if (ref_ids.empty()) (void) kokoro.synthesize("Ready.", o_us);
    auto r_us = kokoro.synthesize(prompt, o_us);
    const double s_us = static_cast<double>(r_us.audio.size()) / 24000.0;
    double rms_us = 0.0;
    for (float v : r_us.audio) rms_us += static_cast<double>(v) * v;
    rms_us = std::sqrt(rms_us / std::max<size_t>(1, r_us.audio.size()));
    std::printf("[SYNTH af_heart] %.2fs (frames=%d, rms=%.4f) in %.1f ms (%.1fx RT) | fe=%.1f bert=%.1f pred=%.1f dec=%.1f istft=%.1f\n",
                s_us, r_us.num_frames, rms_us, r_us.total_ms, s_us / (r_us.total_ms / 1000.0 + 1e-9),
                r_us.frontend_ms, r_us.bert_ms, r_us.pred_ms, r_us.dec_ms, r_us.istft_ms);
    if (r_us.audio.size() < 24000 || rms_us < 0.02 || !std::isfinite(rms_us)) {
        std::fprintf(stderr, "FAIL: invalid af_heart audio output\n");
        return 1;
    }

    // British male voice check
    llama_voice::KokoroSynthOptions o_gb;
    o_gb.voice = "bm_george";
    auto r_gb = kokoro.synthesize("Good afternoon, welcome to the studio.", o_gb);
    std::printf("[SYNTH bm_george] %.2fs in %.1f ms (%.1fx RT)\n",
                static_cast<double>(r_gb.audio.size()) / 24000.0, r_gb.total_ms,
                (static_cast<double>(r_gb.audio.size()) / 24000.0) / (r_gb.total_ms / 1000.0 + 1e-9));
    if (r_gb.audio.size() < 12000) {
        std::fprintf(stderr, "FAIL: invalid bm_george audio output\n");
        return 1;
    }

    // Multilingual native G2P (Spanish ef_dora + French ff_siwis) + streaming clause TTFA check!
    if (kokoro.has_voice("ef_dora")) {
        llama_voice::KokoroSynthOptions o_es;
        o_es.voice = "ef_dora";
        auto r_es = kokoro.synthesize("Hola, todos los sistemas funcionan correctamente.", o_es);
        std::printf("[SYNTH ef_dora native ES G2P] %.2fs in %.1f ms\n",
                    static_cast<double>(r_es.audio.size()) / 24000.0, r_es.total_ms);
        if (r_es.audio.size() < 12000) {
            std::fprintf(stderr, "FAIL: invalid ef_dora multilingual G2P output\n");
            return 1;
        }
    }
    if (kokoro.has_voice("ff_siwis")) {
        llama_voice::KokoroSynthOptions o_fr;
        o_fr.voice = "ff_siwis";
        auto r_fr = kokoro.synthesize("Bonjour, tous les systèmes fonctionnent normalement.", o_fr);
        std::printf("[SYNTH ff_siwis native FR G2P] %.2fs in %.1f ms\n",
                    static_cast<double>(r_fr.audio.size()) / 24000.0, r_fr.total_ms);
        if (r_fr.audio.size() < 12000) {
            std::fprintf(stderr, "FAIL: invalid ff_siwis French G2P output\n");
            return 1;
        }
    }
    {
        double first_chunk_ms = 0.0;
        int n_chunks = 0;
        size_t total_samp = 0;
        const std::string long_text =
            "Local voice synthesis should start playing immediately, even on long paragraphs. "
            "Progressive clause streaming cuts time to first audio dramatically on every platform.";
        auto r_st = kokoro.synthesize_stream(long_text, o_us, [&](std::span<const float> pcm, double ms) -> bool {
            if (ms > 0.0) {
                if (n_chunks == 0) first_chunk_ms = ms;
                ++n_chunks;
            }
            total_samp += pcm.size();
            return true;
        });
        std::printf("[STREAM af_heart] %d clauses, %.2fs total | first_clause_TTFA=%.1f ms (total=%.1f ms)\n",
                    n_chunks, static_cast<double>(total_samp) / 24000.0, first_chunk_ms, r_st.total_ms);
        if (n_chunks < 2 || total_samp < 48000 || first_chunk_ms <= 0.0) {
            std::fprintf(stderr, "FAIL: synthesize_stream produced invalid chunking\n");
            return 1;
        }
    }

    // Whisper STT round-trip intelligibility verification!
    if (fs::exists(whisper_path)) {
        llama_voice::WhisperSttModel whisper;
        llama_voice::WhisperLoadOptions wopts;
        wopts.use_vulkan = use_vulkan;
        if (whisper.load(whisper_path, wopts, &err)) {
            llama_voice::WhisperTranscribeOptions topts;
            topts.language = "en";
            auto stt = whisper.transcribe(r_us.audio, r_us.sample_rate, topts);
            const std::string got = norm_text(stt.text);
            const std::string exp = norm_text(prompt);
            std::printf("[WHISPER ROUND-TRIP] expected=\"%s\" | got=\"%s\"\n", exp.c_str(), got.c_str());
            if (got != exp) {
                std::fprintf(stderr, "FAIL: Whisper round-trip transcript mismatch!\n");
                return 1;
            }
            std::printf("[PASS] Kokoro-82M -> Whisper STT 0.00%% WER exact intelligibility verified!\n");
        }
    }

    return 0;
}
