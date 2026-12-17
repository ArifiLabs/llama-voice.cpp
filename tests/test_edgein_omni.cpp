#include "llama_voice/edgein_omni.hpp"
#include "llama_voice/wav_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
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

std::vector<float> resample_linear(const std::vector<float> & in, uint32_t sr_in, uint32_t sr_out) {
    if (sr_in == sr_out || in.empty()) return in;
    const size_t n_out = static_cast<size_t>(std::llround(static_cast<double>(in.size()) * sr_out / sr_in));
    std::vector<float> out(n_out);
    const double ratio = static_cast<double>(sr_in) / static_cast<double>(sr_out);
    for (size_t i = 0; i < n_out; ++i) {
        const double src = static_cast<double>(i) * ratio;
        const size_t i0 = std::min(static_cast<size_t>(src), in.size() - 1);
        const size_t i1 = std::min(i0 + 1, in.size() - 1);
        const float f = static_cast<float>(src - static_cast<double>(i0));
        out[i] = in[i0] * (1.0f - f) + in[i1] * f;
    }
    return out;
}

} // namespace

int main(int argc, char ** argv) {
    bool use_cpu = false;
    std::string custom_dir;
    std::string quant_pref; // "", "q4_k", or "q8_0"
    std::string wav_in;
    std::string wav_out_dir = "/tmp/llama_voice_test_edgein";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu") == 0) use_cpu = true;
        else if (std::strcmp(argv[i], "--dir") == 0 && i + 1 < argc) custom_dir = argv[++i];
        else if (std::strcmp(argv[i], "--quant") == 0 && i + 1 < argc) quant_pref = argv[++i];
        else if (std::strcmp(argv[i], "--wav") == 0 && i + 1 < argc) wav_in = argv[++i];
        else if (std::strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) wav_out_dir = argv[++i];
    }

    // 1. Always-on deterministic unit tests (0 weights required)
    check(EdgeInOmniModel::mel_token_count(0) == 0, "mel_token_count(0) == 0");
    check(EdgeInOmniModel::mel_token_count(100) == 13, "mel_token_count(100) == 13");
    check(EdgeInOmniModel::mel_token_count(200) == 26, "mel_token_count(200) == 26");
    check(EdgeInOmniModel::mel_token_count(384) == 50, "mel_token_count(384) == 50");
    {
        std::vector<float> sine(16000, 0.0f);
        for (size_t i = 0; i < sine.size(); ++i) sine[i] = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 16000.0f);
        int nf = 0;
        auto mel = EdgeInOmniModel::extract_running_whisper_mel(sine, nf);
        check(nf == 100, "1s 16kHz audio -> 100 mel frames");
        check(mel.size() == 128u * 100u, "mel size == 128 * 100");
        bool all_fin = true;
        for (float v : mel) if (!std::isfinite(v)) all_fin = false;
        check(all_fin, "mel values all finite");
    }

    std::string edir = custom_dir;
    if (edir.empty()) {
        if (const char * ev = std::getenv("EDGEIN_OMNI_DIR"); ev && *ev) edir = ev;
    }
    if (edir.empty()) {
        const char * mdir_env = std::getenv("LLAMA_VOICE_MODELS_DIR");
        const std::string mdir = (mdir_env && *mdir_env) ? std::string(mdir_env) : "models";
        const std::vector<std::string> cands = {
            mdir + "/EdgeIn-Omni-2B",
            mdir
        };
        for (const auto & p : cands) {
            if (fs::exists(p + "/edgein-omni-2b-thinker-q4_k.gguf") ||
                fs::exists(p + "/edgein-omni-2b-thinker-q8_0.gguf")) {
                edir = p;
                break;
            }
        }
    }
    const auto pick_path = [&](const std::string & base, const std::string & compact_q, const std::string & full_q) {
        const std::string p_compact = edir + "/" + base + "-" + compact_q + ".gguf";
        const std::string p_full    = edir + "/" + base + "-" + full_q + ".gguf";
        if (quant_pref == "q8_0") return p_full;
        if (quant_pref == "q4_k" || quant_pref == "compact") return p_compact;
        return fs::exists(p_compact) ? p_compact : p_full;
    };
    const std::string p_thinker = pick_path("edgein-omni-2b-thinker", "q4_k", "q8_0");
    const std::string p_audio   = pick_path("edgein-omni-2b-audio",   "q5_0", "q8_0");
    const std::string p_duplex  = pick_path("edgein-omni-2b-duplex",  "q5_0", "q8_0");
    const std::string p_decoder = edir + "/edgein-omni-2b-decoder-12hz-q8_0.gguf";
    if (edir.empty() || !fs::exists(p_thinker)) {
        std::cout << "[SKIP] EdgeIn-Omni-2B GGUFs not found (unit checks passed)\n";
        return g_fail == 0 ? 0 : 1;
    }

    // 2. Load all 4 native GGUF components
    EdgeInOmniModel model;
    EdgeInLoadOptions lopts;
    lopts.use_vulkan  = !use_cpu;
    lopts.gpu_device  = 0;
    lopts.cpu_threads = 6;
    lopts.max_seq_len = 1024;
    std::string err;
    const auto tl0 = std::chrono::steady_clock::now();
    const bool ok = model.load(p_thinker, p_audio, p_duplex, p_decoder, lopts, &err);
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
    if (!ok) {
        std::cerr << "[FAIL] EdgeInOmniModel::load failed: " << err << "\n";
        return 1;
    }
    std::printf("[INFO] Loaded EdgeIn-Omni-2B on %s (%.1f MiB weights, load=%.1f ms, audio=%d duplex=%d talker=%d dec=%d)\n",
                model.backend_name().c_str(),
                static_cast<double>(model.weight_bytes()) / (1024.0 * 1024.0),
                load_ms, model.has_audio_encoder(), model.has_duplex_heads(),
                model.has_talker(), model.has_decoder());
    std::fflush(stdout);

    fs::create_directories(wav_out_dir);

    // 3. Test 1: Pure Text QA (verifies Qwen3.5-2B Gated DeltaNet + Full-Attn + BPE decode)
    {
        EdgeInGenOptions gopts;
        gopts.max_new_tokens    = 48;
        gopts.temperature       = 0.0f;
        gopts.synthesize_speech = true;
        gopts.stream_chunk_f    = 4;
        int n_chunks = 0;
        auto res = model.generate_text(
            "What is the capital of France? Answer in one short sentence.",
            gopts,
            [&](std::span<const float> ch, bool) -> bool {
                if (!ch.empty()) ++n_chunks;
                return true;
            });
        const double tps = (res.decode_ms > 0.0) ? (static_cast<double>(res.token_ids.size()) * 1000.0 / res.decode_ms) : 0.0;
        const double dur_s = static_cast<double>(res.audio.size()) / 24000.0;
        std::printf("[TEXT+TTS] text=\"%s\"\n"
                    "           toks=%zu prefill=%.1fms decode=%.1fms (%.1f tok/s) | "
                    "frames=%d (%.2fs) chunks=%d talker=%.1fms rp=%.1fms codec=%.1fms ttfa=%.1fms\n",
                    res.text.c_str(), res.token_ids.size(), res.prefill_ms, res.decode_ms, tps,
                    res.n_audio_frames, dur_s, n_chunks, res.talker_ms, res.rp_ms, res.codec_ms, res.ttfa_ms);
        std::fflush(stdout);
        check(res.text.find("Paris") != std::string::npos, "Text QA mentions Paris");
        check(res.n_audio_frames >= 6, "Talker generated >= 6 speech frames");
        check(!res.audio.empty(), "CodecStream produced 24 kHz PCM");
        if (!res.audio.empty()) {
            double e = 0.0;
            bool fin = true;
            for (float v : res.audio) { if (!std::isfinite(v)) fin = false; e += static_cast<double>(v) * v; }
            const double rms = std::sqrt(e / static_cast<double>(res.audio.size()));
            std::printf("[TEXT+TTS] audio rms=%.4f finite=%d\n", rms, fin ? 1 : 0);
            check(fin && rms > 0.005, "Synthesized speech is finite and non-silent");
            write_wav_pcm16_file(wav_out_dir + "/01_paris_reply.wav", res.audio, 24000);
        }
    }

    // 4. Test 2 & 3: Real Audio Input -> ASR, Speech-to-Speech, StateHead & DecisionHead
    std::string test_wav = wav_in;
    if (test_wav.empty()) {
        const std::vector<std::string> cands = {
            "/tmp/llama_voice_test_qwen3_tts/01_ryan_calm.wav",
            wav_out_dir + "/01_paris_reply.wav"
        };
        for (const auto & c : cands) {
            if (fs::exists(c)) { test_wav = c; break; }
        }
    }
    if (!test_wav.empty() && fs::exists(test_wav)) {
        std::vector<float> wav_samples;
        uint32_t wav_sr = 0;
        check(io::read_wav_file(test_wav, wav_samples, wav_sr), "read test wav: " + test_wav);
        auto pcm16k = resample_linear(wav_samples, wav_sr, 16000);
        std::printf("[AUDIO-IN] %s (%.2fs @ 16kHz)\n", test_wav.c_str(), static_cast<double>(pcm16k.size()) / 16000.0);

        // 4a. Verbatim Speech Recognition (zero separate ASR model!)
        {
            EdgeInGenOptions aopts;
            aopts.max_new_tokens = 80;
            aopts.temperature = 0.0f;
            auto asr = model.generate_from_audio(pcm16k, "Transcribe the speech verbatim.", aopts);
            std::printf("[ASR] enc=%.1fms prefill=%.1fms decode=%.1fms text=\"%s\"\n",
                        asr.audio_enc_ms, asr.prefill_ms, asr.decode_ms, asr.text.c_str());
            check(!asr.text.empty(), "ASR returned non-empty transcript");
        }

        // 4b. Full-Duplex StateHead (silence vs active speech vs finished utterance with trailing silence)
        {
            std::vector<float> sil(61440, 0.0f);
            auto st_sil = model.classify_duplex_state(sil, false, 0, 0);
            std::printf("[DUPLEX-STATE] silence: top=%s (sil=%.3f spk=%.3f eot=%.3f bc=%.3f int=%.3f ne=%.3f | en=%.3f) enc=%.1fms llm8=%.1fms head=%.2fms\n",
                        EdgeInStateReading::state_name(st_sil.top_state),
                        st_sil.probs[0], st_sil.probs[1], st_sil.probs[2], st_sil.probs[3], st_sil.probs[4], st_sil.probs[5],
                        st_sil.english_prob, st_sil.encode_ms, st_sil.llm8_ms, st_sil.head_ms);
            check(st_sil.probs[0] > 0.5f, "StateHead classifies silence as silence");

            // Mid-speech window (first 2.0 s of active speech, no trailing silence)
            const size_t mid_n = std::min<size_t>(pcm16k.size(), 32000u);
            auto st_mid = model.classify_duplex_state(std::span<const float>(pcm16k.data(), mid_n), false, 0, 0);
            std::printf("[DUPLEX-STATE] mid-speech: top=%s (sil=%.3f spk=%.3f eot=%.3f bc=%.3f int=%.3f ne=%.3f | en=%.3f) enc=%.1fms llm8=%.1fms head=%.2fms\n",
                        EdgeInStateReading::state_name(st_mid.top_state),
                        st_mid.probs[0], st_mid.probs[1], st_mid.probs[2], st_mid.probs[3], st_mid.probs[4], st_mid.probs[5],
                        st_mid.english_prob, st_mid.encode_ms, st_mid.llm8_ms, st_mid.head_ms);

            // Finished utterance + 0.8 s trailing silence -> DecisionHead at rest vs during playback
            std::vector<float> finished = pcm16k;
            finished.resize(finished.size() + 12800u, 0.0f);
            auto st_end = model.classify_duplex_state(finished, false, 5, 0);
            auto dec_rest = model.evaluate_duplex_decision(finished, st_end, false, 5, 50);
            auto st_int   = model.classify_duplex_state(std::span<const float>(pcm16k.data(), mid_n), true, 51, 0);
            auto dec_play = model.evaluate_duplex_decision(std::span<const float>(pcm16k.data(), mid_n), st_int, true, 0, 0);

            std::printf("[DUPLEX-STATE] end+0.8s sil: top=%s (sil=%.3f spk=%.3f eot=%.3f)\n",
                        EdgeInStateReading::state_name(st_end.top_state), st_end.probs[0], st_end.probs[1], st_end.probs[2]);
            std::printf("[DECISION] at_rest: action=%s (answer=%.3f listen=%.3f ignore=%.3f) head=%.3fms\n",
                        dec_rest.action.c_str(), dec_rest.probs[0], dec_rest.probs[1], dec_rest.probs[2], dec_rest.head_ms);
            std::printf("[DECISION] playing: action=%s (yield=%.3f cont=%.3f ignore=%.3f) head=%.3fms\n",
                        dec_play.action.c_str(), dec_play.probs[0], dec_play.probs[1], dec_play.probs[2], dec_play.head_ms);
            check(!dec_rest.action.empty() && !dec_play.action.empty(), "DecisionHead returned valid actions");
        }

        // 4c. Full Speech-to-Speech (Audio -> Thinker -> Talker + 5-group RP -> Stateful CodecStream -> 24 kHz WAV)
        {
            EdgeInGenOptions s2s_opts;
            s2s_opts.max_new_tokens    = 64;
            s2s_opts.temperature       = 0.0f;
            s2s_opts.synthesize_speech = true;
            s2s_opts.stream_chunk_f    = 4;
            auto s2s = model.generate_from_audio(pcm16k, "", s2s_opts);
            const double dur_s = static_cast<double>(s2s.audio.size()) / 24000.0;
            std::printf("[S2S] reply=\"%s\"\n"
                        "      enc=%.1fms prefill=%.1fms decode=%.1fms talker=%.1fms rp=%.1fms codec=%.1fms total=%.1fms -> %.2fs audio\n",
                        s2s.text.c_str(), s2s.audio_enc_ms, s2s.prefill_ms, s2s.decode_ms,
                        s2s.talker_ms, s2s.rp_ms, s2s.codec_ms, s2s.total_ms, dur_s);
            check(!s2s.text.empty() && !s2s.audio.empty(), "Speech-to-Speech produced text and audio");
            if (!s2s.audio.empty()) {
                write_wav_pcm16_file(wav_out_dir + "/02_s2s_reply.wav", s2s.audio, 24000);
            }
        }
    }

    if (g_fail == 0) {
        std::cout << "[PASS] test_edgein_omni passed all checks!\n";
        return 0;
    }
    std::cerr << "[FAIL] test_edgein_omni had " << g_fail << " failures.\n";
    return 1;
}
