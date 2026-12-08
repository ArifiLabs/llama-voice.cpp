#include "llama_voice/cohere_asr.hpp"
#include "llama_voice/hotwords.hpp"
#include "llama_voice/wav_io.hpp"

#include <cmath>
#include <cstdio>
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

} // namespace

int main(int argc, char ** argv) {
    // 1. Negative test: bad GGUF path must return false cleanly
    check(!llama_voice::CohereAsrModel::is_cohere_asr_gguf("/nonexistent/cohere.gguf"),
          "nonexistent path is_cohere_asr_gguf == false");
    // 1b. Weighted JSON/CSV hotwords parser + phonetic keyterm snap unit checks (0 hardcoded engine words)
    {
        auto j1 = llama_voice::parse_hotwords_spec(
            R"({"entries":[{"term":"Klaviyo","weight":9},{"term":"ArifiLabs","weight":8},{"term":"Supabase","weight":7}]})");
        check(j1.size() == 3 && j1[0].first == "Klaviyo" && j1[0].second > 1.3f, "parse Voice Use weighted vocabulary.json");
        auto j2 = llama_voice::parse_hotwords_spec(R"(["Wojciech", "PostHog", "Ninety One", "Render", "Fly.io"])");
        check(j2.size() == 5 && j2[0].first == "Wojciech", "parse JSON string array keyterms");
        auto csv = llama_voice::parse_hotwords_spec("Ecobee:1.4, ClickHouse\n# comment\nFennix");
        check(csv.size() == 3 && csv[0].first == "Ecobee" && csv[2].first == "Fennix", "parse CSV/newline + term:weight");

        std::vector<std::pair<std::string, float>> dict = {
            {"Klaviyo", 1.0f}, {"Supabase", 1.0f}, {"Fennix", 1.0f}, {"PostHog", 1.0f},
            {"Ninety One", 1.0f}, {"Render", 1.0f}, {"Fly.io", 1.0f}, {"ArifiLabs", 1.0f}
        };
        const std::string snapped = llama_voice::apply_phonetic_keyterm_snap(
            "Reminder: call Clavio about Superbase, Phoenix, post hog, 91, and renderandfly.io at Arify Labs.", dict);
        check(snapped.find("Reminder:") == 0, "common English 'Reminder' not overwritten by 'Render'");
        check(snapped.find("Klaviyo") != std::string::npos, "phonetic snap Clavio -> Klaviyo");
        check(snapped.find("Supabase") != std::string::npos, "phonetic snap Superbase -> Supabase");
        check(snapped.find("Fennix") != std::string::npos, "phonetic snap Phoenix -> Fennix");
        check(snapped.find("PostHog") != std::string::npos, "compound snap post hog -> PostHog");
        check(snapped.find("Ninety One") != std::string::npos, "cardinal snap 91 -> Ninety One");
        check(snapped.find("Render and Fly.io") != std::string::npos, "glued split renderandfly.io -> Render and Fly.io");
        check(snapped.find("ArifiLabs") != std::string::npos, "compound phonetic snap Arify Labs -> ArifiLabs");

        const std::string clean_sent = "Running a local voice assistant next to a loud kitchen fan. Normally, it falls apart.";
        check(llama_voice::apply_phonetic_keyterm_snap(clean_sent, dict) == clean_sent,
              "unrelated clean speech has ZERO false snaps");
    }
    {
        llama_voice::CohereAsrModel m;
        std::string err;
        check(!m.load("/nonexistent/cohere.gguf", {}, &err), "load fails on missing file");
        check(!m.is_loaded(), "is_loaded false after failed load");
    }

    // 2. Locate local Cohere Transcribe 2.0 Nano GGUF if present (optional in minimal CI)
    std::string model_path;
    std::string wav_path;
    bool use_vulkan = true;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--cpu" || a == "--no-vulkan") {
            use_vulkan = false;
        } else if (model_path.empty()) {
            model_path = a;
        } else if (wav_path.empty()) {
            wav_path = a;
        }
    }
    if (model_path.empty()) {
        for (const char * cand : {
                 "models/cohere-transcribe-2.0-nano-q8_0.gguf",
                 "models/cohere-transcribe-2.0-nano-q5_0.gguf",
                 "models/cohere-transcribe-2.0-nano-f16.gguf",
             }) {
            if (std::filesystem::exists(cand)) {
                model_path = cand;
                break;
            }
        }
    }

    if (model_path.empty()) {
        std::printf("[test_cohere_asr] No local Cohere ASR GGUF present; negative/API tests PASSED\n");
        return g_fail == 0 ? 0 : 1;
    }

    check(llama_voice::CohereAsrModel::is_cohere_asr_gguf(model_path), "is_cohere_asr_gguf detects valid file");

    llama_voice::CohereAsrModel model;
    llama_voice::CohereAsrLoadOptions lopts;
    lopts.use_vulkan = use_vulkan;
    std::string err;
    check(model.load(model_path, lopts, &err), "CohereAsrModel::load succeeds");
    if (!model.is_loaded()) {
        std::fprintf(stderr, "Load error: %s\n", err.c_str());
        return 1;
    }

    std::printf("[test_cohere_asr] loaded %s on backend=%s (enc=%uL/%ud dec=%uL/%ud align=%d)\n",
                model_path.c_str(), model.backend_name().c_str(),
                model.config().enc_n_layers, model.config().enc_d_model,
                model.config().dec_n_layers, model.config().dec_d_model,
                model.config().has_align ? 1 : 0);

    // 3. Tokenizer round-trip check
    {
        auto toks = model.encode_phrase("Running a local voice assistant");
        check(!toks.empty(), "encode_phrase produces non-empty tokens");
        auto dec = model.decode_tokens(toks);
        std::printf("[test_cohere_asr] BPE round-trip (%zu toks): '%s'\n", toks.size(), dec.c_str());
        check(dec == "Running a local voice assistant", "BPE encode/decode exact round-trip");
    }

    // 4. Transcribe optional WAV path (argv[2]) or 1s silence smoke test
    std::vector<float> audio;
    uint32_t sr = 16000;
    if (!wav_path.empty()) {
        check(llama_voice::io::read_wav_file(wav_path, audio, sr), "read input WAV");
    } else {
        audio.assign(16000, 0.0f);
    }

    // Verbatim greedy + word timestamps
    {
        llama_voice::CohereAsrDecodeOptions dopts;
        dopts.language        = "en";
        dopts.clean_mode      = false;
        dopts.word_timestamps = model.config().has_align;
        dopts.beam_size       = 1;
        auto res = model.transcribe(audio, sr, dopts);
        const double rtf = (res.total_ms / 1000.0) / std::max(1e-6, res.audio_s);
        std::printf("[test_cohere_asr] [verbatim greedy] audio=%.2fs -> mel=%.1fms enc=%.1fms dec=%.1fms align=%.1fms total=%.1fms (%.1fx RT, %zu toks, %zu words)\n",
                    res.audio_s, res.mel_ms, res.encode_ms, res.decode_ms, res.align_ms, res.total_ms,
                    1.0 / std::max(1e-6, rtf), res.tokens.size(), res.words.size());
        std::printf("[test_cohere_asr] text: \"%s\"\n", res.text.c_str());
        if (!res.words.empty()) {
            std::printf("[test_cohere_asr] words[0..min(5)]:");
            for (size_t i = 0; i < std::min<size_t>(5, res.words.size()); ++i) {
                std::printf(" [%s %.2f-%.2fs]", res.words[i].word.c_str(), res.words[i].start_s, res.words[i].end_s);
            }
            std::printf("\n");
            // Verify monotonic non-overlapping word timestamps
            bool mono = true;
            for (size_t i = 0; i < res.words.size(); ++i) {
                if (res.words[i].end_s < res.words[i].start_s) mono = false;
                if (i > 0 && res.words[i].start_s + 1e-6 < res.words[i - 1].end_s) mono = false;
            }
            check(mono, "word timestamps are monotonic and non-overlapping");
        }
        if (!wav_path.empty()) {
            check(!res.text.empty(), "verbatim transcription of speech WAV is non-empty");
            // Second warm run (post lazy Vulkan pipeline warmup) + determinism check
            auto res2 = model.transcribe(audio, sr, dopts);
            const double rtf2 = (res2.total_ms / 1000.0) / std::max(1e-6, res2.audio_s);
            std::printf("[test_cohere_asr] [WARM verbatim greedy] audio=%.2fs -> mel=%.1fms enc=%.1fms dec=%.1fms align=%.1fms total=%.1fms (%.1fx RT)\n",
                        res2.audio_s, res2.mel_ms, res2.encode_ms, res2.decode_ms, res2.align_ms, res2.total_ms,
                        1.0 / std::max(1e-6, rtf2));
            check(res2.text == res.text, "warm greedy transcription matches cold bit-for-bit");
        }
    }

    // Clean dictation mode + Tree-KV Beam Search (beam=3) + Hotword check
    if (!wav_path.empty()) {
        llama_voice::CohereAsrDecodeOptions dopts;
        dopts.language   = "en";
        dopts.clean_mode = true;
        dopts.beam_size  = 3;
        model.set_hotwords({"ArifiLabs", "Ecobee", "Wojciech"});
        auto res  = model.transcribe(audio, sr, dopts);
        auto res2 = model.transcribe(audio, sr, dopts);
        const double rtf2 = (res2.total_ms / 1000.0) / std::max(1e-6, res2.audio_s);
        std::printf("[test_cohere_asr] [WARM clean beam=3 + 3 hotwords] mel=%.1fms enc=%.1fms dec=%.1fms total=%.1fms (%.1fx RT) text: \"%s\"\n",
                    res2.mel_ms, res2.encode_ms, res2.decode_ms, res2.total_ms, 1.0 / std::max(1e-6, rtf2), res2.text.c_str());
        check(res2.text == res.text, "warm beam=3 transcription matches cold");
        check(res.text.find("ArifiLabs") == std::string::npos &&
              res.text.find("Ecobee") == std::string::npos &&
              res.text.find("Wojciech") == std::string::npos,
              "unrelated hotwords cause ZERO hallucinations (refund-on-abort)");

        // Cached 24-layer Conformer acoustic LLR check (0 extra encoder passes, ~4 ms)
        const std::vector<int32_t> true_toks(
            res.tokens.begin(),
            res.tokens.begin() + std::min<size_t>(res.tokens.size(), 6));
        const auto fake_toks = model.encode_phrase("Hey Jarvis turn off the lamp");
        if (!true_toks.empty() && !fake_toks.empty()) {
            auto sc_true = model.score_phrase_cached(true_toks);
            auto sc_fake = model.score_phrase_cached(fake_toks);
            std::printf("[test_cohere_asr] [cached LLR] true=%.2f (min=%.2f, mg=%.2f, %.2fms) vs unrelated=%.2f (min=%.2f, %.2fms)\n",
                        sc_true.avg_logprob, sc_true.min_tok_logprob, sc_true.avg_margin, sc_true.ms,
                        sc_fake.avg_logprob, sc_fake.min_tok_logprob, sc_fake.ms);
            check(sc_true.avg_logprob > -0.5f && sc_true.avg_margin > -0.2f,
                  "cached Conformer LLR matches greedy decode probabilities on true prefix");
            check(sc_true.avg_logprob > sc_fake.avg_logprob + 4.0f,
                  "cached Conformer LLR strongly prefers true phrase over unrelated phrase");
        }
    }

    if (g_fail == 0) {
        std::printf("test_cohere_asr: ALL PASSED\n");
        return 0;
    }
    return 1;
}
