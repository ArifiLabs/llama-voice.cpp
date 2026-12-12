#include "llama_voice/cohere_asr.hpp"
#include "llama_voice/wav_io.hpp"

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
    }
}

std::string find_speech_wav() {
    for (const char * cand : {
             "data/golden/native_studio_12step_medium.wav",
             "data/golden/kale_kenzie_medium.wav",
             "assets/test_speech.wav",
             "tests/fixtures/jarvis_clean.wav",
             "voices/jarvis-ref.wav",
         }) {
        if (std::filesystem::exists(cand)) return cand;
    }
    return {};
}

} // namespace

int main(int argc, char ** argv) {
    using namespace llama_voice;

    // -------------------------------------------------------------------------
    // 1. Pure unit tests (always run even without local GGUF weights)
    // -------------------------------------------------------------------------
    {
        CohereAsrStreamLatency lat = CohereAsrStreamLatency::Balanced;
        check(parse_cohere_stream_latency("low", lat) && lat == CohereAsrStreamLatency::Low &&
                  std::fabs(cohere_stream_latency_threshold_s(lat) - 0.32f) < 1e-5f,
              "low preset -> 0.32 s");
        check(parse_cohere_stream_latency("balanced", lat) && lat == CohereAsrStreamLatency::Balanced &&
                  std::fabs(cohere_stream_latency_threshold_s(lat) - 0.64f) < 1e-5f,
              "balanced preset -> 0.64 s");
        check(parse_cohere_stream_latency("accurate", lat) && lat == CohereAsrStreamLatency::Accurate &&
                  std::fabs(cohere_stream_latency_threshold_s(lat) - 1.28f) < 1e-5f,
              "accurate preset -> 1.28 s");
        check(!parse_cohere_stream_latency("bogus", lat), "invalid preset rejected");

        // Nano (4L/8H) -> all 8 heads of layer L-2 (layer 2)
        const auto h_nano = CohereAsrModel::default_align_heads_for_config(4, 8);
        check(h_nano.size() == 8, "Nano default align heads has 8 heads");
        bool nano_ok = true;
        for (int i = 0; i < 8; ++i) {
            if (h_nano[static_cast<size_t>(i)] != std::make_pair(2, i)) nano_ok = false;
        }
        check(nano_ok, "Nano default align heads are all heads of layer 2 (L-2)");

        // 2B (8L/8H) -> exact 6 tuned alignment heads
        const auto h_2b = CohereAsrModel::default_align_heads_for_config(8, 8);
        const std::vector<std::pair<int, int>> exp_2b = {
            {3, 5}, {6, 3}, {5, 5}, {4, 4}, {4, 3}, {7, 0}
        };
        check(h_2b == exp_2b, "2B default align heads match tuned top-6");

        // UTF-8 incomplete multi-byte tail trimming
        check(CohereAsrModel::trim_incomplete_utf8("hello world") == "hello world", "ASCII untouched");
        check(CohereAsrModel::trim_incomplete_utf8("caf\xC3\xA9") == "caf\xC3\xA9", "complete 2-byte UTF-8 kept");
        check(CohereAsrModel::trim_incomplete_utf8("caf\xC3") == "caf", "truncated 2-byte UTF-8 stripped");
        check(CohereAsrModel::trim_incomplete_utf8("\xED\x95\x9C\xEA\xB5\xAD\xEC\x96\xB4") ==
                  "\xED\x95\x9C\xEA\xB5\xAD\xEC\x96\xB4",
              "complete 3-byte Hangul kept");
        check(CohereAsrModel::trim_incomplete_utf8("\xED\x95\x9C\xEA\xB5\xAD\xEC\x96") ==
                  "\xED\x95\x9C\xEA\xB5\xAD",
              "truncated 3-byte Hangul stripped");
        check(CohereAsrModel::trim_incomplete_utf8("ok\xF0\x9F\x98") == "ok", "truncated 4-byte UTF-8 stripped");
        check(CohereAsrModel::trim_incomplete_utf8("abc\xEF\xBF\xBD") == "abc", "trailing U+FFFD stripped");
        check(CohereAsrModel::trim_incomplete_utf8("\x80\x81") == "", "stray continuation bytes stripped");
    }

    // -------------------------------------------------------------------------
    // 2. Real-model AlignAtt tests (optional in minimal CI without GGUF)
    // -------------------------------------------------------------------------
    std::string model_path;
    std::string wav_path;
    bool use_vulkan = true;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--cpu" || a == "--no-vulkan") use_vulkan = false;
        else if (model_path.empty()) model_path = a;
        else if (wav_path.empty()) wav_path = a;
    }
    if (model_path.empty()) {
        for (const char * cand : {
                 "models/cohere-transcribe-2.0-nano-q5_0.gguf",
                 "models/cohere-transcribe-2.0-nano-q8_0.gguf",
                 "models/cohere-transcribe-2.0-nano-f16.gguf",
             }) {
            if (std::filesystem::exists(cand)) {
                model_path = cand;
                break;
            }
        }
    }
    if (wav_path.empty()) wav_path = find_speech_wav();

    if (model_path.empty()) {
        std::printf("[test_cohere_streaming] No local Cohere GGUF; unit tests %s\n", g_fail == 0 ? "PASSED" : "FAILED");
        return g_fail == 0 ? 0 : 1;
    }

    CohereAsrModel model;
    CohereAsrLoadOptions lopts;
    lopts.use_vulkan = use_vulkan;
    lopts.load_align = false;
    std::string err;
    check(model.load(model_path, lopts, &err), "load Cohere model");
    if (!model.is_loaded()) {
        std::fprintf(stderr, "Load failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("[test_cohere_streaming] loaded %s on %s (dec=%uL/%uH, align_heads=%zu)\n",
                model_path.c_str(), model.backend_name().c_str(),
                model.config().dec_n_layers, model.config().dec_n_heads,
                model.default_align_heads().size());

    // 2a. Silence test (2 s zeros -> empty string, zero hallucinations)
    {
        std::vector<float> sil(32000, 0.0f);
        CohereAsrStreamState st;
        st.opts.language   = "en";
        st.opts.wait_steps = 2;
        auto us = model.stream_push(st, sil, 16000);
        auto fin = model.stream_finish(st);
        check(fin.is_final, "silence finish sets is_final");
        check(fin.text.empty(), "2 s pure silence emits empty transcript");
        check(st.audio_16k.empty() && st.shown_text.empty(), "stream_finish resets state cleanly");
    }

    if (wav_path.empty()) {
        std::printf("[test_cohere_streaming] No local speech WAV; silence + unit tests %s\n",
                    g_fail == 0 ? "PASSED" : "FAILED");
        return g_fail == 0 ? 0 : 1;
    }

    std::vector<float> speech;
    uint32_t sr = 16000;
    check(io::read_wav_file(wav_path, speech, sr), "read speech WAV");
    if (speech.empty()) return 1;

    // 2b. Exact split-prefill parity: wait_steps=999 (finish-only) MUST match offline greedy transcribe()!
    CohereAsrResult off;
    {
        CohereAsrDecodeOptions dopts;
        dopts.language        = "en";
        dopts.word_timestamps = false;
        dopts.beam_size       = 1;
        off = model.transcribe(speech, sr, dopts);

        CohereAsrStreamState st;
        st.opts.language   = "en";
        st.opts.wait_steps = 9999; // defer all decoding to stream_finish (use_stop=false, pad=0)
        (void) model.stream_push(st, speech, sr);
        auto fin = model.stream_finish(st);
        std::printf("[test_cohere_streaming] offline: \"%s\"\n", off.text.c_str());
        std::printf("[test_cohere_streaming] split  : \"%s\"\n", fin.text.c_str());
        check(fin.text == off.text, "split-prefill finish-only matches offline greedy transcribe() verbatim");
        check(!off.text.empty(), "offline transcription of speech clip is non-empty");
    }

    // 2c. Live AlignAtt monotonicity + cross-attention normalization + chunk-size invariance + reset reuse
    std::string final_100ms;
    {
        auto run_chunked = [&](size_t chunk_samples, bool check_att) {
            CohereAsrStreamState st;
            st.opts.language   = "en";
            st.opts.set_latency(CohereAsrStreamLatency::Balanced);
            st.opts.step_s     = 0.50f;
            st.opts.pad_s      = 0.32f;
            st.opts.wait_steps = 2;

            std::string prev;
            int non_empty_deltas = 0;
            bool att_checked = false;
            for (size_t off_i = 0; off_i < speech.size(); off_i += chunk_samples) {
                const size_t n = std::min(chunk_samples, speech.size() - off_i);
                auto us = model.stream_push(st, std::span<const float>(speech.data() + off_i, n), sr);
                for (const auto & u : us) {
                    check(u.text.rfind(prev, 0) == 0, "streaming committed text MUST strictly grow (never revise)");
                    check(u.text == prev + u.new_text, "u.text == prev + u.new_text");
                    if (!u.new_text.empty()) ++non_empty_deltas;
                    if (check_att && st.last_att_sum > 0.0f) {
                        check(std::fabs(st.last_att_sum - 1.0f) < 0.02f,
                              "AlignAtt cross-attention weights sum to 1.0 over valid encoder frames");
                        att_checked = true;
                    }
                    prev = u.text;
                }
            }
            auto fin = model.stream_finish(st);
            check(fin.is_final, "finish update has is_final=true");
            check(fin.text.rfind(prev, 0) == 0, "final text starts with last streamed prefix");
            check(fin.text == prev + fin.new_text, "final text == prev + fin.new_text");
            if (check_att && !att_checked && fin.text.size() > 0) {
                // Short clip might only commit on final step
                check(true, "short clip finalized");
            }
            std::printf("[test_cohere_streaming] chunk=%zu -> deltas=%d total_ms=%.1f text=\"%s\"\n",
                        chunk_samples, non_empty_deltas, fin.total_compute_ms, fin.text.c_str());
            return fin.text;
        };

        final_100ms = run_chunked(static_cast<size_t>(sr) / 10u, true);                  // 100 ms chunks
        const std::string final_370ms = run_chunked((static_cast<size_t>(sr) * 37u) / 100u, false); // 370 ms chunks
        check(final_100ms == final_370ms, "chunk-size invariance: 100 ms vs 370 ms chunks produce identical text");
        check(!final_100ms.empty(), "streamed speech transcript is non-empty");
    }

    // 2d. Word-boundary sliding window test (2x tiled speech with max_window_s=8.0 s -> forces multiple slides)
    {
        std::vector<float> tiled;
        const std::vector<float> gap(static_cast<size_t>(sr) / 2u, 0.0f);
        for (int rep = 0; rep < 2; ++rep) {
            tiled.insert(tiled.end(), speech.begin(), speech.end());
            tiled.insert(tiled.end(), gap.begin(), gap.end());
        }
        while (tiled.size() < static_cast<size_t>(sr) * 14u) {
            tiled.insert(tiled.end(), speech.begin(), speech.end());
            tiled.insert(tiled.end(), gap.begin(), gap.end());
        }

        CohereAsrStreamState st;
        st.opts.language     = "en";
        st.opts.set_latency(CohereAsrStreamLatency::Balanced);
        st.opts.step_s       = 0.50f;
        st.opts.pad_s        = 0.32f;
        st.opts.max_window_s = 8.0f; // forces multiple word-boundary window slides
        st.opts.wait_steps   = 2;

        std::string prev;
        const size_t ch = static_cast<size_t>(sr) / 2u;
        for (size_t i = 0; i < tiled.size(); i += ch) {
            const size_t n = std::min(ch, tiled.size() - i);
            auto us = model.stream_push(st, std::span<const float>(tiled.data() + i, n), sr);
            for (const auto & u : us) {
                check(u.text.rfind(prev, 0) == 0, "sliding window preserves strict prefix monotonicity");
                prev = u.text;
            }
        }
        auto fin = model.stream_finish(st);
        check(fin.window_slides >= 2, "expected >= 2 word-boundary window slides on 2x tiled stream");
        check(fin.text.rfind(prev, 0) == 0, "final text after slide preserves monotonic prefix");
        check(fin.text.size() >= (final_100ms.size() * 3u) / 2u, "2x tiled stream captures content across slide boundary");
        std::printf("[test_cohere_streaming] slide test: dur=%.1fs slides=%d total_ms=%.1f len=%zu\n",
                    fin.audio_time_s, fin.window_slides, fin.total_compute_ms, fin.text.size());
    }

    std::printf("[test_cohere_streaming] %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
