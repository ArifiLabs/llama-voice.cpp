#include "llama_voice/reverb_tts.hpp"
#include "llama_voice/wav_io.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/resource.h>
#include <vector>

namespace {

template <typename T>
bool load_npy(const std::string & path, std::vector<T> & out, std::vector<size_t> & shape) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[6];
    f.read(magic, 6);
    if (!f || std::memcmp(magic, "\x93NUMPY", 6) != 0) return false;
    uint8_t ver[2];
    f.read(reinterpret_cast<char *>(ver), 2);
    uint32_t hdr_len = 0;
    if (ver[0] == 1) {
        uint16_t h16 = 0;
        f.read(reinterpret_cast<char *>(&h16), 2);
        hdr_len = h16;
    } else {
        f.read(reinterpret_cast<char *>(&hdr_len), 4);
    }
    std::string hdr(hdr_len, '\0');
    f.read(hdr.data(), hdr_len);

    const size_t pos = hdr.find("'shape':");
    if (pos == std::string::npos) return false;
    const size_t lp = hdr.find('(', pos);
    const size_t rp = hdr.find(')', lp);
    if (lp == std::string::npos || rp == std::string::npos) return false;
    std::string inner = hdr.substr(lp + 1, rp - lp - 1);
    shape.clear();
    size_t i = 0;
    while (i < inner.size()) {
        while (i < inner.size() && (inner[i] == ' ' || inner[i] == ',')) ++i;
        if (i >= inner.size()) break;
        size_t j = i;
        while (j < inner.size() && inner[j] >= '0' && inner[j] <= '9') ++j;
        if (j > i) shape.push_back(static_cast<size_t>(std::stoull(inner.substr(i, j - i))));
        i = j;
    }
    size_t total = 1;
    for (size_t d : shape) total *= d;
    out.resize(total);
    return static_cast<bool>(f.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(total * sizeof(T))));
}

double max_rss_mb() {
    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return static_cast<double>(ru.ru_maxrss) / 1024.0;
}

} // namespace

int main(int argc, char ** argv) {
    const char * env_voice = std::getenv("LLAMA_VOICE_TEST_VOICE");
    std::string reverb_gguf = "models/reverb-tts-q8_0.gguf";
    std::string dac_gguf    = "models/higgs-dac-decoder-f16.gguf";
    std::string voice_json  = env_voice ? env_voice : "models/voices/en_male_narrator_1.json";
    std::string golden_dir  = "data/golden";
    bool use_vulkan = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--reverb" && i + 1 < argc) reverb_gguf = argv[++i];
        else if (a == "--dac" && i + 1 < argc) dac_gguf = argv[++i];
        else if (a == "--voice" && i + 1 < argc) voice_json = argv[++i];
        else if (a == "--golden-dir" && i + 1 < argc) golden_dir = argv[++i];
        else if (a == "--cpu") use_vulkan = false;
    }

    llama_voice::VoiceProfile voice;
    std::string err;
    if (!voice.load_auto(voice_json, &err)) {
        std::fprintf(stderr, "SKIP: voice profile not found (%s)\n", err.c_str());
        return EXIT_SUCCESS;
    }

    llama_voice::ReverbPipeline pipe;
    llama_voice::ReverbLoadOptions lopts;
    lopts.use_vulkan = use_vulkan;
    if (!pipe.load(reverb_gguf, dac_gguf, lopts, &err)) {
        std::fprintf(stderr, "FAIL: ReverbPipeline::load: %s\n", err.c_str());
        return EXIT_FAILURE;
    }

    const std::string utt_short  = "All systems are online and operating within normal parameters.";
    const std::string utt_medium =
        "Local voice synthesis should be fast, private, and indistinguishable from studio audio. "
        "Running every transformer layer and neural vocoder stage natively on the GPU eliminates "
        "Python overhead and keeps latency low.";

    // Gate 1: Exact BPE Tokenizer Parity vs HuggingFace Qwen2Tokenizer golden input_ids
    {
        const std::string prompt = llama_voice::BpeTokenizer::format_reverb_prompt(utt_short, voice.transcript, voice.language);
        const auto got_ids = pipe.acoustic_model().tokenizer().encode(prompt);
        std::vector<int32_t> ref_ids;
        std::vector<size_t> shape;
        if (load_npy(golden_dir + "/float32_fast_8step_short_input_ids.npy", ref_ids, shape)) {
            bool exact = (got_ids.size() == ref_ids.size());
            if (exact) {
                for (size_t i = 0; i < ref_ids.size(); ++i) {
                    if (got_ids[i] != ref_ids[i]) { exact = false; break; }
                }
            }
            std::printf("[Gate 1: BPE Tokenizer] %s (got=%zu ref=%zu)\n",
                        exact ? "PASS TOKENS_EXACT" : "FAIL", got_ids.size(), ref_ids.size());
            if (!exact) {
                std::fprintf(stderr, "Got: ");
                for (int32_t x : got_ids) std::fprintf(stderr, "%d ", x);
                std::fprintf(stderr, "\nRef: ");
                for (int32_t x : ref_ids) std::fprintf(stderr, "%d ", x);
                std::fprintf(stderr, "\n");
                return EXIT_FAILURE;
            }
        }
    }

    // Gate 2: Single-pass step-0 log_probs numerical parity vs PyTorch FP32 reference
    {
        std::vector<int32_t> ref_ids;
        std::vector<float> ref_lp;
        std::vector<size_t> s1, s2;
        if (load_npy(golden_dir + "/float32_fast_8step_short_input_ids.npy", ref_ids, s1) &&
            load_npy(golden_dir + "/fp32_step0_lp.npy", ref_lp, s2) && s2.size() == 3) {
            const int F = static_cast<int>(s2[1]);
            std::vector<int32_t> masked(static_cast<size_t>(8 * F), 1024);
            // Cast away const via non-const access — run via a fresh call or helper
            // Wait: pipe.acoustic_model() is const; load/call via non-const ReverbTtsModel? Let's call via const_cast only in test.
            auto & model = const_cast<llama_voice::ReverbTtsModel &>(pipe.acoustic_model());
            auto cand_lp = model.eval_cb01_log_probs(ref_ids, voice, masked, F);

            double dot = 0.0, nr = 0.0, nc = 0.0, sq_err = 0.0;
            float max_abs = 0.0f;
            for (size_t i = 0; i < ref_lp.size(); ++i) {
                const double r = ref_lp[i];
                const double c = cand_lp[i];
                dot    += r * c;
                nr     += r * r;
                nc     += c * c;
                const double d = c - r;
                sq_err += d * d;
                if (std::fabs(d) > max_abs) max_abs = static_cast<float>(std::fabs(d));
            }
            const double cos_sim = dot / std::sqrt(nr * nc + 1e-18);
            const double rmse    = std::sqrt(sq_err / static_cast<double>(ref_lp.size()));

            // Top-1 argmax agreement across [2, F] slots
            int top1_match = 0;
            const int total_slots = 2 * F;
            for (int slot = 0; slot < total_slots; ++slot) {
                const float * r_row = ref_lp.data() + static_cast<size_t>(slot) * 1024;
                const float * c_row = cand_lp.data() + static_cast<size_t>(slot) * 1024;
                int br = 0, bc = 0;
                for (int v = 1; v < 1024; ++v) {
                    if (r_row[v] > r_row[br]) br = v;
                    if (c_row[v] > c_row[bc]) bc = v;
                }
                if (br == bc) ++top1_match;
            }
            const double top1_pct = 100.0 * static_cast<double>(top1_match) / total_slots;
            const bool ok = cos_sim > 0.999 && top1_pct >= 85.0;
            std::printf("[Gate 2: Step-0 log_probs vs PyTorch FP32] %s | cos=%.6f rmse=%.4f max_abs=%.3f top1=%.1f%% (%d/%d)\n",
                        ok ? "PASS" : "FAIL", cos_sim, rmse, max_abs, top1_pct, top1_match, total_slots);
            if (!ok) return EXIT_FAILURE;
        }
    }

    // Gate 3: End-to-End Synthesis Benchmark (8-step & 12-step, short & medium)
    // Warmup one tiny utterance
    {
        llama_voice::SynthesisOptions wopt;
        wopt.sampler.steps = 8;
        (void) pipe.synthesize("Ready.", voice, wopt);
    }

    struct Case { const char * name; std::string text; int steps; float speed; const char * wav_file; };
    const std::vector<Case> cases = {
        {"fast_8step_short",    utt_short,  8,  1.04f, "native_fast_8step_short.wav"},
        {"studio_12step_short", utt_short,  12, 1.05f, "native_studio_12step_short.wav"},
        {"fast_8step_medium",   utt_medium, 8,  1.04f, "native_fast_8step_medium.wav"},
        {"studio_12step_medium",utt_medium, 12, 1.05f, "native_studio_12step_medium.wav"},
    };

    for (const auto & tc : cases) {
        llama_voice::SynthesisOptions sopt;
        sopt.sampler.steps           = tc.steps;
        sopt.sampler.polish_bias     = 0.8f;
        sopt.sampler.polish_guidance = 0.3f;
        sopt.sampler.speed           = tc.speed;
        sopt.sampler.seed            = 42;
        sopt.trim_silence            = true;
        sopt.studio_fx               = true;

        auto res = pipe.synthesize(tc.text, voice, sopt);
        const double audio_s = static_cast<double>(res.audio_f32.size()) / res.sample_rate;
        const double rtf     = (res.total_ms / 1000.0) / std::max(audio_s, 1e-6);

        llama_voice::io::write_wav_pcm16(golden_dir + "/" + tc.wav_file, res.audio_pcm16, res.sample_rate);

        std::printf(
            "  %-22s | audio=%.2fs (F=%d) | prefill=%5.1fms main=%5.1fms polish=%5.1fms dac=%5.1fms dsp=%4.2fms | TOTAL=%6.1fms (RTF=%.4f, %.1fx RT) | peak_rss=%.0fMB\n",
            tc.name,
            audio_s,
            res.llm_stats.target_frames,
            res.llm_stats.prefill_ms,
            res.llm_stats.main_steps_ms,
            res.llm_stats.polish_ms,
            res.dac_stats.total_ms,
            res.dsp_ms,
            res.total_ms,
            rtf,
            1.0 / rtf,
            max_rss_mb());

        double sq = 0.0;
        for (float v : res.audio_f32) sq += static_cast<double>(v) * static_cast<double>(v);
        const double rms = res.audio_f32.empty() ? 0.0 : std::sqrt(sq / static_cast<double>(res.audio_f32.size()));
        if (res.audio_f32.size() < 4800 || rms < 0.03) {
            std::fprintf(stderr, "FAIL: synthesized audio too short or silent for %s (n=%zu rms=%.4f)\n",
                         tc.name, res.audio_f32.size(), rms);
            return EXIT_FAILURE;
        }
    }

    std::printf("PASS: test_reverb_tts (backend=%s, peak_rss=%.1f MB)\n",
                pipe.acoustic_model().backend_name().c_str(), max_rss_mb());
    return EXIT_SUCCESS;
}
