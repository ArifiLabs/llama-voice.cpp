#include "llama_voice/kale_tts.hpp"
#include "llama_voice/platform.hpp"
#include "llama_voice/wav_io.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

bool load_npy_raw(const std::string & path, std::vector<uint8_t> & out_bytes) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[6];
    f.read(magic, 6);
    if (!f || std::memcmp(magic, "\x93NUMPY", 6) != 0) return false;
    uint8_t maj = 0, min = 0;
    f.read(reinterpret_cast<char *>(&maj), 1);
    f.read(reinterpret_cast<char *>(&min), 1);
    uint32_t hlen = 0;
    if (maj == 1) {
        uint16_t h16 = 0;
        f.read(reinterpret_cast<char *>(&h16), 2);
        hlen = h16;
    } else {
        f.read(reinterpret_cast<char *>(&hlen), 4);
    }
    f.seekg(hlen, std::ios::cur);
    const auto cur = f.tellg();
    f.seekg(0, std::ios::end);
    const auto end = f.tellg();
    f.seekg(cur);
    const size_t nbytes = static_cast<size_t>(end - cur);
    out_bytes.resize(nbytes);
    f.read(reinterpret_cast<char *>(out_bytes.data()), static_cast<std::streamsize>(nbytes));
    return static_cast<bool>(f);
}

std::vector<float> load_npy_f32(const std::string & path) {
    std::vector<uint8_t> raw;
    if (!load_npy_raw(path, raw) || raw.size() % 4 != 0) return {};
    std::vector<float> out(raw.size() / 4);
    std::memcpy(out.data(), raw.data(), raw.size());
    return out;
}

std::vector<int32_t> load_npy_i64_to_i32(const std::string & path) {
    std::vector<uint8_t> raw;
    if (!load_npy_raw(path, raw) || raw.size() % 8 != 0) return {};
    const size_t n = raw.size() / 8;
    std::vector<int32_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        int64_t v = 0;
        std::memcpy(&v, raw.data() + i * 8, 8);
        out[i] = static_cast<int32_t>(v);
    }
    return out;
}

double cosine_sim(const float * a, const float * b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na * nb) + 1e-18);
}

double snr_db(const float * a, const float * b, size_t n) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(a[i]) - b[i];
        sig += static_cast<double>(b[i]) * b[i];
        err += d * d;
    }
    return 10.0 * std::log10(sig / std::max(err, 1e-20));
}

double peak_rss_mb() {
    return llama_voice::platform::peak_rss_mb();
}

} // namespace

int main(int argc, char ** argv) {
    const std::string model_path  = (argc > 1) ? argv[1] : "models/kale-nano.gguf";
    const std::string golden_dir  = (argc > 2) ? argv[2] : "data/golden";
    int threads = 8;
    for (int i = 3; i < argc; ++i) {
        if (std::string(argv[i]) == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
    }

    if (argc <= 1 && (!std::filesystem::exists(model_path) || !std::filesystem::exists(golden_dir + "/kale_kenzie_short_ids.npy"))) {
        std::printf("SKIP: test_kale_tts (optional model/golden not present: %s)\n", model_path.c_str());
        return EXIT_SUCCESS;
    }

    llama_voice::KaleTtsModel model;
    llama_voice::KaleLoadOptions lopts;
    lopts.cpu_threads = threads;
    std::string err;
    if (!model.load(model_path, lopts, &err)) {
        std::fprintf(stderr, "FAIL: load(%s): %s\n", model_path.c_str(), err.c_str());
        return EXIT_FAILURE;
    }
    std::printf("Loaded %s (%zu voices, %d CPU threads, peak_rss=%.1f MB)\n",
                model_path.c_str(), model.voices().size(), threads, peak_rss_mb());

    // 1. Stage-by-stage golden parity against ONNX Runtime
    const auto ids        = load_npy_i64_to_i32(golden_dir + "/kale_kenzie_short_ids.npy");
    const auto g_bert     = load_npy_f32(golden_dir + "/kale_gold_bert_out.npy");
    const auto g_dur      = load_npy_f32(golden_dir + "/kale_gold_durations.npy");
    const auto g_f0       = load_npy_f32(golden_dir + "/kale_gold_f0.npy");
    const auto g_n        = load_npy_f32(golden_dir + "/kale_gold_n_pred.npy");
    const auto g_asr      = load_npy_f32(golden_dir + "/kale_gold_asr.npy");
    const auto g_dec      = load_npy_f32(golden_dir + "/kale_gold_dec_out.npy");
    const auto g_hout     = load_npy_f32(golden_dir + "/kale_gold_head_out.npy");
    const auto g_houtb    = load_npy_f32(golden_dir + "/kale_gold_head_out_b.npy");
    const auto g_harm     = load_npy_f32(golden_dir + "/kale_gold_harm_src.npy");
    const auto g_noise    = load_npy_f32(golden_dir + "/kale_gold_noise.npy");
    const auto g_wave     = load_npy_f32(golden_dir + "/kale_gold_waveform.npy");

    if (ids.empty() || g_wave.empty()) {
        std::fprintf(stderr, "FAIL: missing golden files in %s\n", golden_dir.c_str());
        return EXIT_FAILURE;
    }

    llama_voice::KaleSynthOptions sopts;
    sopts.voice = "kenzie";
    sopts.speed = 1.0f;

    // Warmup + parity check
    llama_voice::KaleDebugOutputs dbg;
    auto res = model.synthesize_ids(ids, sopts, g_noise.data(), &dbg);

    auto check_vec = [&](const char * label, const std::vector<float> & got, const std::vector<float> & ref, double min_cos) -> bool {
        if (got.size() != ref.size()) {
            std::fprintf(stderr, "[FAIL] %s size mismatch: got %zu vs ref %zu\n", label, got.size(), ref.size());
            return false;
        }
        const double c = cosine_sim(got.data(), ref.data(), got.size());
        const double s = snr_db(got.data(), ref.data(), got.size());
        std::printf("  [%-10s] cos=%.6f  SNR=%6.2f dB  (n=%zu)\n", label, c, s, got.size());
        if (c < min_cos) {
            std::fprintf(stderr, "[FAIL] %s cos %.6f < %.6f\n", label, c, min_cos);
            return false;
        }
        return true;
    };

    bool ok = true;
    ok &= check_vec("bert_out",   dbg.bert_out,   g_bert,  0.9995);

    int dur_mismatches = 0;
    if (dbg.durations.size() == g_dur.size()) {
        for (size_t i = 0; i < dbg.durations.size(); ++i) {
            if (dbg.durations[i] != static_cast<int32_t>(std::lround(g_dur[i]))) ++dur_mismatches;
        }
    } else {
        dur_mismatches = 999;
    }
    std::printf("  [%-10s] mismatches=%d / %zu (total T=%d)\n", "durations", dur_mismatches, g_dur.size(), res.num_frames);
    if (dur_mismatches > 0) ok = false;

    ok &= check_vec("f0",         dbg.f0,         g_f0,    0.9990);
    ok &= check_vec("n_pred",     dbg.n_pred,     g_n,     0.9990);
    ok &= check_vec("asr",        dbg.asr,        g_asr,   0.9990);
    ok &= check_vec("dec_out",    dbg.dec_out,    g_dec,   0.9990);
    ok &= check_vec("head_out",   dbg.head_out,   g_hout,  0.9990);
    ok &= check_vec("head_out_b", dbg.head_out_b, g_houtb, 0.9990);
    ok &= check_vec("harm_src",   dbg.harm_src,   g_harm,  0.9500);
    ok &= check_vec("waveform",   res.audio,      g_wave,  0.9990);

    // 2. Steady-state speed benchmark (pure C++20 English text -> IPA -> IDs -> WAV!)
    const std::string short_text = "All systems are online and operating within normal parameters.";
    const std::string med_text =
        "Local voice synthesis should be fast, private, and indistinguishable from studio audio. "
        "Running every neural layer natively in C plus plus eliminates Python overhead and keeps latency low.";

    auto r_short = model.synthesize(short_text, sopts);
    const double dur_s = static_cast<double>(r_short.audio.size()) / r_short.sample_rate;
    std::printf("  [E2E short ] %.2fs in %6.2f ms (RTF=%.4f, %.1fx RT) | fe=%.2f bert=%.2f pred=%.2f dec=%.2f voc=%.2f\n",
                dur_s, r_short.total_ms, r_short.total_ms / 1000.0 / dur_s, dur_s / (r_short.total_ms / 1000.0),
                r_short.frontend_ms, r_short.bert_ms, r_short.pred_ms, r_short.dec_ms, r_short.vocoder_ms);
    llama_voice::io::write_wav_f32(golden_dir + "/kale_native_kenzie_short.wav", r_short.audio, r_short.sample_rate);

    auto r_med = model.synthesize(med_text, sopts);
    const double dur_m = static_cast<double>(r_med.audio.size()) / r_med.sample_rate;
    std::printf("  [E2E medium] %.2fs in %6.2f ms (RTF=%.4f, %.1fx RT) | fe=%.2f bert=%.2f pred=%.2f dec=%.2f voc=%.2f\n",
                dur_m, r_med.total_ms, r_med.total_ms / 1000.0 / dur_m, dur_m / (r_med.total_ms / 1000.0),
                r_med.frontend_ms, r_med.bert_ms, r_med.pred_ms, r_med.dec_ms, r_med.vocoder_ms);
    llama_voice::io::write_wav_f32(golden_dir + "/kale_native_kenzie_medium.wav", r_med.audio, r_med.sample_rate);

    // Also test British voice ("jack") to exercise en-gb frontend & voice switch
    llama_voice::KaleSynthOptions jopts = sopts;
    jopts.voice = "jack";
    auto r_jack = model.synthesize(short_text, jopts);
    const double dur_j = static_cast<double>(r_jack.audio.size()) / r_jack.sample_rate;
    std::printf("  [E2E jack  ] %.2fs in %6.2f ms (RTF=%.4f, %.1fx RT) | peak_rss=%.1f MB\n",
                dur_j, r_jack.total_ms, r_jack.total_ms / 1000.0 / dur_j, dur_j / (r_jack.total_ms / 1000.0),
                peak_rss_mb());
    llama_voice::io::write_wav_f32(golden_dir + "/kale_native_jack_short.wav", r_jack.audio, r_jack.sample_rate);

    // Non-silence sanity check
    double rms_s = 0.0;
    for (float x : r_short.audio) rms_s += static_cast<double>(x) * x;
    rms_s = std::sqrt(rms_s / std::max<size_t>(1, r_short.audio.size()));
    if (rms_s < 0.02) {
        std::fprintf(stderr, "FAIL: E2E short RMS too low (%.5f)\n", rms_s);
        ok = false;
    }

    if (!ok) return EXIT_FAILURE;
    std::printf("PASS: test_kale_tts (pure C++20/ggml-cpu, peak_rss=%.1f MB)\n", peak_rss_mb());
    return EXIT_SUCCESS;
}
