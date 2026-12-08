#include "llama_voice/higgs_dac.hpp"
#include "llama_voice/wav_io.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

// Minimal .npy loader for 1D/2D int32 or float32 C-contiguous arrays (used by golden parity tests).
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

    // Parse shape tuple "(a, b, ...)"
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
        if (j > i) {
            shape.push_back(static_cast<size_t>(std::stoull(inner.substr(i, j - i))));
        }
        i = j;
    }
    size_t total = 1;
    for (size_t d : shape) total *= d;
    out.resize(total);
    return static_cast<bool>(f.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(total * sizeof(T))));
}

struct Parity {
    float max_abs   = 0.0f;
    float rmse      = 0.0f;
    float snr_db    = 0.0f;
    float pearson_r = 0.0f;
};

Parity compute_parity(const std::vector<float> & ref, const std::vector<float> & cand) {
    Parity p{};
    const size_t n = std::min(ref.size(), cand.size());
    double sum_r = 0.0, sum_c = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sum_r += ref[i];
        sum_c += cand[i];
    }
    const double mean_r = sum_r / static_cast<double>(n);
    const double mean_c = sum_c / static_cast<double>(n);

    double err_sq = 0.0, sig_sq = 0.0, cov = 0.0, vr = 0.0, vc = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double r = ref[i];
        const double c = cand[i];
        const float d  = static_cast<float>(std::fabs(c - r));
        if (d > p.max_abs) p.max_abs = d;
        err_sq += static_cast<double>(d) * static_cast<double>(d);
        sig_sq += r * r;
        const double dr = r - mean_r;
        const double dc = c - mean_c;
        cov += dr * dc;
        vr  += dr * dr;
        vc  += dc * dc;
    }
    p.rmse      = static_cast<float>(std::sqrt(err_sq / static_cast<double>(n)));
    p.snr_db    = (err_sq == 0.0) ? 999.0f : static_cast<float>(10.0 * std::log10(sig_sq / err_sq));
    p.pearson_r = static_cast<float>(cov / std::sqrt(vr * vc + 1e-18));
    return p;
}

} // namespace

int main(int argc, char ** argv) {
    std::string gguf_path  = "models/higgs-dac-decoder-f32.gguf";
    std::string codes_path = "data/golden/float32_fast_8step_short_gen_codes.npy";
    std::string ref_path   = "data/golden/float32_fast_8step_short_raw_audio.npy";
    std::string wav_out;
    bool use_vulkan = true;
    int  iters      = 3;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) gguf_path = argv[++i];
        else if (a == "--codes" && i + 1 < argc) codes_path = argv[++i];
        else if (a == "--ref" && i + 1 < argc) ref_path = argv[++i];
        else if (a == "--wav-out" && i + 1 < argc) wav_out = argv[++i];
        else if (a == "--cpu") use_vulkan = false;
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
    }

    std::vector<int32_t> codes;
    std::vector<size_t> cshape;
    if (!load_npy(codes_path, codes, cshape) || cshape.size() != 2 || cshape[0] != 8) {
        std::fprintf(stderr, "SKIP: golden codes not found at %s (run bench/profile_reverb_baseline.py first)\n", codes_path.c_str());
        return EXIT_SUCCESS;
    }

    std::vector<float> ref_audio;
    std::vector<size_t> rshape;
    if (!load_npy(ref_path, ref_audio, rshape)) {
        std::fprintf(stderr, "FAIL: missing golden ref audio at %s\n", ref_path.c_str());
        return EXIT_FAILURE;
    }

    llama_voice::HiggsDacDecoder dac;
    std::string err;
    llama_voice::HiggsDacLoadOptions opts;
    opts.use_vulkan = use_vulkan;
    if (!dac.load(gguf_path, opts, &err)) {
        std::fprintf(stderr, "FAIL: HiggsDacDecoder::load: %s\n", err.c_str());
        return EXIT_FAILURE;
    }

    const size_t n_frames = cshape[1];
    llama_voice::HiggsDacDecodeStats stats{};
    // Warmup 1 pass
    auto wav = dac.decode(codes, n_frames, &stats);
    const double warmup_ms = stats.total_ms;

    double sum_compute_ms = 0.0, sum_total_ms = 0.0;
    for (int it = 0; it < iters; ++it) {
        wav = dac.decode(codes, n_frames, &stats);
        sum_compute_ms += stats.compute_ms;
        sum_total_ms   += stats.total_ms;
    }
    const double avg_compute_ms = sum_compute_ms / std::max(iters, 1);
    const double avg_total_ms   = sum_total_ms / std::max(iters, 1);
    const double audio_s        = static_cast<double>(wav.size()) / static_cast<double>(dac.config().sample_rate);
    const double rtf            = (avg_total_ms / 1000.0) / audio_s;

    if (!wav_out.empty()) {
        llama_voice::io::write_wav_f32(wav_out, wav, dac.config().sample_rate);
    }

    const auto p = compute_parity(ref_audio, wav);
    std::printf(
        "HiggsDAC [%s] (%s)\n"
        "  frames=%zu samples=%zu (%.2fs @ %uHz) | warmup=%.2f ms | avg compute=%.2f ms total=%.2f ms (RTF=%.4f, %.1fx realtime)\n"
        "  Parity vs PyTorch FP32: SNR=%.2f dB | pearson_r=%.6f | rmse=%.3e | max_abs=%.3e\n",
        dac.backend_name().c_str(),
        gguf_path.c_str(),
        n_frames,
        wav.size(),
        audio_s,
        dac.config().sample_rate,
        warmup_ms,
        avg_compute_ms,
        avg_total_ms,
        rtf,
        1.0 / rtf,
        p.snr_db,
        p.pearson_r,
        p.rmse,
        p.max_abs);

    if (wav.size() != ref_audio.size()) {
        std::fprintf(stderr, "FAIL: sample count mismatch %zu vs %zu\n", wav.size(), ref_audio.size());
        return EXIT_FAILURE;
    }
    if (p.snr_db < 40.0f || p.pearson_r < 0.9995f) {
        std::fprintf(stderr, "FAIL: parity below threshold (SNR=%.2f dB, r=%.6f)\n", p.snr_db, p.pearson_r);
        return EXIT_FAILURE;
    }

    // Verify exact FIR-halo chunked streaming decode (chunk=32, halo=10) matches full decode!
    {
        std::vector<float> stitched;
        stitched.reserve(wav.size());
        llama_voice::HiggsDacDecodeStats cstats{};
        // 1 warmup pass so Vulkan pipeline compile doesn't distort first-chunk TTFA measurement
        (void) dac.decode_chunked(codes, n_frames, nullptr, 32, 10, nullptr);
        const auto tc0 = std::chrono::steady_clock::now();
        double first_chunk_ms = 0.0;
        int n_chunks = 0;
        const bool cok = dac.decode_chunked(
            codes,
            n_frames,
            [&](std::span<const float> ch) -> bool {
                if (n_chunks == 0) {
                    first_chunk_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
                }
                ++n_chunks;
                stitched.insert(stitched.end(), ch.begin(), ch.end());
                return true;
            },
            /*chunk_frames=*/32,
            /*halo_frames=*/10,
            &cstats);
        if (!cok || stitched.size() != wav.size()) {
            std::fprintf(stderr, "FAIL: decode_chunked size mismatch %zu vs %zu\n", stitched.size(), wav.size());
            return EXIT_FAILURE;
        }
        const auto cp = compute_parity(wav, stitched);
        std::printf(
            "  Chunked FIR-halo (32/10): chunks=%d first_chunk=%.2f ms total=%.2f ms | vs full: SNR=%.2f dB r=%.6f max_abs=%.3e\n",
            n_chunks, first_chunk_ms, cstats.total_ms, cp.snr_db, cp.pearson_r, cp.max_abs);
        if (cp.snr_db < 40.0f || cp.pearson_r < 0.9999f) {
            std::fprintf(stderr, "FAIL: chunked streaming parity below threshold (SNR=%.2f dB, r=%.6f)\n", cp.snr_db, cp.pearson_r);
            return EXIT_FAILURE;
        }
    }
    std::printf("PASS: test_higgs_dac\n");
    return EXIT_SUCCESS;
}
