#include "llama_voice/ap_bwe.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

double pearson_corr(const std::vector<float> & a, const std::vector<float> & b) {
    const size_t n = std::min(a.size(), b.size());
    if (n == 0) return 0.0;
    double ma = 0.0, mb = 0.0;
    for (size_t i = 0; i < n; ++i) { ma += a[i]; mb += b[i]; }
    ma /= static_cast<double>(n);
    mb /= static_cast<double>(n);
    double num = 0.0, da = 0.0, db = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double xa = a[i] - ma, xb = b[i] - mb;
        num += xa * xb;
        da  += xa * xa;
        db  += xb * xb;
    }
    return (da > 1e-18 && db > 1e-18) ? num / std::sqrt(da * db) : 0.0;
}

double rms_energy(const std::vector<float> & x, size_t beg, size_t end) {
    end = std::min(end, x.size());
    if (beg >= end) return 0.0;
    double s = 0.0;
    for (size_t i = beg; i < end; ++i) s += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    return std::sqrt(s / static_cast<double>(end - beg));
}

} // namespace

int main() {
    // 1. Negative load guard
    {
        llama_voice::ApBweModel m;
        std::string err;
        if (m.load("/nonexistent/ap_bwe.gguf", {}, &err) || m.is_loaded()) {
            std::fprintf(stderr, "FAIL: nonexistent model should not load\n");
            return 1;
        }
        if (llama_voice::ApBweModel::is_ap_bwe_gguf("/nonexistent/ap_bwe.gguf")) {
            std::fprintf(stderr, "FAIL: is_ap_bwe_gguf should return false for missing file\n");
            return 1;
        }
        std::printf("[PASS] 1. Invalid GGUF guard\n");
    }

    // 2. Auto-cutoff spectral rolloff detector (narrowband 3.2 kHz vs wideband 11 kHz)
    {
        const uint32_t sr = 48000;
        const size_t N = sr;
        std::vector<float> nb(N, 0.0f), wb(N, 0.0f);
        for (size_t i = 0; i < N; ++i) {
            const double t = static_cast<double>(i) / sr;
            nb[i] = static_cast<float>(0.25 * std::sin(2.0 * kPi * 600.0 * t) +
                                       0.20 * std::sin(2.0 * kPi * 1800.0 * t) +
                                       0.15 * std::sin(2.0 * kPi * 3400.0 * t));
            wb[i] = nb[i] + static_cast<float>(0.08 * std::sin(2.0 * kPi * 7000.0 * t) +
                                               0.06 * std::sin(2.0 * kPi * 11200.0 * t));
        }
        const float c_nb = llama_voice::ApBweModel::detect_cutoff_hz(nb, sr);
        const float c_wb = llama_voice::ApBweModel::detect_cutoff_hz(wb, sr);
        if (!(c_nb >= 3200.0f && c_nb <= 4200.0f)) {
            std::fprintf(stderr, "FAIL: narrowband cutoff expected 3200..4200 Hz, got %.1f\n", c_nb);
            return 1;
        }
        if (!(c_wb >= 10000.0f && c_wb <= 13000.0f)) {
            std::fprintf(stderr, "FAIL: wideband cutoff expected 10000..13000 Hz, got %.1f\n", c_wb);
            return 1;
        }
        std::printf("[PASS] 2. Auto-cutoff detector (nb=%.0f Hz, wb=%.0f Hz)\n", c_nb, c_wb);
    }

    // 3. Real GGUF model checks if models/ap-bwe-8k-48k-q8_0.gguf is present locally
    const std::string model_path = "models/ap-bwe-8k-48k-q8_0.gguf";
    if (!std::filesystem::exists(model_path)) {
        std::printf("[SKIP] 3..6. %s not present (CI-safe pass)\n", model_path.c_str());
        return 0;
    }

    if (!llama_voice::ApBweModel::is_ap_bwe_gguf(model_path)) {
        std::fprintf(stderr, "FAIL: is_ap_bwe_gguf returned false for %s\n", model_path.c_str());
        return 1;
    }

    llama_voice::ApBweModel m;
    llama_voice::ApBweLoadOptions lo;
    lo.use_vulkan  = false; // CPU-only inside unit test for deterministic zero-VRAM CI
    lo.cpu_threads = 2;
    std::string err;
    if (!m.load(model_path, lo, &err)) {
        std::fprintf(stderr, "FAIL: load %s failed: %s\n", model_path.c_str(), err.c_str());
        return 1;
    }

    // Build 1.2s speech-like harmonic test signal (0.2s silence + 0.8s multi-harmonic 220..3200 Hz + 0.2s silence)
    const uint32_t sr = 48000;
    const size_t N = static_cast<size_t>(sr * 1.2);
    std::vector<float> sig(N, 0.0f);
    for (size_t i = static_cast<size_t>(sr * 0.2); i < static_cast<size_t>(sr * 1.0); ++i) {
        const double t = static_cast<double>(i) / sr;
        double v = 0.0;
        for (int h = 1; h <= 12; ++h) {
            const double f = 220.0 * h;
            v += (0.12 / h) * std::sin(2.0 * kPi * f * t + 0.3 * h);
        }
        sig[i] = static_cast<float>(v);
    }

    // 3. Mix = 0.0 must be near-bit-exact STFT/iSTFT pass-through
    {
        llama_voice::ApBweOptions o;
        o.mix = 0.0f;
        o.soft_limit = false;
        const auto r = m.enhance_mono(sig, sr, o);
        const double c = pearson_corr(sig, r.left_48k);
        if (r.left_48k.size() != N || c < 0.9999) {
            std::fprintf(stderr, "FAIL: mix=0 pass-through corr=%.6f\n", c);
            return 1;
        }
        std::printf("[PASS] 3. Mix=0 STFT/iSTFT identity pass-through (corr=%.6f)\n", c);
    }

    // 4. Full restoration (mix=1.0, pause_gate=true): preserves speech, finite values, keeps silent tail quiet
    llama_voice::ApBweResult r_mono;
    {
        llama_voice::ApBweOptions o;
        o.mix        = 1.0f;
        o.pause_gate = true;
        r_mono = m.enhance_mono(sig, sr, o);
        if (r_mono.left_48k.size() != N) {
            std::fprintf(stderr, "FAIL: mono output size mismatch\n");
            return 1;
        }
        for (float v : r_mono.left_48k) {
            if (!std::isfinite(v)) {
                std::fprintf(stderr, "FAIL: non-finite sample in AP-BWE output\n");
                return 1;
            }
        }
        const double c_lo = pearson_corr(sig, r_mono.left_48k);
        const double sil_rms = rms_energy(r_mono.left_48k, 0, static_cast<size_t>(sr * 0.15));
        if (c_lo < 0.92 || sil_rms > 1e-3) {
            std::fprintf(stderr, "FAIL: mono BWE corr=%.4f sil_rms=%.6f\n", c_lo, sil_rms);
            return 1;
        }
        std::printf("[PASS] 4. Mono AP-BWE Q8_0 (corr=%.4f, silence_rms=%.6f, %.1f ms, %.2fx RT)\n",
                    c_lo, sil_rms, r_mono.total_ms, r_mono.rtf);
    }

    // 5. Batched stereo B=2 (dual-mono L==R must match mono output bit-closely, and Mid/Side mode must stay coherent)
    {
        llama_voice::ApBweOptions o;
        o.mix        = 1.0f;
        o.pause_gate = true;
        o.stereo_mid_side = false;
        const auto r_st = m.enhance_stereo(sig, sig, sr, o);
        const double c_lr = pearson_corr(r_st.left_48k, r_st.right_48k);
        const double c_sm = pearson_corr(r_st.left_48k, r_mono.left_48k);
        if (r_st.channels != 2 || r_st.right_48k.size() != N || c_lr < 0.9999 || c_sm < 0.9999) {
            std::fprintf(stderr, "FAIL: stereo dual-mono parity c_lr=%.6f c_sm=%.6f\n", c_lr, c_sm);
            return 1;
        }
        o.stereo_mid_side = true;
        const auto r_ms = m.enhance_stereo(sig, sig, sr, o);
        const double c_ms_lr = pearson_corr(r_ms.left_48k, r_ms.right_48k);
        if (c_ms_lr < 0.9999) {
            std::fprintf(stderr, "FAIL: stereo Mid/Side symmetry c_ms_lr=%.6f\n", c_ms_lr);
            return 1;
        }
        std::printf("[PASS] 5. Stereo batched B=2 (dual-mono c_lr=%.6f c_mono=%.6f, Mid/Side c_lr=%.6f, %.2fx RT)\n",
                    c_lr, c_sm, c_ms_lr, r_st.rtf);
    }

    return 0;
}
