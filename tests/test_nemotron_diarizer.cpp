#include "llama_voice/nemotron_diarizer.hpp"
#include "llama_voice/wav_io.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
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

struct RttmSeg {
    double      t0 = 0.0;
    double      t1 = 0.0;
    std::string spk;
};

std::vector<RttmSeg> load_rttm(const std::string & path) {
    std::vector<RttmSeg> out;
    std::ifstream ifs(path);
    std::string line;
    while (std::getline(ifs, line)) {
        std::istringstream iss(line);
        std::string kind, uri, ch, t0_s, dur_s, na1, na2, spk;
        if (!(iss >> kind >> uri >> ch >> t0_s >> dur_s >> na1 >> na2 >> spk)) continue;
        if (kind != "SPEAKER") continue;
        const double t0  = std::stod(t0_s);
        const double dur = std::stod(dur_s);
        out.push_back({t0, t0 + dur, spk});
    }
    return out;
}

// Computes exact frame-level DER (10 ms grid, optional forgiveness collar, optimal 1-to-1 speaker mapping).
struct DerReport {
    double der          = 1.0;
    double miss_rate    = 0.0;
    double fa_rate      = 0.0;
    double conf_rate    = 0.0;
    int    ref_speakers = 0;
    int    hyp_speakers = 0;
};

DerReport compute_der(const std::vector<RttmSeg> & ref,
                      const std::vector<NemotronDiarSegment> & hyp,
                      double total_s,
                      double collar_s = 0.25) {
    constexpr double dt = 0.01;
    const int n_frames = static_cast<int>(std::ceil(total_s / dt));

    std::map<std::string, int> ref_map;
    for (const auto & s : ref) {
        if (!ref_map.count(s.spk)) {
            int id = static_cast<int>(ref_map.size());
            ref_map[s.spk] = id;
        }
    }
    std::map<int, int> hyp_map;
    for (const auto & s : hyp) {
        if (!hyp_map.count(s.speaker_id)) {
            int id = static_cast<int>(hyp_map.size());
            hyp_map[s.speaker_id] = id;
        }
    }

    const int n_ref = static_cast<int>(ref_map.size());
    const int n_hyp = static_cast<int>(hyp_map.size());

    // Build collar exclusion mask around reference boundaries
    std::vector<uint8_t> skip(static_cast<size_t>(n_frames), 0);
    if (collar_s > 0.0) {
        for (const auto & s : ref) {
            for (double b : {s.t0, s.t1}) {
                const int f0 = std::max(0, static_cast<int>(std::floor((b - collar_s) / dt)));
                const int f1 = std::min(n_frames, static_cast<int>(std::ceil((b + collar_s) / dt)));
                for (int f = f0; f < f1; ++f) skip[static_cast<size_t>(f)] = 1;
            }
        }
    }

    std::vector<uint16_t> ref_mask(static_cast<size_t>(n_frames), 0);
    for (const auto & s : ref) {
        const int sid = ref_map[s.spk];
        const int f0 = std::clamp(static_cast<int>(std::floor(s.t0 / dt)), 0, n_frames);
        const int f1 = std::clamp(static_cast<int>(std::ceil(s.t1 / dt)), 0, n_frames);
        for (int f = f0; f < f1; ++f) ref_mask[static_cast<size_t>(f)] |= static_cast<uint16_t>(1u << sid);
    }

    std::vector<uint16_t> hyp_mask(static_cast<size_t>(n_frames), 0);
    for (const auto & s : hyp) {
        const int sid = hyp_map[s.speaker_id];
        const int f0 = std::clamp(static_cast<int>(std::floor(s.start_s / dt)), 0, n_frames);
        const int f1 = std::clamp(static_cast<int>(std::ceil(s.end_s / dt)), 0, n_frames);
        for (int f = f0; f < f1; ++f) hyp_mask[static_cast<size_t>(f)] |= static_cast<uint16_t>(1u << sid);
    }

    // Co-occurrence matrix [n_ref x n_hyp]
    std::vector<std::vector<int>> co(static_cast<size_t>(n_ref), std::vector<int>(static_cast<size_t>(n_hyp), 0));
    for (int f = 0; f < n_frames; ++f) {
        if (skip[static_cast<size_t>(f)]) continue;
        const uint16_t rm = ref_mask[static_cast<size_t>(f)];
        const uint16_t hm = hyp_mask[static_cast<size_t>(f)];
        for (int r = 0; r < n_ref; ++r) {
            if (!(rm & (1u << r))) continue;
            for (int h = 0; h < n_hyp; ++h) {
                if (hm & (1u << h)) ++co[static_cast<size_t>(r)][static_cast<size_t>(h)];
            }
        }
    }

    // Exact optimal bipartite matching over small n_ref, n_hyp (<= 8)
    const int dim = std::max(n_ref, n_hyp);
    std::vector<int> perm(static_cast<size_t>(dim));
    std::iota(perm.begin(), perm.end(), 0);
    std::vector<int> best_perm = perm;
    int best_score = -1;
    if (dim <= 8) {
        do {
            int sc = 0;
            for (int r = 0; r < n_ref; ++r) {
                const int h = perm[static_cast<size_t>(r)];
                if (h < n_hyp) sc += co[static_cast<size_t>(r)][static_cast<size_t>(h)];
            }
            if (sc > best_score) {
                best_score = sc;
                best_perm  = perm;
            }
        } while (std::next_permutation(perm.begin(), perm.end()));
    }

    std::vector<int> ref_to_hyp(static_cast<size_t>(n_ref), -1);
    for (int r = 0; r < n_ref; ++r) {
        if (best_perm[static_cast<size_t>(r)] < n_hyp) {
            ref_to_hyp[static_cast<size_t>(r)] = best_perm[static_cast<size_t>(r)];
        }
    }

    int64_t total_ref = 0, miss = 0, fa = 0, conf = 0;
    for (int f = 0; f < n_frames; ++f) {
        if (skip[static_cast<size_t>(f)]) continue;
        const uint16_t rm = ref_mask[static_cast<size_t>(f)];
        const uint16_t hm = hyp_mask[static_cast<size_t>(f)];
        int nr = 0, nh = 0, matched = 0;
        for (int r = 0; r < n_ref; ++r) {
            if (rm & (1u << r)) {
                ++nr;
                const int h = ref_to_hyp[static_cast<size_t>(r)];
                if (h >= 0 && (hm & (1u << h))) ++matched;
            }
        }
        for (int h = 0; h < n_hyp; ++h) {
            if (hm & (1u << h)) ++nh;
        }
        total_ref += nr;
        if (nr > nh) miss += (nr - nh);
        if (nh > nr) fa   += (nh - nr);
        conf += std::min(nr, nh) - matched;
    }

    DerReport rep;
    rep.ref_speakers = n_ref;
    rep.hyp_speakers = n_hyp;
    if (total_ref > 0) {
        rep.miss_rate = static_cast<double>(miss) / static_cast<double>(total_ref);
        rep.fa_rate   = static_cast<double>(fa)   / static_cast<double>(total_ref);
        rep.conf_rate = static_cast<double>(conf) / static_cast<double>(total_ref);
        rep.der       = rep.miss_rate + rep.fa_rate + rep.conf_rate;
    }
    return rep;
}

std::string find_file(const std::vector<std::string> & cands) {
    for (const auto & p : cands) {
        if (!p.empty() && fs::exists(p)) return p;
    }
    return {};
}

} // namespace

int main() {
    // 1. Unit tests for geometry validation, hysteresis binarization, and RTTM/JSON/SRT output.
    {
        auto g_stream = NemotronDiarGeometry::from_preset("streaming");
        auto g_fast   = NemotronDiarGeometry::from_preset("low_latency");
        auto g_off    = NemotronDiarGeometry::from_preset("offline");
        std::string err;
        check(g_stream.validate(8, 1, 5000, &err), "streaming geometry valid: " + err);
        check(g_fast.validate(8, 1, 5000, &err),   "low_latency geometry valid: " + err);
        check(g_off.validate(8, 1, 5000, &err),    "offline geometry valid: " + err);

        // Synthetic 2-speaker timeline with overlap: spk0 [0.5..3.0s], spk1 [2.0..4.5s]
        constexpr int n_frames = 500; // 5.0 s @ 10 ms
        constexpr int n_spk    = 8;
        std::vector<float> probs(static_cast<size_t>(n_frames) * n_spk, 0.01f);
        for (int f = 50; f < 300; ++f)  probs[static_cast<size_t>(f) * n_spk + 0] = 0.92f;
        for (int f = 200; f < 450; ++f) probs[static_cast<size_t>(f) * n_spk + 1] = 0.88f;

        auto segs = nemotron_diar_segments_from_probs(probs.data(), n_frames, n_spk, 0.01);
        check(segs.size() == 2, "synthetic overlap produces 2 segments");
        if (segs.size() == 2) {
            check(segs[0].speaker_id == 0 && segs[1].speaker_id == 1, "segment speaker ordering");
            check(segs[0].end_s > segs[1].start_s, "segments reflect real overlap");
        }

        NemotronDiarResult r;
        r.n_frames         = n_frames;
        r.num_speakers     = n_spk;
        r.sec_per_frame    = 0.01;
        r.frame_probs      = probs;
        r.segments         = segs;
        r.audio_duration_s = 5.0;
        check(r.speaker_for_time(1.0, 1.5) == 0, "speaker_for_time spk0");
        check(r.speaker_for_time(3.5, 4.0) == 1, "speaker_for_time spk1");
        check(r.active_speakers_at(2.5) == 2,    "active_speakers_at detects overlap == 2");
        check(r.active_speakers_at(0.1) == 0,    "active_speakers_at detects silence == 0");

        const std::string rttm = r.to_rttm("demo");
        const std::string json = r.to_json();
        const std::string srt  = r.to_srt();
        check(rttm.find("SPEAKER demo 1") != std::string::npos, "RTTM format valid");
        check(json.find("\"nemotron-3-diarization\"") != std::string::npos, "JSON format valid");
        check(srt.find("-->") != std::string::npos, "SRT format valid");
    }

    // 2. Real model verification against official NVIDIA AMI ground truth (Vulkan0 + CPU).
    const char * env_dir   = std::getenv("LLAMA_VOICE_MODELS_DIR");
    const std::string mdir = (env_dir && *env_dir) ? std::string(env_dir) : "models";
    const char * env_model = std::getenv("NEMOTRON_DIAR_GGUF");
    const std::string model_path = find_file({
        env_model ? std::string(env_model) : std::string(),
        mdir + "/Nemotron-3-Diarization.q8_0.gguf"
    });
    const std::string wav_path = find_file({
        mdir + "/test-fixtures/nemotron-diar/ami_en2002d_2132.wav"
    });
    const std::string rttm_path = find_file({
        mdir + "/test-fixtures/nemotron-diar/ami_en2002d_2132.rttm"
    });

    if (model_path.empty() || wav_path.empty()) {
        std::cout << "[SKIP] Nemotron-3-Diarization GGUF or AMI WAV not present; unit tests passed.\n";
        return g_fail == 0 ? 0 : 1;
    }

    std::vector<float> wav_samples;
    uint32_t wav_sr = 0;
    std::string err;
    check(io::read_wav_file(wav_path, wav_samples, wav_sr), "read AMI wav: " + wav_path);
    check(wav_sr == 16000 && !wav_samples.empty(), "AMI wav is 16 kHz mono");
    const auto ref_rttm = !rttm_path.empty() ? load_rttm(rttm_path) : std::vector<RttmSeg>{};

    // 2A. Vulkan0 (GPU) offline + streaming + low-latency on real 60 s AMI meeting
    NemotronDiarizerModel gpu_model;
    NemotronDiarLoadOptions gpu_opts;
    gpu_opts.use_vulkan = true;
    check(gpu_model.load(model_path, gpu_opts, &err), "load Nemotron-3-Diarization GPU: " + err);
    if (!gpu_model.is_loaded()) return 1;

    // Warmup + timed offline pass
    auto off_warm = gpu_model.diarize_offline(std::span<const float>(wav_samples).subspan(0, 16000 * 5));
    check(off_warm.n_frames > 400, "warmup produced 10 ms frames");

    auto off_res = gpu_model.diarize_offline(wav_samples);
    const double off_rtf = off_res.total_ms / (off_res.audio_duration_s * 1000.0);
    auto off_der = compute_der(ref_rttm, off_res.segments, off_res.audio_duration_s, 0.25);
    std::printf(
        "  [%s offline] wt=%.1f MiB | audio=%.2fs | total=%.1f ms (fe=%.1f infer=%.1f, %.1fx RT) | "
        "spk=%d max_conc=%d segs=%zu overlap=%.1f%% | AMI DER(0.25s)=%.2f%% (miss=%.2f%% fa=%.2f%% conf=%.2f%%)\n",
        gpu_model.backend_name().c_str(),
        static_cast<double>(gpu_model.weight_bytes()) / (1024.0 * 1024.0),
        off_res.audio_duration_s, off_res.total_ms, off_res.fe_ms, off_res.infer_ms,
        1.0 / std::max(1e-6, off_rtf),
        off_res.detected_speakers, off_res.max_concurrent_speakers, off_res.segments.size(),
        off_res.overlap_ratio * 100.0,
        off_der.der * 100.0, off_der.miss_rate * 100.0, off_der.fa_rate * 100.0, off_der.conf_rate * 100.0);

    check(off_res.detected_speakers >= 2, "offline detected >= 2 AMI speakers");
    check(off_res.max_concurrent_speakers >= 2, "offline detected overlapping speakers on AMI");
    check(off_der.der < 0.15, "offline AMI DER(0.25s) < 15% (got " + std::to_string(off_der.der * 100.0) + "%)");

    // Streaming AOSC (1.04 s default preset) fed in 160 ms chunks
    NemotronDiarStream stream(gpu_model, NemotronDiarGeometry::streaming());
    const auto ts0 = std::chrono::steady_clock::now();
    constexpr size_t kStep = 2560; // 160 ms @ 16 kHz
    for (size_t off = 0; off < wav_samples.size(); off += kStep) {
        const size_t n = std::min(kStep, wav_samples.size() - off);
        stream.feed_audio(std::span<const float>(wav_samples.data() + off, n));
    }
    stream.finish();
    const auto ts1 = std::chrono::steady_clock::now();
    auto st_res = stream.result();
    st_res.audio_duration_s = off_res.audio_duration_s;
    st_res.total_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
    auto st_der = compute_der(ref_rttm, st_res.segments, st_res.audio_duration_s, 0.25);
    std::printf(
        "  [%s streaming-1.04s] total=%.1f ms (fe=%.1f infer=%.1f, %.1fx RT) | "
        "spk=%d max_conc=%d segs=%zu | AMI DER(0.25s)=%.2f%% (miss=%.2f%% fa=%.2f%% conf=%.2f%%)\n",
        gpu_model.backend_name().c_str(),
        st_res.total_ms, st_res.fe_ms, st_res.infer_ms,
        (st_res.audio_duration_s * 1000.0) / std::max(1e-3, st_res.total_ms),
        st_res.detected_speakers, st_res.max_concurrent_speakers, st_res.segments.size(),
        st_der.der * 100.0, st_der.miss_rate * 100.0, st_der.fa_rate * 100.0, st_der.conf_rate * 100.0);

    check(st_res.detected_speakers >= 2, "streaming detected >= 2 AMI speakers");
    check(st_der.der < 0.20, "streaming AMI DER(0.25s) < 20% (got " + std::to_string(st_der.der * 100.0) + "%)");

    // 2B. CPU backend (0 MiB VRAM) parity vs Vulkan0 on first 10 seconds
    NemotronDiarizerModel cpu_model;
    NemotronDiarLoadOptions cpu_opts;
    cpu_opts.use_vulkan  = false;
    cpu_opts.cpu_threads = 6;
    check(cpu_model.load(model_path, cpu_opts, &err), "load Nemotron-3-Diarization CPU: " + err);
    if (cpu_model.is_loaded()) {
        auto clip = std::span<const float>(wav_samples).subspan(0, std::min<size_t>(wav_samples.size(), 16000 * 10));
        auto g10  = gpu_model.diarize_offline(clip);
        auto c10  = cpu_model.diarize_offline(clip);
        check(g10.frame_probs.size() == c10.frame_probs.size() && !g10.frame_probs.empty(),
              "GPU vs CPU frame_probs size matches");
        float max_diff = 0.0f;
        double sum_abs = 0.0;
        const size_t n = std::min(g10.frame_probs.size(), c10.frame_probs.size());
        for (size_t i = 0; i < n; ++i) {
            const float d = std::fabs(g10.frame_probs[i] - c10.frame_probs[i]);
            if (d > max_diff) max_diff = d;
            sum_abs += d;
        }
        const double mean_diff = n > 0 ? sum_abs / static_cast<double>(n) : 1.0;
        std::printf(
            "  [CPU vs %s parity 10s] cpu=%.1f ms (%.1fx RT) gpu=%.1f ms (%.1fx RT) | mean_diff=%.5f max_diff=%.5f\n",
            gpu_model.backend_name().c_str(),
            c10.total_ms, (c10.audio_duration_s * 1000.0) / std::max(1e-3, c10.total_ms),
            g10.total_ms, (g10.audio_duration_s * 1000.0) / std::max(1e-3, g10.total_ms),
            mean_diff, max_diff);
        check(mean_diff < 0.01, "GPU vs CPU mean prob diff < 0.01");
        check(max_diff < 0.10,  "GPU vs CPU max prob diff < 0.10");
    }

    if (g_fail == 0) {
        std::cout << "PASS: test_nemotron_diarizer (Engine #18 Nemotron-3-Diarization AMI DER + streaming AOSC + Vulkan/CPU parity passed)\n";
        return 0;
    }
    return 1;
}
