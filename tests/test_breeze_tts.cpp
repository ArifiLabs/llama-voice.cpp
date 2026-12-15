#include "llama_voice/breeze_tts.hpp"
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

struct AudioStats {
    bool   finite = true;
    float  peak   = 0.0f;
    float  rms    = 0.0f;
    double dur_s  = 0.0;
};

AudioStats analyze_audio(const std::vector<float> & x, uint32_t sr) {
    AudioStats st;
    if (x.empty() || sr == 0) return st;
    st.dur_s = static_cast<double>(x.size()) / static_cast<double>(sr);
    double sum2 = 0.0;
    for (float v : x) {
        if (!std::isfinite(v)) {
            st.finite = false;
            continue;
        }
        st.peak = std::max(st.peak, std::fabs(v));
        sum2 += static_cast<double>(v) * static_cast<double>(v);
    }
    st.rms = static_cast<float>(std::sqrt(sum2 / static_cast<double>(x.size())));
    return st;
}

} // namespace

int main(int argc, char ** argv) {
    bool use_cpu = false;
    std::string custom_model;
    std::string greedy_dump;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu") == 0) {
            use_cpu = true;
        } else if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            custom_model = argv[++i];
        } else if (std::strcmp(argv[i], "--greedy-dump") == 0 && i + 1 < argc) {
            greedy_dump = argv[++i];
        }
    }

    // 1. Offline unit tests (always run even without cached weights)
    {
        BreezeTtsSynthOptions o1;
        check(BreezeTtsModel::select_mode(o1) == "tts_plain", "mode tts_plain");
        o1.instruct = "warm husky voice";
        check(BreezeTtsModel::select_mode(o1) == "tts_instruction", "mode tts_instruction");
        o1.ref_wav_path = "ref.wav";
        o1.ref_text = "hello";
        check(BreezeTtsModel::select_mode(o1) == "ref_edit_tata", "mode ref_edit_tata");
        o1.instruct.clear();
        check(BreezeTtsModel::select_mode(o1) == "ref_clone_tata", "mode ref_clone_tata");
        check(!BreezeTtsModel::is_breeze_tts_gguf("/nonexistent/file.gguf"), "missing gguf returns false");
    }

    const char * env_dir      = std::getenv("LLAMA_VOICE_MODELS_DIR");
    const std::string mdir    = (env_dir && *env_dir) ? std::string(env_dir) : "models";
    const std::string q4hq_p  = mdir + "/breeze-tts-2-arifi-q4hq.gguf";
    const std::string q5_cp4_p = mdir + "/breeze-tts-2-q5_0-cp4k.gguf";
    const std::string q4_path  = mdir + "/breeze-tts-2-q4_k.gguf";
    const std::string q8_path  = mdir + "/breeze-tts-2-q8_0.gguf";
    const std::string model_p  = !custom_model.empty()
                                     ? custom_model
                                     : (fs::exists(q4hq_p) ? q4hq_p
                                        : (fs::exists(q4_path) ? q4_path
                                           : (fs::exists(q5_cp4_p) ? q5_cp4_p : q8_path)));
    const std::string dec_q8   = mdir + "/qwen3-tts-decoder-12hz-q8_0.gguf";
    const std::string dec_f16  = mdir + "/qwen3-tts-decoder-12hz-f16.gguf";
    const std::string dec_path = fs::exists(dec_q8) ? dec_q8 : dec_f16;
    const std::string enc_path = mdir + "/breeze-tts-2-encoder-12hz-f16.gguf";

    if (!fs::exists(model_p) || !fs::exists(dec_path)) {
        std::cout << "[SKIP] Breeze-TTS-2 weights not found in " << mdir
                  << " (unit checks passed)\n";
        return g_fail == 0 ? 0 : 1;
    }

    check(BreezeTtsModel::is_breeze_tts_gguf(model_p), "is_breeze_tts_gguf detects model");
    check(!BreezeTtsModel::is_breeze_tts_gguf(dec_path), "is_breeze_tts_gguf rejects decoder");

    // 2. Load Breeze-TTS-2 (+ shared 12 Hz decoder + Mimi encoder if present)
    BreezeTtsModel model;
    BreezeTtsLoadOptions lopts;
    lopts.use_vulkan  = !use_cpu;
    lopts.gpu_device  = 0;
    lopts.cpu_threads = 6;
    std::string err;
    if (!model.load(model_p, dec_path, fs::exists(enc_path) ? enc_path : "", lopts, &err)) {
        std::cerr << "[FAIL] model.load failed: " << err << "\n";
        return 1;
    }
    std::cout << "[INFO] Loaded Breeze-TTS-2 (quant=" << model.config().quant
              << ", enc=" << (model.has_encoder() ? "yes" : "no")
              << ") on " << model.backend_name()
              << " (" << (model.weight_bytes() / (1024.0 * 1024.0)) << " MiB weights)\n";

    if (!greedy_dump.empty()) {
        auto run_case = [&](const std::string & tag, const std::string & txt, const BreezeTtsSynthOptions & o) {
            auto r = model.synthesize(txt, o);
            write_wav_pcm16_file(greedy_dump + "_" + tag + ".wav", r.audio, r.sample_rate);
            std::cout << "[GREEDY] " << tag << " cfg=" << r.cfg_branches << "B frames=" << r.n_frames
                      << " pf=" << r.prefill_ms << " bb=" << r.backbone_ms << " dd=" << r.depth_ms
                      << " total=" << r.total_ms << "\n";
        };
        BreezeTtsSynthOptions o1;
        o1.speaker = "S0"; o1.guidance_scale = 1.0f; o1.temperature = 0.0f; o1.depth_temperature = 0.0f;
        o1.max_new_tokens = 24; o1.seed = 42;
        run_case("b1", "Good evening. All systems are online.", o1);

        BreezeTtsSynthOptions o2 = o1;
        o2.instruct = "A warm, articulate British male voice speaking calmly and clearly.";
        o2.guidance_scale = 2.0f;
        run_case("b2", "Good evening. All systems are online.", o2);

        const char * env_ref_wav = std::getenv("LLAMA_VOICE_BREEZE_REF_WAV");
        const char * env_ref_txt = std::getenv("LLAMA_VOICE_BREEZE_REF_TXT");
        const std::string ref_wav   = env_ref_wav ? std::string(env_ref_wav) : std::string();
        const std::string ref_txt_p = env_ref_txt ? std::string(env_ref_txt) : std::string();
        if (!ref_wav.empty() && !ref_txt_p.empty() && fs::exists(ref_wav) && fs::exists(ref_txt_p)) {
            std::ifstream ifs(ref_txt_p);
            std::string ref_txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            while (!ref_txt.empty() && (ref_txt.back() == '\n' || ref_txt.back() == '\r')) ref_txt.pop_back();
            BreezeTtsSynthOptions o3 = o1;
            o3.ref_wav_path = ref_wav; o3.ref_text = ref_txt;
            o3.instruct = "Cold, clinical, menacing baritone with deliberate pauses";
            o3.guidance_scale_ref = 1.9f; o3.guidance_scale_ins = 1.6f;
            run_case("b3", "Good evening, Mr. Anderson. All systems are online.", o3);
            run_case("b3_turn2", "The closet light is now off.", o3);
        }
        return 0;
    }

    // 3. Tokenizer special-token & BPE sanity checks
    {
        auto ids = model.tokenize("[S0]<ins_bos>Warm voice.<ins_eos>Hello world!", true);
        check(ids.size() >= 6, "tokenized length >= 6");
        check(ids[0] == 2, "starts with <bos>=2");
        check(ids[1] == 262146, "has [S0]=262146");
        check(ids[2] == 262156, "has <ins_bos>=262156");
        bool has_ins_eos = std::find(ids.begin(), ids.end(), 262157) != ids.end();
        check(has_ins_eos, "has <ins_eos>=262157");
        std::cout << "[INFO] Tokenized sample (" << ids.size() << " tokens):";
        for (int32_t t : ids) std::cout << " " << t;
        std::cout << "\n";
    }

    // 4. Voice Design (tts_instruction + single CFG B=2) smoke synthesis
    const std::string out_dir = (fs::temp_directory_path() / "llama_voice_test_breeze_tts").string();
    fs::create_directories(out_dir);
    BreezeTtsSynthOptions opts;
    opts.speaker        = "S0";
    opts.instruct       = "A warm, articulate British male voice speaking calmly and clearly.";
    opts.guidance_scale = 2.0f;
    opts.max_new_tokens = 250;
    opts.seed           = 42;

    auto res = model.synthesize("Good evening. All lights in the living room are now on.", opts);
    const auto st = analyze_audio(res.audio, res.sample_rate);
    const double rtf = (res.total_ms / 1000.0) / std::max(st.dur_s, 1e-6);
    std::cout << "[BREEZE] mode=" << res.mode << " cfg=" << res.cfg_branches << "B"
              << " frames=" << res.n_frames << " dur=" << st.dur_s << "s"
              << " peak=" << st.peak << " rms=" << st.rms
              << " te=" << res.text_enc_ms << "ms pf=" << res.prefill_ms << "ms"
              << " bb=" << res.backbone_ms << "ms dd=" << res.depth_ms << "ms"
              << " dec=" << res.decode_ms << "ms total=" << res.total_ms << "ms"
              << " (" << (1.0 / std::max(rtf, 1e-9)) << "x RT)\n";

    check(res.mode == "tts_instruction", "mode == tts_instruction");
    check(res.cfg_branches == 2, "cfg_branches == 2");
    check(res.n_frames >= 8 && res.n_frames <= 250, "reasonable frame count");
    check(st.finite && st.peak > 0.05f && st.rms > 0.01f, "finite non-silent audio");

    const std::string smoke_wav = out_dir + "/00_smoke_design.wav";
    write_wav_pcm16_file(smoke_wav, res.audio, res.sample_rate);

    // 5. Mimi encoder -> decoder roundtrip test (if encoder is loaded)
    if (model.has_encoder() && !res.audio.empty()) {
        int enc_frames = 0;
        double enc_ms = 0.0;
        auto codes = model.encode_reference_wav(smoke_wav, enc_frames, &enc_ms, &err);
        std::cout << "[MIMI-ENC] encoded " << smoke_wav << " -> " << enc_frames
                  << " frames in " << enc_ms << " ms\n";
        check(enc_frames >= res.n_frames - 2 && enc_frames <= res.n_frames + 2,
              "Mimi encoder frame count matches 12.5 Hz duration");
        bool valid_range = !codes.empty();
        for (int32_t v : codes) {
            if (v < 0 || v >= 2048) { valid_range = false; break; }
        }
        check(valid_range, "all Mimi encoded RVQ codes in [0..2047]");

        // 5b. Persistent .breeze.codes sidecar cache round-trip & invalidation check
        const std::string cache_path = out_dir + "/00_smoke_design.wav.breeze.codes";
        check(BreezeTtsModel::save_codes_cache(cache_path, codes, enc_frames, 12345u, 67890, "Hello cache."),
              "save_codes_cache succeeded");
        std::vector<int32_t> loaded_codes;
        int loaded_frames = 0;
        std::string loaded_txt;
        check(BreezeTtsModel::load_codes_cache(cache_path, loaded_codes, loaded_frames, 12345u, 67890, &loaded_txt),
              "load_codes_cache succeeded on matching size+mtime");
        check(loaded_frames == enc_frames && loaded_codes == codes && loaded_txt == "Hello cache.",
              "loaded .breeze.codes matches saved codes & ref_text bit-for-bit");
        check(!BreezeTtsModel::load_codes_cache(cache_path, loaded_codes, loaded_frames, 99999u, 67890),
              "load_codes_cache rejects mismatched source WAV size");
    }

    // 6. Causal streaming BigVGAN decode parity & TTFA check
    if (res.n_frames >= 16) {
        std::vector<float> streamed;
        int n_chunks = 0;
        bool saw_final = false;
        auto sres = model.synthesize_stream(
            "Good evening. All lights in the living room are now on.", opts,
            [&](std::span<const float> ch, bool is_final) -> bool {
                if (!ch.empty()) {
                    streamed.insert(streamed.end(), ch.begin(), ch.end());
                    ++n_chunks;
                }
                if (is_final) saw_final = true;
                return true;
            },
            /*first_chunk_frames=*/10, /*chunk_frames=*/16, /*left_halo_frames=*/25);
        const size_t n_cmp = std::min(res.audio.size(), streamed.size());
        double dot = 0.0, ea = 0.0, eb = 0.0;
        for (size_t i = 0; i < n_cmp; ++i) {
            dot += static_cast<double>(res.audio[i]) * static_cast<double>(streamed[i]);
            ea  += static_cast<double>(res.audio[i]) * static_cast<double>(res.audio[i]);
            eb  += static_cast<double>(streamed[i])  * static_cast<double>(streamed[i]);
        }
        const double corr = (ea > 0.0 && eb > 0.0) ? (dot / std::sqrt(ea * eb)) : 0.0;
        std::cout << "[STREAM] chunks=" << n_chunks << " ttfa=" << sres.ttfa_ms
                  << "ms (vs offline " << res.total_ms << "ms) samples=" << streamed.size()
                  << "/" << res.audio.size() << " corr=" << corr << "\n";
        check(saw_final, "streaming emitted final callback");
        check(n_chunks >= 2, "streaming emitted multiple chunks");
        check(streamed.size() == res.audio.size(), "streaming sample count matches offline");
        check(corr >= 0.995, "streaming causal BigVGAN corr >= 0.995 vs offline");
        check(sres.ttfa_ms > 0.0 && sres.ttfa_ms < res.total_ms * 0.75, "streaming TTFA beats offline total");
    }

    if (g_fail == 0) {
        std::cout << "[PASS] test_breeze_tts (" << model.backend_name() << ")\n";
        return 0;
    }
    std::cerr << "[FAIL] test_breeze_tts: " << g_fail << " failures\n";
    return 1;
}
