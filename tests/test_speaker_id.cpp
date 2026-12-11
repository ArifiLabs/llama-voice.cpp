#include "llama_voice/speaker_id.hpp"
#include "llama_voice/kale_tts.hpp"
#include "llama_voice/silero_vad.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <tuple>
#include <vector>

namespace fs = std::filesystem;

static bool read_f32_bin(const std::string & path, std::vector<float> & out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const auto sz = f.tellg();
    if (sz <= 0 || (sz % 4) != 0) return false;
    f.seekg(0);
    out.resize(static_cast<size_t>(sz / 4));
    return static_cast<bool>(f.read(reinterpret_cast<char *>(out.data()), sz));
}

int main(int argc, char ** argv) {
    std::string model_path = "models/wespeaker-resnet34-f16.gguf";
    std::string kale_path  = "models/kale-nano.gguf";
    std::string ref_fbank;
    std::string ref_emb;
    bool use_vulkan = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--kale" && i + 1 < argc) kale_path = argv[++i];
        else if (a == "--ref-fbank" && i + 1 < argc) ref_fbank = argv[++i];
        else if (a == "--ref-emb" && i + 1 < argc) ref_emb = argv[++i];
        else if (a == "--cpu") use_vulkan = false;
    }

    // 1. Always-run unit tests (CI-safe, no model weights required)
    {
        std::vector<float> sine(16000, 0.0f);
        for (size_t i = 0; i < sine.size(); ++i) {
            sine[i] = 0.25f * std::sin(2.0f * 3.1415926535f * 440.0f * static_cast<float>(i) / 16000.0f);
        }
        int n_frames = 0;
        auto fb = llama_voice::SpeakerIdModel::compute_kaldi_fbank80(sine, n_frames);
        if (n_frames != 98 || fb.size() != static_cast<size_t>(n_frames * 80)) {
            std::fprintf(stderr, "FAIL: expected 98 fbank frames for 1s 16kHz audio, got %d (%zu)\n",
                         n_frames, fb.size());
            return 1;
        }
        for (float v : fb) {
            if (!std::isfinite(v)) {
                std::fprintf(stderr, "FAIL: non-finite fbank value\n");
                return 1;
            }
        }
        // CMN check: mean across frames for bin 0 should be ~0
        double mean0 = 0.0;
        for (int t = 0; t < n_frames; ++t) mean0 += fb[static_cast<size_t>(t) * 80];
        mean0 /= static_cast<double>(n_frames);
        if (std::fabs(mean0) > 1e-4) {
            std::fprintf(stderr, "FAIL: CMN mean != 0 (got %.6f)\n", mean0);
            return 1;
        }
        std::vector<float> a{1.0f, 0.0f, 0.0f}, b{1.0f, 0.0f, 0.0f}, c{0.0f, 1.0f, 0.0f};
        if (std::fabs(llama_voice::SpeakerIdModel::cosine_similarity(a, b) - 1.0f) > 1e-5f ||
            std::fabs(llama_voice::SpeakerIdModel::cosine_similarity(a, c)) > 1e-5f) {
            std::fprintf(stderr, "FAIL: cosine_similarity sanity failed\n");
            return 1;
        }

        // Guided enrollment prompts + multi-exemplar + outlier rejection + margin gate + disk persistence unit tests
        const auto prompts = llama_voice::SpeakerIdModel::guided_enrollment_prompts();
        if (prompts.size() != 5) {
            std::fprintf(stderr, "FAIL: expected 5 guided enrollment prompts, got %zu\n", prompts.size());
            return 1;
        }
        // Quality gate rejects silence and accepts normal speech-level signal
        std::vector<float> quiet(16000, 0.0001f);
        auto q_bad = llama_voice::SpeakerIdModel::prepare_speech_clip(quiet, 16000, nullptr, 0.45f, 0.80);
        if (q_bad.accepted) {
            std::fprintf(stderr, "FAIL: expected silence to be rejected by prepare_speech_clip\n");
            return 1;
        }
        auto q_ok = llama_voice::SpeakerIdModel::prepare_speech_clip(sine, 16000, nullptr, 0.45f, 0.80);
        if (!q_ok.accepted || q_ok.speech_s < 0.80) {
            std::fprintf(stderr, "FAIL: expected 1s sine to pass prepare_speech_clip (tip=%s)\n", q_ok.tip.c_str());
            return 1;
        }

        // Multi-exemplar enrollment + outlier rejection + impostor margin gate + .speaker save/load round-trip
        llama_voice::SpeakerIdModel unit_spk;
        std::vector<float> e_alice1(256, 0.0f), e_alice2(256, 0.0f), e_outlier(256, 0.0f), e_bob(256, 0.0f);
        e_alice1[0] = 1.0f;
        e_alice2[0] = 0.96f; e_alice2[1] = 0.28f; // cos ~0.96 with alice1
        e_outlier[2] = 1.0f;                       // orthogonal outlier (cos = 0.0)
        e_bob[3] = 1.0f;
        float cons = 0.0f;
        if (!unit_spk.enroll_sample("Alice", e_alice1, &cons, 0.45f, true) || std::fabs(cons - 1.0f) > 1e-4f) {
            std::fprintf(stderr, "FAIL: first Alice sample rejected\n");
            return 1;
        }
        if (!unit_spk.enroll_sample("Alice", e_alice2, &cons, 0.45f, false) || cons < 0.90f) {
            std::fprintf(stderr, "FAIL: second Alice sample rejected (cons=%.3f)\n", cons);
            return 1;
        }
        if (unit_spk.enroll_sample("Alice", e_outlier, &cons, 0.45f, false)) {
            std::fprintf(stderr, "FAIL: outlier sample should have been rejected!\n");
            return 1;
        }
        (void) unit_spk.enroll_sample("Bob", e_bob, &cons, 0.45f, true);
        // Ambiguous query right between Alice and Bob must be rejected by margin gate!
        std::vector<float> e_ambig(256, 0.0f);
        e_ambig[0] = 0.7071f; e_ambig[3] = 0.7071f;
        auto m_ambig = unit_spk.identify(e_ambig, 0.35f, 0.06f);
        if (m_ambig.name != "unknown") {
            std::fprintf(stderr, "FAIL: ambiguous impostor should fail margin gate, got %s (score=%.3f, margin=%.3f)\n",
                         m_ambig.name.c_str(), m_ambig.score, m_ambig.margin);
            return 1;
        }
        // Speaker Person Card persistence + escaping + preservation across re-enrollment
        llama_voice::SpeakerPersonCard alice_card;
        alice_card.display_name       = "Alice Arifi";
        alice_card.relationship       = "owner";
        alice_card.notes              = "Speaks French & English; prefers \"brief\" answers.";
        alice_card.preferred_voice    = "jarvis_studio";
        alice_card.preferred_language = "fr";
        if (!unit_spk.set_person_card("Alice", alice_card)) {
            std::fprintf(stderr, "FAIL: set_person_card(Alice) failed\n");
            return 1;
        }
        if (alice_card.header_summary("Alice").find("Alice Arifi (owner)") == std::string::npos) {
            std::fprintf(stderr, "FAIL: header_summary mismatch\n");
            return 1;
        }
        // Re-enrolling Alice with reset_existing=true must preserve her person card
        if (!unit_spk.enroll_sample("Alice", e_alice1, &cons, 0.45f, true) ||
            !unit_spk.enroll_sample("Alice", e_alice2, &cons, 0.45f, false)) {
            std::fprintf(stderr, "FAIL: Alice re-enrollment failed\n");
            return 1;
        }
        llama_voice::SpeakerPersonCard preserved;
        if (!unit_spk.get_person_card("Alice", preserved) || preserved.relationship != "owner") {
            std::fprintf(stderr, "FAIL: person card lost on reset_existing re-enrollment\n");
            return 1;
        }

        // Save & reload .speaker profiles from temp dir (testing BOTH with card and without card)
        const fs::path tmp_dir = fs::temp_directory_path() / "llama_voice_spk_unit_test";
        std::error_code ec;
        fs::remove_all(tmp_dir, ec);
        std::string serr;
        if (!unit_spk.save_gallery_dir(tmp_dir.string(), &serr)) {
            std::fprintf(stderr, "FAIL: save_gallery_dir: %s\n", serr.c_str());
            return 1;
        }
        llama_voice::SpeakerIdModel reloaded;
        const int n_loaded = reloaded.load_gallery_dir(tmp_dir.string(), &serr);
        fs::remove_all(tmp_dir, ec);
        if (n_loaded != 2 || reloaded.gallery_size() != 2) {
            std::fprintf(stderr, "FAIL: expected 2 reloaded .speaker profiles, got %d (%s)\n", n_loaded, serr.c_str());
            return 1;
        }
        llama_voice::SpeakerPersonCard loaded_alice_card, loaded_bob_card;
        if (!reloaded.get_person_card("Alice", loaded_alice_card) ||
            loaded_alice_card.display_name != "Alice Arifi" ||
            loaded_alice_card.relationship != "owner" ||
            loaded_alice_card.notes != "Speaks French & English; prefers \"brief\" answers." ||
            loaded_alice_card.preferred_voice != "jarvis_studio" ||
            loaded_alice_card.preferred_language != "fr") {
            std::fprintf(stderr, "FAIL: Alice person card round-trip mismatch\n");
            return 1;
        }
        if (!reloaded.get_person_card("Bob", loaded_bob_card) || !loaded_bob_card.empty()) {
            std::fprintf(stderr, "FAIL: Bob legacy profile without card should remain empty\n");
            return 1;
        }
        auto m_alice = reloaded.identify(e_alice1, 0.35f, 0.06f);
        if (m_alice.name != "Alice" || m_alice.margin < 0.5f) {
            std::fprintf(stderr, "FAIL: reloaded Alice identify failed (%s, score=%.3f, margin=%.3f)\n",
                         m_alice.name.c_str(), m_alice.score, m_alice.margin);
            return 1;
        }
        std::printf("[PASS] Kaldi 80-dim Fbank + Guided Enrollment + Outlier Rejection + Margin Gate + .speaker Persistence (%d frames)\n", n_frames);
    }

    if (!fs::exists(model_path)) {
        std::printf("[SKIP] Model not found at %s (unit tests passed)\n", model_path.c_str());
        return 0;
    }

    llama_voice::SpeakerIdModel spk;
    llama_voice::SpeakerIdLoadOptions opts;
    opts.use_vulkan = use_vulkan;
    std::string err;
    if (!spk.load(model_path, opts, &err)) {
        std::fprintf(stderr, "FAIL: SpeakerIdModel::load(%s): %s\n", model_path.c_str(), err.c_str());
        return 1;
    }
    std::printf("[INFO] Loaded %s on %s (emb_dim=%u)\n",
                model_path.c_str(), spk.backend_name().c_str(), spk.emb_dim());

    // 2. Optional exact ONNX Runtime numerical parity test
    if (!ref_fbank.empty() && !ref_emb.empty()) {
        std::vector<float> fb, ref;
        if (!read_f32_bin(ref_fbank, fb) || !read_f32_bin(ref_emb, ref)) {
            std::fprintf(stderr, "FAIL: unable to read reference fbank/emb files\n");
            return 1;
        }
        int T = static_cast<int>(fb.size() / 80);
        auto res = spk.embed_fbank(fb, T);
        if (res.raw_embedding.size() != ref.size()) {
            std::fprintf(stderr, "FAIL: embedding dim mismatch (%zu vs %zu)\n",
                         res.raw_embedding.size(), ref.size());
            return 1;
        }
        float cos_raw = llama_voice::SpeakerIdModel::cosine_similarity(res.raw_embedding, ref);
        float max_abs = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(res.raw_embedding[i] - ref[i]));
        }
        std::printf("[PARITY] T=%d infer=%.2f ms cos=%.6f max_abs_err=%.5f\n",
                    T, res.infer_ms, cos_raw, max_abs);
        if (cos_raw < 0.9995f) {
            std::fprintf(stderr, "FAIL: ONNX parity cos=%.6f < 0.9995\n", cos_raw);
            return 1;
        }
        std::printf("[PASS] Exact ONNX parity verified (cos=%.6f)\n", cos_raw);
    }

    // 3. Real multi-speaker discrimination & 2-speaker diarization using Kale-Nano voices
    if (fs::exists(kale_path)) {
        llama_voice::KaleTtsModel kale;
        llama_voice::KaleLoadOptions kopts;
        kopts.cpu_threads = 4;
        if (!kale.load(kale_path, kopts, &err)) {
            std::fprintf(stderr, "FAIL: Kale load: %s\n", err.c_str());
            return 1;
        }
        llama_voice::KaleSynthOptions o1, o2, o3, o4;
        o1.voice = "owen";
        o2.voice = "owen";
        o3.voice = "kenzie";
        o4.voice = "jack";

        auto a1 = kale.synthesize("The weather in Seattle is sunny and seventy two degrees this morning.", o1);
        auto a2 = kale.synthesize("Please schedule the deployment meeting for three thirty tomorrow afternoon.", o2);
        auto a3 = kale.synthesize("Good morning everyone, our quarterly report looks strong across all regions.", o3);
        auto a4 = kale.synthesize("We need to verify the acoustic benchmark on both desktop and laptop hardware.", o4);

        auto e1 = spk.embed(a1.audio, a1.sample_rate);
        auto e2 = spk.embed(a2.audio, a2.sample_rate);
        auto e3 = spk.embed(a3.audio, a3.sample_rate);
        auto e4 = spk.embed(a4.audio, a4.sample_rate);

        float cos_same  = llama_voice::SpeakerIdModel::cosine_similarity(e1.embedding, e2.embedding);
        float cos_diff1 = llama_voice::SpeakerIdModel::cosine_similarity(e1.embedding, e3.embedding);
        float cos_diff2 = llama_voice::SpeakerIdModel::cosine_similarity(e1.embedding, e4.embedding);
        float cos_diff3 = llama_voice::SpeakerIdModel::cosine_similarity(e3.embedding, e4.embedding);

        std::printf("[VERIFY] owen-owen=%.4f | owen-kenzie=%.4f | owen-jack=%.4f | kenzie-jack=%.4f | infer=%.2f ms (total=%.2f ms for %.2fs audio)\n",
                    cos_same, cos_diff1, cos_diff2, cos_diff3, e2.infer_ms, e2.total_ms, e2.audio_s);

        if (cos_same <= std::max({cos_diff1, cos_diff2, cos_diff3}) + 0.15f) {
            std::fprintf(stderr, "FAIL: insufficient speaker separation margin!\n");
            return 1;
        }

        // Enrollment & Identification check
        spk.clear_gallery();
        spk.enroll("owen", e1.embedding);
        spk.enroll("kenzie", e3.embedding);
        spk.enroll("jack", e4.embedding);
        auto m2 = spk.identify(e2.embedding, 0.30f);
        std::printf("[IDENTIFY] owen clip #2 -> %s (score=%.4f)\n", m2.name.c_str(), m2.score);
        if (m2.name != "owen") {
            std::fprintf(stderr, "FAIL: expected owen, got %s\n", m2.name.c_str());
            return 1;
        }

        // 2-speaker conversation diarization (unsupervised clustering + enrolled)
        std::vector<float> conv;
        std::vector<std::tuple<double, double, std::string>> segs;
        auto append_clip = [&](const llama_voice::KaleSynthResult & clip, const std::string & txt) {
            double s0 = static_cast<double>(conv.size()) / static_cast<double>(clip.sample_rate);
            conv.insert(conv.end(), clip.audio.begin(), clip.audio.end());
            double s1 = static_cast<double>(conv.size()) / static_cast<double>(clip.sample_rate);
            segs.emplace_back(s0, s1, txt);
            conv.insert(conv.end(), static_cast<size_t>(clip.sample_rate / 4), 0.0f);
        };
        append_clip(a1, "Turn 1 (owen)");
        append_clip(a3, "Turn 2 (kenzie)");
        append_clip(a2, "Turn 3 (owen)");

        auto d_enrolled = spk.diarize(conv, a1.sample_rate, segs, 0.45f);
        if (d_enrolled.size() != 3 ||
            d_enrolled[0].speaker != "owen" ||
            d_enrolled[1].speaker != "kenzie" ||
            d_enrolled[2].speaker != "owen") {
            std::fprintf(stderr, "FAIL: enrolled diarization got [%s, %s, %s]\n",
                         d_enrolled[0].speaker.c_str(), d_enrolled[1].speaker.c_str(), d_enrolled[2].speaker.c_str());
            return 1;
        }

        spk.clear_gallery();
        auto d_unsup = spk.diarize(conv, a1.sample_rate, segs, 0.45f);
        std::printf("[DIARIZE] unsupervised: [%s, %s, %s]\n",
                    d_unsup[0].speaker.c_str(), d_unsup[1].speaker.c_str(), d_unsup[2].speaker.c_str());
        if (d_unsup.size() != 3 ||
            d_unsup[0].speaker != d_unsup[2].speaker ||
            d_unsup[0].speaker == d_unsup[1].speaker) {
            std::fprintf(stderr, "FAIL: unsupervised diarization clustering mismatch\n");
            return 1;
        }
        std::printf("[PASS] Multi-speaker verification, enrollment & 2-speaker diarization verified!\n");
    }

    return 0;
}
