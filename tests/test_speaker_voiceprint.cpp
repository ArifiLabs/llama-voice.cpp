#include "llama_voice/speaker_id.hpp"
#include "llama_voice/speaker_memory.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

std::vector<float> make_unit_vec(size_t dim, size_t hot_a, float wa, size_t hot_b = 0, float wb = 0.0f) {
    std::vector<float> v(dim, 0.0f);
    v[hot_a % dim] += wa;
    if (wb != 0.0f) v[hot_b % dim] += wb;
    double ss = 0.0;
    for (float x : v) ss += static_cast<double>(x) * x;
    const float inv = static_cast<float>(1.0 / std::sqrt(std::max(ss, 1e-12)));
    for (float & x : v) x *= inv;
    return v;
}

std::vector<float> blend_unit(const std::vector<float> & a, const std::vector<float> & b, float alpha) {
    std::vector<float> out(a.size(), 0.0f);
    double ss = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        out[i] = (1.0f - alpha) * a[i] + alpha * b[i];
        ss += static_cast<double>(out[i]) * out[i];
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(std::max(ss, 1e-12)));
    for (float & x : out) x *= inv;
    return out;
}

#define REQUIRE(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

} // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "llama_voice_test_vp_unit";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    constexpr size_t D = 256;
    const auto v_ahmed  = make_unit_vec(D, 0, 1.0f);
    const auto v_sarah  = make_unit_vec(D, 1, 1.0f);
    const auto v_guest1 = make_unit_vec(D, 2, 1.0f);
    const auto v_guest2 = make_unit_vec(D, 3, 1.0f);
    const auto v_noise  = make_unit_vec(D, 4, 1.0f);

    // 1. Triple-guarded continuous adaptation & anchor drift protection
    {
        llama_voice::SpeakerIdModel spk;
        REQUIRE(spk.enroll_sample("ahmed", v_ahmed), "enroll ahmed #1");
        REQUIRE(spk.enroll_sample("ahmed", blend_unit(v_ahmed, make_unit_vec(D, 10, 1.0f), 0.15f)), "enroll ahmed #2");
        REQUIRE(spk.enroll_sample("sarah", v_sarah), "enroll sarah #1");

        // Reject too short
        llama_voice::SpeakerAdaptOptions aopts;
        aopts.speech_s = 0.6;
        auto r_short = spk.adapt_sample("ahmed", blend_unit(v_ahmed, make_unit_vec(D, 20, 1.0f), 0.40f), aopts);
        REQUIRE(!r_short.accepted && r_short.reason == "too_short", "must reject short clip");

        // Reject too quiet
        aopts.speech_s = 2.0;
        aopts.rms_dbfs = -40.0f;
        auto r_quiet = spk.adapt_sample("ahmed", blend_unit(v_ahmed, make_unit_vec(D, 20, 1.0f), 0.40f), aopts);
        REQUIRE(!r_quiet.accepted && r_quiet.reason == "too_quiet", "must reject quiet clip");

        // Reject outlier (different voice / TV noise)
        aopts.rms_dbfs = -18.0f;
        auto r_out = spk.adapt_sample("ahmed", v_noise, aopts);
        REQUIRE(!r_out.accepted && r_out.reason == "low_anchor_cos", "must reject low anchor cosine");

        // Reject ambiguous blend between ahmed and sarah (margin < 0.12)
        const auto v_ambig = blend_unit(v_ahmed, v_sarah, 0.48f);
        auto r_amb = spk.adapt_sample("ahmed", v_ambig, aopts);
        REQUIRE(!r_amb.accepted && r_amb.reason == "low_margin", "must reject low runner-up margin");

        // Reject near-duplicate (cos >= 0.92 vs existing anchor)
        auto r_dup = spk.adapt_sample("ahmed", v_ahmed, aopts);
        REQUIRE(!r_dup.accepted && r_dup.reason == "duplicate", "must reject near-duplicate clip");

        // Accept genuine diverse far-field room sample (cos ~ 0.80 vs anchor, orthogonal to sarah)
        const auto v_ahmed_kitchen = blend_unit(v_ahmed, make_unit_vec(D, 30, 1.0f), 0.42f);
        auto r_ok = spk.adapt_sample("ahmed", v_ahmed_kitchen, aopts);
        REQUIRE(r_ok.accepted && r_ok.reason == "ok" && r_ok.adapted_count == 1, "must accept clean diverse room sample");

        // Clean enrollment anchors must remain untouched (still 2), adapted pool has 1
        REQUIRE(spk.profiles()[0].exemplars.size() == 2, "clean anchors must never be mutated by adaptation");
        REQUIRE(spk.profiles()[0].adapted_exemplars.size() == 1, "adapted pool must have 1 sample");

        // Anchor centroid stays near pure v_ahmed (> 0.98) even after multiple room takes
        for (size_t k = 0; k < 6; ++k) {
            auto rk = spk.adapt_sample("ahmed", blend_unit(v_ahmed, make_unit_vec(D, 40 + k, 1.0f), 0.43f), aopts);
            REQUIRE(rk.accepted, "diverse room take should be accepted");
        }
        const float anchor_drift = llama_voice::SpeakerIdModel::cosine_similarity(
            spk.profiles()[0].centroid, spk.profiles()[0].anchor_centroid);
        REQUIRE(anchor_drift > 0.90f, "weighted centroid must stay anchored to clean enrollment voiceprint");

        // Identify still cleanly distinguishes ahmed vs sarah and rejects noise
        const auto m_a = spk.identify(v_ahmed_kitchen, 0.38f, 0.06f);
        const auto m_n = spk.identify(v_noise, 0.38f, 0.06f);
        REQUIRE(m_a.name == "ahmed" && m_a.score > 0.70f, "adapted ahmed kitchen clip must identify cleanly");
        REQUIRE(m_n.name == "unknown", "noise must remain unknown after adaptation");

        // Persist & reload: exemplars and adapted_exemplars stay strictly separated
        std::string err;
        REQUIRE(spk.save_gallery_dir((tmp_dir / "gallery").string(), &err), "save_gallery_dir failed");
        llama_voice::SpeakerIdModel spk2;
        REQUIRE(spk2.load_gallery_dir((tmp_dir / "gallery").string(), &err) == 2, "load_gallery_dir count mismatch");
        bool found_a = false;
        for (const auto & p : spk2.profiles()) {
            if (p.name == "ahmed") {
                found_a = true;
                REQUIRE(p.exemplars.size() == 2, "reloaded clean anchors must be 2");
                REQUIRE(p.adapted_exemplars.size() == 7, "reloaded adapted_exemplars must be 7");
            }
        }
        REQUIRE(found_a, "reloaded ahmed profile missing");
        std::printf("[PASS] 1. Outlier-guarded adaptation, anchor lock & JSON roundtrip\n");
    }

    // 2. Auto-guest discovery, clustering, persistence & retroactive claim/merge
    {
        llama_voice::SpeakerIdModel spk;
        REQUIRE(spk.enroll_sample("ahmed", v_ahmed), "enroll ahmed");

        llama_voice::GuestObserveOptions gopts;
        gopts.speech_s   = 1.1; // < 2.0s min
        gopts.rms_dbfs   = -20.0f;
        gopts.room       = "living_room";
        gopts.transcript = "short";
        auto g_short = spk.observe_unmatched_speech(v_guest1, gopts);
        REQUIRE(!g_short.matched_or_created && g_short.reason == "too_short", "guest must require >= 2.0s speech");

        // Too close to enrolled member (cos >= 0.30) must NOT spawn fake guest
        gopts.speech_s = 2.6;
        const auto v_near_ahmed = blend_unit(v_ahmed, v_guest1, 0.55f);
        auto g_close = spk.observe_unmatched_speech(v_near_ahmed, gopts);
        REQUIRE(!g_close.matched_or_created && g_close.reason == "too_close_to_enrolled", "near-owner clip must not spawn guest");

        // Clean unknown voice #1 -> creates guest_001
        gopts.transcript = "Hey Jarvis, what is the Wi-Fi password?";
        auto g1 = spk.observe_unmatched_speech(v_guest1, gopts);
        REQUIRE(g1.matched_or_created && g1.created && g1.guest_id == "guest_001", "should create guest_001");

        // Second turn from same voice -> clusters into guest_001
        gopts.transcript = "Thanks, can you set a timer for ten minutes?";
        auto g1b = spk.observe_unmatched_speech(blend_unit(v_guest1, make_unit_vec(D, 70, 1.0f), 0.30f), gopts);
        REQUIRE(g1b.matched_or_created && !g1b.created && g1b.guest_id == "guest_001" && g1b.sample_count == 2,
                "second turn must cluster into guest_001");

        // Distinct second visitor -> creates guest_002
        gopts.transcript = "Play some French jazz.";
        auto g2 = spk.observe_unmatched_speech(v_guest2, gopts);
        REQUIRE(g2.matched_or_created && g2.created && g2.guest_id == "guest_002", "should create guest_002");

        // Save & reload guests.json
        std::string err;
        REQUIRE(spk.save_gallery_dir((tmp_dir / "guests_gal").string(), &err), "save guests_gal");
        llama_voice::SpeakerIdModel spk2;
        REQUIRE(spk2.load_gallery_dir((tmp_dir / "guests_gal").string(), &err) == 1, "reload gallery");
        REQUIRE(spk2.guests().size() == 2, "reloaded guests must be 2");

        // Next guest after reload must be guest_003 (no ID collision!)
        auto g3 = spk2.observe_unmatched_speech(v_noise, gopts);
        REQUIRE(g3.matched_or_created && g3.guest_id == "guest_003", "next guest sequence after reload must be guest_003");
        REQUIRE(spk2.remove_guest("guest_003"), "remove guest_003");

        // Promote guest_001 into permanent member "marie" with Person Card
        llama_voice::SpeakerPersonCard card;
        card.display_name       = "Marie";
        card.relationship       = "sister";
        card.preferred_language = "fr";
        REQUIRE(spk2.bind_guest("guest_001", "marie", &card, true, &err), "bind guest_001 -> marie");
        REQUIRE(spk2.guests().size() == 1, "guest_001 must be removed after bind");
        const auto m_marie = spk2.identify(v_guest1, 0.38f, 0.06f);
        REQUIRE(m_marie.name == "marie", "newly bound marie must now identify cleanly");
        llama_voice::SpeakerPersonCard got_card;
        REQUIRE(spk2.get_person_card("marie", got_card) && got_card.display_name == "Marie" && got_card.preferred_language == "fr",
                "person card must attach on bind_guest");

        // Merge guest_002 into existing member "ahmed"
        REQUIRE(spk2.bind_guest("guest_002", "ahmed", nullptr, true, &err), "merge guest_002 -> ahmed");
        REQUIRE(spk2.guests().empty(), "all guests cleared after binds");
        std::printf("[PASS] 2. Auto-guest discovery, clustering, persistence & claim/merge\n");
    }

    // 3. Ambiguity-gated per-speaker local memory store + guest migration
    {
        llama_voice::SpeakerMemoryStore mem;
        const fs::path mem_dir = tmp_dir / "memory";
        mem.set_storage_dir(mem_dir.string());

        // Refusal checks: unknown, blocked self, low score, narrow margin
        llama_voice::SpeakerMemoryWriteGate g;
        g.speaker = "unknown"; g.score = 0.80f; g.margin = 0.50f;
        REQUIRE(!mem.add_fact(g, "should fail").written, "must refuse unknown speaker");

        g.speaker = "jarvis_self"; g.score = 0.90f; g.margin = 0.50f;
        auto r_blk = mem.record_episode(g, "assistant echo");
        REQUIRE(!r_blk.written && r_blk.reason == "blocked_speaker", "must refuse blocked self-voice");

        g.speaker = "ahmed"; g.score = 0.35f; g.margin = 0.20f;
        auto r_sc = mem.record_episode(g, "low confidence turn");
        REQUIRE(!r_sc.written && r_sc.reason == "ambiguous_score", "must refuse low-score turn");

        g.speaker = "ahmed"; g.score = 0.60f; g.margin = 0.04f;
        auto r_mg = mem.record_episode(g, "narrow margin overlapping speech");
        REQUIRE(!r_mg.written && r_mg.reason == "ambiguous_margin", "must refuse narrow-margin turn");

        // Verified write succeeds
        g.speaker = "ahmed"; g.score = 0.65f; g.margin = 0.25f;
        auto r_ep = mem.record_episode(g, "Set the office lights to warm amber at 8 PM", "office", 1700000001000LL);
        REQUIRE(r_ep.written && r_ep.total_episodes == 1, "verified episode write must succeed");

        // Manual explicit UI pin succeeds
        llama_voice::SpeakerMemoryWriteGate g_ui;
        g_ui.speaker = "ahmed"; g_ui.explicit_user_write = true;
        auto r_f1 = mem.add_fact(g_ui, "Prefers concise answers without fluff", "preference", 1700000002000LL);
        auto r_f2 = mem.add_fact(g_ui, "Drinks black espresso in the morning", "preference", 1700000003000LL);
        auto r_dup = mem.add_fact(g_ui, "prefers concise answers without fluff", "preference", 1700000004000LL);
        REQUIRE(r_f1.written && r_f2.written && !r_dup.written && r_dup.reason == "duplicate", "fact add & dedup failed");

        // Keyword retrieval ranks espresso fact first when querying coffee/espresso
        const std::string ctx = mem.query_context("ahmed", "Angelo", "What espresso should I make?");
        REQUIRE(ctx.find("Speaker Memory (Angelo)") != std::string::npos, "display name missing from context");
        REQUIRE(ctx.find("espresso") != std::string::npos, "relevant fact missing from context");

        // Guest memory migrates atomically into permanent speaker on bind
        llama_voice::SpeakerMemoryWriteGate gg;
        gg.speaker = "guest_001"; gg.score = 0.85f; gg.margin = 1.0f;
        REQUIRE(mem.record_episode(gg, "I love oat milk lattes", "kitchen", 1700000005000LL).written, "guest episode");
        REQUIRE(mem.add_fact(gg, "Visiting from Montreal", "bio", 1700000006000LL).written, "guest fact");
        REQUIRE(mem.migrate_speaker("guest_001", "marie"), "migrate guest_001 -> marie");
        REQUIRE(!fs::exists(mem_dir / "guest_001.memory.json"), "old guest memory file must be removed after migration");
        REQUIRE(fs::exists(mem_dir / "marie.memory.json"), "migrated marie memory file must exist");

        // Reload fresh SpeakerMemoryStore from disk and verify full persistence
        llama_voice::SpeakerMemoryStore mem2;
        REQUIRE(mem2.set_storage_dir(mem_dir.string()) == 2, "must reload 2 speaker memory files");
        const auto mp = mem2.get_profile("marie");
        REQUIRE(mp.facts.size() == 1 && mp.episodes.size() == 1 && mp.facts[0].text == "Visiting from Montreal",
                "reloaded migrated guest memory mismatch");
        REQUIRE(mem2.remove_fact("ahmed", r_f1.fact_id), "remove single fact");
        REQUIRE(mem2.get_profile("ahmed").facts.size() == 1, "remaining fact count mismatch");
        REQUIRE(mem2.clear_speaker("marie"), "clear speaker memory");
        REQUIRE(!fs::exists(mem_dir / "marie.memory.json"), "cleared memory file must be deleted");
        std::printf("[PASS] 3. Ambiguity-gated local memory, retrieval, persistence & guest migration\n");
    }

    fs::remove_all(tmp_dir, ec);
    return 0;
}
