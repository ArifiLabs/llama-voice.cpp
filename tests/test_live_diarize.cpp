// Deterministic unit tests for include/llama_voice/live_diarize.hpp (no model weights needed).
#include "llama_voice/live_diarize.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace llama_voice;

static int g_fail = 0;
static int g_checks = 0;

#define CHECK(cond)                                                                          \
    do {                                                                                     \
        ++g_checks;                                                                          \
        if (!(cond)) {                                                                       \
            ++g_fail;                                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);             \
        }                                                                                    \
    } while (0)

#define CHECK_NEAR(a, b, tol) CHECK(std::fabs(static_cast<double>(a) - static_cast<double>(b)) <= (tol))

namespace {

struct Act {
    double start_ms;
    double end_ms;
    int    slot;
    float  prob;
};

// Frame-major [n_frames x 8] probabilities at 10 ms from activity intervals (max-combined).
std::vector<float> make_probs(double total_ms, const std::vector<Act> & acts, double step_ms = 10.0) {
    const int nf = static_cast<int>(std::lround(total_ms / step_ms));
    std::vector<float> p(static_cast<size_t>(nf) * 8u, 0.02f);
    for (int f = 0; f < nf; ++f) {
        const double t = f * step_ms;
        for (const auto & a : acts) {
            if (t >= a.start_ms && t < a.end_ms) {
                float & v = p[static_cast<size_t>(f) * 8u + static_cast<size_t>(a.slot)];
                v = std::max(v, a.prob);
            }
        }
    }
    return p;
}

LiveTimedWord tw(const std::string & t, double a, double b) {
    LiveTimedWord w;
    w.text     = t;
    w.start_ms = a;
    w.end_ms   = b;
    return w;
}

// Mimics the Cohere SentencePiece vocab.decode(): concat pieces, U+2581 -> ' ', trim ends.
struct FakeVocab {
    std::vector<std::string> pieces;
    int32_t id(const std::string & p) {
        for (size_t i = 0; i < pieces.size(); ++i) if (pieces[i] == p) return static_cast<int32_t>(i);
        pieces.push_back(p);
        return static_cast<int32_t>(pieces.size() - 1);
    }
    std::string decode(std::span<const int32_t> ids) const {
        std::string raw;
        for (int32_t i : ids) raw += pieces[static_cast<size_t>(i)];
        std::string out;
        for (size_t i = 0; i < raw.size();) {
            if (i + 2 < raw.size() && static_cast<unsigned char>(raw[i]) == 0xE2 &&
                static_cast<unsigned char>(raw[i + 1]) == 0x96 && static_cast<unsigned char>(raw[i + 2]) == 0x81) {
                out.push_back(' ');
                i += 3;
            } else {
                out.push_back(raw[i++]);
            }
        }
        size_t a = 0, b = out.size();
        while (a < b && out[a] == ' ') ++a;
        while (b > a && out[b - 1] == ' ') --b;
        return out.substr(a, b - a);
    }
};

const std::string WS = "\xE2\x96\x81"; // U+2581

} // namespace

static void test_single_speaker() {
    LiveDiarizeSession s;
    const auto p = make_probs(3000, {{0, 3000, 0, 0.92f}});
    auto d0 = s.ingest_diarizer_frames(0.0, 10.0, 300, 8, p);
    CHECK(d0.roster_changed);
    CHECK(d0.speaker_roster.size() == 1);
    CHECK(d0.active_speakers.size() == 1 && d0.active_speakers[0] == 0);
    CHECK_NEAR(s.diar_covered_ms(), 3000.0, 1e-6);

    auto d = s.ingest_timed_words({tw("hello", 100, 400), tw("world,", 480, 800), tw("this", 900, 1100),
                                   tw("is", 1150, 1250), tw("Ahmed.", 1300, 1700)},
                                  1800.0);
    CHECK(d.new_segments.size() == 1);
    CHECK(d.updated_segments.empty());
    const auto & seg = d.new_segments[0];
    CHECK(seg.segment_id == 1);
    CHECK(seg.speaker_slot == 0);
    CHECK(seg.speaker_label == "Speaker 1");
    CHECK(seg.display_name == "Speaker 1");
    CHECK(!seg.is_guest && !seg.is_overlap && !seg.is_final);
    CHECK(seg.text == "hello world, this is Ahmed.");
    CHECK_NEAR(seg.start_ms, 100, 1e-9);
    CHECK_NEAR(seg.end_ms, 1700, 1e-9);
    CHECK(seg.words.size() == 5);
    CHECK(seg.words[0].confidence > 0.9f);

    auto f = s.finalize();
    CHECK(f.new_segments.empty());
    CHECK(f.updated_segments.size() == 1 && f.updated_segments[0].is_final);
    CHECK(s.segments().size() == 1);
}

static void test_two_speaker_switch_and_pending() {
    LiveDiarizeConfig cfg;
    cfg.max_pending_ms = 5000.0;
    LiveDiarizeSession s(cfg);
    // STT first (diarizer lagging): words must wait.
    auto d1 = s.ingest_timed_words({tw("good", 200, 500), tw("morning", 550, 1000), tw("everyone", 1100, 1800),
                                    tw("hi", 2100, 2400), tw("there", 2450, 2900), tw("friend", 3000, 3800)},
                                   3900.0);
    CHECK(!d1.has_segments());
    CHECK(s.pending_words() == 6);

    const auto p = make_probs(4000, {{0, 2000, 0, 0.9f}, {2000, 4000, 1, 0.88f}});
    // Feed first 2.0 s only: first three words resolve.
    auto d2 = s.ingest_diarizer_frames(0.0, 10.0, 200, 8, std::span<const float>(p.data(), 200 * 8));
    CHECK(d2.new_segments.size() == 1);
    CHECK(d2.new_segments[0].text == "good morning everyone");
    CHECK(s.pending_words() == 3);
    // Rest of diarizer arrives.
    auto d3 = s.ingest_diarizer_frames(2000.0, 10.0, 200, 8, std::span<const float>(p.data() + 200 * 8, 200 * 8));
    CHECK(d3.new_segments.size() == 1);
    CHECK(d3.updated_segments.size() == 1);
    CHECK(d3.updated_segments[0].segment_id == 1 && d3.updated_segments[0].is_final);
    CHECK(d3.new_segments[0].segment_id == 2);
    CHECK(d3.new_segments[0].speaker_slot == 1);
    CHECK(d3.new_segments[0].speaker_label == "Speaker 2");
    CHECK(d3.new_segments[0].text == "hi there friend");
    CHECK(!d3.new_segments[0].is_final);
    CHECK(d3.speaker_roster.size() == 2);
    CHECK(s.pending_words() == 0);
}

static void test_overlap() {
    LiveDiarizeSession s;
    const auto p = make_probs(3000, {{0, 3000, 0, 0.9f}, {1000, 2000, 1, 0.8f}});
    s.ingest_diarizer_frames(0, 10, 300, 8, p);
    auto d = s.ingest_timed_words({tw("so", 200, 500), tw("then", 1200, 1500), tw("we", 2300, 2500)}, 2600);
    CHECK(d.new_segments.size() == 1);
    const auto & seg = d.new_segments[0];
    CHECK(seg.speaker_slot == 0);
    CHECK(seg.is_overlap);
    CHECK(seg.overlapping_speakers.size() == 1 && seg.overlapping_speakers[0] == 1);
    CHECK(!seg.words[0].is_overlap);
    CHECK(seg.words[1].is_overlap);
    CHECK(seg.words[1].overlapping_speakers.size() == 1 && seg.words[1].overlapping_speakers[0] == 1);
    CHECK(!seg.words[2].is_overlap);
    CHECK(d.active_speakers.size() == 1);

    // Overlapping second speaker dominating a long word takes the turn and lists slot 0.
    LiveDiarizeSession s2;
    const auto p2 = make_probs(3000, {{0, 3000, 0, 0.6f}, {1000, 3000, 1, 0.95f}});
    s2.ingest_diarizer_frames(0, 10, 300, 8, p2);
    auto e = s2.ingest_timed_words({tw("wait", 200, 600), tw("actually", 1200, 1700)}, 1800);
    CHECK(e.new_segments.size() == 2);
    CHECK(e.new_segments[1].speaker_slot == 1);
    CHECK(e.new_segments[1].is_overlap);
    CHECK(e.new_segments[1].overlapping_speakers.size() == 1 && e.new_segments[1].overlapping_speakers[0] == 0);
}

static void test_turn_switch_debounce() {
    LiveDiarizeSession s;
    // Slot 0 keeps talking; slot 1 backchannels "yeah" (80 ms, more confident).
    const auto p = make_probs(4000, {{0, 2500, 0, 0.7f}, {1440, 1640, 1, 0.95f}, {3000, 4000, 1, 0.9f}});
    s.ingest_diarizer_frames(0, 10, 400, 8, p);
    auto d = s.ingest_timed_words({tw("and", 1000, 1300), tw("yeah", 1500, 1580), tw("then", 1700, 2000),
                                   tw("ok", 3100, 3180)},
                                  4000);
    CHECK(d.new_segments.size() == 2);
    CHECK(d.new_segments[0].speaker_slot == 0);
    CHECK(d.new_segments[0].text == "and yeah then");
    CHECK(d.new_segments[0].words[1].speaker_slot == 0);
    // Short "ok" switches because slot 0 is no longer active.
    CHECK(d.new_segments[1].speaker_slot == 1);
    CHECK(d.new_segments[1].text == "ok");
}

static void test_segment_gap_split_and_inherit() {
    LiveDiarizeSession s;
    const auto p = make_probs(6000, {{0, 1000, 0, 0.9f}, {3000, 4000, 0, 0.9f}});
    s.ingest_diarizer_frames(0, 10, 600, 8, p);
    auto d = s.ingest_timed_words({tw("one", 100, 500), tw("two", 3100, 3500), tw("um", 5000, 5200)}, 6000);
    CHECK(d.new_segments.size() == 2);                 // 2.6 s pause > max_segment_gap_ms
    CHECK(d.new_segments[0].is_final);
    CHECK(d.new_segments[1].text == "two um");         // silent word inherits current speaker
    CHECK(d.new_segments[1].words[1].confidence == 0.0f);
}

static void test_no_diarizer_and_timeout() {
    LiveDiarizeConfig cfg;
    cfg.wait_for_diarizer = false;
    LiveDiarizeSession s(cfg);
    auto d = s.ingest_timed_words({tw("hello", 0, 300)}, 400);
    CHECK(d.new_segments.size() == 1 && d.new_segments[0].speaker_slot == 0);
    CHECK(d.roster_changed && d.speaker_roster.size() == 1);

    LiveDiarizeSession t; // waits, then times out on the STT clock
    auto a = t.ingest_timed_words({tw("hello", 0, 300)}, 400);
    CHECK(!a.has_segments() && t.pending_words() == 1);
    auto b = t.ingest_timed_words({tw("again", 3000, 3300)}, 3400);
    CHECK(b.new_segments.size() == 1 && b.new_segments[0].text == "hello");
    CHECK(t.pending_words() == 1);
}

static void test_cohere_time_base() {
    FakeVocab v;
    const int32_t t_hel = v.id(WS + "hel"), t_lo = v.id("lo"), t_wor = v.id(WS + "wor"), t_ld = v.id("ld"),
                  t_again = v.id(WS + "again"), t_now = v.id(WS + "now.");
    auto dec = [&v](std::span<const int32_t> ids) { return v.decode(ids); };

    LiveDiarizeSession s;
    // Absolute timeline: slot 0 until 25.4 s, slot 1 from 25.4 s to 40 s.
    const auto p = make_probs(40000, {{0, 25400, 0, 0.9f}, {25400, 40000, 1, 0.9f}});
    s.sync_diarizer_probs(p, 8, 10.0);
    CHECK(s.history_frames() > 0);
    auto again = s.sync_diarizer_probs(p, 8, 10.0); // idempotent
    CHECK(again.timeline_frames.empty());

    CohereAsrStreamState st;
    st.dropped_samples = 25ull * 16000ull; // window slid: active window starts at 25.000 s
    std::vector<int32_t> prev_t = st.committed_toks;
    std::vector<int>     prev_f = st.committed_frames;
    st.committed_toks   = {t_hel, t_lo, t_wor};
    st.committed_frames = {1, 3, 6};
    CohereAsrStreamUpdate u;
    u.audio_time_s = 26.0;
    u.new_tokens   = 3;
    u.new_text     = "hello wor";
    u.text         = "earlier stuff hello wor";
    auto d = s.ingest_stt_update(u, st, prev_t, prev_f, dec);
    CHECK(d.new_segments.size() == 2);
    CHECK(d.new_segments[0].speaker_slot == 0);
    CHECK(d.new_segments[0].text == "hello");
    CHECK(d.new_segments[1].speaker_slot == 1 && d.new_segments[1].text == "wor");
    CHECK_NEAR(d.new_segments[0].words[0].start_ms, 25080.0, 1e-6); // 25000 + 1*80
    CHECK_NEAR(d.new_segments[0].words[0].end_ms, 25320.0, 1e-6);   // 25000 + 3*80 + 80
    CHECK(s.pending_words() == 0);
    // "wor" (25480..25560) lies in slot 1 territory -> new segment.
    CHECK(s.segments().size() == 2);
    CHECK(s.segments().back().speaker_slot == 1);
    CHECK(s.segments().back().text == "wor");

    // Next push: "ld" continues "wor" across pushes; hint path via upd.new_tokens.
    prev_t = st.committed_toks;
    prev_f = st.committed_frames;
    st.committed_toks.push_back(t_ld);
    st.committed_frames.push_back(7);
    u.new_tokens = 1;
    u.new_text   = "ld";
    u.text      += "ld";
    auto d2 = s.ingest_stt_update(u, st, prev_t, prev_f, dec);
    CHECK(d2.new_segments.empty());
    CHECK(d2.updated_segments.size() == 1);
    CHECK(d2.updated_segments[0].text == "world");
    CHECK_NEAR(d2.updated_segments[0].end_ms, 25000.0 + 8 * 80.0, 1e-6);

    // Window slide inside the next push: keep from last word start ("wor"), drop 0.16 s = 2 frames;
    // hint 0 forces the prev-snapshot diff path.
    prev_t = st.committed_toks;
    prev_f = st.committed_frames;
    st.dropped_samples += 2 * 1280;
    st.committed_toks   = {t_wor, t_ld, t_again};
    st.committed_frames = {6 - 2, 7 - 2, 12 - 2};
    u.new_tokens = 0;
    u.new_text   = " again";
    u.text      += " again";
    auto d3 = s.ingest_stt_update(u, st, prev_t, prev_f, dec);
    CHECK(d3.has_segments());
    const auto & last = s.segments().back();
    CHECK(last.text == "world again");
    CHECK_NEAR(last.words.back().start_ms, 25000.0 + 12 * 80.0, 1e-6); // invariant across the slide

    // stream_finish(): Cohere state is reset -> no frames; text spread up to audio_time_s.
    prev_t = st.committed_toks;
    prev_f = st.committed_frames;
    CohereAsrStreamState fin_st; // reset state
    CohereAsrStreamUpdate fin;
    fin.is_final     = true;
    fin.audio_time_s = 27.5;
    fin.new_text     = " right now.";
    fin.text         = u.text + " right now.";
    auto d4 = s.ingest_stt_update(fin, fin_st, prev_t, prev_f, dec);
    CHECK(d4.has_segments());
    const auto & fl = s.segments().back();
    CHECK(fl.text == "world again right now.");
    CHECK(fl.is_final);
    CHECK(fl.words.size() == 4);
    CHECK(fl.words[2].start_ms >= 25960.0 - 1e-6);
    CHECK_NEAR(fl.words[3].end_ms, 27500.0, 1e-6);
    (void)t_now;

    // Multi-update push via ingest_stt_updates (sum of new_tokens = tail of committed_toks).
    LiveDiarizeSession s2;
    s2.sync_diarizer_probs(p, 8, 10.0);
    CohereAsrStreamState st2;
    st2.committed_toks   = {t_hel, t_lo, t_again};
    st2.committed_frames = {2, 3, 9};
    std::vector<CohereAsrStreamUpdate> ups(2);
    ups[0].new_tokens = 2; ups[0].new_text = "hello"; ups[0].text = "hello"; ups[0].audio_time_s = 1.0;
    ups[1].new_tokens = 1; ups[1].new_text = " again"; ups[1].text = "hello again"; ups[1].audio_time_s = 1.5;
    auto d5 = s2.ingest_stt_updates(ups, st2, {}, {}, dec, /*stt_offset_ms=*/1000.0);
    CHECK(d5.new_segments.size() == 1);
    CHECK(d5.new_segments[0].text == "hello again");
    CHECK_NEAR(d5.new_segments[0].start_ms, 1000.0 + 160.0, 1e-6);
    CHECK_NEAR(d5.stt_time_ms, 2500.0, 1e-6);
}

static void test_cjk_tokens() {
    FakeVocab v;
    const int32_t a = v.id(WS + "\xE4\xBD\xA0\xE5\xA5\xBD"); // 你好
    const int32_t b = v.id("\xE4\xB8\x96\xE7\x95\x8C");      // 世界
    auto dec = [&v](std::span<const int32_t> ids) { return v.decode(ids); };
    LiveDiarizeSession s;
    const auto p = make_probs(2000, {{0, 600, 0, 0.9f}, {600, 2000, 1, 0.9f}});
    s.ingest_diarizer_frames(0, 10, 200, 8, p);
    CohereAsrStreamState st;
    st.committed_toks   = {a, b};
    st.committed_frames = {2, 9};
    CohereAsrStreamUpdate u;
    u.new_tokens = 2;
    u.new_text   = "\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xB8\x96\xE7\x95\x8C";
    u.audio_time_s = 1.5;
    auto d = s.ingest_stt_update(u, st, {}, {}, dec);
    CHECK(d.new_segments.size() == 2);                  // per-piece attribution splits on the turn
    CHECK(d.new_segments[0].text == "\xE4\xBD\xA0\xE5\xA5\xBD");
    CHECK(d.new_segments[1].text == "\xE4\xB8\x96\xE7\x95\x8C");
    CHECK(d.new_segments[1].words[0].space_before == false);
}

static void test_labels_and_rebind() {
    LiveDiarizeSession s;
    const auto p = make_probs(4000, {{0, 2000, 0, 0.9f}, {2000, 4000, 1, 0.9f}});
    s.ingest_diarizer_frames(0, 10, 400, 8, p);
    s.ingest_timed_words({tw("hi", 100, 400), tw("hello", 2100, 2500)}, 2600);
    CHECK(s.segments().size() == 2);

    auto b = s.bind_speaker_slot(0, "ahmed", "Ahmed", false, 0.81f);
    CHECK(b.roster_changed);
    CHECK(b.new_segments.empty());
    CHECK(b.updated_segments.size() == 1);
    CHECK(b.updated_segments[0].speaker_label == "ahmed" && b.updated_segments[0].display_name == "Ahmed");
    CHECK(s.speaker(0).bound && s.speaker(0).score > 0.8f);
    auto again = s.bind_speaker_slot(0, "ahmed", "Ahmed", false, 0.85f);
    CHECK(again.updated_segments.empty());              // nothing visible changed

    auto g = s.bind_speaker_slot(1, "guest_001", "", true, 0.55f);
    CHECK(g.updated_segments.size() == 1);
    CHECK(g.updated_segments[0].is_guest);
    CHECK(g.updated_segments[0].display_name == "guest_001");

    // Future segments for a bound slot carry the bound label.
    s.ingest_diarizer_frames(4000, 10, 100, 8, make_probs(1000, {{0, 1000, 1, 0.9f}}));
    auto n = s.ingest_timed_words({tw("more", 3600, 3900)}, 4500);
    CHECK(n.updated_segments.size() == 1 && n.updated_segments[0].text == "hello more");
    CHECK(n.updated_segments[0].speaker_label == "guest_001");

    // UI claim: guest_001 -> Sara (all slots, retroactive).
    auto r = s.rebind_label("guest_001", "sara", "Sara", false);
    CHECK(r.updated_segments.size() == 1);
    CHECK(r.updated_segments[0].speaker_label == "sara" && !r.updated_segments[0].is_guest);
    CHECK(s.speaker(1).display_name == "Sara");
    CHECK_NEAR(s.speaker(1).score, 0.55f, 1e-6);

    auto u = s.bind_speaker_slot(0, "", "", false, 0.0f);
    CHECK(u.updated_segments.size() == 1 && u.updated_segments[0].speaker_label == "Speaker 1");
    CHECK(!s.speaker(0).bound);

    auto bad = s.bind_speaker_slot(9, "x", "x", false, 1.0f);
    CHECK(bad.empty());

    // User pin: automatic probe binds are ignored, probing stops; pin + empty label unpins.
    auto pn = s.bind_speaker_slot(1, "maya", "Maya", false, 1.0f, /*pin=*/true);
    CHECK(pn.updated_segments.size() == 1 && pn.updated_segments[0].display_name == "Maya");
    CHECK(s.speaker(1).pinned);
    auto auto_bind = s.bind_speaker_slot(1, "guest_003", "", true, 0.6f);
    CHECK(auto_bind.empty() && s.speaker(1).label == "maya");
    auto rb = s.rebind_label("maya", "maya_k", "Maya K", false);   // label rename keeps the pin
    CHECK(rb.updated_segments.size() == 1 && s.speaker(1).pinned);
    auto up = s.bind_speaker_slot(1, "", "", false, 0.0f, /*pin=*/true);
    CHECK(!s.speaker(1).pinned && up.updated_segments.size() == 1 && up.updated_segments[0].speaker_label == "Speaker 2");
}

static void test_exports() {
    std::vector<LiveDiarizeSegment> segs(2);
    segs[0].segment_id = 1; segs[0].speaker_slot = 0; segs[0].speaker_label = "ahmed"; segs[0].display_name = "Ahmed";
    segs[0].start_ms = 1234; segs[0].end_ms = 3456; segs[0].text = "Hello there."; segs[0].is_final = true;
    segs[1].segment_id = 2; segs[1].speaker_slot = 1; segs[1].speaker_label = "guest_001"; segs[1].is_guest = true;
    segs[1].is_overlap = true; segs[1].overlapping_speakers = {0};
    segs[1].start_ms = 3661001; segs[1].end_ms = 3662500; segs[1].text = "Say \"hi\" <now> & go\n"; segs[1].is_final = false;

    const std::string srt = LiveDiarizeSession::format_srt(segs);
    CHECK(srt == "1\n00:00:01,234 --> 00:00:03,456\nAhmed: Hello there.\n\n"
                 "2\n01:01:01,001 --> 01:01:02,500\nguest_001: Say \"hi\" <now> & go \n\n");
    LiveDiarizeExportOptions fo;
    fo.finals_only = true;
    CHECK(LiveDiarizeSession::format_srt(segs, fo) == "1\n00:00:01,234 --> 00:00:03,456\nAhmed: Hello there.\n\n");

    const std::string vtt = LiveDiarizeSession::format_vtt(segs);
    CHECK(vtt == "WEBVTT\n\n00:00:01.234 --> 00:00:03.456\n<v Ahmed>Hello there.\n\n"
                 "01:01:01.001 --> 01:01:02.500\n<v guest_001>Say \"hi\" &lt;now&gt; &amp; go \n\n");
    LiveDiarizeExportOptions mo;
    mo.mark_overlap = true;
    CHECK(LiveDiarizeSession::format_text(segs, mo) ==
          "[00:00:01] Ahmed: Hello there.\n[01:01:01] guest_001 [overlap]: Say \"hi\" <now> & go \n");

    const std::string j = LiveDiarizeSession::segment_to_json(segs[1]);
    CHECK(j == "{\"segment_id\":2,\"speaker_slot\":1,\"speaker_label\":\"guest_001\",\"display_name\":\"guest_001\","
               "\"is_guest\":true,\"is_overlap\":true,\"overlapping_speakers\":[0],\"start_ms\":3661001,"
               "\"end_ms\":3662500,\"text\":\"Say \\\"hi\\\" <now> & go\\n\",\"is_final\":false}");
    CHECK(LiveDiarizeSession::segments_to_json(segs).front() == '[');

    LiveDiarizeSpeaker sp;
    sp.slot = 2; sp.label = "Speaker 3"; sp.score = 0.5f; sp.color_idx = 2; sp.speech_ms = 1500;
    CHECK(LiveDiarizeSession::speaker_to_json(sp) ==
          "{\"slot\":2,\"label\":\"Speaker 3\",\"display_name\":\"Speaker 3\",\"is_guest\":false,\"bound\":false,"
          "\"pinned\":false,\"score\":0.5,\"color_idx\":2,\"first_seen_ms\":0,\"last_active_ms\":0,\"speech_ms\":1500}");

    LiveDiarizeTimelineFrame f;
    f.time_ms = 160; f.active_mask = 3; f.probs = {0.912f, 0.5f, 0.0f, 0.0001f, 0, 0, 0, 1.0f};
    CHECK(LiveDiarizeSession::timeline_frame_to_json(f) == "{\"t\":160,\"mask\":3,\"p\":[0.912,0.5,0,0,0,0,0,1]}");

    // Invalid / truncated UTF-8 is dropped so JSON stays valid; valid multibyte kept.
    LiveDiarizeSegment u;
    u.text = std::string("caf\xC3\xA9 \xE4\xBD") + "\x01";
    const std::string uj = LiveDiarizeSession::segment_to_json(u);
    CHECK(uj.find("\"text\":\"caf\xC3\xA9 \\u0001\"") != std::string::npos);

    // Words JSON.
    LiveDiarizeSegment w = segs[0];
    LiveDiarizeWord lw; lw.text = "Hello"; lw.start_ms = 1234; lw.end_ms = 1500; lw.speaker_slot = 0; lw.confidence = 0.9f;
    w.words.push_back(lw);
    CHECK(LiveDiarizeSession::segment_to_json(w, true).find(
              "\"words\":[{\"text\":\"Hello\",\"start_ms\":1234,\"end_ms\":1500,\"speaker_slot\":0,"
              "\"is_overlap\":false,\"overlapping_speakers\":[],\"confidence\":0.9}]") != std::string::npos);
}

static void test_timeline_decimation() {
    // slot 0 = 1.0 for the first half of every 80 ms bucket, else 0 => bucket mean 0.5.
    std::vector<float> p(100 * 8, 0.0f);
    for (int f = 0; f < 100; ++f) {
        if ((f * 10) % 80 < 40) p[static_cast<size_t>(f) * 8] = 1.0f;
        p[static_cast<size_t>(f) * 8 + 1] = 0.25f;
    }
    LiveDiarizeSession a;
    auto d = a.ingest_diarizer_frames(0, 10, 100, 8, p);
    CHECK(d.timeline_frames.size() == 12);
    for (size_t i = 0; i < d.timeline_frames.size(); ++i) {
        CHECK_NEAR(d.timeline_frames[i].time_ms, 80.0 * static_cast<double>(i), 1e-9);
        CHECK_NEAR(d.timeline_frames[i].probs[0], 0.5f, 1e-6);
        CHECK_NEAR(d.timeline_frames[i].probs[1], 0.25f, 1e-6);
        CHECK(d.timeline_frames[i].active_mask == 1);
    }
    auto fz = a.finalize();
    CHECK(fz.timeline_frames.size() == 1);
    CHECK_NEAR(fz.timeline_frames[0].time_ms, 960.0, 1e-9);
    CHECK_NEAR(fz.timeline_frames[0].probs[0], 1.0f, 1e-6); // partial bucket: frames 960..990 (phase 0..30)

    // Chunked feeding (7 frames per call) yields identical buckets.
    LiveDiarizeSession b;
    std::vector<LiveDiarizeTimelineFrame> got;
    for (int f0 = 0; f0 < 100; f0 += 7) {
        const int n = std::min(7, 100 - f0);
        auto dd = b.ingest_diarizer_frames(f0 * 10.0, 10.0, n, 8,
                                           std::span<const float>(p.data() + static_cast<size_t>(f0) * 8, static_cast<size_t>(n) * 8));
        got.insert(got.end(), dd.timeline_frames.begin(), dd.timeline_frames.end());
    }
    CHECK(got.size() == 12);
    bool same = got.size() == d.timeline_frames.size();
    for (size_t i = 0; same && i < got.size(); ++i) {
        same = got[i].time_ms == d.timeline_frames[i].time_ms && got[i].probs == d.timeline_frames[i].probs &&
               got[i].active_mask == d.timeline_frames[i].active_mask;
    }
    CHECK(same);

    // Pass-through at the native step; duplicate re-feed ignored; history bounded.
    LiveDiarizeConfig cfg;
    cfg.timeline_step_ms = 10.0;
    cfg.history_ms       = 2000.0;
    LiveDiarizeSession c(cfg);
    auto e = c.ingest_diarizer_frames(0, 10, 100, 8, p);
    CHECK(e.timeline_frames.size() == 100);
    auto dup = c.ingest_diarizer_frames(500, 10, 50, 8, std::span<const float>(p.data(), 50 * 8));
    CHECK(dup.timeline_frames.empty());
    std::vector<float> longp(1000 * 8, 0.0f);
    c.ingest_diarizer_frames(1000, 10, 1000, 8, longp);
    CHECK(c.history_frames() <= 205);
    CHECK_NEAR(c.diar_covered_ms(), 11000.0, 1e-6);

    // Fewer speakers than 8 (e.g. 4-slot model) and max_speakers clamp.
    LiveDiarizeConfig c4;
    c4.max_speakers = 2;
    LiveDiarizeSession m(c4);
    std::vector<float> p4 = {0.1f, 0.2f, 0.9f, 0.95f};
    auto t4 = m.ingest_diarizer_frames(0, 80, 1, 4, p4);
    CHECK(t4.timeline_frames.size() == 1);
    CHECK(t4.timeline_frames[0].probs[2] == 0.0f && t4.timeline_frames[0].active_mask == 0);
    CHECK(t4.speaker_roster.empty());
}

static void test_probing() {
    LiveDiarizeSession s;
    // slot 0 solo 0..2000, overlap with slot 1 at 2000..3000.
    const auto p = make_probs(3000, {{0, 3000, 0, 0.9f}, {2000, 3000, 1, 0.9f}});
    s.ingest_diarizer_frames(0, 10, 300, 8, p);
    CHECK(s.should_probe_speaker_slot(0, 3000));
    CHECK(!s.should_probe_speaker_slot(1, 3000));     // never solo
    CHECK(!s.should_probe_speaker_slot(5, 3000));     // unseen
    CHECK(!s.should_probe_speaker_slot(-1, 3000));
    auto cands = s.probe_candidates(3000);
    CHECK(cands.size() == 1 && cands[0] == 0);

    const auto runs = s.solo_runs(0, 0, 3000);
    CHECK(runs.size() == 1);
    CHECK_NEAR(runs[0].first, 20.0, 1e-6);
    CHECK_NEAR(runs[0].second, 1980.0, 1e-6);

    // Audio buffer covering 0..3000 ms where sample value encodes its time in ms.
    std::vector<float> audio(48000);
    for (size_t i = 0; i < audio.size(); ++i) audio[i] = static_cast<float>(static_cast<double>(i) / 16.0);
    auto clip = s.extract_clean_slot_audio(0, audio, 0.0);
    CHECK(clip.size() == static_cast<size_t>(1960 * 16));
    CHECK(!clip.empty() && clip.front() >= 20.0f - 0.1f && clip.back() <= 1980.0f);
    auto clip1 = s.extract_clean_slot_audio(0, audio, 0.0, 1.0);    // newest 1.0 s of solo speech
    CHECK(clip1.size() == 16000);
    CHECK(!clip1.empty() && clip1.front() >= 980.0f - 0.1f && clip1.back() <= 1980.0f);
    auto shifted = s.extract_clean_slot_audio(0, std::span<const float>(audio.data(), 16000), 1500.0); // buffer 1500..2500
    CHECK(shifted.size() == static_cast<size_t>(460 * 16));                                         // [1520,1980]
    CHECK(s.extract_clean_slot_audio(1, audio, 0.0).empty());

    s.mark_slot_probed(0, 3000);
    CHECK(!s.should_probe_speaker_slot(0, 4000));     // < 1.5 s since last probe
    CHECK(s.should_probe_speaker_slot(0, 4600));
    CHECK(!s.should_probe_speaker_slot(0, 20000));    // solo speech left the 8 s lookback

    LiveDiarizeConfig cfg;
    cfg.probe_relock_interval_s = 3.0f;
    LiveDiarizeSession l(cfg);
    l.ingest_diarizer_frames(0, 10, 300, 8, p);
    l.bind_speaker_slot(0, "ahmed", "Ahmed", false, 0.9f);
    l.mark_slot_probed(0, 3000);
    CHECK(!l.should_probe_speaker_slot(0, 5000));     // locked: 3 s relock interval
    CHECK(l.should_probe_speaker_slot(0, 6100));
    l.bind_speaker_slot(0, "guest_002", "", true, 0.9f);
    CHECK(l.should_probe_speaker_slot(0, 4600));      // guests re-probe at the normal interval
    l.bind_speaker_slot(0, "ahmed", "Ahmed", false, 1.0f, /*pin=*/true);
    CHECK(!l.should_probe_speaker_slot(0, 9000));     // pinned by the user: never probed

    // Diarizer failure mid-stream: switching to transcript-only flushes pending words.
    LiveDiarizeSession f;
    f.ingest_timed_words({tw("late", 100, 400)}, 500);
    CHECK(f.pending_words() == 1);
    f.set_wait_for_diarizer(false);
    auto fd = f.ingest_timed_words({}, 600);
    CHECK(fd.new_segments.size() == 1 && f.pending_words() == 0);
}

static void test_reset() {
    LiveDiarizeSession s;
    s.ingest_diarizer_frames(0, 10, 100, 8, make_probs(1000, {{0, 1000, 0, 0.9f}}));
    s.ingest_timed_words({tw("x", 100, 300)}, 400);
    s.bind_speaker_slot(0, "ahmed", "Ahmed", false, 0.9f);
    s.reset();
    CHECK(s.segments().empty() && s.roster().empty() && s.history_frames() == 0 && s.pending_words() == 0);
    CHECK(s.speaker(0).label == "Speaker 1" && !s.speaker(0).bound);
    s.ingest_diarizer_frames(0, 10, 100, 8, make_probs(1000, {{0, 1000, 0, 0.9f}}));
    auto d = s.ingest_timed_words({tw("y", 100, 300)}, 400);
    CHECK(d.new_segments.size() == 1 && d.new_segments[0].segment_id == 1);
}

int main() {
    test_single_speaker();
    test_two_speaker_switch_and_pending();
    test_overlap();
    test_turn_switch_debounce();
    test_segment_gap_split_and_inherit();
    test_no_diarizer_and_timeout();
    test_cohere_time_base();
    test_cjk_tokens();
    test_labels_and_rebind();
    test_exports();
    test_timeline_decimation();
    test_probing();
    test_reset();
    if (g_fail) {
        std::fprintf(stderr, "test_live_diarize: %d/%d checks FAILED\n", g_fail, g_checks);
        return EXIT_FAILURE;
    }
    std::printf("test_live_diarize: all %d checks passed\n", g_checks);
    return EXIT_SUCCESS;
}
