#include "llama_voice/llm_client.hpp"
#include "llama_voice/platform.hpp"
#include "llama_voice/barge_in_tracker.hpp"
#include "llama_voice/async_delegator.hpp"
#include "llama_voice/hotwords.hpp"
#include "llama_voice/omarchy_compat.hpp"
#include "llama_voice/stt_pipeline.hpp"
#include "llama_voice/actor_router.hpp"
#include "llama_voice/think_while_talking.hpp"
#include "llama_voice/wav_io.hpp"
#include "llama_voice/audiobook.hpp"
#include "llama_voice/model_hub.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);            \
            return 1;                                                                       \
        }                                                                                   \
    } while (0)

namespace {

// Minimal cross-platform loopback HTTP mock for prewarm_llm_endpoint unit tests
struct MockLlmServer {
    llama_voice::platform::SocketHandle listen_fd = llama_voice::platform::kInvalidSocket;
    int port = 0;
    std::atomic<bool> stop{false};
    std::atomic<bool> sleeping{false};
    std::atomic<int>  props_hits{0};
    std::atomic<int>  completion_hits{0};
    std::atomic<int>  wake_hits{0};
    std::atomic<int>  chat_prewarm_zero_hits{0};
    std::atomic<int>  chat_prewarm_one_hits{0};
    std::atomic<bool> reject_zero_tokens{false};
    std::atomic<bool> sse_engaged{true};
    std::atomic<bool> sse_flat_schema{false};
    std::atomic<bool> slots_busy{false};
    std::atomic<bool> slots_supported{true};
    std::atomic<int>  slots_hits{0};
    std::thread       worker;

    bool start() {
        listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd == llama_voice::platform::kInvalidSocket) return false;
        int opt = 1;
        ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char *>(&opt), sizeof(opt));
        sockaddr_in addr{};
        addr.sin_family      = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port        = 0;
        if (::bind(listen_fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) return false;
        socklen_t alen = sizeof(addr);
        if (::getsockname(listen_fd, reinterpret_cast<sockaddr *>(&addr), &alen) != 0) return false;
        port = ntohs(addr.sin_port);
        if (::listen(listen_fd, 8) != 0) return false;

        worker = std::thread([this]() {
            while (!stop.load()) {
                sockaddr_in cli{};
                socklen_t clen = sizeof(cli);
                auto cfd = ::accept(listen_fd, reinterpret_cast<sockaddr *>(&cli), &clen);
                if (cfd == llama_voice::platform::kInvalidSocket) break;
                char buf[2048];
                const auto n = ::recv(cfd, buf, sizeof(buf) - 1, 0);
                if (n > 0) {
                    buf[n] = '\0';
                    std::string req(buf, static_cast<size_t>(n));
                    std::string body;
                    if (req.rfind("GET /props ", 0) == 0) {
                        props_hits.fetch_add(1);
                        body = sleeping.load() ? "{\"is_sleeping\":true}" : "{\"is_sleeping\":false}";
                    } else if (req.rfind("GET /slots ", 0) == 0) {
                        slots_hits.fetch_add(1);
                        if (!slots_supported.load()) {
                            const std::string nf = "{\"error\":\"not found\"}";
                            std::string resp =
                                "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: " +
                                std::to_string(nf.size()) + "\r\nConnection: close\r\n\r\n" + nf;
                            (void) ::send(cfd, resp.data(), static_cast<int>(resp.size()), llama_voice::platform::kSendFlags);
                            llama_voice::platform::close_socket(cfd);
                            continue;
                        }
                        body = slots_busy.load()
                            ? "[{\"id\":0,\"is_processing\":false},{\"id\":1,\"is_processing\":true}]"
                            : "[{\"id\":0,\"is_processing\":false},{\"id\":1,\"is_processing\":false}]";
                    } else if (req.rfind("POST /completion ", 0) == 0) {
                        completion_hits.fetch_add(1);
                        sleeping.store(false);
                        body = "{\"content\":\"ok\"}";
                    } else if (req.rfind("POST /wake ", 0) == 0) {
                        wake_hits.fetch_add(1);
                        body = "{\"ok\":true}";
                    } else if (req.rfind("POST /v1/chat/completions ", 0) == 0) {
                        if (req.find("\"stream\":true") != std::string::npos) {
                            const bool eng = sse_engaged.load();
                            std::string chunk0;
                            if (sse_flat_schema.load()) {
                                chunk0 = std::string("data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":null}}],\"reasoning_auto\":\"") +
                                         (eng ? "escalated" : "fast") + "\",\"reasoning_auto_escalated\":" + (eng ? "true" : "false") + "}\n\n";
                            } else {
                                chunk0 = std::string("data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{}}],\"reasoning_auto\":{\"engaged\":") +
                                         (eng ? "true" : "false") +
                                         ",\"mode\":\"tools\",\"trig\":\"" + (eng ? "entropy" : "none") +
                                         "\",\"tok_idx\":1,\"lp\":-1.25,\"entropy\":2.34}}\n\n";
                            }
                            std::string sse = chunk0 +
                                (eng ? "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"checking sensors\"}}]}\n\n" : "") +
                                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Kitchen lights are off.\"}}]}\n\n"
                                "data: [DONE]\n\n";
                            std::string resp =
                                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: " +
                                std::to_string(sse.size()) + "\r\nConnection: close\r\n\r\n" + sse;
                            (void) ::send(cfd, resp.data(), static_cast<int>(resp.size()), llama_voice::platform::kSendFlags);
                            llama_voice::platform::close_socket(cfd);
                            continue;
                        }
                        const bool is_zero = (req.find("\"n_predict\":0") != std::string::npos) &&
                                             (req.find("\"cache_prompt\":true") != std::string::npos);
                        if (is_zero) {
                            chat_prewarm_zero_hits.fetch_add(1);
                            if (reject_zero_tokens.load()) {
                                const std::string err_b = "{\"error\":\"max_tokens must be >= 1\"}";
                                std::string resp =
                                    "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: " +
                                    std::to_string(err_b.size()) + "\r\nConnection: close\r\n\r\n" + err_b;
                                (void) ::send(cfd, resp.data(), static_cast<int>(resp.size()), llama_voice::platform::kSendFlags);
                                llama_voice::platform::close_socket(cfd);
                                continue;
                            }
                            body = "{\"choices\":[{\"message\":{\"content\":\"\"}}]}";
                        } else {
                            chat_prewarm_one_hits.fetch_add(1);
                            body = "{\"choices\":[{\"message\":{\"content\":\"ok\"}}]}";
                        }
                    } else {
                        body = "{}";
                    }
                    std::string resp =
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                        std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
                    (void) ::send(cfd, resp.data(), static_cast<int>(resp.size()), llama_voice::platform::kSendFlags);
                }
                llama_voice::platform::close_socket(cfd);
            }
        });
        return true;
    }

    ~MockLlmServer() {
        stop.store(true);
        if (listen_fd != llama_voice::platform::kInvalidSocket) {
#ifdef _WIN32
            ::shutdown(listen_fd, SD_BOTH);
#else
            ::shutdown(listen_fd, SHUT_RDWR);
#endif
            llama_voice::platform::close_socket(listen_fd);
            listen_fd = llama_voice::platform::kInvalidSocket;
        }
        if (worker.joinable()) worker.join();
    }
};

} // namespace

int main() {
    llama_voice::platform::SocketRuntimeGuard sock_guard;
    CHECK(sock_guard.ok);

    // 1. CPU affinity spec parser
    {
        std::vector<int> cores;
        std::string err;
        CHECK(llama_voice::platform::parse_cpu_affinity_spec("4-7", cores, &err));
        CHECK((cores == std::vector<int>{4, 5, 6, 7}));

        CHECK(llama_voice::platform::parse_cpu_affinity_spec("6, 4-5, 12-13, 5", cores, &err));
        CHECK((cores == std::vector<int>{4, 5, 6, 12, 13}));

        CHECK(!llama_voice::platform::parse_cpu_affinity_spec("", cores, &err));
        CHECK(!llama_voice::platform::parse_cpu_affinity_spec("7-4", cores, &err));
        CHECK(!llama_voice::platform::parse_cpu_affinity_spec("abc", cores, &err));
        CHECK(!llama_voice::platform::parse_cpu_affinity_spec("-1", cores, &err));
    }

    // 2. Wake-word LLM pre-warm behavior (zero KV touch when awake; wakes when sleeping; custom path POST)
    {
        MockLlmServer srv;
        CHECK(srv.start());
        const std::string base = "http://127.0.0.1:" + std::to_string(srv.port);

        // 2a. Server already awake -> GET /props only, ZERO /completion call!
        srv.sleeping.store(false);
        auto r_awake = llama_voice::prewarm_llm_endpoint(base, 2000);
        CHECK(r_awake.reachable);
        CHECK(!r_awake.was_sleeping);
        CHECK(!r_awake.woke);
        CHECK(srv.props_hits.load() == 1);
        CHECK(srv.completion_hits.load() == 0);

        // 2b. Server sleeping -> GET /props sees is_sleeping:true -> POST /completion wakes it!
        srv.sleeping.store(true);
        auto r_sleep = llama_voice::prewarm_llm_endpoint(base, 2000);
        CHECK(r_sleep.reachable);
        CHECK(r_sleep.was_sleeping);
        CHECK(r_sleep.woke);
        CHECK(srv.props_hits.load() == 2);
        CHECK(srv.completion_hits.load() == 1);
        CHECK(!srv.sleeping.load());

        // 2c. Explicit custom webhook path -> direct POST
        auto r_custom = llama_voice::prewarm_llm_endpoint(base + "/wake", 2000);
        CHECK(r_custom.reachable);
        CHECK(r_custom.woke);
        CHECK(srv.wake_hits.load() == 1);

        // 3. X1 89e4b6354d zero-LM-head speculative prefix pre-warm (n_predict=0 + cache_prompt=true)
        llama_voice::LlmStreamConfig cfg;
        cfg.base_url = base + "/v1";
        cfg.model    = "default";
        std::vector<llama_voice::ChatMessage> msgs = {{"user", "Check the kitchen thermostat and living room lights"}};

        // 3a. Modern ArifiLabs/llama.cpp server accepts n_predict=0 directly (zero LM-head overhead)
        srv.reject_zero_tokens.store(false);
        auto r_z = llama_voice::prewarm_chat_prefix(cfg, msgs, 2000);
        CHECK(r_z.reachable);
        CHECK(r_z.woke);
        CHECK(r_z.zero_lm_head);
        CHECK(srv.chat_prewarm_zero_hits.load() == 1);
        CHECK(srv.chat_prewarm_one_hits.load() == 0);

        // 3b. Older/third-party server rejecting max_tokens=0 with HTTP 400 auto-falls back to max_tokens=1
        srv.reject_zero_tokens.store(true);
        auto r_fb = llama_voice::prewarm_chat_prefix(cfg, msgs, 2000);
        CHECK(r_fb.reachable);
        CHECK(r_fb.woke);
        CHECK(!r_fb.zero_lm_head);
        CHECK(srv.chat_prewarm_zero_hits.load() == 2);
        CHECK(srv.chat_prewarm_one_hits.load() == 1);

        // 4. X1 89e4b6354d SSE chunk-0 reasoning_auto telemetry (BOTH flat 89e4b6354d & nested object schemas)
        for (bool use_flat : {true, false}) {
            srv.sse_flat_schema.store(use_flat);
            for (bool want_eng : {true, false}) {
                srv.sse_engaged.store(want_eng);
                std::atomic<bool> cancel{false};
                std::string full_out, err, thoughts;
                llama_voice::LlmReasoningAutoTelemetry got_ra;
                int ra_calls = 0;
                const bool ok = llama_voice::stream_openai_chat(
                    cfg, msgs,
                    [&](const std::string &) { return true; },
                    cancel, &full_out, &err,
                    [&](const std::string & th) { thoughts += th; return true; },
                    [&](const llama_voice::LlmReasoningAutoTelemetry & ra) {
                        got_ra = ra;
                        ++ra_calls;
                        return true;
                    });
                CHECK(ok);
                CHECK(ra_calls == 1);
                CHECK(got_ra.present);
                CHECK(got_ra.engaged == want_eng);
                if (use_flat) {
                    CHECK(got_ra.mode == (want_eng ? "escalated" : "fast"));
                    CHECK(got_ra.trig == (want_eng ? "escalated" : "fast"));
                } else {
                    CHECK(got_ra.mode == "tools");
                    CHECK(got_ra.trig == (want_eng ? "entropy" : "none"));
                    CHECK(got_ra.tok_idx == 1);
                    CHECK(got_ra.lp < -1.0 && got_ra.lp > -1.5);
                    CHECK(got_ra.entropy > 2.3 && got_ra.entropy < 2.4);
                }
                CHECK(full_out == "Kitchen lights are off.");
                CHECK(thoughts.empty() != want_eng);
            }
        }
    }

    // 5. Heard-words-only BargeInTracker unit tests (zero VRAM)
    {
        llama_voice::BargeInTracker bt;
        bt.set_full_text("[mood:dry] First sentence finished cleanly. Second sentence was interrupted halfway through. Third never started.");
        bt.record_clause("[mood:dry] First sentence finished cleanly.", 0.0, 1200.0);
        bt.record_clause("Second sentence was interrupted halfway through.", 1300.0, 3300.0);

        // 5a. Cancelled before any audio played -> empty spoken_text, full unspoken_text
        auto t0 = bt.compute_truncation(0.0);
        CHECK(t0.spoken_text.empty());
        CHECK(t0.truncated);
        CHECK(t0.unspoken_text.find("First sentence") != std::string::npos);
        CHECK(t0.unspoken_text.find("Third never started.") != std::string::npos);

        // 5b. Interrupted mid-clause 2 (2100 ms = 40% into clause 2) -> keeps clause 1 + whole-word prefix of clause 2
        auto t_mid = bt.compute_truncation(2100.0);
        CHECK(t_mid.truncated);
        CHECK(t_mid.spoken_text.rfind("First sentence finished cleanly. Second", 0) == 0);
        CHECK(t_mid.spoken_text.find("through.") == std::string::npos);
        CHECK(t_mid.unspoken_text.find("through.") != std::string::npos);
        CHECK(t_mid.unspoken_text.find("Third never started.") != std::string::npos);
        CHECK(t_mid.spoken_text.find("[mood:") == std::string::npos);

        // 5c. Played all recorded audio when full_text matches -> not truncated
        llama_voice::BargeInTracker bt_done;
        bt_done.set_full_text("All lights are off.");
        bt_done.record_clause("All lights are off.", 0.0, 900.0);
        auto t_all = bt_done.compute_truncation(1200.0);
        CHECK(!t_all.truncated);
        CHECK(t_all.spoken_text == "All lights are off.");
        CHECK(t_all.unspoken_text.empty());
    }

    // 6. Conversational AsyncTaskDelegator (anti-talk-over spacing, coalescing & completion)
    {
        llama_voice::AsyncTaskDelegator del;
        bool ack_q = false;
        const std::string tid = del.create_task(
            "Web search: Paris weather", "Checking Paris weather for you.", "jarvis_studio",
            "sess_1", 8000, 10000, &ack_q);
        CHECK(ack_q);
        CHECK(del.active_count() == 1);
        CHECK(del.pending_speech_count() == 1);

        // Strict anti-talk-over: never pops while assistant is speaking or room is not quiet
        llama_voice::SpokenTaskUpdate upd;
        CHECK(!del.pop_ready_speech(upd, 10100, /*room_is_quiet=*/true,  /*assistant_speaking=*/true,  "sess_1"));
        CHECK(!del.pop_ready_speech(upd, 10100, /*room_is_quiet=*/false, /*assistant_speaking=*/false, "sess_1"));
        // Wrong session must not steal pinned task speech
        CHECK(!del.pop_ready_speech(upd, 10100, /*room_is_quiet=*/true,  /*assistant_speaking=*/false, "sess_2"));
        // Matching quiet session pops initial ack cleanly
        CHECK(del.pop_ready_speech(upd, 10200, /*room_is_quiet=*/true,   /*assistant_speaking=*/false, "sess_1"));
        CHECK(upd.kind == "ack" && upd.task_id == tid);

        // Progress note inside 8000 ms spacing window is suppressed (silent progress update only)
        bool pq = true;
        CHECK(del.post_progress(tid, "Querying forecast API...", 30, false, 13000, &pq));
        CHECK(!pq);
        CHECK(del.pending_speech_count() == 0);

        // Progress note after 8000 ms spacing window is queued; a second update while waiting coalesces in-place
        CHECK(del.post_progress(tid, "Halfway through results.", 50, false, 19000, &pq));
        CHECK(pq);
        CHECK(del.pending_speech_count() == 1);
        CHECK(del.post_progress(tid, "Almost done, summarizing.", 80, false, 19500, &pq));
        CHECK(pq);
        CHECK(del.pending_speech_count() == 1);

        // Completion purges stale unspoken progress notes and always queues the final result
        CHECK(del.complete_task(tid, "Paris is 18 degrees and sunny.", "normal", 20000, false));
        CHECK(del.active_count() == 0);
        CHECK(del.pending_speech_count() == 1);
        CHECK(del.pop_ready_speech(upd, 20100, /*room_is_quiet=*/true, /*assistant_speaking=*/false, "sess_1"));
        CHECK(upd.kind == "complete" && upd.text == "Paris is 18 degrees and sunny.");
    }

    // 7. INC-029 regression: Hotword phonetic snap must NEVER overwrite "bedroom" -> "Bathroom"
    {
        const std::vector<std::pair<std::string, float>> terms = {
            {"Bathroom", 1.0f},
            {"Chandelier", 1.0f},
            {"Jarvis", 1.0f},
            {"Arifi", 1.0f},
        };

        // Common room noun "bedroom" MUST NOT snap to "Bathroom" even when "Bedroom" is absent from hotwords.txt
        CHECK(llama_voice::apply_phonetic_keyterm_snap("Turn on the bedroom light.", terms) ==
              "Turn on the bedroom light.");
        CHECK(llama_voice::apply_phonetic_keyterm_snap("Turn on the bedroom and kitchen lights.", terms) ==
              "Turn on the bedroom and kitchen lights.");
        // Shared-suffix stem guard: "playroom" / "sunroom" must not snap to "Bathroom"
        CHECK(llama_voice::apply_phonetic_keyterm_snap("Check the playroom.", terms) ==
              "Check the playroom.");
        CHECK(llama_voice::apply_phonetic_keyterm_snap("Open the sunroom blinds.", terms) ==
              "Open the sunroom blinds.");
        // Common room noun "bathroom" stays intact as well (never mutated)
        CHECK(llama_voice::apply_phonetic_keyterm_snap("Turn on the bathroom light.", terms) ==
              "Turn on the bathroom light.");
        // True phonetic misspellings of real proper keyterms STILL snap cleanly
        CHECK(llama_voice::apply_phonetic_keyterm_snap("Turn on the shandelier.", terms) ==
              "Turn on the Chandelier.");
        CHECK(llama_voice::apply_phonetic_keyterm_snap("Hey Jarvas.", terms) ==
              "Hey Jarvis.");
    }

    // 8. INC-029 regression: Lossless one-breath wake handoff + leading wake-phrase stripping
    {
        // 8a. Leading wake phrase stripping
        CHECK(llama_voice::strip_leading_wake_phrase("Jarvis, turn on the kitchen.", "hey_jarvis") ==
              "Turn on the kitchen.");
        CHECK(llama_voice::strip_leading_wake_phrase("Hey Jarvis, turn on the bedroom light.", "hey_jarvis") ==
              "Turn on the bedroom light.");
        CHECK(llama_voice::strip_leading_wake_phrase("Okay Jarvis turn off the chandelier.", "hey_jarvis") ==
              "Turn off the chandelier.");
        // Non-wake utterances untouched
        CHECK(llama_voice::strip_leading_wake_phrase("Turn on the kitchen.", "hey_jarvis") ==
              "Turn on the kitchen.");
        // Bare wake phrase without follow-up command returns empty
        CHECK(llama_voice::strip_leading_wake_phrase("Hey Jarvis.", "hey_jarvis").empty());

        // 8a-2. INC-036 regression: Phonetic wake variants ("Jervis", "Jarvas", "Garvis") & wake-word-agnostic 1-edit
        CHECK(llama_voice::strip_leading_wake_phrase("Jervis, turn off the kitchen.", "hey_jarvis") ==
              "Turn off the kitchen.");
        CHECK(llama_voice::strip_leading_wake_phrase("Hey Jervis, turn off the kitchen.", "hey_jarvis") ==
              "Turn off the kitchen.");
        CHECK(llama_voice::strip_leading_wake_phrase("Jarvas turn on the bedroom light.", "hey_jarvis") ==
              "Turn on the bedroom light.");
        CHECK(llama_voice::strip_leading_wake_phrase("Garvis, what time is it?", "hey_jarvis") ==
              "What time is it?");
        CHECK(llama_voice::strip_leading_wake_phrase("Jervis.", "hey_jarvis").empty());
        CHECK(llama_voice::strip_leading_wake_phrase("Alixa, play jazz.", "alexa") ==
              "Play jazz.");
        // Distant-mic wake-preroll vocative mishears ("Jerry, ...", "Jeremy, ...", "Driver's ...") strip ONLY when from_wake_preroll=true
        CHECK(llama_voice::strip_leading_wake_phrase("Jerry, turn off the kitchen.", "hey_jarvis", {}, true) ==
              "Turn off the kitchen.");
        CHECK(llama_voice::strip_leading_wake_phrase("Jeremy, turn off the kitchen.", "hey_jarvis", {}, true) ==
              "Turn off the kitchen.");
        CHECK(llama_voice::strip_leading_wake_phrase("Driver's kitchen light on.", "hey_jarvis", {}, true) ==
              "Kitchen light on.");
        CHECK(llama_voice::strip_leading_wake_phrase("Driver's kitchen light on.", "hey_jarvis", {}, false) ==
              "Driver's kitchen light on.");
        CHECK(llama_voice::strip_leading_wake_phrase("Jerry, turn off the kitchen.", "hey_jarvis", {}, false) ==
              "Jerry, turn off the kitchen.");
        // Common command words must NEVER be falsely stripped as phonetic wake variants
        CHECK(llama_voice::strip_leading_wake_phrase("Service the heater.", "hey_jarvis") ==
              "Service the heater.");
        CHECK(llama_voice::strip_leading_wake_phrase("Please turn on the lights.", "hey_jarvis") ==
              "Please turn on the lights.");

        // 8b. One-breath wake handoff extraction (32000 samples = 2.0 s of 16 kHz audio with speech onset)
        std::vector<int16_t> speech_2s(32000, 0);
        for (size_t i = 4800; i < 30000; ++i) {
            speech_2s[i] = static_cast<int16_t>((i % 2 == 0) ? 2400 : -2400);
        }
        // Case 1 (15:56:09): VAD-SPOTTER heard full one-breath "Jarvis, turn on the kitchen."
        auto h_vs = llama_voice::extract_one_breath_wake_handoff(
            speech_2s, "Jarvis, turn on the kitchen.", "hey_jarvis",
            /*settle_delay_ms=*/0, /*wake_preroll_ms=*/350,
            /*is_vad_spotter=*/true, /*is_weak_or_nearmiss=*/true);
        CHECK(h_vs.size() >= 24000); // Preserves full utterance from speech onset instead of dropping!

        // Case 1b (INC-036 20:00:37): VAD-SPOTTER heard phonetic "Jervis turn off the" -> full buffer preserved!
        auto h_vs_jervis = llama_voice::extract_one_breath_wake_handoff(
            speech_2s, "Jervis turn off the", "hey_jarvis",
            /*settle_delay_ms=*/0, /*wake_preroll_ms=*/600,
            /*is_vad_spotter=*/true, /*is_weak_or_nearmiss=*/true);
        CHECK(h_vs_jervis.size() == speech_2s.size());

        // Case 1c (INC-036 LLR / INC-030 Clip C): VAD-SPOTTER accepted multi-word LLR burst -> full buffer preserved!
        auto h_vs_llr3 = llama_voice::extract_one_breath_wake_handoff(
            speech_2s, "Jeremy, stand up.", "hey_jarvis",
            /*settle_delay_ms=*/0, /*wake_preroll_ms=*/600,
            /*is_vad_spotter=*/true, /*is_weak_or_nearmiss=*/true);
        CHECK(h_vs_llr3.size() == speech_2s.size());
        auto h_vs_llr6 = llama_voice::extract_one_breath_wake_handoff(
            speech_2s, "Drop is turn off the heat.", "hey_jarvis",
            /*settle_delay_ms=*/0, /*wake_preroll_ms=*/600,
            /*is_vad_spotter=*/true, /*is_weak_or_nearmiss=*/true);
        CHECK(h_vs_llr6.size() == speech_2s.size());

        // Case 1d: VAD-SPOTTER pure wake phrase (exact, phonetic, or 2-word LLR garble) -> still empty!
        CHECK(llama_voice::extract_one_breath_wake_handoff(
            speech_2s, "Jarvis.", "hey_jarvis", 0, 600, true, true).empty());
        CHECK(llama_voice::extract_one_breath_wake_handoff(
            speech_2s, "Jervis.", "hey_jarvis", 0, 600, true, true).empty());
        CHECK(llama_voice::extract_one_breath_wake_handoff(
            speech_2s, "Dark Star", "hey_jarvis", 0, 600, true, true).empty());

        // Case 2 (13:34:34): Near-miss openWakeWord heard "Jarvis, turn on the"
        auto h_nm = llama_voice::extract_one_breath_wake_handoff(
            speech_2s, "Jarvis, turn on the", "hey_jarvis",
            /*settle_delay_ms=*/240, /*wake_preroll_ms=*/350,
            /*is_vad_spotter=*/false, /*is_weak_or_nearmiss=*/true);
        CHECK(h_nm.size() >= 24000); // Preserves speech onset so "turn on" is never clipped!

        // Case 3 (15:56:30): Weak wake where Stage-2 only caught "Jarvis" during 160ms settle + 110ms STT
        auto h_wk = llama_voice::extract_one_breath_wake_handoff(
            speech_2s, "Jarvis", "hey_jarvis",
            /*settle_delay_ms=*/160, /*wake_preroll_ms=*/350,
            /*is_vad_spotter=*/false, /*is_weak_or_nearmiss=*/true);
        CHECK(h_wk.size() >= 6000); // Adds generous Stage-2 margin past 160ms settle!

        // Case 4: Strong 2-breath wake ("Hey Jarvis." + pause, settle=0) -> empty handoff (zero noise carryover)
        auto h_2b = llama_voice::extract_one_breath_wake_handoff(
            speech_2s, "Hey Jarvis.", "hey_jarvis",
            /*settle_delay_ms=*/0, /*wake_preroll_ms=*/350,
            /*is_vad_spotter=*/false, /*is_weak_or_nearmiss=*/false);
        CHECK(h_2b.empty());

        // Case 5 (Dec 16 16:43:01 regression): Strong+owner (settle=0, empty wake_stt_text) with active
        // speech at the tail ("Jarvis, tur...") preserves from wake onset (inc_wake=true) instead of 0 ms;
        // whereas paused strong+owner (quiet tail) stays empty (inc_wake=false)!
        std::vector<int16_t> one_breath_tail(40000, 0); // 2.5 s: silence, "Jarvis" @ 1.7-2.2s, "tur..." @ 2.3-2.5s
        for (size_t i = 27200; i < 35200; ++i) one_breath_tail[i] = static_cast<int16_t>((i % 2 == 0) ? 3200 : -3200);
        for (size_t i = 36800; i < 40000; ++i) one_breath_tail[i] = static_cast<int16_t>((i % 2 == 0) ? 2400 : -2400);
        bool inc_wake_ob = false;
        auto h_strong_ob = llama_voice::extract_one_breath_wake_handoff(
            one_breath_tail, "", "hey_jarvis",
            /*settle_delay_ms=*/0, /*wake_preroll_ms=*/600,
            /*is_vad_spotter=*/false, /*is_weak_or_nearmiss=*/false, {}, &inc_wake_ob);
        CHECK(inc_wake_ob);
        CHECK(h_strong_ob.size() >= 14000 && h_strong_ob.size() <= 24000); // ~0.9-1.5 s intact "Jarvis, tur..."

        std::vector<int16_t> paused_tail(40000, 0); // 2.5 s: "Jarvis" @ 1.4-2.0s, quiet tail @ 2.0-2.5s
        for (size_t i = 22400; i < 32000; ++i) paused_tail[i] = static_cast<int16_t>((i % 2 == 0) ? 3200 : -3200);
        bool inc_wake_paused = true;
        auto h_strong_paused = llama_voice::extract_one_breath_wake_handoff(
            paused_tail, "", "hey_jarvis",
            /*settle_delay_ms=*/0, /*wake_preroll_ms=*/600,
            /*is_vad_spotter=*/false, /*is_weak_or_nearmiss=*/false, {}, &inc_wake_paused);
        CHECK(!inc_wake_paused);
        CHECK(h_strong_paused.empty());
    }

    // 9. L-063 Omarchy voice-lite compatibility: constant-time Bearer auth, voice aliases, LRU VAD sessions, health URL
    {
        // 9a. Constant-time Bearer auth
        CHECK(llama_voice::constant_time_equals("secret-123", "secret-123"));
        CHECK(!llama_voice::constant_time_equals("secret-123", "secret-124"));
        CHECK(!llama_voice::constant_time_equals("secret-123", "secret-1234"));
        CHECK(llama_voice::verify_bearer_authorization("Bearer topsecret", "topsecret"));
        CHECK(llama_voice::verify_bearer_authorization("  Bearer topsecret\r\n", "topsecret"));
        CHECK(!llama_voice::verify_bearer_authorization("Bearer wrong", "topsecret"));
        CHECK(!llama_voice::verify_bearer_authorization("", "topsecret"));
        CHECK(llama_voice::verify_bearer_authorization("", "")); // Open loopback when no key set

        // 9b. --api-key-file fails closed on missing/empty file
        std::string key_out, key_err;
        CHECK(!llama_voice::load_api_key_secret("/nonexistent/path/voice.key", key_out, "VOICE_API_KEY", &key_err));

        // 9c. Omarchy & OpenAI voice preset aliases
        CHECK(llama_voice::resolve_voice_preset_alias("woman") == "af_heart");
        CHECK(llama_voice::resolve_voice_preset_alias("MAN")   == "am_michael");
        CHECK(llama_voice::resolve_voice_preset_alias("alloy") == "af_heart");
        CHECK(llama_voice::resolve_voice_preset_alias("onyx")  == "am_michael");
        CHECK(llama_voice::resolve_voice_preset_alias("jarvis_studio").empty());

        // 9d. Bounded LRU VadSessionStore + sub-frame buffering + reset
        struct MockVad {
            llama_voice::SileroVadModel::State make_state() const noexcept { return {}; }
            float process_chunk(std::span<const float> chunk, llama_voice::SileroVadModel::State &) const {
                float peak = 0.0f;
                for (float v : chunk) peak = std::max(peak, std::fabs(v));
                return peak > 0.2f ? 0.92f : 0.04f;
            }
            std::vector<float> process_stream(std::span<const float> audio, llama_voice::SileroVadModel::State & st) const {
                std::vector<float> out;
                for (size_t pos = 0; pos + 512 <= audio.size(); pos += 512) {
                    out.push_back(process_chunk(audio.subspan(pos, 512), st));
                }
                return out;
            }
        } mvad;

        llama_voice::VadSessionStore store;
        std::vector<float> half_speech(256, 0.5f);
        auto r1 = store.score(mvad, half_speech, "sess-A");
        CHECK(r1.pending && !r1.speech); // Buffered 256 < 512 samples
        auto r2 = store.score(mvad, half_speech, "sess-A");
        CHECK(!r2.pending && r2.speech && r2.prob > 0.9f); // 512 samples reached -> speech!
        store.reset("sess-A");
        auto r3 = store.score(mvad, {}, "sess-A");
        CHECK(!r3.pending && !r3.speech && r3.prob == 0.0f);

        // LRU cap at kMaxSessions (16)
        std::vector<float> quiet(512, 0.0f);
        for (int s = 0; s < 24; ++s) {
            (void) store.score(mvad, quiet, "sess-" + std::to_string(s));
        }
        CHECK(store.size() == llama_voice::VadSessionStore::kMaxSessions);

        // 9e. Silero-VAD EOT fallback: active tail -> low prob, trailing silence -> high prob
        std::vector<float> active_tail(512 * 20, 0.5f);
        CHECK(llama_voice::estimate_silero_turn_eot_prob(mvad, active_tail) < 0.2f);
        std::vector<float> done_utt(512 * 30, 0.0f);
        for (size_t i = 0; i < 512 * 10; ++i) done_utt[i] = 0.5f; // 320 ms speech + 640 ms silence
        CHECK(llama_voice::estimate_silero_turn_eot_prob(mvad, done_utt) > 0.85f);

        // 9f. Health URL parser
        const auto pu = llama_voice::parse_http_health_url("http://127.0.0.1:18198/health");
        CHECK(pu.ok && pu.host == "127.0.0.1" && pu.port == 18198 && pu.path == "/health");
        CHECK(!llama_voice::parse_http_health_url("https://example.com/health").ok);

        // 9g. L-063B Risk-tiered STT confidence gating
        CHECK(llama_voice::confidence_from_avg_logprob(0.0f) == 1.0f);
        CHECK(llama_voice::confidence_from_avg_logprob(-25.0f) == 0.0f);
        const float c_mid = llama_voice::confidence_from_avg_logprob(-0.12f); // ~0.8869
        CHECK(c_mid > 0.88f && c_mid < 0.89f);

        llama_voice::RiskTier rt = llama_voice::RiskTier::Reversible;
        CHECK(llama_voice::parse_risk_tier("reversible", rt) && rt == llama_voice::RiskTier::Reversible);
        CHECK(llama_voice::parse_risk_tier("DESTRUCTIVE", rt) && rt == llama_voice::RiskTier::Destructive);
        CHECK(llama_voice::parse_risk_tier("screen", rt) && rt == llama_voice::RiskTier::Screen);
        CHECK(!llama_voice::parse_risk_tier("unknown_tier", rt));

        const auto g_rev = llama_voice::evaluate_risk_gate(-0.12f, llama_voice::RiskTier::Reversible);
        const auto g_des = llama_voice::evaluate_risk_gate(-0.12f, llama_voice::RiskTier::Destructive);
        const auto g_scr = llama_voice::evaluate_risk_gate(-0.22f, llama_voice::RiskTier::Screen);
        const auto g_scr_fail = llama_voice::evaluate_risk_gate(-0.30f, llama_voice::RiskTier::Screen);
        CHECK(g_rev.allowed && g_rev.threshold == 0.85f);
        CHECK(!g_des.allowed && g_des.threshold == 0.92f);
        CHECK(g_scr.allowed && g_scr.threshold == 0.78f);
        CHECK(!g_scr_fail.allowed);
        CHECK(llama_voice::evaluate_risk_gate(-0.05f, llama_voice::RiskTier::Destructive).allowed);

        // 9h. L-063B Dialogue exit phrase detector
        CHECK(llama_voice::is_dialogue_exit_phrase("stop"));
        CHECK(llama_voice::is_dialogue_exit_phrase("  Goodbye! "));
        CHECK(llama_voice::is_dialogue_exit_phrase("End dialogue."));
        CHECK(llama_voice::is_dialogue_exit_phrase("quit"));
        CHECK(!llama_voice::is_dialogue_exit_phrase("please stop the kitchen timer"));
        CHECK(!llama_voice::is_dialogue_exit_phrase("tell me the weather"));
        CHECK(!llama_voice::is_dialogue_exit_phrase(""));
    }

    // 10. L-075B / L-076 Hybrid Cinema Actor Router & Wake/ASR Diagnostics Ring Buffer
    {
        using Router = llama_voice::BreezeActorRouter;
        CHECK(Router::has_inline_breeze_cue("Well (laugh) that worked."));
        CHECK(Router::has_inline_breeze_cue("(sigh) Rain on the glass."));
        CHECK(!Router::has_inline_breeze_cue("[chuckle] Ladies and gentlemen!")); // Legacy bracket cues stay on OmniVoice/Reverb!
        CHECK(!Router::has_inline_breeze_cue("[laugh] Welcome back, sir."));
        CHECK(!Router::has_inline_breeze_cue("Turn on the kitchen lights."));

        const auto parsed_cue = llama_voice::VoiceDirectives::parse_segments("[mood:whisper] [sigh] All systems nominal.");
        const std::string prep = Router::prepare_breeze_text("[mood:whisper] [sigh] All systems nominal.", parsed_cue);
        CHECK(prep == "(sigh) All systems nominal.");

        const std::string m_inst = Router::mood_to_breeze_instruct("whisper");
        CHECK(m_inst.find("whisper") != std::string::npos);
        const std::string smith_dark = Router::mood_to_breeze_instruct("dark", "smith_studio");
        CHECK(smith_dark.find("contempt") != std::string::npos);
        const std::string smith_dry = Router::mood_to_breeze_instruct("dry", "smith__dry");
        CHECK(smith_dry.find("clinical") != std::string::npos);
        CHECK(Router::mood_to_breeze_instruct("manic", "joker_studio").find("without shouting") != std::string::npos);
        CHECK(Router::mood_to_breeze_instruct("dry", "jarvis_studio").find("British RP") != std::string::npos);
        CHECK(Router::mood_to_breeze_instruct("calm", "hal9000_studio").find("clinical monotone") != std::string::npos);
        CHECK(Router::mood_to_breeze_instruct("dark", "noir_studio").find("hardboiled") != std::string::npos);
        CHECK(Router::has_inline_breeze_cue("Mr. Anderson... (clears throat) forgive me."));

        // L-097 Multi-beat Breeze acting split (single-beat stays 1 pass; mid-line mood/instruct switch splits cleanly)
        {
            const std::string single_line = "[mood:dark] Good evening. (clears throat) All systems online.";
            const auto p_single = llama_voice::VoiceDirectives::parse_segments(single_line);
            const auto b_single = Router::split_breeze_beats(single_line, p_single, "smith_studio");
            CHECK(b_single.size() == 1);
            CHECK(b_single[0].text == "Good evening. (clears throat) All systems online.");
            CHECK(b_single[0].instruct.find("contempt") != std::string::npos);

            const std::string multi_line =
                "[mood:dark] Good evening, Mr. Anderson. "
                "[mood:amused] (clears throat) Forgive me, sir. "
                "[pause:180] [instruct:Speak with icy calm precision.] All systems are online.";
            const auto p_multi = llama_voice::VoiceDirectives::parse_segments(multi_line);
            const auto b_multi = Router::split_breeze_beats(multi_line, p_multi, "smith_studio");
            CHECK(b_multi.size() == 3);
            CHECK(b_multi[0].text == "Good evening, Mr. Anderson.");
            CHECK(b_multi[0].instruct.find("contempt") != std::string::npos);
            CHECK(b_multi[1].text == "(clears throat) Forgive me, sir.");
            CHECK(b_multi[1].instruct.find("clinical") != std::string::npos);
            CHECK(b_multi[2].text == "All systems are online.");
            CHECK(b_multi[2].pause_before_ms == 180);
            CHECK(b_multi[2].instruct == "Speak with icy calm precision.");
        }

        // Language guard: EN/FR/ZH/JA/KO allowed; Bosnian/Arabic/Romanian stay on OmniVoice
        CHECK(Router::is_breeze_supported_lang("en"));
        CHECK(Router::is_breeze_supported_lang("zh"));
        CHECK(!Router::is_breeze_supported_lang("fr-FR"));
        CHECK(!Router::is_breeze_supported_lang("bs"));
        CHECK(!Router::is_breeze_supported_lang("ar"));
        CHECK(!Router::is_breeze_supported_lang("ro"));

        // --breeze-voices routing (keeps *_fast on Reverb, routes listed personas when ref exists)
        const std::vector<std::string> bvoices = {"jarvis", "noir"};
        CHECK(Router::should_auto_route_breeze("Good evening.", "jarvis", "", "", "en", false, bvoices, false, true));
        CHECK(!Router::should_auto_route_breeze("Good evening.", "jarvis_fast", "", "", "en", false, bvoices, false, true));
        CHECK(!Router::should_auto_route_breeze("Dobar dan.", "jarvis", "", "", "bs", false, bvoices, false, true));
        CHECK(Router::should_auto_route_breeze("(laugh) Quite right, sir.", "jarvis", "", "", "en", false, {}, true, true));
        CHECK(!Router::should_auto_route_breeze("Kitchen lights off.", "jarvis", "", "", "en", false, {}, true, true));

        // Dual-CFG defaults engage only when BOTH ref and instruct are present
        float gs = 2.0f, gs_ref = 0.0f, gs_ins = 0.0f;
        Router::apply_dual_cfg_defaults(gs, gs_ref, gs_ins, true, true, "noir_studio");
        CHECK(gs_ref > 2.2f && gs_ref < 2.4f && gs_ins > 1.4f && gs_ins < 1.6f);
        float gs_ref_s = 0.0f, gs_ins_s = 0.0f;
        Router::apply_dual_cfg_defaults(gs, gs_ref_s, gs_ins_s, true, true, "smith_studio");
        CHECK(gs_ref_s > 1.85f && gs_ref_s < 1.95f && gs_ins_s > 1.55f && gs_ins_s < 1.65f);
        float gs_ref_h = 0.0f, gs_ins_h = 0.0f;
        Router::apply_dual_cfg_defaults(gs, gs_ref_h, gs_ins_h, true, true, "hal9000_studio");
        CHECK(gs_ref_h > 2.45f && gs_ref_h < 2.55f && gs_ins_h > 0.95f && gs_ins_h < 1.05f);
        float gs_ref2 = 0.0f, gs_ins2 = 0.0f;
        Router::apply_dual_cfg_defaults(gs, gs_ref2, gs_ins2, true, false);
        CHECK(gs_ref2 == 0.0f && gs_ins2 == 0.0f);

        // Persona sibling -ref.wav / -ref.txt resolution
        const auto tmp_dir = std::filesystem::temp_directory_path() / "lv_test_actor_router";
        std::error_code ec;
        std::filesystem::create_directories(tmp_dir, ec);
        {
            std::ofstream w(tmp_dir / "jarvis-ref.wav", std::ios::binary);
            w << "RIFF";
            std::ofstream t(tmp_dir / "jarvis-ref.txt");
            t << "At your service, sir.\n";
            std::ofstream sw(tmp_dir / "smith-ref.wav", std::ios::binary);
            sw << "RIFF";
            std::ofstream st(tmp_dir / "smith-ref.txt");
            st << "In one life.\n";
            std::ofstream sc(tmp_dir / "smith-ref.wav.breeze.codes", std::ios::binary);
            sc << "BRZC";
            std::ofstream smw(tmp_dir / "smith__manic-ref.wav", std::ios::binary);
            smw << "RIFF";
        }
        std::string rwav, rtxt;
        CHECK(Router::resolve_persona_ref("jarvis_studio", {tmp_dir.string()}, "fallback", rwav, rtxt));
        CHECK(rwav.find("jarvis-ref.wav") != std::string::npos);
        CHECK(rtxt == "At your service, sir.");
        CHECK(Router::resolve_persona_ref("breeze:jarvis", {tmp_dir.string()}, "fallback", rwav, rtxt));
        // Mood stem without .breeze.codes prefers cached root_base .breeze.codes sidecar
        CHECK(Router::resolve_persona_ref("smith__manic", {tmp_dir.string()}, "fallback", rwav, rtxt));
        CHECK(rwav.find("smith-ref.wav") != std::string::npos);
        CHECK(rtxt == "In one life.");
        CHECK(!Router::resolve_persona_ref("breeze:S0", {tmp_dir.string()}, "fallback", rwav, rtxt));
        std::filesystem::remove_all(tmp_dir, ec);

        // WakeAsrTurnLog ring eviction + stats JSON
        llama_voice::WakeAsrTurnLog log;
        for (int i = 0; i < 40; ++i) {
            llama_voice::WakeAsrTurnRecord rec;
            rec.time       = "2026-12-13T01:00:00";
            rec.kind       = (i % 2 == 0) ? "wake" : "asr";
            rec.model      = (i % 2 == 0) ? "hey_jarvis" : "cohere_asr_v2";
            rec.source     = (i % 2 == 0) ? "vad_spotter" : "wyoming-asr";
            rec.accepted   = true;
            rec.handoff_ms = 1400;
            rec.has_cmd    = true;
            rec.total_ms   = 150.0;
            rec.voxlock    = (i == 39) ? "voxlock=WIN(cos 0.27->0.44)" : "";
            rec.transcript = (i % 2 == 1) ? "Turn off the kitchen." : "";
            log.record(std::move(rec));
        }
        CHECK(log.size() == llama_voice::WakeAsrTurnLog::kMaxTurns);
        const std::string rec_all  = log.build_recent_json(32);
        const std::string rec_asr  = log.build_recent_json(10, "asr");
        const std::string stats_js = log.build_stats_json({"computer"}, "auto", true, 5, 2, 10, 4);
        CHECK(rec_all.find("\"count\":32") != std::string::npos);
        CHECK(rec_asr.find("\"count\":10") != std::string::npos);
        CHECK(rec_asr.find("\"kind\":\"wake\"") == std::string::npos);
        CHECK(stats_js.find("\"wake_hits\":20") != std::string::npos);
        CHECK(stats_js.find("\"asr_turns\":20") != std::string::npos);
        CHECK(stats_js.find("\"asr_voxlock_wins\":1") != std::string::npos);
        CHECK(stats_js.find("\"computer\"") != std::string::npos);
    }

    // 11. INC-038 regression: Silero VAD leading/trailing dead-noise trimming for 1.2s+ clips
    {
        // 11a. Normal 2.80s clip (87 frames) with 704 ms leading room noise/click before speech (INC-038 exact shape)
        std::vector<float> p38(87, 0.02f);
        p38[15] = 0.06f; // 50 ms ambient click at t=500ms ignored by VAD
        p38[21] = 0.31f; // soft onset at 672ms (>= cont_thresh 0.27)
        for (size_t i = 22; i <= 52; ++i) p38[i] = 0.96f;
        const auto t38 = llama_voice::compute_vad_speech_trim_bounds(p38, 44800);
        CHECK(!t38.no_speech);
        CHECK(t38.trimmed);
        // first_sp walks back to frame 21 (672 ms) - 320 ms pre-pad = 352 ms (5632 samples);
        // trailing silence < 1.0 s beyond post_pad so tail stays intact at 44800 (never clips quiet endings!)
        CHECK(t38.start_sample == 21u * 512u - 5120u);
        CHECK(t38.end_sample == 44800u);

        // 11b. Far-field 5.00s clip (INC-033 shape: brief >=0.45 onset + soft 0.28-0.36 continuation + >2.5s trailing timeout noise)
        std::vector<float> p33(156, 0.02f);
        p33[24] = 0.49f; p33[25] = 0.65f; p33[26] = 0.67f;
        p33[27] = 0.32f; p33[31] = 0.36f; p33[32] = 0.29f; p33[37] = 0.29f; p33[44] = 0.30f;
        // Late isolated noise blip at frame 140 (> 512 ms silence gap) must NOT prevent trailing trim!
        p33[140] = 0.30f;
        const auto t33 = llama_voice::compute_vad_speech_trim_bounds(p33, 80000);
        CHECK(!t33.no_speech);
        CHECK(t33.trimmed);
        CHECK(t33.start_sample == 24u * 512u - 5120u);
        CHECK(t33.end_sample == 45u * 512u + 8192u); // preserves soft tail through frame 44, drops >3s dead tail!

        // 11c. One-breath allow_trim_start=false keeps start_sample=0 while still trimming >2.5s dead tail
        const auto t_ob = llama_voice::compute_vad_speech_trim_bounds(
            p33, 80000, 0.45f, 512, 19200, 5120, 8192, 4000, 0.20f, /*allow_trim_start=*/false);
        CHECK(t_ob.trimmed);
        CHECK(t_ob.start_sample == 0);
        CHECK(t_ob.end_sample == 45u * 512u + 8192u);

        // 11d. Quiet whisper (0.20 <= max_prob < 0.45) left untrimmed, never marked no_speech
        std::vector<float> p_wh(80, 0.05f);
        p_wh[30] = 0.31f;
        const auto t_wh = llama_voice::compute_vad_speech_trim_bounds(p_wh, 40960);
        CHECK(!t_wh.no_speech);
        CHECK(!t_wh.trimmed);

        // 11e. Pure dead room noise (< 0.20) marked no_speech
        std::vector<float> p_sil(80, 0.04f);
        const auto t_sil = llama_voice::compute_vad_speech_trim_bounds(p_sil, 40960);
        CHECK(t_sil.no_speech);
        CHECK(!t_sil.trimmed);

        // 11f. Very short clip (< 1.2s) left untrimmed
        std::vector<float> p_sh(28, 0.02f);
        p_sh[16] = 0.90f; p_sh[17] = 0.90f;
        const auto t_sh = llama_voice::compute_vad_speech_trim_bounds(p_sh, 14336);
        CHECK(!t_sh.no_speech);
        CHECK(!t_sh.trimmed);
    }

    // 12. L-081: Think-While-Talking Verdict Guard, AudioRunwayTracker & ParallelThoughtState
    {
        using TWT = llama_voice::ThinkWhileTalking;
        CHECK(TWT::contains_early_verdict("Yes, that is right."));
        CHECK(TWT::contains_early_verdict("No, it won't work."));
        CHECK(TWT::contains_early_verdict("So the answer is B."));
        CHECK(TWT::contains_early_verdict("That equals 42 dollars."));
        CHECK(TWT::contains_early_verdict("There are three options here."));
        CHECK(TWT::contains_early_verdict("That argument is not valid."));
        CHECK(TWT::contains_early_verdict("It does not follow logically."));
        CHECK(!TWT::contains_early_verdict("Good question, let me walk through the trade-offs."));
        CHECK(!TWT::contains_early_verdict("Let me check both options carefully."));
        CHECK(!TWT::contains_early_verdict("Looking at how the pieces fit together."));

        llama_voice::AudioRunwayTracker rw;
        CHECK(rw.runway_s() == 0.0);
        rw.on_audio_emitted(1.5);
        CHECK(rw.runway_s() > 1.0 && rw.runway_s() <= 1.55);
        rw.on_audio_emitted(0.8);
        CHECK(rw.runway_s() > 1.8 && rw.runway_s() <= 2.35);
        rw.reset();
        CHECK(rw.runway_s() == 0.0);

        llama_voice::ParallelThoughtState ps;
        CHECK(!ps.is_done());
        ps.append_thought("First check step A. ");
        ps.append_thought("Then verify step B.");
        CHECK(ps.chunk_count() == 2);
        CHECK(ps.thought_snapshot(100) == "First check step A. Then verify step B.");
        CHECK(ps.thought_snapshot(10) == "fy step B.");
        ps.set_final_answer("Option B is faster.");
        ps.mark_done();
        CHECK(ps.is_done());
        std::atomic<bool> cflag{false};
        CHECK(ps.wait_done(0.1, cflag));

        const std::string p_wait = TWT::build_anchor_steering_prompt(
            "Be concise.", ps.thought_snapshot(), false, "", "Good question.");
        CHECK(p_wait.find("still in progress") != std::string::npos);
        CHECK(p_wait.find("Good question.") != std::string::npos);
        const std::string p_done = TWT::build_anchor_steering_prompt(
            "Be concise.", ps.thought_snapshot(), true, ps.final_answer(), "Good question.");
        CHECK(p_done.find("COMPLETE") != std::string::npos);
        CHECK(p_done.find("Option B is faster.") != std::string::npos);
    }

    // 13. L-089 (INC-039): SpeakerLeaveTracker background TV/YouTube EOS & tail trim
    {
        // Case 1: Real INC-039 curve (owner spoke 0..2.1 s, YouTube narrator 2.0..4.0 s -> trims to 2.5 s)
        llama_voice::SpeakerLeaveTracker tr;
        tr.set_head_cos(0.42f);
        CHECK(tr.head_confirmed());
        CHECK(!tr.observe_window(24000, 48000, 0.05f, 0.39f)); // [1.5..3.0s] still owner
        CHECK(!tr.observe_window(32000, 56000, 0.06f, -0.03f)); // [2.0..3.5s] 1st non-speaker window
        CHECK(!tr.triggered());
        CHECK(tr.observe_window(40000, 64000, 0.06f, 0.06f));   // [2.5..4.0s] 2nd consecutive -> fires!
        CHECK(tr.triggered());
        CHECK(tr.trim_end_sample() == 40000u);                  // 2.0s + 0.5s cushion = 2.5s

        // Case 2: Quiet pause never counts as non-speaker
        llama_voice::SpeakerLeaveTracker tr_pause;
        tr_pause.set_head_cos(0.48f);
        CHECK(!tr_pause.observe_window(32000, 56000, 0.003f, 0.01f)); // silence skipped
        CHECK(!tr_pause.observe_window(40000, 64000, 0.004f, 0.02f)); // silence skipped
        CHECK(!tr_pause.triggered());

        // Case 3: Single brief dip recovers cleanly when speaker resumes
        llama_voice::SpeakerLeaveTracker tr_dip;
        tr_dip.set_head_cos(0.45f);
        CHECK(!tr_dip.observe_window(32000, 56000, 0.04f, 0.14f)); // brief dip (1)
        CHECK(!tr_dip.observe_window(40000, 64000, 0.05f, 0.38f)); // speaker resumes -> reset!
        CHECK(!tr_dip.observe_window(48000, 72000, 0.04f, 0.15f)); // another single dip (1, not 2)
        CHECK(!tr_dip.triggered());

        // Case 4: Unconfirmed head (cos < 0.30) stays disarmed
        llama_voice::SpeakerLeaveTracker tr_unconf;
        tr_unconf.set_head_cos(0.18f);
        CHECK(!tr_unconf.head_confirmed());
        CHECK(!tr_unconf.observe_window(32000, 56000, 0.06f, 0.02f));
        CHECK(!tr_unconf.observe_window(40000, 64000, 0.06f, 0.03f));
        CHECK(!tr_unconf.triggered());

        // Case 5: Long 10 s single-speaker question never triggers
        llama_voice::SpeakerLeaveTracker tr_long;
        tr_long.set_head_cos(0.55f);
        for (size_t ws = 32000; ws <= 136000; ws += 8000) {
            CHECK(!tr_long.observe_window(ws, ws + 24000, 0.05f, 0.44f));
        }
        CHECK(!tr_long.triggered());

        // Case 6 (INC-050): Simultaneous overlap / continuous competing speech pinning VAD past 5 s
        llama_voice::SpeakerLeaveTracker tr_ov;
        tr_ov.set_head_cos(0.18f);
        CHECK(!tr_ov.head_confirmed());
        CHECK(tr_ov.overlap_suspected());
        CHECK(!tr_ov.observe_window(32000, 56000, 0.06f, 0.08f)); // 3.5s (1)
        CHECK(!tr_ov.observe_window(48000, 72000, 0.06f, 0.06f)); // 4.5s (2)
        CHECK(tr_ov.observe_window(64000, 88000, 0.06f, 0.05f));  // 5.5s (3 >= unconfirmed_min_samples) -> fires!
        CHECK(tr_ov.triggered() && tr_ov.unconfirmed_triggered());
        CHECK(tr_ov.trim_end_sample() == 40000u); // keeps opening command window for post-EOS VoxLock

        // Case 7 (INC-050): Noisy overlap opening where target speaker clearly speaks later -> confirms head & holds
        llama_voice::SpeakerLeaveTracker tr_late;
        tr_late.set_head_cos(0.22f);
        CHECK(!tr_late.head_confirmed());
        CHECK(!tr_late.observe_window(32000, 56000, 0.05f, 0.12f)); // noisy opening
        CHECK(!tr_late.observe_window(48000, 72000, 0.05f, 0.45f)); // target speaks clearly -> confirms & resets!
        CHECK(tr_late.head_confirmed());
        CHECK(!tr_late.triggered());
    }

    // 14. L-090: High-bit-depth WAV export (24-bit PCM + 32-bit float) and Audiobook chapter parser
    {
        CHECK(llama_voice::io::parse_wav_bit_depth("wav") == 16);
        CHECK(llama_voice::io::parse_wav_bit_depth("pcm16") == 16);
        CHECK(llama_voice::io::parse_wav_bit_depth("wav24") == 24);
        CHECK(llama_voice::io::parse_wav_bit_depth("pcm24") == 24);
        CHECK(llama_voice::io::parse_wav_bit_depth("wav32") == 32);
        CHECK(llama_voice::io::parse_wav_bit_depth("f32") == 32);
        CHECK(llama_voice::io::parse_wav_bit_depth("FLOAT32") == 32);

        const std::vector<float> sig = {0.0f, 0.25f, -0.5f, 0.999f, -0.999f, 0.123456f, -0.654321f};

        // 24-bit signed PCM WAV encode -> RIFF header check -> decode round-trip
        const auto wav24 = llama_voice::io::encode_wav_pcm24(sig, 48000);
        CHECK(wav24.size() == 44 + sig.size() * 3);
        uint16_t fmt24 = 0, bits24 = 0;
        uint32_t sr24 = 0;
        std::memcpy(&fmt24, wav24.data() + 20, 2);
        std::memcpy(&sr24, wav24.data() + 24, 4);
        std::memcpy(&bits24, wav24.data() + 34, 2);
        CHECK(fmt24 == 1 && bits24 == 24 && sr24 == 48000);
        std::vector<float> dec24;
        uint32_t dec24_sr = 0;
        CHECK(llama_voice::io::decode_wav_bytes(wav24, dec24, dec24_sr));
        CHECK(dec24_sr == 48000 && dec24.size() == sig.size());
        for (size_t i = 0; i < sig.size(); ++i) {
            CHECK(std::fabs(dec24[i] - sig[i]) < 1e-5f);
        }

        // 32-bit IEEE float WAV encode -> RIFF header check -> exact decode round-trip
        const auto wav32 = llama_voice::io::encode_wav_f32(sig, 24000);
        CHECK(wav32.size() == 44 + sig.size() * 4);
        uint16_t fmt32 = 0, bits32 = 0;
        uint32_t sr32 = 0;
        std::memcpy(&fmt32, wav32.data() + 20, 2);
        std::memcpy(&sr32, wav32.data() + 24, 4);
        std::memcpy(&bits32, wav32.data() + 34, 2);
        CHECK(fmt32 == 3 && bits32 == 32 && sr32 == 24000);
        std::vector<float> dec32;
        uint32_t dec32_sr = 0;
        CHECK(llama_voice::io::decode_wav_bytes(wav32, dec32, dec32_sr));
        CHECK(dec32_sr == 24000 && dec32.size() == sig.size());
        for (size_t i = 0; i < sig.size(); ++i) {
            CHECK(std::fabs(dec32[i] - sig[i]) < 1e-7f);
        }

        // Audiobook Markdown + plain-text chapter parsing
        const std::string md =
            "# Book Title\n\n"
            "## Chapter 1: Arrival\n"
            "The rain hammered against the glass.\n"
            "He stepped inside.\n\n"
            "Second paragraph here.\n\n"
            "Chapter 2: The Signal\n"
            "Chapter one of his life ended.\n\n"
            "Epilogue\n"
            "All systems stood quiet.\n";
        const auto chs = llama_voice::parse_audiobook_chapters(md);
        CHECK(chs.size() == 3);
        CHECK(chs[0].index == 1 && chs[0].title == "Chapter 1: Arrival");
        CHECK(chs[0].paragraphs.size() == 2);
        CHECK(chs[0].paragraphs[0] == "The rain hammered against the glass. He stepped inside.");
        CHECK(chs[0].paragraphs[1] == "Second paragraph here.");
        CHECK(chs[1].index == 2 && chs[1].title == "Chapter 2: The Signal");
        CHECK(chs[1].paragraphs.size() == 1);
        CHECK(chs[1].paragraphs[0] == "Chapter one of his life ended.");
        CHECK(chs[2].index == 3 && chs[2].title == "Epilogue");
        CHECK(chs[2].paragraphs.size() == 1);

        // Chapter JSON formatter
        std::vector<llama_voice::AudiobookChapterTiming> tms = {
            {1, "Chapter 1: \"Arrival\"", 0.0, 4.25, 4.25, 74},
            {2, "Chapter 2: The Signal", 4.90, 8.10, 3.20, 30},
        };
        const std::string j = llama_voice::format_audiobook_chapters_json(tms, 8.10, 48000, "book.wav");
        CHECK(j.find("\"audio_file\": \"book.wav\"") != std::string::npos);
        CHECK(j.find("\"sample_rate\": 48000") != std::string::npos);
        CHECK(j.find("\"chapter_count\": 2") != std::string::npos);
        CHECK(j.find("Chapter 1: \\\"Arrival\\\"") != std::string::npos);
    }

    // 15. L-104: Breeze -breeze-ref.wav override + Dimitri & Atlas Dual-CFG / mood profiles
    {
        float g = 2.0f, gref = 0.0f, gins = 0.0f;
        llama_voice::BreezeActorRouter::apply_dual_cfg_defaults(g, gref, gins, true, true, "dimitri_studio");
        CHECK(std::fabs(gref - 2.1f) < 1e-4f && std::fabs(gins - 1.6f) < 1e-4f);

        gref = 0.0f; gins = 0.0f;
        llama_voice::BreezeActorRouter::apply_dual_cfg_defaults(g, gref, gins, true, true, "atlas__calm_studio");
        CHECK(std::fabs(gref - 1.45f) < 1e-4f && std::fabs(gins - 2.40f) < 1e-4f);

        CHECK(llama_voice::BreezeActorRouter::uses_narrator_mastering("atlas"));
        CHECK(llama_voice::BreezeActorRouter::uses_narrator_mastering("atlas__calm_studio"));
        CHECK(!llama_voice::BreezeActorRouter::uses_narrator_mastering("jarvis_studio"));
        CHECK(!llama_voice::BreezeActorRouter::uses_narrator_mastering("joker_studio"));
        CHECK(!llama_voice::BreezeActorRouter::uses_narrator_mastering("smith_studio"));
        CHECK(!llama_voice::BreezeActorRouter::uses_narrator_mastering("dimitri_studio"));

        const std::string di = llama_voice::BreezeActorRouter::mood_to_breeze_instruct("sarc", "dimitri_studio");
        CHECK(di.find("French") != std::string::npos);
        const std::string ai = llama_voice::BreezeActorRouter::mood_to_breeze_instruct("calm", "atlas_studio");
        CHECK(ai.find("soulful") != std::string::npos && ai.find("low baritone") != std::string::npos);

        namespace fs = std::filesystem;
        const fs::path tmpd = fs::temp_directory_path() / "llama_voice_test_breeze_ref";
        std::error_code ec;
        fs::remove_all(tmpd, ec);
        fs::create_directories(tmpd, ec);
        {
            std::ofstream(tmpd / "dimitri-ref.wav") << "fr_wav";
            std::ofstream(tmpd / "dimitri-ref.txt") << "Bonjour le monde.";
            std::ofstream(tmpd / "dimitri-breeze-ref.wav") << "en_bridge_wav";
            std::ofstream(tmpd / "dimitri-breeze-ref.txt") << "Good evening, all systems are online.";
            std::ofstream(tmpd / "dimitri-breeze-ref.wav.breeze.codes") << "codes";
        }
        std::string out_wav, out_txt;
        CHECK(llama_voice::BreezeActorRouter::resolve_persona_ref(
            "dimitri__sarc_studio", {tmpd.string()}, "", out_wav, out_txt));
        CHECK(out_wav.find("dimitri-breeze-ref.wav") != std::string::npos);
        CHECK(out_txt == "Good evening, all systems are online.");
        fs::remove_all(tmpd, ec);
    }

    // 16. Model hub integrity gate: every builtin preset has a valid repo, filename, and 64-char hex SHA-256
    {
        const auto & presets = llama_voice::hub::builtin_presets();
        CHECK(presets.size() >= 24);
        bool saw_overtone = false, saw_breeze = false, saw_lavasr = false, saw_omnivoice = false;
        for (const auto & p : presets) {
            CHECK(p.preset && p.preset[0] != '\0');
            CHECK(p.repo && llama_voice::hub::is_safe_hf_token(p.repo));
            CHECK(p.filename && llama_voice::hub::is_safe_hf_token(p.filename));
            CHECK(p.sha256 && std::strlen(p.sha256) == 64);
            for (size_t i = 0; i < 64; ++i) {
                const char c = p.sha256[i];
                CHECK((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'));
            }
            if (std::strcmp(p.preset, "overtone-base") == 0) saw_overtone = true;
            if (std::strcmp(p.preset, "breeze-tts-2") == 0) saw_breeze = true;
            if (std::strcmp(p.preset, "lavasr-v2") == 0) saw_lavasr = true;
            if (std::strcmp(p.preset, "omnivoice") == 0) saw_omnivoice = true;
        }
        CHECK(saw_overtone && saw_breeze && saw_lavasr && saw_omnivoice);
    }

    // 17. Adaptive filter rescue clean-room gate (zero OOV/proper-noun double-STT overwrite on 0 dB pass-through)
    {
        // 17a. Quiet room (21.2 dB) + per-frame adaptive 0.0 dB pass-through + OOV low logprob (-0.57) -> SKIP raw rescue
        const auto d_clean = llama_voice::decide_adaptive_filter_rescue(
            /*pass1_empty=*/false, /*low_conf=*/true, /*lp=*/-0.57f, /*lost_wake=*/false,
            /*local_snr_db=*/21.2f, /*per_frame_adaptive=*/true, /*mean_attn_db=*/0.1f, /*clean_gate=*/true);
        CHECK(!d_clean.run_raw_rescue && !d_clean.run_12db_floor);
        CHECK(d_clean.skip_reason && std::strcmp(d_clean.skip_reason, "clean_room_passthrough") == 0);

        // 17b. Moderate room (14 dB) where DPDFNet still applied near-zero attenuation (0.4 dB) -> SKIP raw rescue
        const auto d_zero_attn = llama_voice::decide_adaptive_filter_rescue(
            false, true, -0.45f, false, 14.0f, true, 0.4f, true);
        CHECK(!d_zero_attn.run_raw_rescue && !d_zero_attn.run_12db_floor);
        CHECK(d_zero_attn.skip_reason && std::strcmp(d_zero_attn.skip_reason, "near_zero_dpdf_attn") == 0);

        // 17c. Genuine far-field room (10.5 dB) where DPDFNet attenuated 2.4 dB -> ALLOW raw rescue
        const auto d_ff = llama_voice::decide_adaptive_filter_rescue(
            false, true, -0.35f, false, 10.5f, true, 2.4f, true);
        CHECK(d_ff.run_raw_rescue && !d_ff.run_12db_floor);

        // 17d. Harsh noise (< 5 dB) + very low confidence (-0.65) -> run 12 dB floor + AGC rescue
        const auto d_harsh = llama_voice::decide_adaptive_filter_rescue(
            false, true, -0.65f, false, 2.5f, true, 5.2f, true);
        CHECK(d_harsh.run_12db_floor && !d_harsh.run_raw_rescue);

        // 17e. Empty Pass 1 or one-breath lost wake ALWAYS allows raw rescue even in clean room
        const auto d_empty = llama_voice::decide_adaptive_filter_rescue(
            true, true, -1.0f, false, 28.0f, true, 0.0f, true);
        CHECK(d_empty.run_raw_rescue);
        const auto d_wake = llama_voice::decide_adaptive_filter_rescue(
            false, false, -0.05f, true, 28.0f, true, 0.0f, true);
        CHECK(d_wake.run_raw_rescue);

        // 17f. Legacy hard-wet DPDFNet (per_frame_adaptive=false) OR kill-switch off preserves legacy rescue
        const auto d_wet = llama_voice::decide_adaptive_filter_rescue(
            false, true, -0.57f, false, 21.2f, false, 6.0f, true);
        CHECK(d_wet.run_raw_rescue);
        const auto d_kill = llama_voice::decide_adaptive_filter_rescue(
            false, true, -0.57f, false, 21.2f, true, 0.0f, false);
        CHECK(d_kill.run_raw_rescue);
    }

    // 18. VoxLock logprob-drop guard (prevents clean-room verified-owner override on huge logprob collapse)
    {
        // 18a. Exact 17:35:44 incident: clean room verified owner ("Play title.", lp=-0.24), VoxLock cos 0.37->0.45 but lp -0.24->-1.33 -> KEEP ORIG
        llama_voice::VoxLockOverrideInput inc;
        inc.same_verified_owner = true;
        inc.vl_owner_ok         = true;
        inc.mix_wake_cos        = 0.37f;
        inc.vl_wake_cos         = 0.45f;
        inc.orig_avg_logprob    = -0.24f;
        inc.vl_avg_logprob      = -1.33f;
        inc.local_snr_db        = 22.0f;
        const auto d_inc = llama_voice::decide_voxlock_override(inc);
        CHECK(!d_inc.accept);
        CHECK(d_inc.reason && std::strcmp(d_inc.reason, "lp_drop") == 0);

        // 18b. Clean room unverified-label edge case with severe logprob collapse (cos 0.37->0.45, lp -0.24->-1.33, SNR 22 dB) -> KEEP ORIG
        llama_voice::VoxLockOverrideInput collapse = inc;
        collapse.same_verified_owner = false;
        const auto d_col = llama_voice::decide_voxlock_override(collapse);
        CHECK(!d_col.accept);
        CHECK(d_col.reason && std::strcmp(d_col.reason, "lp_collapse") == 0);

        // 18c. Real INC-050 competing speech / overlap (spk_mismatch=true, mix_cos 0.14 -> vl_cos 0.52) -> VOXLOCK WINS even if background had higher lp
        llama_voice::VoxLockOverrideInput ov;
        ov.same_verified_owner  = false;
        ov.vl_owner_ok          = true;
        ov.spk_mismatch         = true;
        ov.overlap_head_rescued = true;
        ov.mix_wake_cos         = 0.14f;
        ov.vl_wake_cos          = 0.52f;
        ov.orig_avg_logprob     = -0.05f;
        ov.vl_avg_logprob       = -0.62f;
        ov.local_snr_db         = 6.0f;
        const auto d_ov = llama_voice::decide_voxlock_override(ov);
        CHECK(d_ov.accept);

        // 18d. Verified owner turn where VoxLock genuinely IMPROVES both cosine & logprob -> VOXLOCK WINS
        llama_voice::VoxLockOverrideInput win = inc;
        win.orig_avg_logprob = -0.45f;
        win.vl_avg_logprob   = -0.18f;
        const auto d_win = llama_voice::decide_voxlock_override(win);
        CHECK(d_win.accept);

        // 18e. Kill-switch off (lp_guard_enabled=false) preserves legacy strong_bio_win override
        llama_voice::VoxLockOverrideInput kill = inc;
        kill.lp_guard_enabled = false;
        const auto d_kill = llama_voice::decide_voxlock_override(kill);
        CHECK(d_kill.accept);
    }

    // 19. Continuous-Audio Custom Wake Spotting (continuous media/TV + custom wake phrase root fixes)
    {
        // 19a. Speaker-agnostic conversational jump arms custom phrases; enrolled installs keep steady TV
        // out of heavy capture so the 384 ms CPU WeSpeaker sliding probe handles normal-volume owner wakes.
        CHECK(llama_voice::decide_vad_spotter_barge_in(true, true, 5000, 4000, 0.032f, 0.022f, false));
        CHECK(!llama_voice::decide_vad_spotter_barge_in(true, true, 5000, 4000, 0.032f, 0.022f, true));
        CHECK(llama_voice::decide_vad_spotter_barge_in(true, true, 5000, 4000, 0.060f, 0.022f, true));
        // Legacy mode (no custom phrases) still demands 1.60x and >= 0.045
        CHECK(!llama_voice::decide_vad_spotter_barge_in(false, true, 5000, 4000, 0.032f, 0.022f, false));
        // Cooldown blocks both modes cleanly
        CHECK(!llama_voice::decide_vad_spotter_barge_in(true, true, 3500, 4000, 0.250f, 0.022f, true));

        // 19b. Miss cooldown drops from 2000 ms lockout to 550 ms for continuous custom phrases
        CHECK(llama_voice::compute_vad_spotter_miss_cooldown_ms(false, true, 2.0f, true) == 550);
        CHECK(llama_voice::compute_vad_spotter_miss_cooldown_ms(false, false, 2.0f, true) == 2000);
        CHECK(llama_voice::compute_vad_spotter_miss_cooldown_ms(true, true, 2.0f, true) == 400);

        // 19c. Peak speech window isolates mid-clip custom wake burst flanked by continuous media
        std::vector<float> mix(16000 * 2 + 5760, 0.015f); // 2.36 s background floor
        for (size_t i = 15200; i < 21600; ++i) mix[i] = 0.22f * std::sin(0.08f * static_cast<float>(i)); // [0.95..1.35 s] burst
        const auto pw = llama_voice::analyze_peak_speech_window(mix, 16000, 6400);
        CHECK(pw.len == 16000);
        CHECK(pw.start <= 15200 && pw.start + pw.len >= 21600);
        CHECK(pw.prominence_ratio > 5.0f);

        // 19d. Continuous slide gate: steady YouTube (owner_cos 0.08, no jump) -> SKIP (0 ms GPU STT!)
        const auto d_yt = llama_voice::decide_continuous_wake_slide(true, false, 0.08f, 0.09f, 0.020f, 1.10f);
        CHECK(!d_yt.run_stt);

        // 19e. Continuous slide gate: self TTS echo -> HARD BLOCK
        const auto d_self = llama_voice::decide_continuous_wake_slide(true, true, 0.45f, 0.50f, 0.15f, 4.0f);
        CHECK(!d_self.run_stt);

        // 19f. Continuous slide gate: normal-volume owner speaking over YouTube (peak_cos=0.31) -> RUN PEAK CROP!
        const auto d_own = llama_voice::decide_continuous_wake_slide(true, false, 0.14f, 0.31f, 0.030f, 1.35f);
        CHECK(d_own.run_stt && d_own.use_peak_crop);

        // 19g. Continuous slide gate: clipped foreground burst lowering cosine (like 20:01:04) -> RUN PEAK CROP!
        const auto d_clip = llama_voice::decide_continuous_wake_slide(true, false, 0.02f, 0.05f, 0.18f, 6.0f);
        CHECK(d_clip.run_stt && d_clip.use_peak_crop);

        // 19h. Speaker-agnostic mode (no enrolled speakers): prominence rise runs peak crop
        const auto d_ag = llama_voice::decide_continuous_wake_slide(false, false, 0.0f, 0.0f, 0.028f, 1.40f);
        CHECK(d_ag.run_stt && d_ag.use_peak_crop);
    }

    // 20. INC-065: Product-agnostic --wake-extra Stage-2 requirement, empty-STT strong_verified veto,
    //     and LLR-only owner + confidence-gap + phonetic-similarity gating (with no-owner graceful fallback)
    {
        // 20a. --wake-extra models NEVER skip Stage-2 phonetic confirmation when STT is loaded
        // (neither strong+owner nor playback+owner), while gracefully degrading if no STT is loaded.
        CHECK(llama_voice::allow_owner_wake_without_phonetic_confirm(0.85f, 0.62f, true, false, true, false));
        CHECK(llama_voice::allow_owner_wake_without_phonetic_confirm(0.50f, 0.62f, true, true,  true, false));
        CHECK(!llama_voice::allow_owner_wake_without_phonetic_confirm(0.95f, 0.62f, true, false, true, true));
        CHECK(!llama_voice::allow_owner_wake_without_phonetic_confirm(0.95f, 0.62f, true, true,  true, true));
        CHECK(llama_voice::allow_owner_wake_without_phonetic_confirm(0.95f, 0.62f, true, false, false, true)); // no STT -> graceful fallback

        // 20b. strong_verified empty-room / thump veto (stt="", owner_cos < min, llr_avg = -7.05)
        {
            llama_voice::StrongWakeVerifyInput empty_room;
            empty_room.stt_is_wake     = false;
            empty_room.stt_empty       = true;
            empty_room.owner_ok        = false;
            empty_room.has_llr         = true;
            empty_room.llr_avg_logprob = -7.05f;
            empty_room.llr_key_logprob = -6.10f;
            CHECK(std::string(llama_voice::evaluate_strong_verified_wake_veto(empty_room)) == "strong_empty_stt_veto");

            // Empty STT with strong LLR support (noisy real wake where DPDFNet suppressed greedy text) still passes
            llama_voice::StrongWakeVerifyInput noisy_real = empty_room;
            noisy_real.llr_avg_logprob = -2.10f;
            noisy_real.llr_key_logprob = -2.40f;
            CHECK(std::string(llama_voice::evaluate_strong_verified_wake_veto(noisy_real)).empty());

            // Non-empty literal STT wake match ALWAYS passes (even with no enrolled owner)
            llama_voice::StrongWakeVerifyInput guest_ok;
            guest_ok.stt_is_wake = true;
            guest_ok.owner_ok    = false;
            CHECK(std::string(llama_voice::evaluate_strong_verified_wake_veto(guest_ok)).empty());

            // Absent keyword (-5.80) on non-wake transcript is vetoed
            llama_voice::StrongWakeVerifyInput absent_kw;
            absent_kw.stt_is_wake     = false;
            absent_kw.stt_empty       = false;
            absent_kw.stt_word_count  = 2;
            absent_kw.stt_avg_logprob = -1.80f;
            absent_kw.has_llr         = true;
            absent_kw.llr_avg_logprob = -5.80f;
            absent_kw.llr_key_logprob = -5.70f;
            CHECK(std::string(llama_voice::evaluate_strong_verified_wake_veto(absent_kw)) == "strong_homophone_veto");

            // Fluent multi-word TV/podcast non-wake sentence from non-owner is vetoed even when LLR ~ -3.0
            llama_voice::StrongWakeVerifyInput fluent_tv;
            fluent_tv.stt_is_wake     = false;
            fluent_tv.stt_empty       = false;
            fluent_tv.stt_word_count  = llama_voice::count_wake_transcript_words("That's so great to see you, right? Just added Jobin");
            fluent_tv.stt_avg_logprob = -0.05f;
            fluent_tv.owner_ok        = false;
            fluent_tv.has_llr         = true;
            fluent_tv.llr_avg_logprob = -3.04f;
            fluent_tv.llr_key_logprob = -3.10f;
            CHECK(fluent_tv.stt_word_count == 10);
            CHECK(std::string(llama_voice::evaluate_strong_verified_wake_veto(fluent_tv)) == "strong_homophone_veto");
            CHECK(llama_voice::count_wake_transcript_words("Driver's lights off.") == 3);
        }

        // 20c. Language- & wake-phrase-agnostic phonetic similarity (zero hardcoded word blocklists)
        CHECK(llama_voice::wake_transcript_phonetic_similarity("Driver's lights off", "Hey Jarvis") >= 0.50f);
        CHECK(llama_voice::wake_transcript_phonetic_similarity("Nervous.", "Hey Jarvis") >= 0.65f);
        CHECK(llama_voice::wake_transcript_phonetic_similarity("Hey Nofa.", "Hey Nova") >= 0.70f);
        CHECK(llama_voice::wake_transcript_phonetic_similarity("Okay naboo", "Okay Nabu") >= 0.75f);
        CHECK(llama_voice::wake_transcript_phonetic_similarity("Trump!", "Hey Jarvis") < 0.40f);
        CHECK(llama_voice::wake_transcript_phonetic_similarity("Sir, Mr.", "Hey Jarvis") < 0.40f);
        CHECK(llama_voice::wake_transcript_phonetic_similarity("Journalist.", "Hey Jarvis") < 0.50f);

        // 20d. LLR-only rescue gate: enrolled household blocks non-owner TV/guest false rescues
        {
            llama_voice::WakeLlrRescueGateInput tv_non_owner;
            tv_non_owner.has_household_profiles = true;
            tv_non_owner.owner_ok               = false;
            tv_non_owner.stt_empty              = false;
            tv_non_owner.stt_avg_logprob        = -0.15f;
            tv_non_owner.stt_text               = "Trump!";
            tv_non_owner.target_phrase          = "Hey Jarvis";
            tv_non_owner.llr_avg_logprob        = -3.41f;
            tv_non_owner.llr_key_logprob        = -3.30f;
            CHECK(!llama_voice::allow_wake_llr_only_rescue(tv_non_owner));

            // Even with enrolled owner voice, high-confidence unrelated English word with large LLR gap is blocked
            llama_voice::WakeLlrRescueGateInput conf_unrelated = tv_non_owner;
            conf_unrelated.owner_ok        = true;
            conf_unrelated.stt_text        = "Journalist.";
            conf_unrelated.stt_avg_logprob = -0.12f;
            conf_unrelated.llr_avg_logprob = -3.02f;
            conf_unrelated.llr_key_logprob = -3.10f;
            CHECK(!llama_voice::allow_wake_llr_only_rescue(conf_unrelated));

            // Real owner wake softened by denoiser ("Nervous." / "Jonas." / "Driver's lights off." with strong LLR) PASSES!
            llama_voice::WakeLlrRescueGateInput real_owner_slur;
            real_owner_slur.has_household_profiles = true;
            real_owner_slur.owner_ok               = true;
            real_owner_slur.stt_empty              = false;
            real_owner_slur.stt_avg_logprob        = -0.45f;
            real_owner_slur.stt_text               = "Nervous.";
            real_owner_slur.target_phrase          = "Hey Jarvis";
            real_owner_slur.llr_avg_logprob        = -0.80f;
            real_owner_slur.llr_key_logprob        = -0.85f;
            CHECK(llama_voice::allow_wake_llr_only_rescue(real_owner_slur));

            llama_voice::WakeLlrRescueGateInput real_owner_jonas = real_owner_slur;
            real_owner_jonas.stt_text        = "Jonas.";
            real_owner_jonas.stt_avg_logprob = -0.26f;
            real_owner_jonas.llr_avg_logprob = -1.55f;
            real_owner_jonas.llr_key_logprob = -1.55f;
            CHECK(llama_voice::allow_wake_llr_only_rescue(real_owner_jonas));

            llama_voice::WakeLlrRescueGateInput real_owner_drivers = real_owner_slur;
            real_owner_drivers.stt_text        = "Driver's lights off.";
            real_owner_drivers.stt_avg_logprob = -0.10f;
            real_owner_drivers.llr_avg_logprob = -2.15f;
            real_owner_drivers.llr_key_logprob = -2.15f;
            CHECK(llama_voice::allow_wake_llr_only_rescue(real_owner_drivers));

            // Unrelated short phrases with mediocre LLR stay blocked even if owner_ok were true
            llama_voice::WakeLlrRescueGateInput sir_mr = real_owner_slur;
            sir_mr.stt_text        = "Sir, Mr.";
            sir_mr.stt_avg_logprob = -0.10f;
            sir_mr.llr_avg_logprob = -2.07f;
            sir_mr.llr_key_logprob = -2.10f;
            CHECK(!llama_voice::allow_wake_llr_only_rescue(sir_mr));

            llama_voice::WakeLlrRescueGateInput real_owner_empty;
            real_owner_empty.has_household_profiles = true;
            real_owner_empty.owner_ok               = true;
            real_owner_empty.stt_empty              = true;
            real_owner_empty.target_phrase          = "Hey Jarvis";
            real_owner_empty.llr_avg_logprob        = -1.00f;
            real_owner_empty.llr_key_logprob        = -1.10f;
            CHECK(llama_voice::allow_wake_llr_only_rescue(real_owner_empty));

            // Graceful degradation when NO owner profile is enrolled:
            // real noisy/close mishearing STILL passes, while high-conf unrelated words stay blocked!
            llama_voice::WakeLlrRescueGateInput no_owner_real = real_owner_slur;
            no_owner_real.has_household_profiles = false;
            no_owner_real.owner_ok               = false;
            CHECK(llama_voice::allow_wake_llr_only_rescue(no_owner_real));

            llama_voice::WakeLlrRescueGateInput no_owner_tv = tv_non_owner;
            no_owner_tv.has_household_profiles = false;
            no_owner_tv.owner_ok               = false;
            CHECK(!llama_voice::allow_wake_llr_only_rescue(no_owner_tv));
        }
    }

    // 21. Dynamic --vocoder-backend auto local LLM /slots GPU-busy probe
    {
        CHECK(llama_voice::is_loopback_http_url("http://127.0.0.1:8080"));
        CHECK(llama_voice::is_loopback_http_url("http://127.0.0.1:8080/v1"));
        CHECK(llama_voice::is_loopback_http_url("http://localhost:8080"));
        CHECK(llama_voice::is_loopback_http_url("http://[::1]:8080"));
        CHECK(!llama_voice::is_loopback_http_url("https://127.0.0.1:8080"));
        CHECK(!llama_voice::is_loopback_http_url("http://192.168.1.50:8080"));
        CHECK(!llama_voice::is_loopback_http_url("https://api.openai.com/v1"));
        CHECK(!llama_voice::is_loopback_http_url(""));

        CHECK(llama_voice::detail::json_any_field_is_true(
            "[{\"id\":0,\"is_processing\":false},{\"id\":1,\"is_processing\": true}]", "\"is_processing\""));
        CHECK(!llama_voice::detail::json_any_field_is_true(
            "[{\"id\":0,\"is_processing\":false},{\"id\":1,\"is_processing\":false}]", "\"is_processing\""));

        // Non-loopback URL short-circuits without network I/O
        {
            const auto nr = llama_voice::probe_local_llm_gpu_busy("http://192.0.2.1:8080", 25);
            CHECK(!nr.reachable && !nr.supported && !nr.busy);
        }

        MockLlmServer mock;
        CHECK(mock.start());
        const std::string url = "http://127.0.0.1:" + std::to_string(mock.port);

        // Idle -> GPU stays primary (busy=false)
        mock.slots_supported.store(true);
        mock.slots_busy.store(false);
        const auto idle_r = llama_voice::probe_local_llm_gpu_busy(url, 200);
        CHECK(idle_r.reachable && idle_r.supported && !idle_r.busy && idle_r.http_status == 200);

        // Active multi-slot generation -> offloads vocoder to CPU (busy=true)
        mock.slots_busy.store(true);
        const auto busy_r = llama_voice::probe_local_llm_gpu_busy(url, 200);
        CHECK(busy_r.reachable && busy_r.supported && busy_r.busy && busy_r.http_status == 200);

        // Non-llama.cpp server returning 404 on /slots -> degrades cleanly to GPU (busy=false, supported=false)
        mock.slots_supported.store(false);
        const auto nf_r = llama_voice::probe_local_llm_gpu_busy(url, 200);
        CHECK(nf_r.reachable && !nf_r.supported && !nf_r.busy && nf_r.http_status == 404);
        CHECK(mock.slots_hits.load() == 3);
    }

    // 22. Duration-aware short-utterance margin on cont=1 follow-up speaker gate
    {
        // Clean ultra-short 2-word reply ("The TV.", 1.38 s, 26.4 dB SNR, lp=-0.27) -> margin 0.20 (cos=0.24 passes)
        llama_voice::ContFollowupGateInput short_clean;
        short_clean.audio_dur_s          = 1.38f;
        short_clean.snr_db               = 26.4f;
        short_clean.has_asr_logprob      = true;
        short_clean.asr_avg_logprob      = -0.27f;
        short_clean.word_count           = 2;
        short_clean.short_margin_enabled = true;
        CHECK(llama_voice::cont_followup_min_wake_cos(short_clean) < 0.21f);
        CHECK(0.24f >= llama_voice::cont_followup_min_wake_cos(short_clean));
        CHECK(0.15f < llama_voice::cont_followup_min_wake_cos(short_clean)); // clear non-owner still blocked

        // Longer utterance (> 1.60 s) -> strict 0.28 (INC-050 TV/recitation protection)
        llama_voice::ContFollowupGateInput longer = short_clean;
        longer.audio_dur_s = 2.40f;
        CHECK(llama_voice::cont_followup_min_wake_cos(longer) > 0.27f);

        // Noisy room (< 15 dB SNR) -> strict 0.28
        llama_voice::ContFollowupGateInput noisy = short_clean;
        noisy.snr_db = 9.5f;
        CHECK(llama_voice::cont_followup_min_wake_cos(noisy) > 0.27f);

        // Low-confidence transcript (lp < -0.55) -> strict 0.28
        llama_voice::ContFollowupGateInput low_lp = short_clean;
        low_lp.asr_avg_logprob = -0.85f;
        CHECK(llama_voice::cont_followup_min_wake_cos(low_lp) > 0.27f);

        // Fluent > 4-word utterance -> strict 0.28
        llama_voice::ContFollowupGateInput fluent = short_clean;
        fluent.word_count = 6;
        CHECK(llama_voice::cont_followup_min_wake_cos(fluent) > 0.27f);

        // Kill-switch disabled -> strict 0.28
        llama_voice::ContFollowupGateInput disabled = short_clean;
        disabled.short_margin_enabled = false;
        CHECK(llama_voice::cont_followup_min_wake_cos(disabled) > 0.27f);
    }

    std::printf("test_server_helpers: ALL PASS\n");
    return 0;
}
