#include "llama_voice/llm_client.hpp"
#include "llama_voice/platform.hpp"
#include "llama_voice/barge_in_tracker.hpp"
#include "llama_voice/async_delegator.hpp"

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

    std::printf("test_server_helpers: ALL PASS\n");
    return 0;
}
