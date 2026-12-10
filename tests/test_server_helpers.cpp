#include "llama_voice/llm_client.hpp"
#include "llama_voice/platform.hpp"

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
    }

    std::printf("test_server_helpers: ALL PASS\n");
    return 0;
}
