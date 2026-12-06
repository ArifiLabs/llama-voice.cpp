#pragma once

#include <ctime>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <psapi.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace llama_voice::platform {

#ifdef _WIN32
using SocketHandle = SOCKET;
inline constexpr SocketHandle kInvalidSocket = INVALID_SOCKET;
inline constexpr int kSendFlags = 0;

inline void close_socket(SocketHandle s) noexcept {
    if (s != kInvalidSocket) ::closesocket(s);
}

struct SocketRuntimeGuard {
    bool ok = false;
    SocketRuntimeGuard() {
        WSADATA wsa{};
        ok = (::WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
    }
    ~SocketRuntimeGuard() {
        if (ok) ::WSACleanup();
    }
};

inline double peak_rss_mb() noexcept {
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return static_cast<double>(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0);
    }
    return 0.0;
}

inline void local_time(std::time_t t, std::tm & out) noexcept {
    localtime_s(&out, &t);
}
#else
using SocketHandle = int;
inline constexpr SocketHandle kInvalidSocket = -1;
#ifdef MSG_NOSIGNAL
inline constexpr int kSendFlags = MSG_NOSIGNAL;
#else
inline constexpr int kSendFlags = 0;
#endif

inline void close_socket(SocketHandle s) noexcept {
    if (s >= 0) ::close(s);
}

struct SocketRuntimeGuard {
    bool ok = true;
};

inline double peak_rss_mb() noexcept {
    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
#else
    return static_cast<double>(ru.ru_maxrss) / 1024.0;
#endif
}

inline void local_time(std::time_t t, std::tm & out) noexcept {
    localtime_r(&t, &out);
}
#endif

} // namespace llama_voice::platform
