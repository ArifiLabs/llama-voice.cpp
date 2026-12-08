#pragma once

#include <cstdio>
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
#ifdef __APPLE__
#include <mach/mach.h>
#endif
#ifdef __GLIBC__
#include <malloc.h>
#endif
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

inline double current_rss_mb() noexcept {
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return static_cast<double>(pmc.WorkingSetSize) / (1024.0 * 1024.0);
    }
    return 0.0;
}

inline void trim_heap() noexcept {}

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

inline double current_rss_mb() noexcept {
#ifdef __APPLE__
    mach_task_basic_info info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        return static_cast<double>(info.resident_size) / (1024.0 * 1024.0);
    }
    return 0.0;
#else
    FILE * f = std::fopen("/proc/self/statm", "r");
    if (!f) return 0.0;
    unsigned long size_pages = 0, resident_pages = 0;
    const int ok = std::fscanf(f, "%lu %lu", &size_pages, &resident_pages);
    std::fclose(f);
    if (ok != 2) return 0.0;
    const long pg = ::sysconf(_SC_PAGESIZE);
    return (pg > 0) ? (static_cast<double>(resident_pages) * static_cast<double>(pg) / (1024.0 * 1024.0)) : 0.0;
#endif
}

inline void trim_heap() noexcept {
#ifdef __GLIBC__
    (void) ::malloc_trim(0);
#endif
}

inline void local_time(std::time_t t, std::tm & out) noexcept {
    localtime_r(&t, &out);
}
#endif

} // namespace llama_voice::platform
