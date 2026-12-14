#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string>
#include <vector>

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
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach/mach.h>
#endif
#ifdef __GLIBC__
#include <malloc.h>
#endif
#ifdef __linux__
#include <sched.h>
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

inline void init_low_footprint_allocator() noexcept {}

inline void trim_heap() noexcept {}

class MappedFile {
public:
    MappedFile() = default;
    ~MappedFile() { close(); }
    MappedFile(const MappedFile &) = delete;
    MappedFile & operator=(const MappedFile &) = delete;
    MappedFile(MappedFile && o) noexcept
        : hfile_(o.hfile_), hmap_(o.hmap_), ptr_(o.ptr_), size_(o.size_) {
        o.hfile_ = INVALID_HANDLE_VALUE;
        o.hmap_  = nullptr;
        o.ptr_   = nullptr;
        o.size_  = 0;
    }
    MappedFile & operator=(MappedFile && o) noexcept {
        if (this != &o) {
            close();
            hfile_ = o.hfile_; hmap_ = o.hmap_; ptr_ = o.ptr_; size_ = o.size_;
            o.hfile_ = INVALID_HANDLE_VALUE; o.hmap_ = nullptr; o.ptr_ = nullptr; o.size_ = 0;
        }
        return *this;
    }

    bool open(const std::string & path, std::string * err = nullptr) {
        close();
        hfile_ = ::CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hfile_ == INVALID_HANDLE_VALUE) {
            if (err) *err = "CreateFileA failed: " + path;
            return false;
        }
        LARGE_INTEGER fsz{};
        if (!::GetFileSizeEx(hfile_, &fsz) || fsz.QuadPart <= 0) {
            if (err) *err = "Invalid file size for mmap: " + path;
            close();
            return false;
        }
        size_ = static_cast<size_t>(fsz.QuadPart);
        hmap_ = ::CreateFileMappingA(hfile_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hmap_) {
            if (err) *err = "CreateFileMappingA failed: " + path;
            close();
            return false;
        }
        ptr_ = static_cast<uint8_t *>(::MapViewOfFile(hmap_, FILE_MAP_READ, 0, 0, 0));
        if (!ptr_) {
            if (err) *err = "MapViewOfFile failed: " + path;
            close();
            return false;
        }
        return true;
    }

    void close() noexcept {
        if (ptr_)   { ::UnmapViewOfFile(ptr_); ptr_ = nullptr; }
        if (hmap_)  { ::CloseHandle(hmap_);    hmap_ = nullptr; }
        if (hfile_ != INVALID_HANDLE_VALUE) { ::CloseHandle(hfile_); hfile_ = INVALID_HANDLE_VALUE; }
        size_ = 0;
    }

    void evict(size_t /*off*/ = 0, size_t /*len*/ = 0) const noexcept {}

    uint8_t * data() const noexcept { return ptr_; }
    size_t    size() const noexcept { return size_; }
    bool      is_open() const noexcept { return ptr_ != nullptr; }

private:
    HANDLE    hfile_ = INVALID_HANDLE_VALUE;
    HANDLE    hmap_  = nullptr;
    uint8_t * ptr_   = nullptr;
    size_t    size_  = 0;
};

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

inline void init_low_footprint_allocator() noexcept {
#ifdef __GLIBC__
    // Prevent glibc dynamic M_MMAP_THRESHOLD from ratcheting up to 32 MiB during Vulkan/LLVM shader
    // compilation and GGUF loading, which otherwise traps 100-150 MiB of freed temporary buffers in
    // [heap] swap behind small long-lived allocations. Large temporary buffers >= 128 KB go straight
    // to mmap()/munmap() and are returned 100% to the OS immediately on free().
    (void) ::mallopt(M_MMAP_THRESHOLD, 128 * 1024);
    (void) ::mallopt(M_TRIM_THRESHOLD, 128 * 1024);
#endif
}

inline void trim_heap() noexcept {
#ifdef __GLIBC__
    (void) ::malloc_trim(0);
#endif
}

class MappedFile {
public:
    MappedFile() = default;
    ~MappedFile() { close(); }
    MappedFile(const MappedFile &) = delete;
    MappedFile & operator=(const MappedFile &) = delete;
    MappedFile(MappedFile && o) noexcept : ptr_(o.ptr_), size_(o.size_) {
        o.ptr_  = nullptr;
        o.size_ = 0;
    }
    MappedFile & operator=(MappedFile && o) noexcept {
        if (this != &o) {
            close();
            ptr_    = o.ptr_;
            size_   = o.size_;
            o.ptr_  = nullptr;
            o.size_ = 0;
        }
        return *this;
    }

    bool open(const std::string & path, std::string * err = nullptr) {
        close();
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            if (err) *err = "open() failed for mmap: " + path;
            return false;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
            ::close(fd);
            if (err) *err = "fstat() failed for mmap: " + path;
            return false;
        }
        const size_t sz = static_cast<size_t>(st.st_size);
        void * p = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) {
            if (err) *err = "mmap() failed: " + path;
            return false;
        }
        ptr_  = static_cast<uint8_t *>(p);
        size_ = sz;
        return true;
    }

    void close() noexcept {
        if (ptr_ && size_ > 0) {
            ::munmap(ptr_, size_);
        }
        ptr_  = nullptr;
        size_ = 0;
    }

    void evict(size_t off = 0, size_t len = 0) const noexcept {
        if (!ptr_ || size_ == 0) return;
        if (off >= size_) return;
        const size_t end = (len == 0 || off + len > size_) ? size_ : (off + len);
        if (end <= off) return;
        const long ps = ::sysconf(_SC_PAGESIZE);
        const size_t pg = (ps > 0) ? static_cast<size_t>(ps) : 4096u;
        const size_t a_off = (off / pg) * pg;
        const size_t a_end = std::min(size_, ((end + pg - 1u) / pg) * pg);
        if (a_end > a_off) {
            (void)::madvise(ptr_ + a_off, a_end - a_off, MADV_DONTNEED);
        }
    }

    uint8_t * data() const noexcept { return ptr_; }
    size_t    size() const noexcept { return size_; }
    bool      is_open() const noexcept { return ptr_ != nullptr; }

private:
    uint8_t * ptr_  = nullptr;
    size_t    size_ = 0;
};

inline void local_time(std::time_t t, std::tm & out) noexcept {
    localtime_r(&t, &out);
}
#endif

// Parse Linux CPU core list spec such as "4-7" or "4,5,6,7" or "4-7,12-15".
inline bool parse_cpu_affinity_spec(const std::string & spec, std::vector<int> & out_cores, std::string * err = nullptr) {
    out_cores.clear();
    size_t pos = 0;
    while (pos < spec.size()) {
        while (pos < spec.size() && (spec[pos] == ',' || std::isspace(static_cast<unsigned char>(spec[pos])))) ++pos;
        if (pos >= spec.size()) break;
        size_t end = spec.find(',', pos);
        if (end == std::string::npos) end = spec.size();
        std::string tok = spec.substr(pos, end - pos);
        while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.back()))) tok.pop_back();
        pos = end;
        if (tok.empty()) continue;

        const size_t dash = tok.find('-');
        auto parse_int = [](const std::string & s, int & v) -> bool {
            if (s.empty()) return false;
            for (char c : s) {
                if (!std::isdigit(static_cast<unsigned char>(c))) return false;
            }
            v = std::atoi(s.c_str());
            return v >= 0 && v < 1024;
        };
        if (dash == std::string::npos) {
            int c = -1;
            if (!parse_int(tok, c)) {
                if (err) *err = "Invalid CPU core index in --cpu-affinity: " + tok;
                return false;
            }
            out_cores.push_back(c);
        } else {
            int lo = -1, hi = -1;
            if (!parse_int(tok.substr(0, dash), lo) || !parse_int(tok.substr(dash + 1), hi) || lo > hi) {
                if (err) *err = "Invalid CPU core range in --cpu-affinity: " + tok;
                return false;
            }
            for (int c = lo; c <= hi; ++c) out_cores.push_back(c);
        }
    }
    if (out_cores.empty()) {
        if (err) *err = "Empty CPU affinity spec";
        return false;
    }
    std::sort(out_cores.begin(), out_cores.end());
    out_cores.erase(std::unique(out_cores.begin(), out_cores.end()), out_cores.end());
    return true;
}

// Pin the current process (and subsequent threads) to the given CPU cores so auxiliary voice
// workers never preempt an external LLM server's GPU submission threads on core 0..3.
inline bool set_process_cpu_affinity(const std::string & spec, std::string * err = nullptr) {
    std::vector<int> cores;
    if (!parse_cpu_affinity_spec(spec, cores, err)) return false;
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c : cores) {
        if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &set);
    }
    if (::sched_setaffinity(0, sizeof(set), &set) != 0) {
        if (err) *err = "sched_setaffinity failed for spec: " + spec;
        return false;
    }
    return true;
#else
    if (err) *err = "CPU affinity pinning is only supported on Linux";
    return false;
#endif
}

// Set an environment variable ONLY if it is not already set (preserves user kill-switches).
inline void set_env_default(const char * key, const char * val) noexcept {
    if (!key || !val) return;
#ifdef _WIN32
    char tmp[8];
    if (::GetEnvironmentVariableA(key, tmp, sizeof(tmp)) == 0 && ::GetLastError() == ERROR_ENVVAR_NOT_FOUND) {
        ::_putenv_s(key, val);
    }
#else
    ::setenv(key, val, 0);
#endif
}

} // namespace llama_voice::platform
