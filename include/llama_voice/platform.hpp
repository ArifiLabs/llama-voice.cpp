#pragma once

#include <cstdint>
#include <cstdio>
#include <ctime>
#include <string>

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

} // namespace llama_voice::platform
