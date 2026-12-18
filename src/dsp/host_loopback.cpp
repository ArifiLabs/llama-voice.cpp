#include "llama_voice/host_loopback.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#else
#include <fcntl.h>
#include <io.h>
#endif

namespace llama_voice::dsp {

namespace {

std::string to_lower_copy(const std::string & s) {
    std::string out = s;
    for (char & c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

std::string trim_copy(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

#if !defined(_WIN32)
bool executable_in_path(const char * name) {
    if (!name || !*name) return false;
    if (std::strchr(name, '/')) {
        return ::access(name, X_OK) == 0;
    }
    const char * path_env = std::getenv("PATH");
    if (!path_env) return false;
    std::string p(path_env);
    size_t pos = 0;
    while (pos <= p.size()) {
        size_t next = p.find(':', pos);
        if (next == std::string::npos) next = p.size();
        const std::string dir = p.substr(pos, next - pos);
        if (!dir.empty()) {
            const std::string full = dir + "/" + name;
            if (::access(full.c_str(), X_OK) == 0) return true;
        }
        if (next == p.size()) break;
        pos = next + 1;
    }
    return false;
}

bool spawn_pcm_child(const std::vector<std::string> & argv, pid_t & out_pid, int & out_fd, std::string & err) {
    out_pid = -1;
    out_fd  = -1;
    if (argv.empty()) {
        err = "empty child argv";
        return false;
    }
    int pipefd[2] = { -1, -1 };
    if (::pipe(pipefd) != 0) {
        err = std::string("pipe() failed: ") + std::strerror(errno);
        return false;
    }
    // Keep read end non-blocking and close-on-exec so parent poll() never stalls shutdown.
    ::fcntl(pipefd[0], F_SETFD, FD_CLOEXEC);
    ::fcntl(pipefd[1], F_SETFD, FD_CLOEXEC);

    const pid_t pid = ::fork();
    if (pid < 0) {
        err = std::string("fork() failed: ") + std::strerror(errno);
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        return false;
    }
    if (pid == 0) {
        // Child: wire stdout -> pipe write end, silence stderr to /dev/null.
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        const int devnull = ::open("/dev/null", O_RDWR);
        if (devnull >= 0) {
            ::dup2(devnull, STDIN_FILENO);
            ::dup2(devnull, STDERR_FILENO);
            if (devnull > STDERR_FILENO) ::close(devnull);
        }
        std::vector<char *> cargv;
        cargv.reserve(argv.size() + 1);
        for (const auto & a : argv) cargv.push_back(const_cast<char *>(a.c_str()));
        cargv.push_back(nullptr);
        ::execvp(cargv[0], cargv.data());
        _exit(127);
    }

    ::close(pipefd[1]);
    const int flags = ::fcntl(pipefd[0], F_GETFL, 0);
    if (flags >= 0) ::fcntl(pipefd[0], F_SETFL, flags | O_NONBLOCK);
    out_pid = pid;
    out_fd  = pipefd[0];
    return true;
}

void terminate_child(pid_t & pid, int & fd) {
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
    if (pid > 0) {
        ::kill(pid, SIGTERM);
        for (int i = 0; i < 15; ++i) {
            int st = 0;
            const pid_t r = ::waitpid(pid, &st, WNOHANG);
            if (r == pid || r < 0) {
                pid = -1;
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        ::kill(pid, SIGKILL);
        int st = 0;
        (void) ::waitpid(pid, &st, 0);
        pid = -1;
    }
}
#endif

} // namespace

HostLoopbackCapture::~HostLoopbackCapture() {
    stop();
}

bool HostLoopbackCapture::parse_spec(const std::string & raw_spec, std::string & mode, std::string & target) {
    const std::string s = trim_copy(raw_spec);
    if (s.empty()) return false;
    const std::string low = to_lower_copy(s);
    if (low == "auto" || low == "default" || low == "monitor") {
        mode   = "auto";
        target = "@DEFAULT_MONITOR@";
        return true;
    }
    if (low == "pulse" || low == "parec") {
        mode   = "pulse";
        target = "@DEFAULT_MONITOR@";
        return true;
    }
    if (low.rfind("pulse:", 0) == 0) {
        mode   = "pulse";
        target = trim_copy(s.substr(6));
        if (target.empty()) target = "@DEFAULT_MONITOR@";
        return true;
    }
    if (low == "pw" || low == "pipewire") {
        mode   = "pw";
        target.clear();
        return true;
    }
    if (low.rfind("pw:", 0) == 0) {
        mode   = "pw";
        target = trim_copy(s.substr(3));
        return true;
    }
    if (low.rfind("pipewire:", 0) == 0) {
        mode   = "pw";
        target = trim_copy(s.substr(9));
        return true;
    }
    if (low.rfind("file:", 0) == 0) {
        mode   = "file";
        target = trim_copy(s.substr(5));
        return !target.empty();
    }
    if (low.rfind("fifo:", 0) == 0) {
        mode   = "file";
        target = trim_copy(s.substr(5));
        return !target.empty();
    }
    if (low.rfind("pipe:", 0) == 0) {
        mode   = "file";
        target = trim_copy(s.substr(5));
        return !target.empty();
    }
    if (low == "stdin" || low == "-") {
        mode   = "stdin";
        target.clear();
        return true;
    }
    return false;
}

bool HostLoopbackCapture::start(
    const std::string & spec,
    PcmCallback         on_pcm16,
    DisconnectCallback  on_disconnect,
    std::string *       err) {
    stop();

    std::string mode, target;
    if (!parse_spec(spec, mode, target)) {
        if (err) *err = "Invalid --aec-loopback spec: '" + spec + "' (use auto, pulse[:<src>], pw[:<target>], file:<path>, fifo:<path>, or stdin)";
        return false;
    }
#if defined(_WIN32)
    if (mode == "auto" || mode == "pulse" || mode == "pw") {
        if (err) *err = "Host loopback mode '" + mode + "' requires Linux PipeWire/PulseAudio (use file:<path> or stdin on Windows)";
        return false;
    }
#endif
    if (!on_pcm16) {
        if (err) *err = "HostLoopbackCapture requires a non-empty PCM callback";
        return false;
    }

    on_pcm16_      = std::move(on_pcm16);
    on_disconnect_ = std::move(on_disconnect);
    stop_.store(false);
    running_.store(true);
    {
        std::lock_guard<std::mutex> lk(mu_);
        stats_         = HostLoopbackStats{};
        stats_.enabled = true;
        stats_.running = true;
        stats_.spec    = trim_copy(spec);
        stats_.backend = mode;
    }

    thread_ = std::thread(&HostLoopbackCapture::worker_loop, this, std::move(mode), std::move(target));
    return true;
}

void HostLoopbackCapture::stop() {
    stop_.store(true);
    if (thread_.joinable()) {
        thread_.join();
    }
    running_.store(false);
    std::lock_guard<std::mutex> lk(mu_);
    stats_.running   = false;
    stats_.connected = false;
}

HostLoopbackStats HostLoopbackCapture::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

void HostLoopbackCapture::worker_loop(std::string mode, std::string target) {
    constexpr size_t kChunkSamples = 320; // 20 ms @ 16 kHz mono s16le
    constexpr size_t kChunkBytes   = kChunkSamples * sizeof(int16_t);

    auto sleep_interruptible = [&](int total_ms) {
        for (int elapsed = 0; elapsed < total_ms && !stop_.load(); elapsed += 50) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    };

    auto set_connected = [&](bool conn, const std::string & backend_name, const std::string & err_msg = "") {
        std::lock_guard<std::mutex> lk(mu_);
        stats_.connected = conn;
        if (!backend_name.empty()) stats_.backend = backend_name;
        if (!err_msg.empty()) stats_.last_error = err_msg;
        else if (conn) stats_.last_error.clear();
    };

    uint64_t attempt = 0;
    while (!stop_.load()) {
        if (attempt > 0) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                ++stats_.reconnects;
            }
            sleep_interruptible(attempt < 3 ? 500 : 1500);
            if (stop_.load()) break;
        }
        ++attempt;

        std::vector<uint8_t> byte_buf;
        byte_buf.reserve(kChunkBytes * 4);
        auto push_bytes = [&](const uint8_t * data, size_t n) {
            if (n == 0) return;
            byte_buf.insert(byte_buf.end(), data, data + n);
            const size_t full_samples = (byte_buf.size() / sizeof(int16_t));
            if (full_samples >= kChunkSamples) {
                const size_t emit_samples = (full_samples / kChunkSamples) * kChunkSamples;
                const size_t emit_bytes   = emit_samples * sizeof(int16_t);
                std::vector<int16_t> pcm(emit_samples);
                std::memcpy(pcm.data(), byte_buf.data(), emit_bytes);
                byte_buf.erase(byte_buf.begin(), byte_buf.begin() + static_cast<std::ptrdiff_t>(emit_bytes));
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    stats_.samples_read += emit_samples;
                }
                if (on_pcm16_) on_pcm16_(pcm, 16000);
            }
        };

#if !defined(_WIN32)
        if (mode == "auto" || mode == "pulse" || mode == "pw") {
            std::vector<std::string> argv;
            std::string chosen_backend;
            const bool have_parec = executable_in_path("parec");
            const bool have_pw    = executable_in_path("pw-record");
            if (mode == "pulse" || (mode == "auto" && have_parec)) {
                chosen_backend = "parec";
                argv = {
                    "parec",
                    "--format=s16le",
                    "--rate=16000",
                    "--channels=1",
                    "--latency-msec=20",
                    std::string("--device=") + (target.empty() ? "@DEFAULT_MONITOR@" : target),
                };
            } else if (mode == "pw" || (mode == "auto" && have_pw)) {
                chosen_backend = "pw-record";
                argv = {
                    "pw-record",
                    "--format=s16",
                    "--rate=16000",
                    "--channels=1",
                    "--raw",
                    "-P", "stream.capture.sink=true",
                };
                if (!target.empty() && target != "@DEFAULT_MONITOR@") {
                    argv.push_back("--target=" + target);
                }
                argv.push_back("-");
            } else {
                set_connected(false, mode, "Neither 'parec' nor 'pw-record' found in PATH");
                sleep_interruptible(2000);
                continue;
            }

            pid_t child_pid = -1;
            int   read_fd   = -1;
            std::string serr;
            if (!spawn_pcm_child(argv, child_pid, read_fd, serr)) {
                set_connected(false, chosen_backend, serr);
                continue;
            }
            set_connected(true, chosen_backend);

            std::array<uint8_t, 4096> tmp{};
            while (!stop_.load()) {
                struct pollfd pfd{};
                pfd.fd     = read_fd;
                pfd.events = POLLIN;
                const int pr = ::poll(&pfd, 1, 50);
                if (pr < 0) {
                    if (errno == EINTR) continue;
                    break;
                }
                if (pr == 0) {
                    // Check if child died quietly while sink was idle.
                    int st = 0;
                    if (::waitpid(child_pid, &st, WNOHANG) == child_pid) {
                        child_pid = -1;
                        break;
                    }
                    continue;
                }
                if (pfd.revents & (POLLIN | POLLHUP)) {
                    const ssize_t r = ::read(read_fd, tmp.data(), tmp.size());
                    if (r > 0) {
                        push_bytes(tmp.data(), static_cast<size_t>(r));
                    } else if (r == 0) {
                        break; // EOF -> reconnect
                    } else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                        break;
                    }
                }
                if (pfd.revents & POLLERR) break;
            }

            terminate_child(child_pid, read_fd);
            set_connected(false, chosen_backend, stop_.load() ? "" : "loopback stream ended; reconnecting");
            if (on_disconnect_) on_disconnect_();
            continue;
        }

        if (mode == "file" || mode == "stdin") {
            int fd = (mode == "stdin") ? STDIN_FILENO : -1;
            bool is_regular_file = false;
            if (mode == "file") {
                fd = ::open(target.c_str(), O_RDONLY | O_NONBLOCK);
                if (fd < 0) {
                    set_connected(false, "file", std::string("open('") + target + "') failed: " + std::strerror(errno));
                    continue;
                }
                struct stat st{};
                if (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) {
                    is_regular_file = true;
                }
            }
            set_connected(true, mode);

            std::array<uint8_t, 4096> tmp{};
            while (!stop_.load()) {
                struct pollfd pfd{};
                pfd.fd     = fd;
                pfd.events = POLLIN;
                const int pr = ::poll(&pfd, 1, 50);
                if (pr < 0) {
                    if (errno == EINTR) continue;
                    break;
                }
                if (pr == 0) continue;
                const ssize_t r = ::read(fd, tmp.data(), tmp.size());
                if (r > 0) {
                    push_bytes(tmp.data(), static_cast<size_t>(r));
                    if (is_regular_file) {
                        // Pace regular file playback gently so tests don't flood the ring in 0.1 ms.
                        std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    }
                } else if (r == 0) {
                    // Flush any remaining complete samples on EOF.
                    const size_t rem_samples = byte_buf.size() / sizeof(int16_t);
                    if (rem_samples > 0 && on_pcm16_) {
                        std::vector<int16_t> tail(rem_samples);
                        std::memcpy(tail.data(), byte_buf.data(), rem_samples * sizeof(int16_t));
                        byte_buf.clear();
                        {
                            std::lock_guard<std::mutex> lk(mu_);
                            stats_.samples_read += rem_samples;
                        }
                        on_pcm16_(tail, 16000);
                    }
                    if (is_regular_file || mode == "stdin") {
                        // Regular file / stdin finished cleanly; stay idle until stop().
                        while (!stop_.load()) std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    }
                    break; // FIFO writer closed -> re-open cleanly
                } else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                    break;
                }
            }
            if (mode == "file" && fd >= 0) ::close(fd);
            set_connected(false, mode);
            if (!is_regular_file && on_disconnect_) on_disconnect_();
            continue;
        }
#else
        if (mode == "file" || mode == "stdin") {
            std::ifstream fin;
            std::istream * in_ptr = nullptr;
            const bool is_regular_file = (mode == "file");
            if (is_regular_file) {
                fin.open(target, std::ios::binary);
                if (!fin) {
                    set_connected(false, "file", "Cannot open loopback file: " + target);
                    continue;
                }
                in_ptr = &fin;
            } else {
                // Ensure raw s16le PCM on Windows stdin is never truncated by text-mode 0x1A (Ctrl-Z) EOF.
                (void) _setmode(_fileno(stdin), _O_BINARY);
                in_ptr = &std::cin;
            }
            set_connected(true, mode);
            std::array<uint8_t, 4096> tmp{};
            while (!stop_.load() && *in_ptr) {
                in_ptr->read(reinterpret_cast<char *>(tmp.data()), static_cast<std::streamsize>(tmp.size()));
                const std::streamsize got = in_ptr->gcount();
                if (got > 0) {
                    push_bytes(tmp.data(), static_cast<size_t>(got));
                    if (is_regular_file) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    }
                } else {
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                }
            }
            // Flush any remaining complete samples on EOF (matches POSIX branch).
            const size_t rem_samples = byte_buf.size() / sizeof(int16_t);
            if (rem_samples > 0 && on_pcm16_) {
                std::vector<int16_t> tail(rem_samples);
                std::memcpy(tail.data(), byte_buf.data(), rem_samples * sizeof(int16_t));
                byte_buf.clear();
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    stats_.samples_read += rem_samples;
                }
                on_pcm16_(tail, 16000);
            }
            // Regular file / stdin finished cleanly; stay idle while connected until stop() (matches POSIX branch).
            while (!stop_.load()) std::this_thread::sleep_for(std::chrono::milliseconds(50));
            set_connected(false, mode);
            if (!is_regular_file && on_disconnect_) on_disconnect_();
            break;
        }
        break;
#endif
    }
    running_.store(false);
}

} // namespace llama_voice::dsp
