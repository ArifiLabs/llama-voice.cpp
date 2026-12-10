#include "llama_voice/wav_io.hpp"
#include "llama_voice/dpdfnet.hpp"
#include "llama_voice/cohere_asr.hpp"
#include "llama_voice/moonshine_stt.hpp"
#include "llama_voice/whisper_stt.hpp"
#include "llama_voice/silero_vad.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <netdb.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

namespace {

std::atomic<bool> g_stop_rec{false};

void on_signal(int) {
    g_stop_rec.store(true, std::memory_order_relaxed);
}

void print_usage(const char * argv0) {
    std::fprintf(stderr,
        "llama-voice-dictate: Local Push-to-Talk & One-Shot Desktop Dictation (pure C++20, zero Python)\n\n"
        "Usage:\n"
        "  %s --server http://127.0.0.1:10208 [options]\n"
        "  %s --stt models/cohere-transcribe-2.0-nano-q4_k.gguf [--denoise models/dpdfnet8.gguf] [options]\n\n"
        "Options:\n"
        "  --server <url>        Use running llama-voice-server (fastest, 0 extra RAM; default http://127.0.0.1:10208)\n"
        "  --stt <gguf>          Standalone local STT GGUF (Cohere 2.0 / Moonshine / Whisper; no server needed)\n"
        "  --denoise <gguf>      Optional DPDFNet GGUF for noisy mic cleanup (0 MiB VRAM)\n"
        "  --cpu                 Force CPU backend in standalone mode\n"
        "  --threads <N>         CPU threads in standalone mode (default 4)\n"
        "  --wav <path>          Transcribe an existing WAV file instead of live mic capture\n"
        "  --max-seconds <N>     Maximum capture duration in seconds (default 30)\n"
        "  --silence-ms <N>      Auto-stop after N ms of trailing silence once speech starts (default 900; 0=manual SIGINT/SIGUSR1)\n"
        "  --language <code>     Language code (default en)\n"
        "  --copy                Copy transcript to system clipboard (wl-copy / xclip / pbcopy / clip)\n"
        "  --type                Auto-type transcript into focused window (wtype / ydotool / xdotool)\n"
        "  --quiet               Print transcript only (no timing stderr)\n"
        "  --help                Show this help\n\n"
        "Tip (KDE / GNOME / Hyprland global Push-to-Talk shortcut):\n"
        "  Bind a hotkey to toggle `pkill -USR1 llama-voice-dictate || llama-voice-dictate --server http://127.0.0.1:10208 --copy --type`\n",
        argv0, argv0);
}

bool parse_url(const std::string & url, std::string & host, std::string & port, std::string & base_path) {
    std::string s = url;
    if (s.rfind("http://", 0) == 0) s.erase(0, 7);
    const size_t slash = s.find('/');
    const std::string hp = (slash == std::string::npos) ? s : s.substr(0, slash);
    base_path = (slash == std::string::npos) ? "" : s.substr(slash);
    while (!base_path.empty() && base_path.back() == '/') base_path.pop_back();
    const size_t col = hp.rfind(':');
    if (col != std::string::npos) {
        host = hp.substr(0, col);
        port = hp.substr(col + 1);
    } else {
        host = hp;
        port = "80";
    }
    return !host.empty() && !port.empty();
}

std::string build_wav_bytes_16k(const std::vector<float> & pcm) {
    const uint32_t data_bytes = static_cast<uint32_t>(pcm.size() * 2u);
    const uint32_t riff_bytes = 36u + data_bytes;
    std::string out;
    out.resize(44u + data_bytes);
    auto put_u32 = [&](size_t off, uint32_t v) { std::memcpy(&out[off], &v, 4); };
    auto put_u16 = [&](size_t off, uint16_t v) { std::memcpy(&out[off], &v, 2); };
    std::memcpy(&out[0], "RIFF", 4);
    put_u32(4, riff_bytes);
    std::memcpy(&out[8], "WAVEfmt ", 8);
    put_u32(16, 16);
    put_u16(20, 1);     // PCM
    put_u16(22, 1);     // mono
    put_u32(24, 16000); // sample rate
    put_u32(28, 32000); // byte rate
    put_u16(32, 2);     // block align
    put_u16(34, 16);    // bits per sample
    std::memcpy(&out[36], "data", 4);
    put_u32(40, data_bytes);
    int16_t * dst = reinterpret_cast<int16_t *>(&out[44]);
    for (size_t i = 0; i < pcm.size(); ++i) {
        const float c = std::max(-1.0f, std::min(1.0f, pcm[i]));
        dst[i] = static_cast<int16_t>(std::lrintf(c * 32767.0f));
    }
    return out;
}

std::string post_wav_to_server(const std::string & server_url, const std::string & wav_bytes,
                               const std::string & lang, std::string & err) {
    std::string host, port, base_path;
    if (!parse_url(server_url, host, port, base_path)) {
        err = "Invalid server URL: " + server_url;
        return {};
    }

    const std::string boundary = "----LlamaVoiceDictateBoundary7f3a";
    std::ostringstream body;
    body << "--" << boundary << "\r\n"
         << "Content-Disposition: form-data; name=\"file\"; filename=\"dictate.wav\"\r\n"
         << "Content-Type: audio/wav\r\n\r\n"
         << wav_bytes << "\r\n"
         << "--" << boundary << "\r\n"
         << "Content-Disposition: form-data; name=\"response_format\"\r\n\r\ntext\r\n"
         << "--" << boundary << "\r\n"
         << "Content-Disposition: form-data; name=\"language\"\r\n\r\n" << lang << "\r\n"
         << "--" << boundary << "--\r\n";
    const std::string payload = body.str();

#if defined(_WIN32)
    WSADATA wsa{};
    ::WSAStartup(MAKEWORD(2, 2), &wsa);
#endif
    struct addrinfo hints{};
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo * res = nullptr;
    if (::getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0 || !res) {
        err = "Failed resolving " + host + ":" + port;
        return {};
    }

#if defined(_WIN32)
    SOCKET sock = INVALID_SOCKET;
    auto close_s = [](SOCKET s) { if (s != INVALID_SOCKET) ::closesocket(s); };
#else
    int sock = -1;
    auto close_s = [](int s) { if (s >= 0) ::close(s); };
#endif
    for (auto * p = res; p != nullptr; p = p->ai_next) {
        sock = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
#if defined(_WIN32)
        if (sock == INVALID_SOCKET) continue;
        DWORD tv = 30000;
        ::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char *>(&tv), sizeof(tv));
#else
        if (sock < 0) continue;
        struct timeval tv{30, 0};
        ::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
#endif
        if (::connect(sock, p->ai_addr, static_cast<int>(p->ai_addrlen)) == 0) break;
        close_s(sock);
#if defined(_WIN32)
        sock = INVALID_SOCKET;
#else
        sock = -1;
#endif
    }
    ::freeaddrinfo(res);
#if defined(_WIN32)
    if (sock == INVALID_SOCKET) {
#else
    if (sock < 0) {
#endif
        err = "Cannot connect to llama-voice-server at " + host + ":" + port;
        return {};
    }

    std::ostringstream req;
    req << "POST " << base_path << "/v1/audio/transcriptions HTTP/1.1\r\n"
        << "Host: " << host << ":" << port << "\r\n"
        << "Content-Type: multipart/form-data; boundary=" << boundary << "\r\n"
        << "Content-Length: " << payload.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << payload;
    const std::string req_str = req.str();
    size_t sent = 0;
    while (sent < req_str.size()) {
        const auto n = ::send(sock, req_str.data() + sent, static_cast<int>(req_str.size() - sent), 0);
        if (n <= 0) { close_s(sock); err = "Send failed"; return {}; }
        sent += static_cast<size_t>(n);
    }

    std::string raw;
    char buf[4096];
    for (;;) {
        const auto n = ::recv(sock, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
    }
    close_s(sock);

    const size_t he = raw.find("\r\n\r\n");
    if (he == std::string::npos) { err = "Malformed HTTP response"; return {}; }
    std::string txt = raw.substr(he + 4);
    while (!txt.empty() && (txt.back() == '\n' || txt.back() == '\r' || txt.back() == ' ')) txt.pop_back();
    while (!txt.empty() && (txt.front() == '\n' || txt.front() == '\r' || txt.front() == ' ')) txt.erase(txt.begin());
    return txt;
}

#if !defined(_WIN32)
bool capture_live_mic_16k(std::vector<float> & out, int max_seconds, int silence_ms, bool quiet) {
    // Prefer PipeWire (pw-record) -> PulseAudio (parec) -> ALSA (arecord)
    const char * cmd = nullptr;
    if (std::system("command -v pw-record >/dev/null 2>&1") == 0) {
        cmd = "pw-record --rate 16000 --channels 1 --format s16 - 2>/dev/null";
    } else if (std::system("command -v parec >/dev/null 2>&1") == 0) {
        cmd = "parec --rate=16000 --channels=1 --format=s16le --latency-msec=40 2>/dev/null";
    } else if (std::system("command -v arecord >/dev/null 2>&1") == 0) {
        cmd = "arecord -q -f S16_LE -r 16000 -c 1 -t raw - 2>/dev/null";
    } else {
        std::fprintf(stderr, "Error: no desktop mic capture tool found (install pipewire/pw-record, pulseaudio/parec, or alsa-utils/arecord, or pass --wav)\n");
        return false;
    }

    FILE * pipe = ::popen(cmd, "r");
    if (!pipe) return false;
    if (!quiet) std::fprintf(stderr, "[dictate] Listening... (stop speaking or send SIGINT/SIGUSR1)\n");

    constexpr size_t kFrameSamp = 512; // 32 ms @ 16 kHz
    int16_t frame[kFrameSamp];
    const size_t max_samples = static_cast<size_t>(std::max(1, max_seconds)) * 16000u;
    bool heard_speech = false;
    double silent_acc_ms = 0.0;
    out.clear();
    out.reserve(16000u * 6u);

    while (!g_stop_rec.load(std::memory_order_relaxed) && out.size() < max_samples) {
        const size_t got = std::fread(frame, sizeof(int16_t), kFrameSamp, pipe);
        if (got == 0) break;
        double sum2 = 0.0;
        for (size_t i = 0; i < got; ++i) {
            const float s = static_cast<float>(frame[i]) / 32768.0f;
            out.push_back(s);
            sum2 += static_cast<double>(s) * static_cast<double>(s);
        }
        const float rms = static_cast<float>(std::sqrt(sum2 / static_cast<double>(got)));
        const double f_ms = static_cast<double>(got) * 1000.0 / 16000.0;
        if (rms >= 0.016f) {
            heard_speech = true;
            silent_acc_ms = 0.0;
        } else if (heard_speech && silence_ms > 0) {
            silent_acc_ms += f_ms;
            if (silent_acc_ms >= static_cast<double>(silence_ms)) break;
        }
    }
    ::pclose(pipe);
    return !out.empty();
}

void output_clipboard(const std::string & text) {
    const char * cmd = nullptr;
    if (std::getenv("WAYLAND_DISPLAY") && std::system("command -v wl-copy >/dev/null 2>&1") == 0) cmd = "wl-copy";
    else if (std::system("command -v xclip >/dev/null 2>&1") == 0) cmd = "xclip -selection clipboard";
    else if (std::system("command -v pbcopy >/dev/null 2>&1") == 0) cmd = "pbcopy";
    if (!cmd) return;
    if (FILE * p = ::popen(cmd, "w")) {
        std::fwrite(text.data(), 1, text.size(), p);
        ::pclose(p);
    }
}

void output_autotype(const std::string & text) {
    if (std::getenv("WAYLAND_DISPLAY") && std::system("command -v wtype >/dev/null 2>&1") == 0) {
        if (FILE * p = ::popen("wtype -", "w")) {
            std::fwrite(text.data(), 1, text.size(), p);
            ::pclose(p);
        }
    } else if (std::system("command -v xdotool >/dev/null 2>&1") == 0) {
        if (FILE * p = ::popen("xargs -0 xdotool type --clearmodifiers --delay 2 --", "w")) {
            std::fwrite(text.data(), 1, text.size(), p);
            ::pclose(p);
        }
    }
}
#endif

} // namespace

int main(int argc, char ** argv) {
    std::string server_url = "http://127.0.0.1:10208";
    std::string stt_path;
    std::string denoise_path;
    std::string wav_path;
    std::string language = "en";
    bool force_cpu = false;
    int  threads   = 4;
    int  max_sec   = 30;
    int  silence_ms = 900;
    bool do_copy   = false;
    bool do_type   = false;
    bool quiet     = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char * fl) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", fl); std::exit(2); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
        else if (a == "--server")     server_url   = need("--server");
        else if (a == "--stt")        stt_path     = need("--stt");
        else if (a == "--denoise")    denoise_path = need("--denoise");
        else if (a == "--wav")        wav_path     = need("--wav");
        else if (a == "--language")   language     = need("--language");
        else if (a == "--threads")    threads      = std::atoi(need("--threads").c_str());
        else if (a == "--max-seconds") max_sec     = std::atoi(need("--max-seconds").c_str());
        else if (a == "--silence-ms") silence_ms   = std::atoi(need("--silence-ms").c_str());
        else if (a == "--cpu")        force_cpu    = true;
        else if (a == "--copy")       do_copy      = true;
        else if (a == "--type")       do_type      = true;
        else if (a == "--quiet" || a == "-q") quiet = true;
        else { std::fprintf(stderr, "Unknown option: %s\n", a.c_str()); return 2; }
    }

    std::signal(SIGINT, on_signal);
#if !defined(_WIN32)
    std::signal(SIGUSR1, on_signal);
#endif

    std::vector<float> pcm;
    uint32_t sr = 16000;
    if (!wav_path.empty()) {
        std::ifstream wf(wav_path, std::ios::binary);
        if (!wf) {
            std::fprintf(stderr, "Failed opening WAV %s\n", wav_path.c_str());
            return 1;
        }
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(wf)), std::istreambuf_iterator<char>());
        if (!llama_voice::io::decode_wav_bytes(raw, pcm, sr)) {
            std::fprintf(stderr, "Failed decoding WAV %s\n", wav_path.c_str());
            return 1;
        }
        if (sr != 16000) {
            // Linear resample to 16 kHz for dictation
            const double ratio = 16000.0 / static_cast<double>(sr);
            std::vector<float> rs(static_cast<size_t>(pcm.size() * ratio));
            for (size_t i = 0; i < rs.size(); ++i) {
                const double pos = static_cast<double>(i) / ratio;
                const size_t i0 = std::min(pcm.size() - 1, static_cast<size_t>(pos));
                const size_t i1 = std::min(pcm.size() - 1, i0 + 1);
                const float frac = static_cast<float>(pos - static_cast<double>(i0));
                rs[i] = pcm[i0] * (1.0f - frac) + pcm[i1] * frac;
            }
            pcm = std::move(rs);
            sr = 16000;
        }
    } else {
#if !defined(_WIN32)
        if (!capture_live_mic_16k(pcm, max_sec, silence_ms, quiet)) return 1;
#else
        std::fprintf(stderr, "Windows live mic capture requires --wav <path> or --server client input.\n");
        return 1;
#endif
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::string transcript;

    if (!stt_path.empty()) {
        // Standalone zero-server local mode
        if (!denoise_path.empty()) {
            llama_voice::DpdfNetModel dn;
            std::string derr;
            if (dn.load(denoise_path, &derr)) {
                llama_voice::DpdfNetNaturalOptions nopts;
                nopts.enabled = true;
                auto denoised = dn.denoise(pcm, 16000, -1.0f, nopts);
                if (!denoised.empty()) pcm = std::move(denoised);
            }
        }
        std::string serr;
        if (llama_voice::CohereAsrModel::is_cohere_asr_gguf(stt_path)) {
            llama_voice::CohereAsrModel coh;
            llama_voice::CohereAsrLoadOptions lo;
            lo.use_vulkan  = !force_cpu;
            lo.cpu_threads = threads;
            if (!coh.load(stt_path, lo, &serr)) {
                std::fprintf(stderr, "Cohere load failed: %s\n", serr.c_str());
                return 1;
            }
            llama_voice::CohereAsrDecodeOptions dopts;
            dopts.language = language;
            dopts.word_timestamps = false;
            transcript = coh.transcribe(pcm, 16000, dopts).text;
        } else {
            llama_voice::MoonshineSttModel ms;
            llama_voice::MoonshineLoadOptions lo;
            lo.use_vulkan  = !force_cpu;
            lo.cpu_threads = threads;
            if (!ms.load(stt_path, lo, &serr)) {
                std::fprintf(stderr, "STT load failed: %s\n", serr.c_str());
                return 1;
            }
            transcript = ms.transcribe(pcm, 16000).text;
        }
    } else {
        const std::string wav_bytes = build_wav_bytes_16k(pcm);
        std::string herr;
        transcript = post_wav_to_server(server_url, wav_bytes, language, herr);
        if (!herr.empty()) {
            std::fprintf(stderr, "Server error: %s\n", herr.c_str());
            return 1;
        }
    }

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!transcript.empty()) {
        std::printf("%s\n", transcript.c_str());
        std::fflush(stdout);
#if !defined(_WIN32)
        if (do_copy) output_clipboard(transcript);
        if (do_type) output_autotype(transcript);
#endif
    }
    if (!quiet) {
        std::fprintf(stderr, "[dictate] %.2fs audio -> %zu chars in %.1f ms\n",
                     static_cast<double>(pcm.size()) / 16000.0, transcript.size(), ms);
    }
    return 0;
}
