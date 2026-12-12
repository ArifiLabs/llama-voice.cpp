#include "llama_voice/wav_io.hpp"
#include "llama_voice/dpdfnet.hpp"
#include "llama_voice/cohere_asr.hpp"
#include "llama_voice/moonshine_stt.hpp"
#include "llama_voice/whisper_stt.hpp"
#include "llama_voice/silero_vad.hpp"
#include "llama_voice/omarchy_compat.hpp"

#include <algorithm>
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
#include <utility>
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
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

std::atomic<bool> g_stop_rec{false};

void on_signal(int) {
    g_stop_rec.store(true, std::memory_order_relaxed);
}

void print_usage(const char * argv0) {
    std::fprintf(stderr,
        "llama-voice-dictate: Local Push-to-Talk, Dictation & Full-Duplex Desktop Dialogue (pure C++20, zero Python)\n\n"
        "Usage:\n"
        "  Dictate:  %s --server http://127.0.0.1:10208 [options]\n"
        "  Dialogue: %s --dialogue --server http://127.0.0.1:10208 [--llm-url http://127.0.0.1:8080] [options]\n"
        "  Offline:  %s --stt models/cohere-transcribe-2.0-nano-q4_k.gguf [--denoise models/dpdfnet8.gguf] [options]\n\n"
        "Options:\n"
        "  --server <url>          Running llama-voice-server URL (default http://127.0.0.1:10208)\n"
        "  --api-key-file <path>   Bearer secret file (or set VOICE_API_KEY env var)\n"
        "  --stt <gguf>            Standalone local STT GGUF (Cohere 2.0 / Moonshine / Whisper; no server needed)\n"
        "  --denoise <gguf>        Optional DPDFNet GGUF for noisy mic cleanup (0 MiB VRAM)\n"
        "  --cpu                   Force CPU backend in standalone mode\n"
        "  --threads <N>           CPU threads in standalone mode (default 4)\n"
        "  --wav <path>            Use an existing WAV file instead of live mic capture\n"
        "  --out-wav <path>        Save synthesized TTS reply WAV in --dialogue mode (instead of playing audio)\n"
        "  --max-seconds <N>       Maximum capture duration per turn in seconds (default 30)\n"
        "  --silence-ms <N>        Auto-stop after N ms of trailing silence once speech starts (default 900; 0=manual)\n"
        "  --language <code>       Language code (default en)\n"
        "  --stream                Enable live never-revised AlignAtt streaming in standalone Cohere --stt mode\n"
        "  --stream-latency <mode> AlignAtt lookahead preset for --stream: low (0.32s) | balanced (0.64s) | accurate (1.28s)\n"
        "  --risk-tier <tier>      Optional confidence gate: reversible (0.85), destructive (0.92), screen (0.78)\n"
        "  --copy                  Copy transcript to system clipboard (wl-copy / xclip / pbcopy / clip)\n"
        "  --type                  Auto-type transcript into focused window (wtype / ydotool / xdotool)\n"
        "  --dialogue              Enable Super+D full-duplex voice dialogue loop (VAD + EOT + STT + LLM + TTS + barge-in)\n"
        "  --llm-url <url>         OpenAI-compatible /v1/chat/completions base URL for --dialogue replies\n"
        "  --llm-model <name>      Model name sent to --llm-url (default local)\n"
        "  --system-prompt <str>   System prompt for --dialogue assistant replies\n"
        "  --voice <name>          TTS voice name for --dialogue replies (default woman)\n"
        "  --instructions <str>    Optional TTS style instructions (e.g. for Qwen3-TTS 1.7B)\n"
        "  --vad-threshold <f>     Server VAD threshold in --dialogue mode (default 0.50)\n"
        "  --eot-threshold <f>     Server /v1/audio/turn EOT threshold in --dialogue mode (default 0.65)\n"
        "  --no-barge-in           Disable live barge-in playback interruption in --dialogue mode\n"
        "  --no-duck               Disable automatic PipeWire/PulseAudio media ducking in --dialogue mode\n"
        "  --max-turns <N>         Stop --dialogue automatically after N turns (0 = until 'stop'/'goodbye' or SIGINT)\n"
        "  --quiet                 Print transcript/replies only (no timing stderr)\n"
        "  --help                  Show this help\n\n"
        "Tip (Hyprland / Omarchy / KDE / GNOME global shortcuts):\n"
        "  Super+Alt+D Dictate:  pkill -USR1 llama-voice-dictate || llama-voice-dictate --server http://127.0.0.1:8086 --copy --type\n"
        "  Super+D Dialogue:     pkill -INT llama-voice-dictate || llama-voice-dictate --dialogue --server http://127.0.0.1:8086 --llm-url http://127.0.0.1:8080\n",
        argv0, argv0, argv0);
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

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

bool json_extract_string_after(const std::string & json, size_t start_pos, const std::string & key, std::string & out) {
    const std::string pat = "\"" + key + "\"";
    size_t pos = json.find(pat, start_pos);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) ++pos;
    if (pos >= json.size() || json[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < json.size()) {
        char c = json[pos++];
        if (c == '"') return true;
        if (c == '\\' && pos < json.size()) {
            char e = json[pos++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                default:   out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

bool json_extract_number(const std::string & json, const std::string & key, double & out) {
    const std::string pat = "\"" + key + "\"";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) ++pos;
    if (pos >= json.size()) return false;
    char * endp = nullptr;
    out = std::strtod(json.c_str() + pos, &endp);
    return endp != (json.c_str() + pos);
}

bool json_extract_bool(const std::string & json, const std::string & key, bool & out) {
    const std::string pat = "\"" + key + "\"";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) ++pos;
    if (json.compare(pos, 4, "true") == 0)  { out = true;  return true; }
    if (json.compare(pos, 5, "false") == 0) { out = false; return true; }
    return false;
}

struct HttpResp {
    int         status = 0;
    std::string headers;
    std::string body;
};

bool http_post_raw(
    const std::string & server_url,
    const std::string & path_and_query,
    const std::string & content_type,
    const std::string & payload,
    const std::string & api_key,
    const std::string & extra_headers,
    HttpResp &          resp,
    std::string &       err,
    int                 timeout_s = 60) {
    resp = {};
    std::string host, port, base_path;
    if (!parse_url(server_url, host, port, base_path)) {
        err = "Invalid URL: " + server_url;
        return false;
    }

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
        return false;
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
        DWORD tv = static_cast<DWORD>(timeout_s * 1000);
        ::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char *>(&tv), sizeof(tv));
        ::setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char *>(&tv), sizeof(tv));
#else
        if (sock < 0) continue;
        struct timeval tv{timeout_s, 0};
        ::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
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
        err = "Cannot connect to " + host + ":" + port;
        return false;
    }

    std::ostringstream req;
    req << "POST " << base_path << path_and_query << " HTTP/1.1\r\n"
        << "Host: " << host << ":" << port << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << payload.size() << "\r\n";
    if (!api_key.empty()) {
        req << "Authorization: Bearer " << api_key << "\r\n";
    }
    if (!extra_headers.empty()) {
        req << extra_headers;
    }
    req << "Connection: close\r\n\r\n";
    const std::string hdr_str = req.str();

    auto send_buf = [&](const char * data, size_t len) -> bool {
        size_t sent = 0;
        while (sent < len) {
            const auto n = ::send(sock, data + sent, static_cast<int>(len - sent), 0);
            if (n <= 0) return false;
            sent += static_cast<size_t>(n);
        }
        return true;
    };

    if (!send_buf(hdr_str.data(), hdr_str.size()) || (!payload.empty() && !send_buf(payload.data(), payload.size()))) {
        close_s(sock);
        err = "HTTP send failed";
        return false;
    }

    std::string raw;
    char buf[8192];
    for (;;) {
        const auto n = ::recv(sock, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
    }
    close_s(sock);

    const size_t he = raw.find("\r\n\r\n");
    if (he == std::string::npos) {
        err = "Malformed HTTP response";
        return false;
    }
    resp.headers = raw.substr(0, he);
    resp.body    = raw.substr(he + 4);
    const size_t sp1 = resp.headers.find(' ');
    if (sp1 != std::string::npos) {
        resp.status = std::atoi(resp.headers.c_str() + sp1 + 1);
    }
    return true;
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

std::string build_pcm16_bytes(const std::vector<float> & pcm) {
    std::string out(pcm.size() * 2u, '\0');
    int16_t * dst = reinterpret_cast<int16_t *>(out.data());
    for (size_t i = 0; i < pcm.size(); ++i) {
        const float c = std::max(-1.0f, std::min(1.0f, pcm[i]));
        dst[i] = static_cast<int16_t>(std::lrintf(c * 32767.0f));
    }
    return out;
}

struct SttServerResult {
    std::string text;
    float       avg_logprob = 0.0f;
    float       confidence  = 1.0f;
};

bool post_wav_to_server_json(
    const std::string & server_url,
    const std::string & wav_bytes,
    const std::string & lang,
    const std::string & api_key,
    const std::string & risk_tier,
    SttServerResult &   out,
    std::string &       err) {
    out = {};
    const std::string boundary = "----LlamaVoiceDictateBoundary7f3a";
    std::ostringstream body;
    body << "--" << boundary << "\r\n"
         << "Content-Disposition: form-data; name=\"file\"; filename=\"dictate.wav\"\r\n"
         << "Content-Type: audio/wav\r\n\r\n"
         << wav_bytes << "\r\n"
         << "--" << boundary << "\r\n"
         << "Content-Disposition: form-data; name=\"response_format\"\r\n\r\njson\r\n"
         << "--" << boundary << "\r\n"
         << "Content-Disposition: form-data; name=\"language\"\r\n\r\n" << lang << "\r\n";
    if (!risk_tier.empty()) {
        body << "--" << boundary << "\r\n"
             << "Content-Disposition: form-data; name=\"risk_tier\"\r\n\r\n" << risk_tier << "\r\n";
    }
    body << "--" << boundary << "--\r\n";

    HttpResp resp;
    if (!http_post_raw(server_url, "/v1/audio/transcriptions",
                       "multipart/form-data; boundary=" + boundary,
                       body.str(), api_key, "", resp, err, 60)) {
        return false;
    }
    if (resp.status != 200) {
        err = "STT HTTP " + std::to_string(resp.status) + ": " + resp.body;
        return false;
    }
    (void) json_extract_string_after(resp.body, 0, "text", out.text);
    double d = 0.0;
    if (json_extract_number(resp.body, "avg_logprob", d)) out.avg_logprob = static_cast<float>(d);
    if (json_extract_number(resp.body, "confidence", d))  out.confidence  = static_cast<float>(d);
    else out.confidence = llama_voice::confidence_from_avg_logprob(out.avg_logprob);
    out.text = llama_voice::trim_ascii_copy(out.text);
    return true;
}

bool post_vad_chunk(
    const std::string & server_url,
    const std::string & api_key,
    const std::string & session_id,
    const int16_t *     pcm16,
    size_t              n_samples,
    bool                reset,
    float &             prob_out,
    bool &              speech_out) {
    prob_out   = 0.0f;
    speech_out = false;
    std::string payload(reinterpret_cast<const char *>(pcm16), n_samples * sizeof(int16_t));
    std::string path = "/v1/audio/vad?sample_rate=16000";
    if (reset) path += "&reset=1";
    const std::string xhdr = "X-Voice-Session: " + session_id + "\r\n";
    HttpResp resp;
    std::string err;
    if (!http_post_raw(server_url, path, "application/octet-stream", payload, api_key, xhdr, resp, err, 5) ||
        resp.status != 200) {
        return false;
    }
    double p = 0.0;
    if (json_extract_number(resp.body, "speech_prob", p)) prob_out = static_cast<float>(p);
    else if (json_extract_number(resp.body, "prob", p))   prob_out = static_cast<float>(p);
    (void) json_extract_bool(resp.body, "speech", speech_out);
    return true;
}

bool post_turn_eot(
    const std::string &        server_url,
    const std::string &        api_key,
    const std::vector<float> & pcm16k,
    float &                    eot_prob_out) {
    eot_prob_out = 0.0f;
    // Send at most the trailing 8 seconds for fast EOT prediction
    const size_t max_tail = 16000u * 8u;
    const size_t off = (pcm16k.size() > max_tail) ? (pcm16k.size() - max_tail) : 0u;
    std::vector<float> tail(pcm16k.begin() + static_cast<std::ptrdiff_t>(off), pcm16k.end());
    const std::string payload = build_pcm16_bytes(tail);
    HttpResp resp;
    std::string err;
    if (!http_post_raw(server_url, "/v1/audio/turn?sample_rate=16000", "application/octet-stream",
                       payload, api_key, "", resp, err, 10) ||
        resp.status != 200) {
        return false;
    }
    double p = 0.0;
    if (json_extract_number(resp.body, "probability", p)) eot_prob_out = static_cast<float>(p);
    else if (json_extract_number(resp.body, "eot_prob", p)) eot_prob_out = static_cast<float>(p);
    else if (json_extract_number(resp.body, "end_of_turn_prob", p)) eot_prob_out = static_cast<float>(p);
    return true;
}

bool post_tts_wav(
    const std::string & server_url,
    const std::string & api_key,
    const std::string & text,
    const std::string & voice,
    const std::string & language,
    const std::string & instructions,
    std::string &       wav_out,
    std::string &       err) {
    wav_out.clear();
    std::ostringstream js;
    js << "{\"input\":\"" << json_escape(text)
       << "\",\"voice\":\"" << json_escape(voice)
       << "\",\"response_format\":\"wav\"";
    if (!language.empty())     js << ",\"language\":\"" << json_escape(language) << "\"";
    if (!instructions.empty()) js << ",\"instructions\":\"" << json_escape(instructions) << "\"";
    js << "}";
    HttpResp resp;
    if (!http_post_raw(server_url, "/v1/audio/speech", "application/json", js.str(), api_key, "", resp, err, 120)) {
        return false;
    }
    if (resp.status != 200 || resp.body.size() < 44) {
        err = "TTS HTTP " + std::to_string(resp.status) + ": " + resp.body;
        return false;
    }
    wav_out = std::move(resp.body);
    return true;
}

bool post_llm_chat(
    const std::string & llm_url,
    const std::string & model,
    const std::string & system_prompt,
    const std::vector<std::pair<std::string, std::string>> & history,
    std::string &       reply_out,
    std::string &       err) {
    reply_out.clear();
    std::ostringstream js;
    js << "{\"model\":\"" << json_escape(model.empty() ? "local" : model)
       << "\",\"stream\":false,\"max_tokens\":160,\"messages\":[";
    bool first = true;
    if (!system_prompt.empty()) {
        js << "{\"role\":\"system\",\"content\":\"" << json_escape(system_prompt) << "\"}";
        first = false;
    }
    for (const auto & [role, content] : history) {
        if (!first) js << ",";
        first = false;
        js << "{\"role\":\"" << json_escape(role) << "\",\"content\":\"" << json_escape(content) << "\"}";
    }
    js << "]}";
    HttpResp resp;
    if (!http_post_raw(llm_url, "/v1/chat/completions", "application/json", js.str(), "", "", resp, err, 60)) {
        return false;
    }
    if (resp.status != 200) {
        err = "LLM HTTP " + std::to_string(resp.status) + ": " + resp.body;
        return false;
    }
    const size_t msg_pos = resp.body.find("\"message\"");
    const size_t search_from = (msg_pos != std::string::npos) ? msg_pos : 0;
    if (!json_extract_string_after(resp.body, search_from, "content", reply_out)) {
        err = "LLM response missing content";
        return false;
    }
    reply_out = llama_voice::trim_ascii_copy(reply_out);
    return !reply_out.empty();
}

#if !defined(_WIN32)
const char * detect_mic_cmd() {
    if (std::system("command -v pw-record >/dev/null 2>&1") == 0) {
        return "pw-record --rate 16000 --channels 1 --format s16 - 2>/dev/null";
    }
    if (std::system("command -v parec >/dev/null 2>&1") == 0) {
        return "parec --rate=16000 --channels=1 --format=s16le --latency-msec=40 2>/dev/null";
    }
    if (std::system("command -v arecord >/dev/null 2>&1") == 0) {
        return "arecord -q -f S16_LE -r 16000 -c 1 -t raw - 2>/dev/null";
    }
    return nullptr;
}

const char * detect_play_bin() {
    if (std::system("command -v pw-play >/dev/null 2>&1") == 0) return "pw-play";
    if (std::system("command -v paplay >/dev/null 2>&1") == 0)  return "paplay";
    if (std::system("command -v aplay >/dev/null 2>&1") == 0)   return "aplay";
    return nullptr;
}

// RAII PipeWire/PulseAudio media ducker: gently lowers desktop sink volume during
// active voice dialogue and guarantees exact restore on normal exit or signal.
class MediaDucker {
public:
    explicit MediaDucker(bool enable) {
        if (!enable) return;
        if (std::system("command -v wpctl >/dev/null 2>&1") == 0) {
            FILE * p = ::popen("wpctl get-volume @DEFAULT_AUDIO_SINK@ 2>/dev/null", "r");
            if (p) {
                char line[128] = {};
                if (std::fgets(line, sizeof(line), p)) {
                    float v = -1.0f;
                    if (std::sscanf(line, "Volume: %f", &v) == 1 && v > 0.05f && v <= 2.0f) {
                        orig_vol_ = v;
                        use_wpctl_ = true;
                        char cmd[128];
                        std::snprintf(cmd, sizeof(cmd), "wpctl set-volume @DEFAULT_AUDIO_SINK@ %.3f >/dev/null 2>&1",
                                      std::max(0.05f, v * 0.25f));
                        if (std::system(cmd) == 0) active_ = true;
                    }
                }
                ::pclose(p);
            }
        }
    }

    ~MediaDucker() { restore(); }

    void restore() {
        if (!active_) return;
        active_ = false;
        if (use_wpctl_) {
            char cmd[128];
            std::snprintf(cmd, sizeof(cmd), "wpctl set-volume @DEFAULT_AUDIO_SINK@ %.3f >/dev/null 2>&1", orig_vol_);
            (void) std::system(cmd);
        }
    }

private:
    bool  active_    = false;
    bool  use_wpctl_ = false;
    float orig_vol_  = 1.0f;
};

bool capture_live_mic_16k(std::vector<float> & out, int max_seconds, int silence_ms, bool quiet) {
    const char * cmd = detect_mic_cmd();
    if (!cmd) {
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

// Play reply WAV via child process while listening for user barge-in via server VAD.
// Returns true if user barged in (and populates prefill_barge with the interrupting audio).
bool play_wav_with_barge_in(
    const std::string &  wav_bytes,
    FILE *               mic_pipe,
    const std::string &  server_url,
    const std::string &  api_key,
    const std::string &  session_id,
    bool                 enable_barge_in,
    float                vad_threshold,
    std::vector<float> & prefill_barge,
    bool                 quiet) {
    prefill_barge.clear();
    const char * player = detect_play_bin();
    if (!player) return false;

    const std::string tmp_wav = "/tmp/llama_voice_dialogue_" + std::to_string(static_cast<long>(::getpid())) + ".wav";
    {
        std::ofstream ofs(tmp_wav, std::ios::binary);
        if (!ofs) return false;
        ofs.write(wav_bytes.data(), static_cast<std::streamsize>(wav_bytes.size()));
    }

    pid_t pid = ::fork();
    if (pid == 0) {
        if (std::strcmp(player, "aplay") == 0) {
            ::execlp("aplay", "aplay", "-q", tmp_wav.c_str(), static_cast<char *>(nullptr));
        } else {
            ::execlp(player, player, tmp_wav.c_str(), static_cast<char *>(nullptr));
        }
        ::_exit(127);
    }
    if (pid < 0) {
        std::remove(tmp_wav.c_str());
        return false;
    }

    bool barged = false;
    int  speech_streak = 0;
    constexpr size_t kChunk = 1024; // 64 ms @ 16 kHz
    int16_t buf[kChunk];
    std::vector<float> recent;

    while (!g_stop_rec.load(std::memory_order_relaxed)) {
        int status = 0;
        const pid_t w = ::waitpid(pid, &status, WNOHANG);
        if (w == pid || w < 0) {
            pid = -1;
            break;
        }
        if (mic_pipe && enable_barge_in) {
            const size_t got = std::fread(buf, sizeof(int16_t), kChunk, mic_pipe);
            if (got == 0) break;
            float prob = 0.0f;
            bool speech = false;
            if (!post_vad_chunk(server_url, api_key, session_id, buf, got, false, prob, speech)) {
                double sum2 = 0.0;
                for (size_t i = 0; i < got; ++i) {
                    const double s = static_cast<double>(buf[i]) / 32768.0;
                    sum2 += s * s;
                }
                prob = static_cast<float>(std::sqrt(sum2 / static_cast<double>(got)));
                speech = prob >= 0.035f;
            } else {
                speech = prob >= std::max(vad_threshold, 0.58f);
            }
            if (speech) {
                ++speech_streak;
                for (size_t i = 0; i < got; ++i) recent.push_back(static_cast<float>(buf[i]) / 32768.0f);
                if (speech_streak >= 3) {
                    barged = true;
                    prefill_barge = std::move(recent);
                    if (!quiet) std::fprintf(stderr, "[dialogue] Barge-in detected -> interrupting playback\n");
                    break;
                }
            } else {
                speech_streak = 0;
                recent.clear();
            }
        } else {
            ::usleep(20000);
        }
    }

    if (pid > 0) {
        ::kill(pid, SIGTERM);
        int status = 0;
        (void) ::waitpid(pid, &status, 0);
    }
    std::remove(tmp_wav.c_str());
    return barged;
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

bool load_wav_16k(const std::string & wav_path, std::vector<float> & pcm) {
    std::ifstream wf(wav_path, std::ios::binary);
    if (!wf) return false;
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(wf)), std::istreambuf_iterator<char>());
    uint32_t sr = 16000;
    if (!llama_voice::io::decode_wav_bytes(raw, pcm, sr) || pcm.empty()) return false;
    if (sr != 16000) {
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
    }
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    std::string server_url = "http://127.0.0.1:10208";
    std::string api_key_file;
    std::string stt_path;
    std::string denoise_path;
    std::string wav_path;
    std::string out_wav_path;
    std::string language = "en";
    std::string risk_tier_str;
    bool force_cpu   = false;
    int  threads     = 4;
    int  max_sec     = 30;
    int  silence_ms  = 900;
    bool do_copy     = false;
    bool do_type     = false;
    bool quiet       = false;
    bool stream_mode = false;
    llama_voice::CohereAsrStreamLatency stream_latency = llama_voice::CohereAsrStreamLatency::Balanced;

    // L-063B Full-Duplex --dialogue mode options
    bool        dialogue_mode  = false;
    std::string llm_url;
    std::string llm_model      = "local";
    std::string system_prompt  = "You are a concise, natural spoken desktop voice assistant. Reply in one or two short sentences without markdown.";
    std::string voice          = "woman";
    std::string instructions;
    float       vad_threshold  = 0.50f;
    float       eot_threshold  = 0.65f;
    bool        enable_barge   = true;
    bool        enable_duck    = true;
    int         max_turns      = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char * fl) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", fl); std::exit(2); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
        else if (a == "--server")        server_url     = need("--server");
        else if (a == "--api-key-file")  api_key_file   = need("--api-key-file");
        else if (a == "--stt")           stt_path       = need("--stt");
        else if (a == "--denoise")       denoise_path   = need("--denoise");
        else if (a == "--wav")           wav_path       = need("--wav");
        else if (a == "--out-wav")       out_wav_path   = need("--out-wav");
        else if (a == "--language")      language       = need("--language");
        else if (a == "--stream")        stream_mode    = true;
        else if (a == "--stream-latency") {
            const std::string v = need("--stream-latency");
            if (!llama_voice::parse_cohere_stream_latency(v, stream_latency)) {
                std::fprintf(stderr, "Invalid --stream-latency '%s' (use low|balanced|accurate)\n", v.c_str());
                return 2;
            }
        }
        else if (a == "--risk-tier")     risk_tier_str  = need("--risk-tier");
        else if (a == "--threads")       threads        = std::atoi(need("--threads").c_str());
        else if (a == "--max-seconds")   max_sec        = std::atoi(need("--max-seconds").c_str());
        else if (a == "--silence-ms")    silence_ms     = std::atoi(need("--silence-ms").c_str());
        else if (a == "--cpu")           force_cpu      = true;
        else if (a == "--copy")          do_copy        = true;
        else if (a == "--type")          do_type        = true;
        else if (a == "--dialogue")      dialogue_mode  = true;
        else if (a == "--llm-url")       llm_url        = need("--llm-url");
        else if (a == "--llm-model")     llm_model      = need("--llm-model");
        else if (a == "--system-prompt") system_prompt  = need("--system-prompt");
        else if (a == "--voice")         voice          = need("--voice");
        else if (a == "--instructions" || a == "--instruct") instructions = need("--instructions");
        else if (a == "--vad-threshold") vad_threshold  = std::strtof(need("--vad-threshold").c_str(), nullptr);
        else if (a == "--eot-threshold") eot_threshold  = std::strtof(need("--eot-threshold").c_str(), nullptr);
        else if (a == "--no-barge-in")   enable_barge   = false;
        else if (a == "--no-duck")       enable_duck    = false;
        else if (a == "--max-turns")     max_turns      = std::atoi(need("--max-turns").c_str());
        else if (a == "--quiet" || a == "-q") quiet     = true;
        else { std::fprintf(stderr, "Unknown option: %s\n", a.c_str()); return 2; }
    }

    std::string api_key, key_err;
    if (!llama_voice::load_api_key_secret(api_key_file, api_key, "VOICE_API_KEY", &key_err)) {
        std::fprintf(stderr, "Error: %s\n", key_err.c_str());
        return 1;
    }

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
#if !defined(_WIN32)
    std::signal(SIGUSR1, on_signal);
#endif

    // -------------------------------------------------------------------------
    // Mode A: Full-Duplex Desktop Voice Dialogue (--dialogue, Super+D)
    // -------------------------------------------------------------------------
    if (dialogue_mode) {
        const std::string sess_id = "dictate-dlg";
        std::vector<std::pair<std::string, std::string>> history;

        // Headless single-turn WAV dialogue mode (also used for automated E2E verification)
        if (!wav_path.empty()) {
            std::vector<float> pcm;
            if (!load_wav_16k(wav_path, pcm)) {
                std::fprintf(stderr, "Failed loading WAV %s\n", wav_path.c_str());
                return 1;
            }
            // Exercise /v1/audio/vad and /v1/audio/turn endpoints just like live capture
            float vad_p = 0.0f, eot_p = 0.0f;
            bool  vad_s = false;
            std::vector<int16_t> pcm16(pcm.size());
            for (size_t i = 0; i < pcm.size(); ++i) {
                pcm16[i] = static_cast<int16_t>(std::lrintf(std::clamp(pcm[i], -1.0f, 1.0f) * 32767.0f));
            }
            const size_t probe = std::min<size_t>(pcm16.size(), 16000u);
            (void) post_vad_chunk(server_url, api_key, sess_id, pcm16.data(), probe, true, vad_p, vad_s);
            (void) post_turn_eot(server_url, api_key, pcm, eot_p);

            SttServerResult stt_res;
            std::string err;
            if (!post_wav_to_server_json(server_url, build_wav_bytes_16k(pcm), language, api_key, risk_tier_str, stt_res, err)) {
                std::fprintf(stderr, "Dialogue STT error: %s\n", err.c_str());
                return 1;
            }
            if (!quiet) {
                std::fprintf(stderr, "[dialogue] vad=%.2f eot=%.2f conf=%.3f user=\"%s\"\n",
                             vad_p, eot_p, stt_res.confidence, stt_res.text.c_str());
            }
            if (stt_res.text.empty()) return 0;

            std::string reply;
            if (llama_voice::is_dialogue_exit_phrase(stt_res.text)) {
                reply = "Goodbye.";
            } else if (!llm_url.empty()) {
                history.emplace_back("user", stt_res.text);
                if (!post_llm_chat(llm_url, llm_model, system_prompt, history, reply, err)) {
                    std::fprintf(stderr, "Dialogue LLM error: %s\n", err.c_str());
                    return 1;
                }
            } else {
                reply = "Heard: " + stt_res.text;
            }
            std::printf("User: %s\nAssistant: %s\n", stt_res.text.c_str(), reply.c_str());
            std::fflush(stdout);

            std::string wav_out;
            if (!post_tts_wav(server_url, api_key, reply, voice, language, instructions, wav_out, err)) {
                std::fprintf(stderr, "Dialogue TTS error: %s\n", err.c_str());
                return 1;
            }
            if (!out_wav_path.empty()) {
                std::ofstream ofs(out_wav_path, std::ios::binary);
                if (!ofs) {
                    std::fprintf(stderr, "Failed writing %s\n", out_wav_path.c_str());
                    return 1;
                }
                ofs.write(wav_out.data(), static_cast<std::streamsize>(wav_out.size()));
            }
            return 0;
        }

#if defined(_WIN32)
        std::fprintf(stderr, "Live mic --dialogue mode requires Linux PipeWire/PulseAudio/ALSA or --wav.\n");
        return 1;
#else
        const char * mic_cmd = detect_mic_cmd();
        if (!mic_cmd) {
            std::fprintf(stderr, "Error: no desktop mic capture tool found for --dialogue\n");
            return 1;
        }
        MediaDucker ducker(enable_duck);
        FILE * mic = ::popen(mic_cmd, "r");
        if (!mic) {
            std::fprintf(stderr, "Error starting mic capture\n");
            return 1;
        }
        if (!quiet) {
            std::fprintf(stderr, "[dialogue] Full-duplex voice session active (say 'stop' or 'goodbye', or Ctrl+C to end)\n");
        }

        constexpr size_t kChunk = 1024; // 64 ms @ 16 kHz
        int16_t chunk[kChunk];
        std::vector<float> turn_pcm;
        std::vector<float> prefill_barge;
        int turns_done = 0;

        while (!g_stop_rec.load(std::memory_order_relaxed)) {
            if (max_turns > 0 && turns_done >= max_turns) break;
            turn_pcm = std::move(prefill_barge);
            prefill_barge.clear();
            bool heard_speech = !turn_pcm.empty();
            double silent_ms = 0.0;
            bool need_vad_reset = !heard_speech;
            const size_t max_samples = static_cast<size_t>(std::max(3, max_sec)) * 16000u;

            while (!g_stop_rec.load(std::memory_order_relaxed) && turn_pcm.size() < max_samples) {
                const size_t got = std::fread(chunk, sizeof(int16_t), kChunk, mic);
                if (got == 0) { g_stop_rec.store(true); break; }
                float prob = 0.0f;
                bool  speech = false;
                if (!post_vad_chunk(server_url, api_key, sess_id, chunk, got, need_vad_reset, prob, speech)) {
                    double sum2 = 0.0;
                    for (size_t i = 0; i < got; ++i) {
                        const double s = static_cast<double>(chunk[i]) / 32768.0;
                        sum2 += s * s;
                    }
                    speech = std::sqrt(sum2 / static_cast<double>(got)) >= 0.018;
                } else {
                    speech = prob >= vad_threshold;
                }
                need_vad_reset = false;
                const double c_ms = static_cast<double>(got) * 1000.0 / 16000.0;

                if (speech) {
                    heard_speech = true;
                    silent_ms    = 0.0;
                    for (size_t i = 0; i < got; ++i) turn_pcm.push_back(static_cast<float>(chunk[i]) / 32768.0f);
                } else if (heard_speech) {
                    for (size_t i = 0; i < got; ++i) turn_pcm.push_back(static_cast<float>(chunk[i]) / 32768.0f);
                    silent_ms += c_ms;
                    if (silent_ms >= 320.0) {
                        float eot_p = 0.0f;
                        if (post_turn_eot(server_url, api_key, turn_pcm, eot_p) && eot_p >= eot_threshold) {
                            break;
                        }
                    }
                    if (silence_ms > 0 && silent_ms >= static_cast<double>(silence_ms)) break;
                }
            }
            if (g_stop_rec.load(std::memory_order_relaxed) || turn_pcm.size() < 4000u) continue;

            SttServerResult stt_res;
            std::string err;
            if (!post_wav_to_server_json(server_url, build_wav_bytes_16k(turn_pcm), language, api_key, risk_tier_str, stt_res, err)) {
                if (!quiet) std::fprintf(stderr, "[dialogue] STT error: %s\n", err.c_str());
                continue;
            }
            if (stt_res.text.empty()) continue;

            std::printf("User: %s\n", stt_res.text.c_str());
            std::fflush(stdout);
            ++turns_done;

            if (llama_voice::is_dialogue_exit_phrase(stt_res.text)) {
                if (!quiet) std::fprintf(stderr, "[dialogue] Exit phrase heard -> ending session\n");
                break;
            }

            std::string reply;
            if (!llm_url.empty()) {
                history.emplace_back("user", stt_res.text);
                while (history.size() > 24u) history.erase(history.begin());
                if (!post_llm_chat(llm_url, llm_model, system_prompt, history, reply, err)) {
                    if (!quiet) std::fprintf(stderr, "[dialogue] LLM error: %s\n", err.c_str());
                    continue;
                }
                history.emplace_back("assistant", reply);
            } else {
                reply = stt_res.text;
            }
            std::printf("Assistant: %s\n", reply.c_str());
            std::fflush(stdout);

            std::string wav_out;
            if (post_tts_wav(server_url, api_key, reply, voice, language, instructions, wav_out, err)) {
                (void) play_wav_with_barge_in(wav_out, mic, server_url, api_key, sess_id,
                                              enable_barge, vad_threshold, prefill_barge, quiet);
            } else if (!quiet) {
                std::fprintf(stderr, "[dialogue] TTS error: %s\n", err.c_str());
            }
        }

        ::pclose(mic);
        ducker.restore();
        return 0;
#endif
    }

    // -------------------------------------------------------------------------
    // Mode B1: Standalone Live AlignAtt Streaming Dictation (--stt cohere.gguf --stream)
    // -------------------------------------------------------------------------
    if (stream_mode && !stt_path.empty() && llama_voice::CohereAsrModel::is_cohere_asr_gguf(stt_path)) {
        llama_voice::CohereAsrModel coh;
        llama_voice::CohereAsrLoadOptions lo;
        lo.use_vulkan  = !force_cpu;
        lo.cpu_threads = threads;
        lo.load_align  = false;
        std::string serr;
        if (!coh.load(stt_path, lo, &serr)) {
            std::fprintf(stderr, "Cohere load failed: %s\n", serr.c_str());
            return 1;
        }
        llama_voice::CohereAsrStreamOptions sopts;
        sopts.language   = language;
        sopts.set_latency(stream_latency);
        sopts.step_s     = 0.50f;
        sopts.pad_s      = 0.32f;
        sopts.wait_steps = 2;
        llama_voice::CohereAsrStreamState sst;
        sst.reset(sopts);

        const auto t0 = std::chrono::steady_clock::now();
        double audio_s = 0.0;
        std::string transcript;
        float avg_logprob = 0.0f;
        bool printed_any = false;

        auto emit_delta = [&](const std::string & delta) {
            if (delta.empty()) return;
            std::fwrite(delta.data(), 1, delta.size(), stdout);
            std::fflush(stdout);
            printed_any = true;
        };

        if (!wav_path.empty()) {
            std::vector<float> wav_pcm;
            if (!load_wav_16k(wav_path, wav_pcm)) {
                std::fprintf(stderr, "Failed loading WAV %s\n", wav_path.c_str());
                return 1;
            }
            audio_s = static_cast<double>(wav_pcm.size()) / 16000.0;
            constexpr size_t kChunk = 1600; // 100 ms
            for (size_t off = 0; off < wav_pcm.size(); off += kChunk) {
                const size_t n = std::min(kChunk, wav_pcm.size() - off);
                auto us = coh.stream_push(sst, std::span<const float>(wav_pcm.data() + off, n), 16000);
                for (const auto & u : us) emit_delta(u.new_text);
            }
            auto fin = coh.stream_finish(sst);
            emit_delta(fin.new_text);
            if (printed_any) { std::putchar('\n'); std::fflush(stdout); }
            transcript  = std::move(fin.text);
            avg_logprob = fin.avg_logprob;
        } else {
#if !defined(_WIN32)
            const char * cmd = detect_mic_cmd();
            if (!cmd) {
                std::fprintf(stderr, "Error: no desktop mic capture tool found (or pass --wav)\n");
                return 1;
            }
            FILE * pipe = ::popen(cmd, "r");
            if (!pipe) return 1;
            if (!quiet) {
                std::fprintf(stderr, "[dictate] Live AlignAtt streaming (%s)... (stop speaking or Ctrl+C)\n",
                             llama_voice::cohere_stream_latency_name(stream_latency));
            }
            constexpr size_t kFrameSamp = 512; // 32 ms @ 16 kHz
            int16_t frame[kFrameSamp];
            float fbuf[kFrameSamp];
            const size_t max_samples = (max_sec > 0) ? (static_cast<size_t>(max_sec) * 16000u) : static_cast<size_t>(-1);
            size_t total_samp = 0;
            bool heard_speech = false;
            double silent_acc_ms = 0.0;
            while (!g_stop_rec.load(std::memory_order_relaxed) && total_samp < max_samples) {
                const size_t got = std::fread(frame, sizeof(int16_t), kFrameSamp, pipe);
                if (got == 0) break;
                double sum2 = 0.0;
                for (size_t i = 0; i < got; ++i) {
                    const float s = static_cast<float>(frame[i]) / 32768.0f;
                    fbuf[i] = s;
                    sum2 += static_cast<double>(s) * static_cast<double>(s);
                }
                total_samp += got;
                const float rms = static_cast<float>(std::sqrt(sum2 / static_cast<double>(got)));
                const double f_ms = static_cast<double>(got) * 1000.0 / 16000.0;
                if (rms >= 0.016f) {
                    heard_speech = true;
                    silent_acc_ms = 0.0;
                } else if (heard_speech && silence_ms > 0) {
                    silent_acc_ms += f_ms;
                }
                if (heard_speech) {
                    auto us = coh.stream_push(sst, std::span<const float>(fbuf, got), 16000);
                    for (const auto & u : us) emit_delta(u.new_text);
                    if (silence_ms > 0 && silent_acc_ms >= static_cast<double>(silence_ms)) break;
                }
            }
            ::pclose(pipe);
            audio_s = static_cast<double>(total_samp) / 16000.0;
            auto fin = coh.stream_finish(sst);
            emit_delta(fin.new_text);
            if (printed_any) { std::putchar('\n'); std::fflush(stdout); }
            transcript  = std::move(fin.text);
            avg_logprob = fin.avg_logprob;
#else
            std::fprintf(stderr, "Windows live mic capture requires --wav <path>.\n");
            return 1;
#endif
        }

        if (!transcript.empty()) {
#if !defined(_WIN32)
            if (do_copy) output_clipboard(transcript);
            if (do_type) output_autotype(transcript);
#endif
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!quiet) {
            std::fprintf(stderr, "[dictate-stream] %.2fs audio -> %zu chars (conf=%.3f) in %.1f ms\n",
                         audio_s, transcript.size(),
                         llama_voice::confidence_from_avg_logprob(avg_logprob), ms);
        }
        return 0;
    }

    // -------------------------------------------------------------------------
    // Mode B: Push-to-Talk & One-Shot Dictation (existing default mode)
    // -------------------------------------------------------------------------
    std::vector<float> pcm;
    if (!wav_path.empty()) {
        if (!load_wav_16k(wav_path, pcm)) {
            std::fprintf(stderr, "Failed loading WAV %s\n", wav_path.c_str());
            return 1;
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
    float avg_logprob = 0.0f;

    if (!stt_path.empty()) {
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
            auto cr = coh.transcribe(pcm, 16000, dopts);
            transcript  = std::move(cr.text);
            avg_logprob = cr.avg_logprob;
        } else if (llama_voice::WhisperSttModel::is_whisper_gguf(stt_path)) {
            llama_voice::WhisperSttModel ws;
            llama_voice::WhisperLoadOptions lo;
            lo.use_vulkan  = !force_cpu;
            lo.cpu_threads = threads;
            if (!ws.load(stt_path, lo, &serr)) {
                std::fprintf(stderr, "Whisper load failed: %s\n", serr.c_str());
                return 1;
            }
            llama_voice::WhisperTranscribeOptions wopts;
            wopts.language = language;
            auto wr = ws.transcribe(pcm, 16000, wopts);
            transcript  = std::move(wr.text);
            avg_logprob = wr.avg_logprob;
        } else {
            llama_voice::MoonshineSttModel ms;
            llama_voice::MoonshineLoadOptions lo;
            lo.use_vulkan  = !force_cpu;
            lo.cpu_threads = threads;
            if (!ms.load(stt_path, lo, &serr)) {
                std::fprintf(stderr, "STT load failed: %s\n", serr.c_str());
                return 1;
            }
            auto mr = ms.transcribe(pcm, 16000);
            transcript  = std::move(mr.text);
            avg_logprob = mr.avg_logprob;
        }
    } else {
        SttServerResult sres;
        std::string herr;
        if (!post_wav_to_server_json(server_url, build_wav_bytes_16k(pcm), language, api_key, risk_tier_str, sres, herr)) {
            std::fprintf(stderr, "Server error: %s\n", herr.c_str());
            return 1;
        }
        transcript  = std::move(sres.text);
        avg_logprob = sres.avg_logprob;
    }

    if (!risk_tier_str.empty()) {
        llama_voice::RiskTier tier = llama_voice::RiskTier::Reversible;
        if (llama_voice::parse_risk_tier(risk_tier_str, tier)) {
            const auto dec = llama_voice::evaluate_risk_gate(avg_logprob, tier);
            if (!dec.allowed) {
                if (!quiet) {
                    std::fprintf(stderr, "[dictate] Blocked by risk_tier=%s (confidence=%.3f < %.2f)\n",
                                 llama_voice::risk_tier_name(tier), dec.confidence, dec.threshold);
                }
                return 3;
            }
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
        std::fprintf(stderr, "[dictate] %.2fs audio -> %zu chars (conf=%.3f) in %.1f ms\n",
                     static_cast<double>(pcm.size()) / 16000.0, transcript.size(),
                     llama_voice::confidence_from_avg_logprob(avg_logprob), ms);
    }
    return 0;
}
