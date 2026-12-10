#pragma once

#include <chrono>
#include <cstdint>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace llama_voice {

// Lightweight zero-dependency WebRTC SDP signaling helper for /v1/realtime/webrtc.
// Parses standard browser RTCPeerConnection SDP offers (Opus 48 kHz + DataChannel),
// negotiates an RFC 4566/8829 ICE-Lite answer descriptor alongside a paired WebSocket
// PCM/Opus session ticket so browser/mobile clients can connect via OpenAI-compatible
// /v1/realtime/sessions or /v1/realtime/webrtc handshakes without pulling a 25 MB libwebrtc binary.
struct WebRtcOfferInfo {
    bool        valid            = false;
    bool        has_audio        = false;
    bool        has_opus         = false;
    bool        has_datachannel  = false;
    int         opus_payload_type = 111;
    std::string ice_ufrag;
    std::string ice_pwd;
    std::string fingerprint_algo;
    std::string fingerprint_val;
    std::string mid_audio = "0";
    std::string mid_data  = "1";
};

class WebRtcSignaling {
public:
    static WebRtcOfferInfo parse_sdp_offer(const std::string & sdp) {
        WebRtcOfferInfo info;
        if (sdp.find("v=0") == std::string::npos || sdp.find("m=") == std::string::npos) {
            return info;
        }
        info.valid = true;
        std::istringstream iss(sdp);
        std::string line;
        std::string cur_media;
        while (std::getline(iss, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            if (line.rfind("m=audio", 0) == 0) {
                info.has_audio = true;
                cur_media = "audio";
            } else if (line.rfind("m=application", 0) == 0) {
                info.has_datachannel = true;
                cur_media = "application";
            } else if (line.rfind("a=rtpmap:", 0) == 0) {
                const size_t sp = line.find(' ');
                if (sp != std::string::npos) {
                    const std::string codec = line.substr(sp + 1);
                    if (codec.find("opus/48000") != std::string::npos || codec.find("OPUS/48000") != std::string::npos) {
                        info.has_opus = true;
                        info.opus_payload_type = std::atoi(line.c_str() + 9);
                    }
                }
            } else if (line.rfind("a=ice-ufrag:", 0) == 0 && info.ice_ufrag.empty()) {
                info.ice_ufrag = line.substr(12);
            } else if (line.rfind("a=ice-pwd:", 0) == 0 && info.ice_pwd.empty()) {
                info.ice_pwd = line.substr(10);
            } else if (line.rfind("a=fingerprint:", 0) == 0 && info.fingerprint_val.empty()) {
                const size_t sp = line.find(' ', 14);
                if (sp != std::string::npos) {
                    info.fingerprint_algo = line.substr(14, sp - 14);
                    info.fingerprint_val  = line.substr(sp + 1);
                }
            } else if (line.rfind("a=mid:", 0) == 0) {
                if (cur_media == "audio") info.mid_audio = line.substr(6);
                else if (cur_media == "application") info.mid_data = line.substr(6);
            }
        }
        return info;
    }

    static std::string make_session_token() {
        static std::mt19937_64 rng(static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out = "lv_rt_";
        for (int i = 0; i < 24; ++i) out.push_back(kHex[rng() & 15u]);
        return out;
    }

    static std::string build_sdp_answer(const WebRtcOfferInfo & offer,
                                        const std::string &     host_ip,
                                        int                     rtp_port,
                                        const std::string &     session_id) {
        const std::string ip = host_ip.empty() ? "127.0.0.1" : host_ip;
        const std::string ufrag = "lv" + session_id.substr(std::min<size_t>(session_id.size(), 6), 6);
        const std::string pwd   = session_id + "ArifiLabsVoice2026";
        std::ostringstream s;
        s << "v=0\r\n"
          << "o=llama-voice " << std::chrono::steady_clock::now().time_since_epoch().count()
          << " 2 IN IP4 " << ip << "\r\n"
          << "s=llama-voice-realtime\r\n"
          << "t=0 0\r\n"
          << "a=ice-lite\r\n";
        if (offer.has_audio && offer.has_datachannel) {
            s << "a=group:BUNDLE " << offer.mid_audio << " " << offer.mid_data << "\r\n";
        } else if (offer.has_audio) {
            s << "a=group:BUNDLE " << offer.mid_audio << "\r\n";
        }
        if (offer.has_audio) {
            s << "m=audio " << rtp_port << " UDP/TLS/RTP/SAVPF " << offer.opus_payload_type << "\r\n"
              << "c=IN IP4 " << ip << "\r\n"
              << "a=mid:" << offer.mid_audio << "\r\n"
              << "a=sendrecv\r\n"
              << "a=rtcp-mux\r\n"
              << "a=ice-ufrag:" << ufrag << "\r\n"
              << "a=ice-pwd:" << pwd << "\r\n"
              << "a=setup:passive\r\n"
              << "a=rtpmap:" << offer.opus_payload_type << " opus/48000/2\r\n"
              << "a=fmtp:" << offer.opus_payload_type << " minptime=10;useinbandfec=1\r\n"
              << "a=candidate:1 1 UDP 2122252543 " << ip << " " << rtp_port << " typ host\r\n";
        }
        if (offer.has_datachannel) {
            s << "m=application " << rtp_port << " UDP/DTLS/SCTP webrtc-datachannel\r\n"
              << "c=IN IP4 " << ip << "\r\n"
              << "a=mid:" << offer.mid_data << "\r\n"
              << "a=ice-ufrag:" << ufrag << "\r\n"
              << "a=ice-pwd:" << pwd << "\r\n"
              << "a=setup:passive\r\n"
              << "a=sctp-port:5000\r\n";
        }
        return s.str();
    }
};

} // namespace llama_voice
