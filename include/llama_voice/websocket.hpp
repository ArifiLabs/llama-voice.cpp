#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace llama_voice::ws {

// Minimal RFC 3174 SHA-1 strictly for RFC 6455 WebSocket Sec-WebSocket-Accept handshake.
inline std::array<uint8_t, 20> sha1(const uint8_t * data, size_t len) {
    uint32_t h0 = 0x67452301u;
    uint32_t h1 = 0xEFCDAB89u;
    uint32_t h2 = 0x98BADCFEu;
    uint32_t h3 = 0x10325476u;
    uint32_t h4 = 0xC3D2E1F0u;

    const uint64_t bit_len = static_cast<uint64_t>(len) * 8u;
    std::vector<uint8_t> msg(data, data + len);
    msg.push_back(0x80u);
    while ((msg.size() % 64u) != 56u) msg.push_back(0x00u);
    for (int i = 7; i >= 0; --i) {
        msg.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu));
    }

    auto rol = [](uint32_t v, unsigned s) -> uint32_t {
        return (v << s) | (v >> (32u - s));
    };

    uint32_t w[80];
    for (size_t off = 0; off < msg.size(); off += 64u) {
        for (int i = 0; i < 16; ++i) {
            const size_t b = off + static_cast<size_t>(i) * 4u;
            w[i] = (static_cast<uint32_t>(msg[b]) << 24) |
                   (static_cast<uint32_t>(msg[b + 1]) << 16) |
                   (static_cast<uint32_t>(msg[b + 2]) << 8) |
                   static_cast<uint32_t>(msg[b + 3]);
        }
        for (int i = 16; i < 80; ++i) {
            w[i] = rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
        }
        uint32_t a = h0, b = h1, c = h2, d = h3, e = h4;
        for (int i = 0; i < 80; ++i) {
            uint32_t f = 0, k = 0;
            if (i < 20)      { f = (b & c) | ((~b) & d);           k = 0x5A827999u; }
            else if (i < 40) { f = b ^ c ^ d;                      k = 0x6ED9EBA1u; }
            else if (i < 60) { f = (b & c) | (b & d) | (c & d);    k = 0x8F1BBCDCu; }
            else             { f = b ^ c ^ d;                      k = 0xCA62C1D6u; }
            const uint32_t tmp = rol(a, 5) + f + e + k + w[i];
            e = d; d = c; c = rol(b, 30); b = a; a = tmp;
        }
        h0 += a; h1 += b; h2 += c; h3 += d; h4 += e;
    }

    std::array<uint8_t, 20> out{};
    const uint32_t hs[5] = {h0, h1, h2, h3, h4};
    for (int i = 0; i < 5; ++i) {
        out[i * 4 + 0] = static_cast<uint8_t>((hs[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = static_cast<uint8_t>((hs[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = static_cast<uint8_t>((hs[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = static_cast<uint8_t>(hs[i] & 0xFFu);
    }
    return out;
}

inline std::string base64_encode(const uint8_t * data, size_t len) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2u) / 3u) * 4u);
    size_t i = 0;
    while (i + 3u <= len) {
        const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                           (static_cast<uint32_t>(data[i + 1]) << 8) |
                           static_cast<uint32_t>(data[i + 2]);
        out.push_back(kTab[(v >> 18) & 63u]);
        out.push_back(kTab[(v >> 12) & 63u]);
        out.push_back(kTab[(v >> 6) & 63u]);
        out.push_back(kTab[v & 63u]);
        i += 3u;
    }
    const size_t rem = len - i;
    if (rem == 1u) {
        const uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        out.push_back(kTab[(v >> 18) & 63u]);
        out.push_back(kTab[(v >> 12) & 63u]);
        out.push_back('=');
        out.push_back('=');
    } else if (rem == 2u) {
        const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) | (static_cast<uint32_t>(data[i + 1]) << 8);
        out.push_back(kTab[(v >> 18) & 63u]);
        out.push_back(kTab[(v >> 12) & 63u]);
        out.push_back(kTab[(v >> 6) & 63u]);
        out.push_back('=');
    }
    return out;
}

inline std::vector<uint8_t> base64_decode(std::string_view s) {
    auto val = [](unsigned char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+' || c == '-') return 62;
        if (c == '/' || c == '_') return 63;
        return -1;
    };
    std::vector<uint8_t> out;
    out.reserve((s.size() * 3u) / 4u);
    uint32_t buf = 0;
    int bits = 0;
    for (char ch : s) {
        if (ch == '=') break;
        const int v = val(static_cast<unsigned char>(ch));
        if (v < 0) continue;
        buf = (buf << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((buf >> bits) & 0xFFu));
        }
    }
    return out;
}

inline std::string accept_key(std::string_view sec_websocket_key) {
    std::string key(sec_websocket_key);
    while (!key.empty() && (key.front() == ' ' || key.front() == '\t')) key.erase(key.begin());
    while (!key.empty() && (key.back() == ' ' || key.back() == '\t' || key.back() == '\r' || key.back() == '\n')) key.pop_back();
    key += "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    const auto digest = sha1(reinterpret_cast<const uint8_t *>(key.data()), key.size());
    return base64_encode(digest.data(), digest.size());
}

enum class Opcode : uint8_t {
    Continuation = 0x0,
    Text         = 0x1,
    Binary       = 0x2,
    Close        = 0x8,
    Ping         = 0x9,
    Pong         = 0xA,
};

using RecvExactFn = std::function<bool(uint8_t *, size_t)>;
using SendAllFn   = std::function<bool(const void *, size_t)>;

inline bool write_frame(const SendAllFn & send_fn, Opcode opcode, const void * data, size_t len) {
    uint8_t hdr[10];
    size_t hlen = 0;
    hdr[0] = static_cast<uint8_t>(0x80u | (static_cast<uint8_t>(opcode) & 0x0Fu));
    if (len < 126u) {
        hdr[1] = static_cast<uint8_t>(len);
        hlen = 2u;
    } else if (len <= 0xFFFFu) {
        hdr[1] = 126u;
        hdr[2] = static_cast<uint8_t>((len >> 8) & 0xFFu);
        hdr[3] = static_cast<uint8_t>(len & 0xFFu);
        hlen = 4u;
    } else {
        hdr[1] = 127u;
        const uint64_t l64 = static_cast<uint64_t>(len);
        for (int i = 0; i < 8; ++i) {
            hdr[2 + i] = static_cast<uint8_t>((l64 >> ((7 - i) * 8)) & 0xFFu);
        }
        hlen = 10u;
    }
    if (!send_fn(hdr, hlen)) return false;
    if (len > 0u && !send_fn(data, len)) return false;
    return true;
}

inline bool write_text(const SendAllFn & send_fn, std::string_view text) {
    return write_frame(send_fn, Opcode::Text, text.data(), text.size());
}

// Reads a complete WebSocket message (reassembling fragmented data frames and auto-replying to Ping).
inline bool read_message(
    const RecvExactFn & recv_fn,
    const SendAllFn &   send_fn,
    Opcode &            out_opcode,
    std::string &       out_payload,
    size_t              max_payload = 16u * 1024u * 1024u) {
    out_payload.clear();
    bool have_first = false;
    Opcode msg_op = Opcode::Text;

    while (true) {
        uint8_t h2[2];
        if (!recv_fn(h2, 2)) return false;

        const bool    fin    = (h2[0] & 0x80u) != 0;
        const uint8_t op_raw = h2[0] & 0x0Fu;
        const bool    masked = (h2[1] & 0x80u) != 0;
        uint64_t      plen   = h2[1] & 0x7Fu;

        if (plen == 126u) {
            uint8_t ext[2];
            if (!recv_fn(ext, 2)) return false;
            plen = (static_cast<uint64_t>(ext[0]) << 8) | ext[1];
        } else if (plen == 127u) {
            uint8_t ext[8];
            if (!recv_fn(ext, 8)) return false;
            plen = 0;
            for (int i = 0; i < 8; ++i) plen = (plen << 8) | ext[i];
        }

        if (plen > max_payload || out_payload.size() + plen > max_payload) {
            return false;
        }

        uint8_t mask[4] = {0, 0, 0, 0};
        if (masked && !recv_fn(mask, 4)) return false;

        std::string frag(static_cast<size_t>(plen), '\0');
        if (plen > 0u && !recv_fn(reinterpret_cast<uint8_t *>(frag.data()), static_cast<size_t>(plen))) {
            return false;
        }
        if (masked) {
            for (size_t i = 0; i < frag.size(); ++i) {
                frag[i] = static_cast<char>(static_cast<uint8_t>(frag[i]) ^ mask[i & 3u]);
            }
        }

        // Control frames may be interleaved between fragmented data frames (RFC 6455 §5.5)
        if (op_raw == static_cast<uint8_t>(Opcode::Ping)) {
            if (!write_frame(send_fn, Opcode::Pong, frag.data(), frag.size())) return false;
            continue;
        }
        if (op_raw == static_cast<uint8_t>(Opcode::Pong)) {
            continue;
        }
        if (op_raw == static_cast<uint8_t>(Opcode::Close)) {
            out_opcode = Opcode::Close;
            out_payload = std::move(frag);
            return true;
        }

        if (!have_first) {
            msg_op     = static_cast<Opcode>(op_raw);
            have_first = true;
        }
        out_payload.append(frag);
        if (fin) {
            out_opcode = msg_op;
            return true;
        }
    }
}

} // namespace llama_voice::ws
