#include "llama_voice/websocket.hpp"
#include "llama_voice/llm_client.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

} // namespace

int main() {
    // 1. Official RFC 6455 §1.3 handshake test vector
    {
        const std::string acc = llama_voice::ws::accept_key("dGhlIHNhbXBsZSBub25jZQ==");
        check(acc == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=", "RFC 6455 Sec-WebSocket-Accept exact match");
    }

    // 2. Base64 encode/decode round-trip for 0, 1, 2, 3, and 256 byte binary payloads
    for (size_t n : {size_t(0), size_t(1), size_t(2), size_t(3), size_t(17), size_t(256)}) {
        std::vector<uint8_t> raw(n);
        for (size_t i = 0; i < n; ++i) raw[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
        const std::string b64 = llama_voice::ws::base64_encode(raw.data(), raw.size());
        const auto dec = llama_voice::ws::base64_decode(b64);
        check(dec == raw, "base64 round-trip exact match");
    }

    // 3. Framed write + masked fragmented read + interleaved Ping->Pong test
    {
        std::vector<uint8_t> wire;
        auto append_client_frame = [&](bool fin, uint8_t op, const std::string & data, const uint8_t mask[4]) {
            wire.push_back(static_cast<uint8_t>((fin ? 0x80u : 0x00u) | (op & 0x0Fu)));
            if (data.size() < 126u) {
                wire.push_back(static_cast<uint8_t>(0x80u | data.size()));
            } else {
                wire.push_back(static_cast<uint8_t>(0x80u | 126u));
                wire.push_back(static_cast<uint8_t>((data.size() >> 8) & 0xFFu));
                wire.push_back(static_cast<uint8_t>(data.size() & 0xFFu));
            }
            for (int i = 0; i < 4; ++i) wire.push_back(mask[i]);
            for (size_t i = 0; i < data.size(); ++i) {
                wire.push_back(static_cast<uint8_t>(data[i]) ^ mask[i & 3u]);
            }
        };

        const uint8_t m1[4] = {0x37, 0xFA, 0x21, 0x3D};
        const uint8_t m2[4] = {0x12, 0x34, 0x56, 0x78};
        append_client_frame(false, 0x1, "Hello ", m1);
        append_client_frame(true,  0x9, "ping!",  m2); // interleaved Ping
        append_client_frame(true,  0x0, std::string(200, 'x'), m1); // 16-bit extended continuation

        size_t pos = 0;
        std::vector<uint8_t> sent;
        auto recv_fn = [&](uint8_t * dst, size_t n) -> bool {
            if (pos + n > wire.size()) return false;
            std::memcpy(dst, wire.data() + pos, n);
            pos += n;
            return true;
        };
        auto send_fn = [&](const void * src, size_t n) -> bool {
            const auto * p = static_cast<const uint8_t *>(src);
            sent.insert(sent.end(), p, p + n);
            return true;
        };

        llama_voice::ws::Opcode op = llama_voice::ws::Opcode::Close;
        std::string payload;
        check(llama_voice::ws::read_message(recv_fn, send_fn, op, payload), "read fragmented + ping message");
        check(op == llama_voice::ws::Opcode::Text, "opcode == Text");
        check(payload == "Hello " + std::string(200, 'x'), "reassembled payload exact match");
        // Verify Pong reply was emitted: 0x8A, 0x05, "ping!"
        check(sent.size() == 7u && sent[0] == 0x8Au && sent[1] == 0x05u &&
              std::memcmp(sent.data() + 2, "ping!", 5) == 0, "auto Pong reply sent");
    }

    // 4. LLM SSE reasoning_content extraction + streaming <think>...</think> splitter (zero spoken thought leakage!)
    {
        std::string r_out, c_out;
        const std::string sse1 = R"({"choices":[{"delta":{"reasoning_content":"check temp first"}}]})";
        check(llama_voice::detail::llm_extract_delta_reasoning(sse1, r_out) && r_out == "check temp first",
              "extract delta.reasoning_content");
        const std::string sse2 = R"({"choices":[{"delta":{"content":"It is 72 degrees."}}]})";
        check(llama_voice::detail::llm_extract_delta_content(sse2, c_out) && c_out == "It is 72 degrees.",
              "extract delta.content");

        llama_voice::detail::ThinkTagFilter tf;
        std::string spoken, thought;
        for (const char * piece : {"<thi", "nk>step 1: ", "calc</th", "ink>Hello ", "world!"}) {
            tf.feed(piece, spoken, thought);
        }
        tf.flush(spoken, thought);
        check(thought == "step 1: calc", "ThinkTagFilter isolates chunk-split <think> content");
        check(spoken == "Hello world!", "ThinkTagFilter passes only spoken answer to TTS");
    }

    if (g_fail == 0) {
        std::printf("test_websocket: ALL PASSED\n");
        return 0;
    }
    return 1;
}
