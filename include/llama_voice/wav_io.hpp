#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace llama_voice::io {

// Write mono 16-bit PCM WAV to a byte buffer (for HTTP / file output).
inline std::vector<uint8_t> encode_wav_pcm16(std::span<const int16_t> pcm, uint32_t sample_rate) {
    const uint32_t data_bytes = static_cast<uint32_t>(pcm.size() * sizeof(int16_t));
    const uint32_t riff_size  = 36u + data_bytes;
    const uint16_t audio_fmt  = 1; // PCM
    const uint16_t channels   = 1;
    const uint16_t bits       = 16;
    const uint32_t byte_rate  = sample_rate * channels * (bits / 8);
    const uint16_t block_aln  = channels * (bits / 8);

    std::vector<uint8_t> out(44 + data_bytes);
    auto put_u32 = [&](size_t off, uint32_t v) { std::memcpy(out.data() + off, &v, 4); };
    auto put_u16 = [&](size_t off, uint16_t v) { std::memcpy(out.data() + off, &v, 2); };

    std::memcpy(out.data() + 0, "RIFF", 4);
    put_u32(4, riff_size);
    std::memcpy(out.data() + 8, "WAVE", 4);
    std::memcpy(out.data() + 12, "fmt ", 4);
    put_u32(16, 16);
    put_u16(20, audio_fmt);
    put_u16(22, channels);
    put_u32(24, sample_rate);
    put_u32(28, byte_rate);
    put_u16(32, block_aln);
    put_u16(34, bits);
    std::memcpy(out.data() + 36, "data", 4);
    put_u32(40, data_bytes);
    if (data_bytes > 0) {
        std::memcpy(out.data() + 44, pcm.data(), data_bytes);
    }
    return out;
}

// Write mono 24-bit signed little-endian PCM WAV to a byte buffer (studio mastering export).
inline std::vector<uint8_t> encode_wav_pcm24(std::span<const float> samples, uint32_t sample_rate) {
    const uint32_t data_bytes = static_cast<uint32_t>(samples.size() * 3u);
    const uint32_t riff_size  = 36u + data_bytes;
    const uint16_t audio_fmt  = 1; // PCM
    const uint16_t channels   = 1;
    const uint16_t bits       = 24;
    const uint32_t byte_rate  = sample_rate * channels * 3u;
    const uint16_t block_aln  = static_cast<uint16_t>(channels * 3u);

    std::vector<uint8_t> out(44u + data_bytes);
    auto put_u32 = [&](size_t off, uint32_t v) { std::memcpy(out.data() + off, &v, 4); };
    auto put_u16 = [&](size_t off, uint16_t v) { std::memcpy(out.data() + off, &v, 2); };

    std::memcpy(out.data() + 0, "RIFF", 4);
    put_u32(4, riff_size);
    std::memcpy(out.data() + 8, "WAVE", 4);
    std::memcpy(out.data() + 12, "fmt ", 4);
    put_u32(16, 16);
    put_u16(20, audio_fmt);
    put_u16(22, channels);
    put_u32(24, sample_rate);
    put_u32(28, byte_rate);
    put_u16(32, block_aln);
    put_u16(34, bits);
    std::memcpy(out.data() + 36, "data", 4);
    put_u32(40, data_bytes);

    uint8_t * dst = out.data() + 44;
    for (size_t i = 0; i < samples.size(); ++i) {
        const double clamped = std::clamp(static_cast<double>(samples[i]), -1.0, 1.0);
        int32_t q = static_cast<int32_t>(std::llround(clamped * 8388607.0));
        q = std::clamp(q, -8388608, 8388607);
        dst[i * 3 + 0] = static_cast<uint8_t>(q & 0xFF);
        dst[i * 3 + 1] = static_cast<uint8_t>((q >> 8) & 0xFF);
        dst[i * 3 + 2] = static_cast<uint8_t>((q >> 16) & 0xFF);
    }
    return out;
}

// Write mono 32-bit IEEE float WAV to a byte buffer (full FP32 mastering export).
inline std::vector<uint8_t> encode_wav_f32(std::span<const float> samples, uint32_t sample_rate) {
    const uint32_t data_bytes = static_cast<uint32_t>(samples.size() * sizeof(float));
    const uint32_t riff_size  = 36u + data_bytes;
    const uint16_t audio_fmt  = 3; // IEEE float
    const uint16_t channels   = 1;
    const uint16_t bits       = 32;
    const uint32_t byte_rate  = sample_rate * channels * 4u;
    const uint16_t block_aln  = static_cast<uint16_t>(channels * 4u);

    std::vector<uint8_t> out(44u + data_bytes);
    auto put_u32 = [&](size_t off, uint32_t v) { std::memcpy(out.data() + off, &v, 4); };
    auto put_u16 = [&](size_t off, uint16_t v) { std::memcpy(out.data() + off, &v, 2); };

    std::memcpy(out.data() + 0, "RIFF", 4);
    put_u32(4, riff_size);
    std::memcpy(out.data() + 8, "WAVE", 4);
    std::memcpy(out.data() + 12, "fmt ", 4);
    put_u32(16, 16);
    put_u16(20, audio_fmt);
    put_u16(22, channels);
    put_u32(24, sample_rate);
    put_u32(28, byte_rate);
    put_u16(32, block_aln);
    put_u16(34, bits);
    std::memcpy(out.data() + 36, "data", 4);
    put_u32(40, data_bytes);
    if (data_bytes > 0) {
        std::memcpy(out.data() + 44, samples.data(), data_bytes);
    }
    return out;
}

inline bool write_wav_pcm24(const std::string & path, std::span<const float> samples, uint32_t sample_rate) {
    auto bytes = encode_wav_pcm24(samples, sample_rate);
    std::FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    std::fclose(f);
    return ok;
}

// Parse high-bit-depth WAV subtype ("pcm24"/"wav24" -> 24, "f32"/"wav32"/"wav_f32" -> 32, else 16).
inline int parse_wav_bit_depth(const std::string & fmt) {
    std::string lo;
    lo.reserve(fmt.size());
    for (unsigned char c : fmt) lo.push_back(static_cast<char>(std::tolower(c)));
    if (lo == "wav24" || lo == "wav_24" || lo == "pcm24" || lo == "wav_pcm24" || lo == "24") return 24;
    if (lo == "wav32" || lo == "wav_32" || lo == "wav_f32" || lo == "f32" || lo == "float32" || lo == "32") return 32;
    return 16;
}

// Write mono 32-bit IEEE float WAV to a file (exact FP32 parity testing).
inline bool write_wav_f32(const std::string & path, std::span<const float> samples, uint32_t sample_rate) {
    const uint32_t data_bytes = static_cast<uint32_t>(samples.size() * sizeof(float));
    const uint32_t riff_size  = 36u + data_bytes;
    const uint16_t audio_fmt  = 3; // IEEE float
    const uint16_t channels   = 1;
    const uint16_t bits       = 32;
    const uint32_t byte_rate  = sample_rate * channels * (bits / 8);
    const uint16_t block_aln  = channels * (bits / 8);

    std::FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) {
        return false;
    }
    uint8_t hdr[44];
    auto put_u32 = [&](size_t off, uint32_t v) { std::memcpy(hdr + off, &v, 4); };
    auto put_u16 = [&](size_t off, uint16_t v) { std::memcpy(hdr + off, &v, 2); };
    std::memcpy(hdr + 0, "RIFF", 4);
    put_u32(4, riff_size);
    std::memcpy(hdr + 8, "WAVE", 4);
    std::memcpy(hdr + 12, "fmt ", 4);
    put_u32(16, 16);
    put_u16(20, audio_fmt);
    put_u16(22, channels);
    put_u32(24, sample_rate);
    put_u32(28, byte_rate);
    put_u16(32, block_aln);
    put_u16(34, bits);
    std::memcpy(hdr + 36, "data", 4);
    put_u32(40, data_bytes);

    bool ok = std::fwrite(hdr, 1, 44, f) == 44;
    if (ok && data_bytes > 0) {
        ok = std::fwrite(samples.data(), sizeof(float), samples.size(), f) == samples.size();
    }
    std::fclose(f);
    return ok;
}

inline bool write_wav_pcm16(const std::string & path, std::span<const int16_t> pcm, uint32_t sample_rate) {
    auto bytes = encode_wav_pcm16(pcm, sample_rate);
    std::FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) {
        return false;
    }
    const bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    std::fclose(f);
    return ok;
}

// Write stereo 16-bit PCM WAV (planar L/R float32 [-1, 1] -> interleaved stereo).
inline std::vector<uint8_t> encode_wav_stereo_pcm16(
    std::span<const float> left, std::span<const float> right, uint32_t sample_rate) {
    const size_t n = std::min(left.size(), right.size());
    const uint32_t data_bytes = static_cast<uint32_t>(n * 4u);
    const uint32_t riff_size  = 36u + data_bytes;
    const uint16_t audio_fmt  = 1;
    const uint16_t channels   = 2;
    const uint16_t bits       = 16;
    const uint32_t byte_rate  = sample_rate * channels * 2u;
    const uint16_t block_aln  = channels * 2u;

    std::vector<uint8_t> out(44u + data_bytes);
    auto put_u32 = [&](size_t off, uint32_t v) { std::memcpy(out.data() + off, &v, 4); };
    auto put_u16 = [&](size_t off, uint16_t v) { std::memcpy(out.data() + off, &v, 2); };
    std::memcpy(out.data() + 0, "RIFF", 4);
    put_u32(4, riff_size);
    std::memcpy(out.data() + 8, "WAVE", 4);
    std::memcpy(out.data() + 12, "fmt ", 4);
    put_u32(16, 16);
    put_u16(20, audio_fmt);
    put_u16(22, channels);
    put_u32(24, sample_rate);
    put_u32(28, byte_rate);
    put_u16(32, block_aln);
    put_u16(34, bits);
    std::memcpy(out.data() + 36, "data", 4);
    put_u32(40, data_bytes);

    int16_t * dst = reinterpret_cast<int16_t *>(out.data() + 44);
    for (size_t i = 0; i < n; ++i) {
        dst[i * 2 + 0] = static_cast<int16_t>(std::lrintf(std::clamp(left[i],  -1.0f, 1.0f) * 32767.0f));
        dst[i * 2 + 1] = static_cast<int16_t>(std::lrintf(std::clamp(right[i], -1.0f, 1.0f) * 32767.0f));
    }
    return out;
}

// Write stereo 24-bit signed little-endian PCM WAV (planar L/R float32 [-1, 1] -> interleaved stereo).
inline std::vector<uint8_t> encode_wav_stereo_pcm24(
    std::span<const float> left, std::span<const float> right, uint32_t sample_rate) {
    const size_t n = std::min(left.size(), right.size());
    const uint32_t data_bytes = static_cast<uint32_t>(n * 6u);
    const uint32_t riff_size  = 36u + data_bytes;
    const uint16_t audio_fmt  = 1;
    const uint16_t channels   = 2;
    const uint16_t bits       = 24;
    const uint32_t byte_rate  = sample_rate * channels * 3u;
    const uint16_t block_aln  = channels * 3u;

    std::vector<uint8_t> out(44u + data_bytes);
    auto put_u32 = [&](size_t off, uint32_t v) { std::memcpy(out.data() + off, &v, 4); };
    auto put_u16 = [&](size_t off, uint16_t v) { std::memcpy(out.data() + off, &v, 2); };
    std::memcpy(out.data() + 0, "RIFF", 4);
    put_u32(4, riff_size);
    std::memcpy(out.data() + 8, "WAVE", 4);
    std::memcpy(out.data() + 12, "fmt ", 4);
    put_u32(16, 16);
    put_u16(20, audio_fmt);
    put_u16(22, channels);
    put_u32(24, sample_rate);
    put_u32(28, byte_rate);
    put_u16(32, block_aln);
    put_u16(34, bits);
    std::memcpy(out.data() + 36, "data", 4);
    put_u32(40, data_bytes);

    uint8_t * dst = out.data() + 44;
    auto put24 = [&](size_t byte_off, float s) {
        const double cl = std::clamp(static_cast<double>(s), -1.0, 1.0);
        int32_t q = std::clamp(static_cast<int32_t>(std::llround(cl * 8388607.0)), -8388608, 8388607);
        dst[byte_off + 0] = static_cast<uint8_t>(q & 0xFF);
        dst[byte_off + 1] = static_cast<uint8_t>((q >> 8) & 0xFF);
        dst[byte_off + 2] = static_cast<uint8_t>((q >> 16) & 0xFF);
    };
    for (size_t i = 0; i < n; ++i) {
        put24(i * 6u + 0u, left[i]);
        put24(i * 6u + 3u, right[i]);
    }
    return out;
}

// Write stereo 32-bit IEEE float WAV (planar L/R -> interleaved stereo).
inline std::vector<uint8_t> encode_wav_stereo_f32(
    std::span<const float> left, std::span<const float> right, uint32_t sample_rate) {
    const size_t n = std::min(left.size(), right.size());
    const uint32_t data_bytes = static_cast<uint32_t>(n * 8u);
    const uint32_t riff_size  = 36u + data_bytes;
    const uint16_t audio_fmt  = 3;
    const uint16_t channels   = 2;
    const uint16_t bits       = 32;
    const uint32_t byte_rate  = sample_rate * channels * 4u;
    const uint16_t block_aln  = channels * 4u;

    std::vector<uint8_t> out(44u + data_bytes);
    auto put_u32 = [&](size_t off, uint32_t v) { std::memcpy(out.data() + off, &v, 4); };
    auto put_u16 = [&](size_t off, uint16_t v) { std::memcpy(out.data() + off, &v, 2); };
    std::memcpy(out.data() + 0, "RIFF", 4);
    put_u32(4, riff_size);
    std::memcpy(out.data() + 8, "WAVE", 4);
    std::memcpy(out.data() + 12, "fmt ", 4);
    put_u32(16, 16);
    put_u16(20, audio_fmt);
    put_u16(22, channels);
    put_u32(24, sample_rate);
    put_u32(28, byte_rate);
    put_u16(32, block_aln);
    put_u16(34, bits);
    std::memcpy(out.data() + 36, "data", 4);
    put_u32(40, data_bytes);

    float * dst = reinterpret_cast<float *>(out.data() + 44);
    for (size_t i = 0; i < n; ++i) {
        dst[i * 2 + 0] = left[i];
        dst[i * 2 + 1] = right[i];
    }
    return out;
}

inline bool write_wav_stereo(
    const std::string & path, std::span<const float> left, std::span<const float> right,
    uint32_t sample_rate, int bits = 16) {
    std::vector<uint8_t> bytes = (bits == 24)
        ? encode_wav_stereo_pcm24(left, right, sample_rate)
        : (bits == 32 ? encode_wav_stereo_f32(left, right, sample_rate)
                      : encode_wav_stereo_pcm16(left, right, sample_rate));
    std::FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    std::fclose(f);
    return ok;
}

// Decode RIFF WAV preserving stereo channels (if mono, left == right and out_channels == 1).
inline bool decode_wav_stereo_bytes(
    std::span<const uint8_t> bytes,
    std::vector<float> & left,
    std::vector<float> & right,
    uint32_t & sample_rate,
    int & out_channels) {
    if (bytes.size() < 44 || std::memcmp(bytes.data(), "RIFF", 4) != 0 ||
        std::memcmp(bytes.data() + 8, "WAVE", 4) != 0) {
        return false;
    }
    uint16_t fmt = 0, ch = 0, bits = 0;
    sample_rate = 0;
    size_t data_off = 0, data_sz = 0;
    size_t pos = 12;
    while (pos + 8 <= bytes.size()) {
        uint32_t csz = 0;
        std::memcpy(&csz, bytes.data() + pos + 4, 4);
        const size_t payload_off = pos + 8;
        if (payload_off + csz > bytes.size()) break;
        if (std::memcmp(bytes.data() + pos, "fmt ", 4) == 0 && csz >= 16) {
            std::memcpy(&fmt, bytes.data() + payload_off + 0, 2);
            std::memcpy(&ch, bytes.data() + payload_off + 2, 2);
            std::memcpy(&sample_rate, bytes.data() + payload_off + 4, 4);
            std::memcpy(&bits, bytes.data() + payload_off + 14, 2);
        } else if (std::memcmp(bytes.data() + pos, "data", 4) == 0) {
            data_off = payload_off;
            data_sz  = csz;
        }
        pos = payload_off + csz + (csz & 1u);
    }
    if (data_sz == 0 || sample_rate == 0 || ch == 0) return false;
    out_channels = (ch >= 2) ? 2 : 1;
    if (fmt == 1 && bits == 16) {
        const size_t n = data_sz / (2u * ch);
        left.resize(n);
        right.resize(n);
        const int16_t * p = reinterpret_cast<const int16_t *>(bytes.data() + data_off);
        for (size_t i = 0; i < n; ++i) {
            left[i]  = static_cast<float>(p[i * ch + 0]) / 32768.0f;
            right[i] = static_cast<float>(p[i * ch + (ch >= 2 ? 1 : 0)]) / 32768.0f;
        }
        return true;
    }
    if (fmt == 1 && bits == 24) {
        const size_t n = data_sz / (3u * ch);
        left.resize(n);
        right.resize(n);
        const uint8_t * p = bytes.data() + data_off;
        auto read24 = [&](size_t off) -> float {
            int32_t v = static_cast<int32_t>(p[off]) |
                        (static_cast<int32_t>(p[off + 1]) << 8) |
                        (static_cast<int32_t>(p[off + 2]) << 16);
            if (v & 0x800000) v |= ~0xFFFFFF;
            return static_cast<float>(v) / 8388608.0f;
        };
        for (size_t i = 0; i < n; ++i) {
            left[i]  = read24((i * ch + 0) * 3u);
            right[i] = read24((i * ch + (ch >= 2 ? 1 : 0)) * 3u);
        }
        return true;
    }
    if (fmt == 3 && bits == 32) {
        const size_t n = data_sz / (4u * ch);
        left.resize(n);
        right.resize(n);
        const float * p = reinterpret_cast<const float *>(bytes.data() + data_off);
        for (size_t i = 0; i < n; ++i) {
            left[i]  = p[i * ch + 0];
            right[i] = p[i * ch + (ch >= 2 ? 1 : 0)];
        }
        return true;
    }
    return false;
}

inline bool read_wav_stereo_file(
    const std::string & path,
    std::vector<float> & left,
    std::vector<float> & right,
    uint32_t & sample_rate,
    int & out_channels) {
    std::FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz <= 0) { std::fclose(f); return false; }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    const bool ok = std::fread(buf.data(), 1, buf.size(), f) == buf.size();
    std::fclose(f);
    return ok && decode_wav_stereo_bytes(buf, left, right, sample_rate, out_channels);
}

// Decode mono/stereo RIFF WAV (PCM16 or IEEE float32) from memory buffer into mono float32 [-1, 1].
inline bool decode_wav_bytes(std::span<const uint8_t> bytes, std::vector<float> & out, uint32_t & sample_rate) {
    if (bytes.size() < 44 || std::memcmp(bytes.data(), "RIFF", 4) != 0 ||
        std::memcmp(bytes.data() + 8, "WAVE", 4) != 0) {
        return false;
    }
    uint16_t fmt = 0, ch = 0, bits = 0;
    sample_rate = 0;
    size_t data_off = 0, data_sz = 0;
    size_t pos = 12;
    while (pos + 8 <= bytes.size()) {
        uint32_t csz = 0;
        std::memcpy(&csz, bytes.data() + pos + 4, 4);
        const size_t payload_off = pos + 8;
        if (payload_off + csz > bytes.size()) break;
        if (std::memcmp(bytes.data() + pos, "fmt ", 4) == 0 && csz >= 16) {
            std::memcpy(&fmt, bytes.data() + payload_off + 0, 2);
            std::memcpy(&ch, bytes.data() + payload_off + 2, 2);
            std::memcpy(&sample_rate, bytes.data() + payload_off + 4, 4);
            std::memcpy(&bits, bytes.data() + payload_off + 14, 2);
        } else if (std::memcmp(bytes.data() + pos, "data", 4) == 0) {
            data_off = payload_off;
            data_sz  = csz;
        }
        pos = payload_off + csz + (csz & 1u);
    }
    if (data_sz == 0 || sample_rate == 0 || ch == 0) return false;
    if (fmt == 1 && bits == 16) {
        const size_t n = data_sz / (2u * ch);
        out.resize(n);
        const int16_t * p = reinterpret_cast<const int16_t *>(bytes.data() + data_off);
        for (size_t i = 0; i < n; ++i) {
            float acc = 0.0f;
            for (uint16_t c = 0; c < ch; ++c) acc += static_cast<float>(p[i * ch + c]) / 32768.0f;
            out[i] = acc / ch;
        }
        return true;
    }
    if (fmt == 1 && bits == 24) {
        const size_t n = data_sz / (3u * ch);
        out.resize(n);
        const uint8_t * p = bytes.data() + data_off;
        for (size_t i = 0; i < n; ++i) {
            float acc = 0.0f;
            for (uint16_t c = 0; c < ch; ++c) {
                const size_t off = (i * ch + c) * 3u;
                int32_t v = static_cast<int32_t>(p[off]) |
                            (static_cast<int32_t>(p[off + 1]) << 8) |
                            (static_cast<int32_t>(p[off + 2]) << 16);
                if (v & 0x800000) v |= ~0xFFFFFF;
                acc += static_cast<float>(v) / 8388608.0f;
            }
            out[i] = acc / ch;
        }
        return true;
    }
    if (fmt == 3 && bits == 32) {
        const size_t n = data_sz / (4u * ch);
        out.resize(n);
        const float * p = reinterpret_cast<const float *>(bytes.data() + data_off);
        for (size_t i = 0; i < n; ++i) {
            float acc = 0.0f;
            for (uint16_t c = 0; c < ch; ++c) acc += p[i * ch + c];
            out[i] = acc / ch;
        }
        return true;
    }
    return false;
}

inline bool read_wav_file(const std::string & path, std::vector<float> & out, uint32_t & sample_rate) {
    std::FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz <= 0) { std::fclose(f); return false; }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    const bool ok = std::fread(buf.data(), 1, buf.size(), f) == buf.size();
    std::fclose(f);
    return ok && decode_wav_bytes(buf, out, sample_rate);
}

// Match Reverb-TTS trim_silence(): 10 ms windows under -50 dBFS, drop <= 120 ms isolated edge bursts, keep 0.1 s margin.
inline std::vector<float> trim_silence(std::span<const float> audio, uint32_t sample_rate, float keep_s = 0.1f, float silence_db = -50.0f) {
    const size_t window = sample_rate / 100;
    if (window == 0 || audio.size() < window) {
        return std::vector<float>(audio.begin(), audio.end());
    }
    const size_t count = audio.size() / window;
    std::vector<size_t> loud;
    loud.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        double sq = 0.0;
        const size_t base = i * window;
        for (size_t j = 0; j < window; ++j) {
            const double v = static_cast<double>(audio[base + j]);
            sq += v * v;
        }
        const double rms = std::sqrt(sq / static_cast<double>(window));
        const double db  = 20.0 * std::log10(rms + 1e-10);
        if (db >= static_cast<double>(silence_db)) {
            loud.push_back(i);
        }
    }
    if (loud.empty()) {
        return std::vector<float>(audio.begin(), audio.end());
    }

    // Group loud windows separated by > 200 ms (> 20 windows)
    std::vector<std::pair<size_t, size_t>> groups;
    size_t g_start = 0;
    for (size_t i = 1; i < loud.size(); ++i) {
        if (loud[i] - loud[i - 1] > 20) {
            groups.push_back({g_start, i});
            g_start = i;
        }
    }
    groups.push_back({g_start, loud.size()});

    size_t first_g = 0;
    size_t last_g  = groups.size() - 1;
    if (last_g > first_g && (groups[first_g].second - groups[first_g].first) <= 12) {
        ++first_g;
    }
    if (last_g > first_g && (groups[last_g].second - groups[last_g].first) <= 12) {
        --last_g;
    }

    const size_t margin = static_cast<size_t>(std::lround(keep_s * 100.0f));
    const size_t w_beg  = loud[groups[first_g].first];
    const size_t w_end  = loud[groups[last_g].second - 1] + 1;
    const size_t s_beg  = (w_beg > margin ? w_beg - margin : 0) * window;
    const size_t s_end  = std::min(w_end + margin, count) * window;
    return std::vector<float>(audio.begin() + static_cast<ptrdiff_t>(s_beg),
                              audio.begin() + static_cast<ptrdiff_t>(s_end));
}

} // namespace llama_voice::io
