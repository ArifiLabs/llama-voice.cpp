#include "llama_voice/audio_codecs.hpp"
#include "llama_voice/wav_io.hpp"

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wpedantic"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#endif

#define MINIMP3_IMPLEMENTATION
#include "minimp3.h"

#define DR_FLAC_IMPLEMENTATION
#include "dr_flac.h"

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace llama_voice::io {

namespace {

std::string lower_str(const std::string & s) {
    std::string out = s;
    for (char & c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

// ============================================================================
// Extended RIFF WAV decoder (adds PCM24 & PCM32 on top of wav_io PCM16/F32)
// ============================================================================
bool decode_wav_any(std::span<const uint8_t> bytes, std::vector<float> & out, uint32_t & sample_rate) {
    if (decode_wav_bytes(bytes, out, sample_rate)) return true;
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
    // Handle WAVE_FORMAT_EXTENSIBLE (0xFFFE) or PCM 24/32-bit
    if ((fmt == 1 || fmt == 0xFFFE) && bits == 24) {
        const size_t n = data_sz / (3u * ch);
        out.resize(n);
        const uint8_t * p = bytes.data() + data_off;
        for (size_t i = 0; i < n; ++i) {
            float acc = 0.0f;
            for (uint16_t c = 0; c < ch; ++c) {
                const uint8_t * s = p + (i * ch + c) * 3u;
                int32_t v = static_cast<int32_t>(s[0]) | (static_cast<int32_t>(s[1]) << 8) | (static_cast<int32_t>(s[2]) << 16);
                if (v & 0x800000) v |= ~0xFFFFFF;
                acc += static_cast<float>(v) / 8388608.0f;
            }
            out[i] = acc / ch;
        }
        return true;
    }
    if ((fmt == 1 || fmt == 0xFFFE) && bits == 32) {
        const size_t n = data_sz / (4u * ch);
        out.resize(n);
        const int32_t * p = reinterpret_cast<const int32_t *>(bytes.data() + data_off);
        for (size_t i = 0; i < n; ++i) {
            float acc = 0.0f;
            for (uint16_t c = 0; c < ch; ++c) acc += static_cast<float>(p[i * ch + c]) / 2147483648.0f;
            out[i] = acc / ch;
        }
        return true;
    }
    return false;
}

// ============================================================================
// Pure C++20 Zero-Dependency RFC 9639 Lossless FLAC Encoder (Mono 16-bit PCM)
// ============================================================================
class BitWriter {
public:
    std::vector<uint8_t> buf;

    void write_bits(uint64_t val, int nbits) {
        while (nbits > 0) {
            const int space = 8 - bit_pos_;
            const int take  = std::min(nbits, space);
            const int shift = nbits - take;
            const uint8_t chunk = static_cast<uint8_t>((val >> shift) & ((1ULL << take) - 1ULL));
            cur_ = static_cast<uint8_t>((cur_ << take) | chunk);
            bit_pos_ += take;
            nbits    -= take;
            if (bit_pos_ == 8) {
                buf.push_back(cur_);
                cur_     = 0;
                bit_pos_ = 0;
            }
        }
    }

    void write_unary(uint32_t zeros) {
        while (zeros >= 32) {
            write_bits(0, 32);
            zeros -= 32;
        }
        if (zeros > 0) write_bits(0, static_cast<int>(zeros));
        write_bits(1, 1);
    }

    void write_utf8_u64(uint64_t v) {
        if (v < 0x80ULL) {
            write_bits(v, 8);
        } else if (v < 0x800ULL) {
            write_bits(0xC0ULL | (v >> 6), 8);
            write_bits(0x80ULL | (v & 0x3FULL), 8);
        } else if (v < 0x10000ULL) {
            write_bits(0xE0ULL | (v >> 12), 8);
            write_bits(0x80ULL | ((v >> 6) & 0x3FULL), 8);
            write_bits(0x80ULL | (v & 0x3FULL), 8);
        } else if (v < 0x200000ULL) {
            write_bits(0xF0ULL | (v >> 18), 8);
            write_bits(0x80ULL | ((v >> 12) & 0x3FULL), 8);
            write_bits(0x80ULL | ((v >> 6) & 0x3FULL), 8);
            write_bits(0x80ULL | (v & 0x3FULL), 8);
        } else if (v < 0x4000000ULL) {
            write_bits(0xF8ULL | (v >> 24), 8);
            write_bits(0x80ULL | ((v >> 18) & 0x3FULL), 8);
            write_bits(0x80ULL | ((v >> 12) & 0x3FULL), 8);
            write_bits(0x80ULL | ((v >> 6) & 0x3FULL), 8);
            write_bits(0x80ULL | (v & 0x3FULL), 8);
        } else {
            write_bits(0xFCULL | (v >> 30), 8);
            write_bits(0x80ULL | ((v >> 24) & 0x3FULL), 8);
            write_bits(0x80ULL | ((v >> 18) & 0x3FULL), 8);
            write_bits(0x80ULL | ((v >> 12) & 0x3FULL), 8);
            write_bits(0x80ULL | ((v >> 6) & 0x3FULL), 8);
            write_bits(0x80ULL | (v & 0x3FULL), 8);
        }
    }

    void align_zero() {
        if (bit_pos_ > 0) {
            cur_ = static_cast<uint8_t>(cur_ << (8 - bit_pos_));
            buf.push_back(cur_);
            cur_     = 0;
            bit_pos_ = 0;
        }
    }

private:
    uint8_t cur_     = 0;
    int     bit_pos_ = 0;
};

uint8_t flac_crc8(const uint8_t * data, size_t len) {
    uint8_t crc = 0;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 0x80u) ? static_cast<uint8_t>((crc << 1) ^ 0x07u) : static_cast<uint8_t>(crc << 1);
        }
    }
    return crc;
}

uint16_t flac_crc16(const uint8_t * data, size_t len) {
    uint16_t crc = 0;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint16_t>(data[i]) << 8;
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 0x8000u) ? static_cast<uint16_t>((crc << 1) ^ 0x8005u) : static_cast<uint16_t>(crc << 1);
        }
    }
    return crc;
}

int flac_sr_code(uint32_t sr) {
    switch (sr) {
        case 88200:  return 1;
        case 176400: return 2;
        case 192000: return 3;
        case 8000:   return 4;
        case 16000:  return 5;
        case 22050:  return 6;
        case 24000:  return 7;
        case 32000:  return 8;
        case 44100:  return 9;
        case 48000:  return 10;
        case 96000:  return 11;
        default:     return 0;
    }
}

// ============================================================================
// Pure C++20 Ogg Container Framing (CRC-32 poly 0x04C11DB7, non-reflected)
// ============================================================================
uint32_t ogg_crc32(const uint8_t * data, size_t len) {
    static std::array<uint32_t, 256> tbl = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t r = i << 24;
            for (int b = 0; b < 8; ++b) r = (r & 0x80000000u) ? ((r << 1) ^ 0x04C11DB7u) : (r << 1);
            t[i] = r;
        }
        return t;
    }();
    uint32_t crc = 0;
    for (size_t i = 0; i < len; ++i) {
        crc = (crc << 8) ^ tbl[((crc >> 24) ^ data[i]) & 0xFFu];
    }
    return crc;
}

void append_ogg_page(
    std::vector<uint8_t> &   out,
    uint8_t                  header_type,
    uint64_t                 granule_pos,
    uint32_t                 serial,
    uint32_t                 seq_no,
    std::span<const uint8_t> packet) {
    std::vector<uint8_t> segs;
    size_t rem = packet.size();
    do {
        const uint8_t s = static_cast<uint8_t>(std::min<size_t>(255, rem));
        segs.push_back(s);
        rem -= s;
        if (s == 255 && rem == 0) segs.push_back(0);
    } while (rem > 0);

    const size_t start = out.size();
    out.resize(start + 27 + segs.size() + packet.size(), 0);
    uint8_t * p = out.data() + start;
    std::memcpy(p + 0, "OggS", 4);
    p[4] = 0; // version
    p[5] = header_type;
    std::memcpy(p + 6, &granule_pos, 8);
    std::memcpy(p + 14, &serial, 4);
    std::memcpy(p + 18, &seq_no, 4);
    // CRC at offset 22..25 left 0 during computation
    p[26] = static_cast<uint8_t>(segs.size());
    std::memcpy(p + 27, segs.data(), segs.size());
    if (!packet.empty()) std::memcpy(p + 27 + segs.size(), packet.data(), packet.size());
    const uint32_t crc = ogg_crc32(p, 27 + segs.size() + packet.size());
    std::memcpy(p + 22, &crc, 4);
}

bool extract_ogg_packets(std::span<const uint8_t> bytes, std::vector<std::vector<uint8_t>> & packets) {
    packets.clear();
    size_t pos = 0;
    std::vector<uint8_t> cur;
    while (pos + 27 <= bytes.size()) {
        if (std::memcmp(bytes.data() + pos, "OggS", 4) != 0) return !packets.empty();
        const uint8_t n_segs = bytes[pos + 26];
        if (pos + 27 + n_segs > bytes.size()) return false;
        size_t data_pos = pos + 27 + n_segs;
        size_t total_body = 0;
        for (uint8_t i = 0; i < n_segs; ++i) total_body += bytes[pos + 27 + i];
        if (data_pos + total_body > bytes.size()) return false;
        size_t off = data_pos;
        for (uint8_t i = 0; i < n_segs; ++i) {
            const uint8_t sl = bytes[pos + 27 + i];
            cur.insert(cur.end(), bytes.data() + off, bytes.data() + off + sl);
            off += sl;
            if (sl < 255) {
                packets.push_back(std::move(cur));
                cur.clear();
            }
        }
        pos = data_pos + total_body;
    }
    if (!cur.empty()) packets.push_back(std::move(cur));
    return !packets.empty();
}

// ============================================================================
// Optional Runtime Dynamic Loaders (BSD-3 libopus & optional host libmp3lame)
// Zero compile-time dependency, zero LGPL linkage!
// ============================================================================
void * dyn_open(std::initializer_list<const char *> names) {
    for (const char * n : names) {
#if defined(_WIN32)
        HMODULE h = LoadLibraryA(n);
        if (h) return static_cast<void *>(h);
#else
        void * h = dlopen(n, RTLD_LAZY | RTLD_LOCAL);
        if (h) return h;
#endif
    }
    return nullptr;
}

void * dyn_sym(void * handle, const char * sym) {
    if (!handle) return nullptr;
#if defined(_WIN32)
    return reinterpret_cast<void *>(GetProcAddress(static_cast<HMODULE>(handle), sym));
#else
    return dlsym(handle, sym);
#endif
}

struct OpusApi {
    using enc_create_fn  = void * (*)(int32_t fs, int channels, int application, int * err);
    using enc_ctl_fn     = int (*)(void * st, int request, ...);
    using enc_encode_fn  = int32_t (*)(void * st, const int16_t * pcm, int frame_size, uint8_t * data, int32_t max_bytes);
    using enc_destroy_fn = void (*)(void * st);
    using dec_create_fn  = void * (*)(int32_t fs, int channels, int * err);
    using dec_decode_fn  = int (*)(void * st, const uint8_t * data, int32_t len, float * pcm, int frame_size, int decode_fec);
    using dec_destroy_fn = void (*)(void * st);

    void *         lib         = nullptr;
    enc_create_fn  enc_create  = nullptr;
    enc_ctl_fn     enc_ctl     = nullptr;
    enc_encode_fn  enc_encode  = nullptr;
    enc_destroy_fn enc_destroy = nullptr;
    dec_create_fn  dec_create  = nullptr;
    dec_decode_fn  dec_decode  = nullptr;
    dec_destroy_fn dec_destroy = nullptr;

    bool ok() const { return enc_create && enc_encode && enc_destroy && dec_create && dec_decode && dec_destroy; }
};

const OpusApi & get_opus_api() {
    static OpusApi api;
    static std::once_flag once;
    std::call_once(once, [] {
        api.lib = dyn_open({"libopus.so.0", "libopus.so", "libopus.0.dylib", "libopus.dylib", "opus.dll", "libopus-0.dll"});
        if (!api.lib) return;
        api.enc_create  = reinterpret_cast<OpusApi::enc_create_fn>(dyn_sym(api.lib, "opus_encoder_create"));
        api.enc_ctl     = reinterpret_cast<OpusApi::enc_ctl_fn>(dyn_sym(api.lib, "opus_encoder_ctl"));
        api.enc_encode  = reinterpret_cast<OpusApi::enc_encode_fn>(dyn_sym(api.lib, "opus_encode"));
        api.enc_destroy = reinterpret_cast<OpusApi::enc_destroy_fn>(dyn_sym(api.lib, "opus_encoder_destroy"));
        api.dec_create  = reinterpret_cast<OpusApi::dec_create_fn>(dyn_sym(api.lib, "opus_decoder_create"));
        api.dec_decode  = reinterpret_cast<OpusApi::dec_decode_fn>(dyn_sym(api.lib, "opus_decode_float"));
        api.dec_destroy = reinterpret_cast<OpusApi::dec_destroy_fn>(dyn_sym(api.lib, "opus_decoder_destroy"));
    });
    return api;
}

struct LameApi {
    using init_fn        = void * (*)();
    using set_int_fn     = int (*)(void *, int);
    using init_params_fn = int (*)(void *);
    using encode_fn      = int (*)(void *, const short *, const short *, int, unsigned char *, int);
    using flush_fn       = int (*)(void *, unsigned char *, int);
    using close_fn       = int (*)(void *);

    void *         lib             = nullptr;
    init_fn        init            = nullptr;
    set_int_fn     set_in_sr       = nullptr;
    set_int_fn     set_out_sr      = nullptr;
    set_int_fn     set_num_ch      = nullptr;
    set_int_fn     set_mode        = nullptr;
    set_int_fn     set_brate       = nullptr;
    set_int_fn     set_quality     = nullptr;
    init_params_fn init_params     = nullptr;
    encode_fn      encode_buffer   = nullptr;
    flush_fn       encode_flush    = nullptr;
    close_fn       close           = nullptr;

    bool ok() const {
        return init && set_in_sr && set_num_ch && set_brate && init_params && encode_buffer && encode_flush && close;
    }
};

const LameApi & get_lame_api() {
    static LameApi api;
    static std::once_flag once;
    std::call_once(once, [] {
        api.lib = dyn_open({"libmp3lame.so.0", "libmp3lame.so", "libmp3lame.0.dylib", "libmp3lame.dylib", "libmp3lame.dll", "mp3lame.dll"});
        if (!api.lib) return;
        api.init          = reinterpret_cast<LameApi::init_fn>(dyn_sym(api.lib, "lame_init"));
        api.set_in_sr     = reinterpret_cast<LameApi::set_int_fn>(dyn_sym(api.lib, "lame_set_in_samplerate"));
        api.set_out_sr    = reinterpret_cast<LameApi::set_int_fn>(dyn_sym(api.lib, "lame_set_out_samplerate"));
        api.set_num_ch    = reinterpret_cast<LameApi::set_int_fn>(dyn_sym(api.lib, "lame_set_num_channels"));
        api.set_mode      = reinterpret_cast<LameApi::set_int_fn>(dyn_sym(api.lib, "lame_set_mode"));
        api.set_brate     = reinterpret_cast<LameApi::set_int_fn>(dyn_sym(api.lib, "lame_set_brate"));
        api.set_quality   = reinterpret_cast<LameApi::set_int_fn>(dyn_sym(api.lib, "lame_set_quality"));
        api.init_params   = reinterpret_cast<LameApi::init_params_fn>(dyn_sym(api.lib, "lame_init_params"));
        api.encode_buffer = reinterpret_cast<LameApi::encode_fn>(dyn_sym(api.lib, "lame_encode_buffer"));
        api.encode_flush  = reinterpret_cast<LameApi::flush_fn>(dyn_sym(api.lib, "lame_encode_flush"));
        api.close         = reinterpret_cast<LameApi::close_fn>(dyn_sym(api.lib, "lame_close"));
    });
    return api;
}

bool decode_mp3_bytes(std::span<const uint8_t> bytes, std::vector<float> & out, uint32_t & sample_rate) {
    mp3dec_t dec;
    mp3dec_init(&dec);
    mp3dec_frame_info_t info{};
    std::array<mp3d_sample_t, MINIMP3_MAX_SAMPLES_PER_FRAME> pcm{};

    size_t off = 0;
    // Skip ID3v2 tag if present
    if (bytes.size() >= 10 && std::memcmp(bytes.data(), "ID3", 3) == 0) {
        const size_t tag_sz = ((static_cast<size_t>(bytes[6]) & 0x7Fu) << 21) |
                              ((static_cast<size_t>(bytes[7]) & 0x7Fu) << 14) |
                              ((static_cast<size_t>(bytes[8]) & 0x7Fu) << 7) |
                              (static_cast<size_t>(bytes[9]) & 0x7Fu);
        off = std::min(bytes.size(), 10u + tag_sz);
    }

    out.clear();
    sample_rate = 0;
    while (off < bytes.size()) {
        const int rem = static_cast<int>(std::min<size_t>(bytes.size() - off, static_cast<size_t>(std::numeric_limits<int>::max())));
        const int samples = mp3dec_decode_frame(&dec, bytes.data() + off, rem, pcm.data(), &info);
        if (info.frame_bytes <= 0) break;
        off += static_cast<size_t>(info.frame_bytes);
        if (samples > 0 && info.channels > 0) {
            if (sample_rate == 0) sample_rate = static_cast<uint32_t>(info.hz);
            const size_t base = out.size();
            out.resize(base + static_cast<size_t>(samples));
            for (int i = 0; i < samples; ++i) {
                float acc = 0.0f;
                for (int c = 0; c < info.channels; ++c) {
                    acc += static_cast<float>(pcm[static_cast<size_t>(i * info.channels + c)]) / 32768.0f;
                }
                out[base + static_cast<size_t>(i)] = acc / static_cast<float>(info.channels);
            }
        }
    }
    return !out.empty() && sample_rate > 0;
}

bool decode_flac_bytes(std::span<const uint8_t> bytes, std::vector<float> & out, uint32_t & sample_rate) {
    unsigned int ch = 0, sr = 0;
    drflac_uint64 total_frames = 0;
    float * decoded = drflac_open_memory_and_read_pcm_frames_f32(bytes.data(), bytes.size(), &ch, &sr, &total_frames, nullptr);
    if (!decoded || ch == 0 || sr == 0 || total_frames == 0) {
        if (decoded) drflac_free(decoded, nullptr);
        return false;
    }
    sample_rate = sr;
    out.resize(static_cast<size_t>(total_frames));
    for (drflac_uint64 i = 0; i < total_frames; ++i) {
        float acc = 0.0f;
        for (unsigned int c = 0; c < ch; ++c) acc += decoded[i * ch + c];
        out[static_cast<size_t>(i)] = acc / static_cast<float>(ch);
    }
    drflac_free(decoded, nullptr);
    return true;
}

bool decode_ogg_opus_bytes(std::span<const uint8_t> bytes, std::vector<float> & out, uint32_t & sample_rate, std::string * err) {
    const auto & opus = get_opus_api();
    if (!opus.ok()) {
        if (err) *err = "Ogg-Opus decoding requires libopus on host (libopus.so.0 / opus.dll)";
        return false;
    }
    std::vector<std::vector<uint8_t>> packets;
    if (!extract_ogg_packets(bytes, packets) || packets.size() < 2) {
        if (err) *err = "Invalid Ogg-Opus container";
        return false;
    }
    if (packets[0].size() < 19 || std::memcmp(packets[0].data(), "OpusHead", 8) != 0) {
        if (err) *err = "Ogg stream is not Opus (missing OpusHead)";
        return false;
    }
    const int ch = std::max(1, static_cast<int>(packets[0][9]));
    uint16_t pre_skip = 0;
    std::memcpy(&pre_skip, packets[0].data() + 10, 2);

    int oerr = 0;
    void * dec = opus.dec_create(48000, ch, &oerr);
    if (!dec || oerr != 0) {
        if (err) *err = "opus_decoder_create failed";
        return false;
    }
    std::vector<float> frame(static_cast<size_t>(5760 * ch));
    out.clear();
    for (size_t i = 2; i < packets.size(); ++i) {
        if (packets[i].empty()) continue;
        const int n = opus.dec_decode(dec, packets[i].data(), static_cast<int32_t>(packets[i].size()), frame.data(), 5760, 0);
        if (n > 0) {
            const size_t base = out.size();
            out.resize(base + static_cast<size_t>(n));
            for (int j = 0; j < n; ++j) {
                float acc = 0.0f;
                for (int c = 0; c < ch; ++c) acc += frame[static_cast<size_t>(j * ch + c)];
                out[base + static_cast<size_t>(j)] = acc / static_cast<float>(ch);
            }
        }
    }
    opus.dec_destroy(dec);
    if (pre_skip > 0 && pre_skip < out.size()) {
        out.erase(out.begin(), out.begin() + pre_skip);
    }
    sample_rate = 48000;
    return !out.empty();
}

} // namespace

bool has_opus_runtime() { return get_opus_api().ok(); }
bool has_mp3_encoder_runtime() { return get_lame_api().ok(); }

AudioFormat parse_audio_format(const std::string & name) {
    const std::string s = lower_str(name);
    if (s == "wav" || s == ".wav") return AudioFormat::Wav;
    if (s == "pcm" || s == ".pcm" || s == "raw") return AudioFormat::Pcm;
    if (s == "flac" || s == ".flac") return AudioFormat::Flac;
    if (s == "mp3" || s == ".mp3" || s == "mpeg") return AudioFormat::Mp3;
    if (s == "opus" || s == ".opus" || s == "ogg" || s == ".ogg") return AudioFormat::Opus;
    return AudioFormat::Unknown;
}

AudioFormat detect_audio_format(std::span<const uint8_t> bytes) {
    if (bytes.size() >= 12 && std::memcmp(bytes.data(), "RIFF", 4) == 0 && std::memcmp(bytes.data() + 8, "WAVE", 4) == 0) {
        return AudioFormat::Wav;
    }
    if (bytes.size() >= 4 && std::memcmp(bytes.data(), "fLaC", 4) == 0) {
        return AudioFormat::Flac;
    }
    if (bytes.size() >= 4 && std::memcmp(bytes.data(), "OggS", 4) == 0) {
        return AudioFormat::Opus;
    }
    if (bytes.size() >= 3 && std::memcmp(bytes.data(), "ID3", 3) == 0) {
        return AudioFormat::Mp3;
    }
    if (bytes.size() >= 2 && bytes[0] == 0xFFu && (bytes[1] & 0xE0u) == 0xE0u) {
        return AudioFormat::Mp3;
    }
    return AudioFormat::Unknown;
}

const char * audio_format_mime(AudioFormat fmt) {
    switch (fmt) {
        case AudioFormat::Wav:  return "audio/wav";
        case AudioFormat::Pcm:  return "audio/pcm";
        case AudioFormat::Flac: return "audio/flac";
        case AudioFormat::Mp3:  return "audio/mpeg";
        case AudioFormat::Opus: return "audio/opus";
        default:                return "application/octet-stream";
    }
}

bool decode_audio_bytes(
    std::span<const uint8_t> bytes,
    std::vector<float> &     out,
    uint32_t &               sample_rate,
    std::string *            err) {
    const AudioFormat fmt = detect_audio_format(bytes);
    if (fmt == AudioFormat::Wav) {
        if (decode_wav_any(bytes, out, sample_rate)) return true;
        if (err) *err = "Invalid WAV payload";
        return false;
    }
    if (fmt == AudioFormat::Flac) {
        if (decode_flac_bytes(bytes, out, sample_rate)) return true;
        if (err) *err = "Invalid FLAC payload";
        return false;
    }
    if (fmt == AudioFormat::Opus) {
        return decode_ogg_opus_bytes(bytes, out, sample_rate, err);
    }
    if (fmt == AudioFormat::Mp3) {
        if (decode_mp3_bytes(bytes, out, sample_rate)) return true;
        if (err) *err = "Invalid MP3 payload";
        return false;
    }
    // Fallback probe: try MP3 (may have leading garbage before frame sync)
    if (decode_mp3_bytes(bytes, out, sample_rate)) return true;
    if (err) *err = "Unrecognized audio format (supported: WAV, MP3, FLAC, Ogg-Opus)";
    return false;
}

bool read_audio_file(
    const std::string &  path,
    std::vector<float> & out,
    uint32_t &           sample_rate,
    std::string *        err) {
    std::FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) {
        if (err) *err = "Cannot open audio file: " + path;
        return false;
    }
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz <= 0) {
        std::fclose(f);
        if (err) *err = "Empty audio file: " + path;
        return false;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    const bool ok = std::fread(buf.data(), 1, buf.size(), f) == buf.size();
    std::fclose(f);
    if (!ok) {
        if (err) *err = "Short read on audio file: " + path;
        return false;
    }
    return decode_audio_bytes(buf, out, sample_rate, err);
}

std::vector<uint8_t> encode_flac_pcm16(std::span<const int16_t> pcm, uint32_t sample_rate) {
    constexpr uint32_t kBlockSize = 4096;
    BitWriter bw;
    bw.buf.reserve(pcm.size() + 128);

    // 1. Magic "fLaC"
    bw.write_bits('f', 8); bw.write_bits('L', 8); bw.write_bits('a', 8); bw.write_bits('C', 8);

    // 2. STREAMINFO metadata block (last_block=1, type=0, length=34)
    bw.write_bits(1, 1);
    bw.write_bits(0, 7);
    bw.write_bits(34, 24);
    bw.write_bits(kBlockSize, 16); // min block size
    bw.write_bits(kBlockSize, 16); // max block size
    bw.write_bits(0, 24);          // min frame size (unknown)
    bw.write_bits(0, 24);          // max frame size (unknown)
    bw.write_bits(sample_rate, 20);
    bw.write_bits(0, 3);           // channels - 1 = 0 (mono)
    bw.write_bits(15, 5);          // bits_per_sample - 1 = 15 (16-bit)
    bw.write_bits(static_cast<uint64_t>(pcm.size()), 36);
    for (int i = 0; i < 16; ++i) bw.write_bits(0, 8); // MD5 unset (valid per RFC 9639)

    // 3. Encode 4096-sample frames with best fixed predictor order 0..4 + Rice coding
    const int sr_code = flac_sr_code(sample_rate);
    std::vector<int32_t> res_buf[5];
    for (int o = 0; o <= 4; ++o) res_buf[o].reserve(kBlockSize);

    uint64_t frame_idx = 0;
    for (size_t off = 0; off < pcm.size(); off += kBlockSize, ++frame_idx) {
        const uint32_t n = static_cast<uint32_t>(std::min<size_t>(kBlockSize, pcm.size() - off));
        const size_t frame_start = bw.buf.size();

        // Frame header
        bw.write_bits(0x3FFE, 14); // sync code
        bw.write_bits(0, 1);       // reserved
        bw.write_bits(0, 1);       // fixed-blocksize strategy (frame number)
        const int bs_code = (n == 4096) ? 12 : 7; // 12=4096, 7=16-bit (n-1) at end of header
        bw.write_bits(static_cast<uint64_t>(bs_code), 4);
        bw.write_bits(static_cast<uint64_t>(sr_code > 0 ? sr_code : 13), 4); // 13 = 16-bit Hz at end of header
        bw.write_bits(0, 4);       // mono
        bw.write_bits(4, 3);       // 16 bits/sample
        bw.write_bits(0, 1);       // reserved
        bw.write_utf8_u64(frame_idx);
        if (bs_code == 7) bw.write_bits(n - 1, 16);
        if (sr_code == 0) bw.write_bits(sample_rate, 16);
        const uint8_t crc8 = flac_crc8(bw.buf.data() + frame_start, bw.buf.size() - frame_start);
        bw.write_bits(crc8, 8);

        // Pick best fixed predictor order (0..4) minimizing sum of |residual|
        int best_order = 0;
        uint64_t best_sum = std::numeric_limits<uint64_t>::max();
        const int max_order = std::min<int>(4, static_cast<int>(n));
        for (int ord = 0; ord <= max_order; ++ord) {
            auto & rb = res_buf[ord];
            rb.resize(n - static_cast<uint32_t>(ord));
            uint64_t sum = 0;
            for (uint32_t i = static_cast<uint32_t>(ord); i < n; ++i) {
                const int32_t s0 = pcm[off + i];
                int32_t pred = 0;
                if (ord == 1) {
                    pred = pcm[off + i - 1];
                } else if (ord == 2) {
                    pred = 2 * pcm[off + i - 1] - pcm[off + i - 2];
                } else if (ord == 3) {
                    pred = 3 * pcm[off + i - 1] - 3 * pcm[off + i - 2] + pcm[off + i - 3];
                } else if (ord == 4) {
                    pred = 4 * pcm[off + i - 1] - 6 * pcm[off + i - 2] + 4 * pcm[off + i - 3] - pcm[off + i - 4];
                }
                const int32_t r = s0 - pred;
                rb[i - static_cast<uint32_t>(ord)] = r;
                sum += static_cast<uint64_t>(r < 0 ? -r : r);
            }
            if (sum < best_sum) {
                best_sum   = sum;
                best_order = ord;
            }
        }

        const auto & residuals = res_buf[best_order];
        // Choose optimal Rice parameter k (0..14) using exact mean |r|
        uint32_t best_k = 0;
        if (!residuals.empty()) {
            const double mean = static_cast<double>(best_sum) / static_cast<double>(residuals.size());
            if (mean > 1.0) {
                best_k = static_cast<uint32_t>(std::min(14.0, std::floor(std::log2(mean * 0.693147) + 0.5)));
            }
        }

        // Subframe header: 0 (pad) | 001xxx (FIXED order) | 0 (no wasted bits)
        bw.write_bits(0, 1);
        bw.write_bits(static_cast<uint64_t>(8 + best_order), 6);
        bw.write_bits(0, 1);

        // Warmup samples (16-bit signed each)
        for (int i = 0; i < best_order; ++i) {
            bw.write_bits(static_cast<uint16_t>(pcm[off + static_cast<size_t>(i)]), 16);
        }

        // Residual coding: Rice2 (5-bit parameter, supports k up to 30, avoids 4-bit escape overflow!)
        // Check if any unary quotient would be extreme; if needed raise k so unary stays compact
        uint32_t max_u = 0;
        for (int32_t r : residuals) {
            const uint32_t u = (r >= 0) ? (static_cast<uint32_t>(r) << 1) : ((static_cast<uint32_t>(-r) << 1) - 1u);
            if (u > max_u) max_u = u;
        }
        while (best_k < 29 && (max_u >> best_k) > 256u) ++best_k;

        bw.write_bits(1, 2);      // coding method 1 = RICE2 (5-bit param)
        bw.write_bits(0, 4);      // partition order = 0 (single partition)
        bw.write_bits(best_k, 5); // Rice2 parameter
        const uint32_t mask = (best_k > 0) ? ((1u << best_k) - 1u) : 0u;
        for (int32_t r : residuals) {
            const uint32_t u = (r >= 0) ? (static_cast<uint32_t>(r) << 1) : ((static_cast<uint32_t>(-r) << 1) - 1u);
            bw.write_unary(u >> best_k);
            if (best_k > 0) bw.write_bits(u & mask, static_cast<int>(best_k));
        }

        bw.align_zero();
        const uint16_t crc16 = flac_crc16(bw.buf.data() + frame_start, bw.buf.size() - frame_start);
        bw.write_bits(crc16, 16);
    }

    return bw.buf;
}

bool encode_opus_pcm16(
    std::span<const int16_t> pcm,
    uint32_t                 sample_rate,
    std::vector<uint8_t> &   out,
    int                      bitrate_bps,
    std::string *            err) {
    const auto & opus = get_opus_api();
    if (!opus.ok()) {
        if (err) *err = "Opus encoding requires libopus on host (libopus.so.0 / opus.dll)";
        return false;
    }
    // Opus natively supports 8000, 12000, 16000, 24000, 48000 Hz!
    int32_t opus_sr = static_cast<int32_t>(sample_rate);
    std::vector<int16_t> resamp;
    std::span<const int16_t> src = pcm;
    if (opus_sr != 8000 && opus_sr != 12000 && opus_sr != 16000 && opus_sr != 24000 && opus_sr != 48000) {
        // Simple linear resample to 24000 Hz
        opus_sr = 24000;
        const size_t n_out = static_cast<size_t>(std::llround(static_cast<double>(pcm.size()) * 24000.0 / sample_rate));
        resamp.resize(n_out);
        for (size_t i = 0; i < n_out; ++i) {
            const double pos = static_cast<double>(i) * sample_rate / 24000.0;
            const size_t i0 = std::min(pcm.size() - 1, static_cast<size_t>(pos));
            const size_t i1 = std::min(pcm.size() - 1, i0 + 1);
            const double frac = pos - static_cast<double>(i0);
            resamp[i] = static_cast<int16_t>(std::lround(pcm[i0] * (1.0 - frac) + pcm[i1] * frac));
        }
        src = resamp;
    }

    int oerr = 0;
    constexpr int kOpusAppAudio = 2049;
    void * enc = opus.enc_create(opus_sr, 1, kOpusAppAudio, &oerr);
    if (!enc || oerr != 0) {
        if (err) *err = "opus_encoder_create failed";
        return false;
    }
    if (opus.enc_ctl) {
        constexpr int kOpusSetBitrate = 4002;
        opus.enc_ctl(enc, kOpusSetBitrate, bitrate_bps);
    }

    const int frame_samples = opus_sr / 50; // 20 ms frame (480 @ 24 kHz, 960 @ 48 kHz)
    const uint16_t pre_skip = 312;          // standard 6.5 ms @ 48 kHz
    const uint32_t serial   = 0x41524946u;  // "ARIF"
    uint32_t page_seq = 0;
    out.clear();

    // 1. Ogg Page 0: OpusHead (RFC 7845)
    std::array<uint8_t, 19> head{};
    std::memcpy(head.data(), "OpusHead", 8);
    head[8] = 1; // version
    head[9] = 1; // channels = mono
    std::memcpy(head.data() + 10, &pre_skip, 2);
    const uint32_t orig_sr = static_cast<uint32_t>(opus_sr);
    std::memcpy(head.data() + 12, &orig_sr, 4);
    append_ogg_page(out, 0x02, 0, serial, page_seq++, head);

    // 2. Ogg Page 1: OpusTags
    const char * vendor = "llama-voice.cpp";
    const uint32_t vlen = static_cast<uint32_t>(std::strlen(vendor));
    std::vector<uint8_t> tags(8 + 4 + vlen + 4, 0);
    std::memcpy(tags.data(), "OpusTags", 8);
    std::memcpy(tags.data() + 8, &vlen, 4);
    std::memcpy(tags.data() + 12, vendor, vlen);
    append_ogg_page(out, 0x00, 0, serial, page_seq++, tags);

    // 3. Audio packets (granule pos always in 48 kHz ticks per RFC 7845!)
    std::vector<int16_t> frame(static_cast<size_t>(frame_samples), 0);
    std::array<uint8_t, 4000> pkt{};
    uint64_t granule = pre_skip;
    const uint64_t granule_step = static_cast<uint64_t>(frame_samples) * (48000u / static_cast<uint32_t>(opus_sr));

    for (size_t off = 0; off < src.size(); off += static_cast<size_t>(frame_samples)) {
        const size_t take = std::min<size_t>(static_cast<size_t>(frame_samples), src.size() - off);
        std::fill(frame.begin(), frame.end(), int16_t{0});
        std::memcpy(frame.data(), src.data() + off, take * sizeof(int16_t));
        const int32_t nb = opus.enc_encode(enc, frame.data(), frame_samples, pkt.data(), static_cast<int32_t>(pkt.size()));
        if (nb < 0) {
            opus.enc_destroy(enc);
            if (err) *err = "opus_encode failed";
            return false;
        }
        const bool is_last = (off + static_cast<size_t>(frame_samples) >= src.size());
        granule += is_last
            ? static_cast<uint64_t>(take) * (48000u / static_cast<uint32_t>(opus_sr))
            : granule_step;
        append_ogg_page(out, is_last ? 0x04 : 0x00, granule, serial, page_seq++,
                        std::span<const uint8_t>(pkt.data(), static_cast<size_t>(nb)));
    }
    opus.enc_destroy(enc);
    return !out.empty();
}

bool encode_mp3_pcm16(
    std::span<const int16_t> pcm,
    uint32_t                 sample_rate,
    std::vector<uint8_t> &   out,
    int                      bitrate_kbps,
    std::string *            err) {
    const auto & lame = get_lame_api();
    if (!lame.ok()) {
        if (err) *err = "MP3 encoding requires libmp3lame on host (use wav, flac, or opus for zero-dep output)";
        return false;
    }
    void * gfp = lame.init();
    if (!gfp) {
        if (err) *err = "lame_init failed";
        return false;
    }
    lame.set_in_sr(gfp, static_cast<int>(sample_rate));
    if (lame.set_out_sr) lame.set_out_sr(gfp, static_cast<int>(sample_rate));
    lame.set_num_ch(gfp, 1);
    if (lame.set_mode) lame.set_mode(gfp, 3); // MONO
    lame.set_brate(gfp, bitrate_kbps);
    if (lame.set_quality) lame.set_quality(gfp, 5);
    if (lame.init_params(gfp) < 0) {
        lame.close(gfp);
        if (err) *err = "lame_init_params failed";
        return false;
    }

    const size_t max_bytes = static_cast<size_t>(1.25 * static_cast<double>(pcm.size())) + 16384;
    out.resize(max_bytes);
    const int n1 = lame.encode_buffer(gfp, pcm.data(), nullptr, static_cast<int>(pcm.size()),
                                      out.data(), static_cast<int>(out.size()));
    if (n1 < 0) {
        lame.close(gfp);
        if (err) *err = "lame_encode_buffer failed";
        return false;
    }
    const int n2 = lame.encode_flush(gfp, out.data() + n1, static_cast<int>(out.size()) - n1);
    lame.close(gfp);
    if (n2 < 0) {
        if (err) *err = "lame_encode_flush failed";
        return false;
    }
    out.resize(static_cast<size_t>(n1 + n2));
    return !out.empty();
}

bool encode_audio_pcm16(
    AudioFormat              fmt,
    std::span<const int16_t> pcm,
    uint32_t                 sample_rate,
    std::vector<uint8_t> &   out,
    std::string *            err) {
    switch (fmt) {
        case AudioFormat::Wav:
            out = encode_wav_pcm16(pcm, sample_rate);
            return true;
        case AudioFormat::Pcm: {
            out.resize(pcm.size() * sizeof(int16_t));
            if (!out.empty()) std::memcpy(out.data(), pcm.data(), out.size());
            return true;
        }
        case AudioFormat::Flac:
            out = encode_flac_pcm16(pcm, sample_rate);
            return !out.empty();
        case AudioFormat::Opus:
            return encode_opus_pcm16(pcm, sample_rate, out, 48000, err);
        case AudioFormat::Mp3:
            return encode_mp3_pcm16(pcm, sample_rate, out, 128, err);
        default:
            if (err) *err = "Unsupported audio output format";
            return false;
    }
}

bool write_audio_file(
    const std::string &      path,
    std::span<const int16_t> pcm,
    uint32_t                 sample_rate,
    AudioFormat              fmt_override,
    std::string *            err) {
    AudioFormat fmt = fmt_override;
    if (fmt == AudioFormat::Unknown) {
        const size_t dot = path.rfind('.');
        if (dot != std::string::npos) fmt = parse_audio_format(path.substr(dot));
        if (fmt == AudioFormat::Unknown) fmt = AudioFormat::Wav;
    }
    std::vector<uint8_t> bytes;
    if (!encode_audio_pcm16(fmt, pcm, sample_rate, bytes, err)) return false;
    std::FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) {
        if (err) *err = "Failed to open output audio file: " + path;
        return false;
    }
    const bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    std::fclose(f);
    if (!ok && err) *err = "Short write on output audio file: " + path;
    return ok;
}

} // namespace llama_voice::io
