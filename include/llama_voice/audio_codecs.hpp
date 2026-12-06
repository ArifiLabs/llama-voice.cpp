#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace llama_voice::io {

enum class AudioFormat {
    Unknown,
    Wav,
    Pcm,
    Flac,
    Mp3,
    Opus,
};

// Parse format name ("wav", "pcm", "flac", "mp3", "opus", "ogg") case-insensitively.
AudioFormat parse_audio_format(const std::string & name);
AudioFormat detect_audio_format(std::span<const uint8_t> bytes);
const char * audio_format_mime(AudioFormat fmt);

// Universal decoder: WAV (PCM16/24/32/F32), MP3 (minimp3 CC0), FLAC (dr_flac MIT-0), Ogg-Opus (runtime libopus).
// Always outputs mono float32 in [-1, 1] and fills sample_rate.
bool decode_audio_bytes(
    std::span<const uint8_t> bytes,
    std::vector<float> &     out,
    uint32_t &               sample_rate,
    std::string *            err = nullptr);

bool read_audio_file(
    const std::string &  path,
    std::vector<float> & out,
    uint32_t &           sample_rate,
    std::string *        err = nullptr);

// Pure C++20 zero-dependency RFC 9639 lossless FLAC encoder (mono 16-bit PCM).
std::vector<uint8_t> encode_flac_pcm16(std::span<const int16_t> pcm, uint32_t sample_rate);

// Ogg-Opus encoder (pure C++20 Ogg muxer + optional runtime BSD-3 libopus).
bool encode_opus_pcm16(
    std::span<const int16_t> pcm,
    uint32_t                 sample_rate,
    std::vector<uint8_t> &   out,
    int                      bitrate_bps = 48000,
    std::string *            err         = nullptr);

// MP3 encoder (optional runtime libmp3lame; zero compile-time dependency).
bool encode_mp3_pcm16(
    std::span<const int16_t> pcm,
    uint32_t                 sample_rate,
    std::vector<uint8_t> &   out,
    int                      bitrate_kbps = 128,
    std::string *            err          = nullptr);

// Unified encoder for /v1/audio/speech and CLI --out.
bool encode_audio_pcm16(
    AudioFormat              fmt,
    std::span<const int16_t> pcm,
    uint32_t                 sample_rate,
    std::vector<uint8_t> &   out,
    std::string *            err = nullptr);

bool write_audio_file(
    const std::string &      path,
    std::span<const int16_t> pcm,
    uint32_t                 sample_rate,
    AudioFormat              fmt_override = AudioFormat::Unknown,
    std::string *            err          = nullptr);

bool has_opus_runtime();
bool has_mp3_encoder_runtime();

} // namespace llama_voice::io
