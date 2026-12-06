#include "llama_voice/audio_codecs.hpp"
#include "llama_voice/wav_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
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

double pearson_r(const std::vector<float> & a, const std::vector<float> & b) {
    const size_t n = std::min(a.size(), b.size());
    if (n == 0) return 0.0;
    double ma = 0.0, mb = 0.0;
    for (size_t i = 0; i < n; ++i) { ma += a[i]; mb += b[i]; }
    ma /= n; mb /= n;
    double num = 0.0, da = 0.0, db = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double xa = a[i] - ma;
        const double xb = b[i] - mb;
        num += xa * xb;
        da  += xa * xa;
        db  += xb * xb;
    }
    return (da > 0.0 && db > 0.0) ? (num / std::sqrt(da * db)) : 0.0;
}

} // namespace

int main() {
    constexpr uint32_t kSr = 24000;
    constexpr size_t   kN  = 24000; // 1.0 s multi-tone speech-like signal
    std::vector<int16_t> pcm(kN);
    std::vector<float>   ref(kN);
    for (size_t i = 0; i < kN; ++i) {
        const double t = static_cast<double>(i) / kSr;
        const double env = 0.5 - 0.5 * std::cos(2.0 * 3.141592653589793 * t);
        const double s = env * (0.45 * std::sin(2.0 * 3.141592653589793 * 220.0 * t) +
                                0.25 * std::sin(2.0 * 3.141592653589793 * 660.0 * t) +
                                0.15 * std::sin(2.0 * 3.141592653589793 * 1320.0 * t));
        const int16_t v = static_cast<int16_t>(std::lround(s * 32000.0));
        pcm[i] = v;
        ref[i] = static_cast<float>(v) / 32768.0f;
    }

    // 1. WAV round-trip
    {
        std::vector<uint8_t> bytes;
        std::string err;
        check(llama_voice::io::encode_audio_pcm16(llama_voice::io::AudioFormat::Wav, pcm, kSr, bytes, &err), "WAV encode");
        std::vector<float> dec;
        uint32_t dsr = 0;
        check(llama_voice::io::decode_audio_bytes(bytes, dec, dsr, &err), "WAV decode");
        check(dsr == kSr && dec.size() == kN, "WAV sample rate & length");
        check(pearson_r(ref, dec) > 0.999999, "WAV exact parity");
    }

    // 2. Pure C++20 FLAC encoder -> dr_flac decoder (BIT-EXACT lossless!)
    {
        std::vector<uint8_t> flac_bytes;
        std::string err;
        check(llama_voice::io::encode_audio_pcm16(llama_voice::io::AudioFormat::Flac, pcm, kSr, flac_bytes, &err), "FLAC encode");
        std::vector<float> dec;
        uint32_t dsr = 0;
        check(llama_voice::io::decode_audio_bytes(flac_bytes, dec, dsr, &err), "FLAC decode");
        check(dsr == kSr && dec.size() == kN, "FLAC sample rate & length exact");
        float max_err = 0.0f;
        for (size_t i = 0; i < std::min(ref.size(), dec.size()); ++i) {
            max_err = std::max(max_err, std::fabs(ref[i] - dec[i]));
        }
        const double ratio = static_cast<double>(pcm.size() * 2) / static_cast<double>(flac_bytes.size());
        std::printf("[test_audio_codecs] FLAC: %zu B -> %zu B (%.2fx lossless compression, max_err=%.2e)\n",
                    pcm.size() * 2, flac_bytes.size(), ratio, max_err);
        check(max_err < 1e-6f, "FLAC bit-exact lossless round-trip");
        check(ratio > 1.5, "FLAC achieves real compression");
    }

    // 3. Ogg-Opus round-trip (if libopus present on host)
    if (llama_voice::io::has_opus_runtime()) {
        std::vector<uint8_t> opus_bytes;
        std::string err;
        check(llama_voice::io::encode_audio_pcm16(llama_voice::io::AudioFormat::Opus, pcm, kSr, opus_bytes, &err), "Opus encode");
        std::vector<float> dec;
        uint32_t dsr = 0;
        check(llama_voice::io::decode_audio_bytes(opus_bytes, dec, dsr, &err), "Opus decode");
        const double ratio = static_cast<double>(pcm.size() * 2) / static_cast<double>(opus_bytes.size());
        std::printf("[test_audio_codecs] Ogg-Opus: %zu B -> %zu B (%.2fx compression, dec=%zu @ %uHz)\n",
                    pcm.size() * 2, opus_bytes.size(), ratio, dec.size(), dsr);
        check(dsr == 48000 && dec.size() > 40000, "Opus decode valid 48 kHz length");
        check(ratio > 5.0, "Opus achieves >5x compression");
    } else {
        std::printf("[test_audio_codecs] Ogg-Opus runtime skipped (libopus not on host)\n");
    }

    // 4. MP3 encode -> minimp3 decode (if libmp3lame present on host)
    if (llama_voice::io::has_mp3_encoder_runtime()) {
        std::vector<uint8_t> mp3_bytes;
        std::string err;
        check(llama_voice::io::encode_audio_pcm16(llama_voice::io::AudioFormat::Mp3, pcm, kSr, mp3_bytes, &err), "MP3 encode");
        std::vector<float> dec;
        uint32_t dsr = 0;
        check(llama_voice::io::decode_audio_bytes(mp3_bytes, dec, dsr, &err), "MP3 minimp3 decode");
        const double ratio = static_cast<double>(pcm.size() * 2) / static_cast<double>(mp3_bytes.size());
        std::printf("[test_audio_codecs] MP3: %zu B -> %zu B (%.2fx compression, dec=%zu @ %uHz)\n",
                    pcm.size() * 2, mp3_bytes.size(), ratio, dec.size(), dsr);
        check(dsr == kSr && dec.size() >= kN, "MP3 minimp3 decoded sample rate & length");
        check(ratio > 2.5, "MP3 achieves >2.5x compression");
    } else {
        std::printf("[test_audio_codecs] MP3 encoder skipped (libmp3lame not on host)\n");
    }

    if (g_fail == 0) {
        std::printf("test_audio_codecs: ALL PASSED\n");
        return 0;
    }
    return 1;
}
