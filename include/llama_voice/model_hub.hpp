#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#else
#include <process.h>
#endif

namespace llama_voice::hub {

struct ModelPreset {
    const char * preset;
    const char * repo;
    const char * filename;
    const char * license;
    const char * size_str;
    const char * sha256;
    const char * description;
};

inline constexpr const char * kDefaultRepo = "ArifiLabs/llama-voice-gguf";

inline const std::vector<ModelPreset> & builtin_presets() {
    static const std::vector<ModelPreset> kPresets = {
        {"silero-vad", kDefaultRepo, "silero-vad-v5.gguf", "MIT", "1.2 MiB",
         "10842fbc79d1cb60829845ba6e556fc120e0478b631011f7f71bbba6555421ab",
         "Silero VAD v5/v6.3 neural speech detector & barge-in (0 VRAM)"},
        {"dpdfnet-baseline", kDefaultRepo, "dpdfnet-baseline-q8_0.gguf", "Apache-2.0", "2.4 MiB",
         "69161852abb0552f58af3cd004a9b7fec94babef3bcd30be9f862e86764013d2",
         "Ceva-IP DPDFNet Baseline Q8_0 16 kHz speech denoiser (184x RT, 0 VRAM)"},
        {"dpdfnet2", kDefaultRepo, "dpdfnet2-q8_0.gguf", "Apache-2.0", "2.8 MiB",
         "eb33943664d0a665c95edfcea1afec8a4556decf90accc2051953db4ae5298eb",
         "Ceva-IP DPDFNet-2 Q8_0 16 kHz lightweight speech denoiser (76x RT, 0 VRAM)"},
        {"dpdfnet8", kDefaultRepo, "dpdfnet8-q8_0.gguf", "Apache-2.0", "3.9 MiB",
         "cfc30769a7d7e1384bacdf7f28fda5567b8dbe63f97f3d1d76986bfb96d3d642",
         "Ceva-IP DPDFNet-8 Q8_0 16 kHz max-quality kitchen/wake denoiser (35x RT, 0 VRAM)"},
        {"dpdfnet2-48khz-hr", kDefaultRepo, "dpdfnet2-48khz-hr-q8_0.gguf", "Apache-2.0", "3.1 MiB",
         "d08102e8a7a59559d7693cf17d7b40e66e52dd83dbe0ac848e19cf23def1416f",
         "Ceva-IP DPDFNet-2 48 kHz HR Q8_0 studio speech denoiser (35x RT, 0 VRAM)"},
        {"dpdfnet8-48khz-hr", kDefaultRepo, "dpdfnet8-48khz-hr-q8_0.gguf", "Apache-2.0", "4.2 MiB",
         "46415227e03c5e2a068ed522f4a5ac488fa72bd1d7ab37bef7a9cda73067f8db",
         "Ceva-IP DPDFNet-8 48 kHz HR Q8_0 max-quality studio denoiser (15x RT, 0 VRAM)"},
        {"openwakeword", kDefaultRepo, "openwakeword.gguf", "Apache-2.0", "4.7 MiB",
         "ac2f278aa251f44c2285776a91662cc57cdc9f0e07aeeda0accc307a3798ddca",
         "openWakeWord streaming bundle (hey_jarvis + 4 wake words, 0 VRAM)"},
        {"wespeaker", kDefaultRepo, "wespeaker-resnet34-f16.gguf", "Apache-2.0", "12.7 MiB",
         "6a1c6abe5fe46a5c3d7174786f608c97f3831cddf0468e26985d43168014f91d",
         "Wespeaker ResNet34-LM speaker ID, enrollment & diarization (F16)"},
        {"whisper-tiny-q5_0", kDefaultRepo, "whisper-tiny-q5_0.gguf", "MIT", "36.9 MiB",
         "7b57e1b43b5d30a77acd3081926d59ba3bbf8a19dd716a39d4b477f2810c84f8",
         "OpenAI Whisper Tiny Q5_0 (99-language STT + SRT/VTT timestamps)"},
        {"whisper-tiny-q8_0", kDefaultRepo, "whisper-tiny-q8_0.gguf", "MIT", "42.9 MiB",
         "94fb89791e3af3132af22840e46cf363b675899e1f07db75b25d39a67f55bd15",
         "OpenAI Whisper Tiny Q8_0 (99-language STT + SRT/VTT timestamps)"},
        {"whisper-tiny-f16", kDefaultRepo, "whisper-tiny-f16.gguf", "MIT", "75.4 MiB",
         "f28e249d1e60e4787985efde503e4305de925f36c0042828aa27d2420200b247",
         "OpenAI Whisper Tiny F16 (99-language STT + SRT/VTT timestamps)"},
        {"kokoro-82m", kDefaultRepo, "kokoro-82m-f16.gguf", "Apache-2.0", "216.0 MiB",
         "d51b19295b1169e7914e2f77ec459f0e4e46ed7c9e7099f3be97de734d948fde",
         "Kokoro-82M Multilingual TTS F16 (54 voices across 9 languages)"},
        {"cohere-nano-q4", kDefaultRepo, "cohere-transcribe-2.0-nano-q4_k.gguf", "Apache-2.0", "273.4 MiB",
         "ef8463f409b479817408a03f2d974ffedb3e822bae4a5c96a5318476c776a0bd",
         "Cohere Transcribe 2.0 Nano Q4_K (best CPU-only/compact STT, 14 langs, 10 ms timestamps)"},
        {"cohere-nano", kDefaultRepo, "cohere-transcribe-2.0-nano-q5_0.gguf", "Apache-2.0", "315.2 MiB",
         "40c2963b0d04779e0e7476fac600e44831a8a576cc0f6efe0fcd30cbd7be4a5f",
         "Cohere Transcribe 2.0 Nano Q5_0 (default GPU/unified STT + Stage-2 Wake LLR, 14 langs)"},
        {"cohere-full", kDefaultRepo, "cohere-transcribe-2.0-q5_0.gguf", "Apache-2.0", "1.43 GiB",
         "d029383a41d01687f6615530133c88d8cb372e808acd90b96870ac9e5a7832c6",
         "Cohere Transcribe 2.0 Full 2B Q5_0 (max-accuracy dictation, 14 langs, 10 ms timestamps)"},
        {"lavasr-v2", "ArifiLabs/LavaSR-v2-GGUF", "lavasr-v2-q8_0.gguf", "Apache-2.0", "14.9 MiB",
         "8f1d8623d858078211f28aed489b61bd644838f8d975225c025e71454c9ffe36",
         "Engine #15 LavaSR v2 Q8_0 48 kHz generative speech restorer (311x RT Vulkan / 154x RT CPU)"},
        {"srota-turn", "ArifiLabs/Srota-Turn-GGUF", "srota-turn-q4_k.gguf", "Apache-2.0", "123.3 MiB",
         "a1c837a83c575f7b60c6f3286dfc36b3a238f049e503fe0bb4c42a65ddba6b93",
         "Engine #16 Srota-Turn Q4_K stereo/mono neural end-of-turn detector (#1 TurnBench v2)"},
        {"omnivoice", "ArifiLabs/OmniVoice-GGUF", "omnivoice-q5_0.gguf", "Apache-2.0", "413.5 MiB",
         "b0c708a5975b24fb51fd5a8bc768ddbfbb49cb6d5606fe7721ee31b71a353588",
         "Engine #17 OmniVoice Q5_0 600+-language TTS & zero-ref Voice Design (shares HiggsDAC)"},
        {"nemotron-diarizer", "ArifiLabs/Nemotron-3-Diarization-GGUF", "Nemotron-3-Diarization.q8_0.gguf", "NVIDIA-Open", "102.1 MiB",
         "08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1",
         "Engine #18 Nemotron-3-Diarization Q8_0 (overlap-aware 8-speaker diarizer, 361x RT Vulkan)"},
        {"voxlock", "ArifiLabs/VoxLock-GGUF", "voxlock-q8_0.gguf", "Apache-2.0", "27.0 MiB",
         "b7f0028e9f5f17fe3e921a408b8a9b11e746f61c72a05395c7271c86eb3f78fe",
         "Engine #19 VoxLock Q8_0 target speaker extraction (0 MiB VRAM CPU AVX-512, multi-person wake)"},
        {"qwen3-tts-decoder", "ArifiLabs/Qwen3-TTS-12Hz-GGUF", "qwen3-tts-decoder-12hz-q8_0.gguf", "Apache-2.0", "165.0 MiB",
         "bb9c4e5994e68a2416fe1bb3e4ae528171fd7623cfe080dc8dfb44ff9ea6af7f",
         "Shared 12.5 Hz causal BigVGAN speech decoder Q8_0 (-18% faster, shared by Qwen3-TTS & Breeze-TTS-2)"},
        {"qwen3-tts-1b7", "ArifiLabs/Qwen3-TTS-12Hz-GGUF", "qwen3-tts-1b7-customvoice-q5_0-cp4k.gguf", "Apache-2.0", "1.42 GiB",
         "4f8d2ffd58fdb5fbb966c0e8cfad942d35abee5c1b781eb9d8012f2949b8f869",
         "Engine #20 Qwen3-TTS-12Hz 1.7B CustomVoice (Q5_0+CP:Q4_K, 9 voices, 10 langs, commercial Apache-2.0)"},
        {"breeze-tts-2", "ArifiLabs/Breeze-TTS-2-GGUF", "breeze-tts-2-arifi-q4hq.gguf", "Breeze-NC", "1.70 GiB",
         "36eddbabaeb61b6527cef677b0bd517a2f61f18611f4a38a67f11cf0b9f9fea2",
         "Engine #21 Breeze-TTS-2 arifi-q4hq actor TTS (Voice Design, Clone, Dual-CFG, (laugh)/(sigh), non-commercial)"},
        {"breeze-tts-encoder", "ArifiLabs/Breeze-TTS-2-GGUF", "breeze-tts-2-encoder-12hz-f16.gguf", "Apache-2.0", "107.2 MiB",
         "f118f53d32e5cc516db66f520886024080508b12488b8544560fb99183573e54",
         "Mimi 12.5 Hz speech encoder F16 for Breeze-TTS-2 zero-Python voice cloning (optional with .breeze.codes)"},
        {"overtone-base", "ArifiLabs/Overtone-GGUF", "overtone-base-q8_0.gguf", "Apache-2.0", "35.2 MiB",
         "2f964cb33abb7d40f0887f305b62bb5deea0078b5313f8e5ae7cf2c69e2c8b16",
         "Engine #22 Overtone Base Q8_0 48 kHz generative audio restorer (full 0-24 kHz studio air reconstruction)"},
        {"ap-bwe-8k", "ArifiLabs/AP-BWE-GGUF", "ap-bwe-8k-48k-q8_0.gguf", "MIT", "33.8 MiB",
         "63ade16a1a69bd46a75d5628a3f173ee40a2fb405a023b58ffa07f345b365986",
         "Engine #23 AP-BWE Q8_0 zero-hiss 8 kHz -> 48 kHz Amplitude+Phase speech bandwidth extension"},
        {"ap-bwe-16k", "ArifiLabs/AP-BWE-GGUF", "ap-bwe-16k-48k-q8_0.gguf", "MIT", "33.8 MiB",
         "54e9b3ea20025accedff60981bd88ac757778d098cb819d2cc598397ccc99c52",
         "Engine #23 AP-BWE Q8_0 zero-hiss 16 kHz -> 48 kHz Amplitude+Phase speech bandwidth extension"},
        {"ap-bwe-24k", "ArifiLabs/AP-BWE-GGUF", "ap-bwe-24k-48k-q8_0.gguf", "MIT", "33.8 MiB",
         "f9baa5993b27aba64d7161531880d4d67e5cf9ad52e9714777e310fa3c91f544",
         "Engine #23 AP-BWE Q8_0 zero-hiss 24 kHz -> 48 kHz TTS/speech bandwidth extension"},
        {"sava", "ArifiLabs/SAVA-GGUF", "sava-q8_0.gguf", "Apache-2.0", "26.4 MiB",
         "d6fde89547328f59e9c4b071d4a90201fb8d1eb972137e6efada5b26d14d5d35",
         "Engine #24 Inworld SAVA Q8_0 unified streaming VAD + 4-horizon EOT (29.3x RT 1-core CPU, 0 VRAM)"},
        {"sava-f16", "ArifiLabs/SAVA-GGUF", "sava-f16.gguf", "Apache-2.0", "48.8 MiB",
         "e7646bbd856fca1cd181fc6111fea2a63f9811646cc4f9e1317e1a99735ba3a1",
         "Engine #24 Inworld SAVA F16 lossless reference (corr=1.000000 vs PyTorch, 0 VRAM)"},
        {"whisper-large-v3-turbo", "ArifiLabs/Whisper-Large-v3-Turbo-GGUF", "whisper-large-v3-turbo-q5_0.gguf", "MIT", "581.7 MiB",
         "96f01f3f5a70b6be83cea04d0c504895b091df7f3d759f29b94eda9a49ce45bf",
         "OpenAI Whisper Large v3 Turbo Q5_0 (99-language fallback STT + timestamps)"},
        {"edgein-thinker", "ArifiLabs/EdgeIn-Omni-2B-GGUF", "edgein-omni-2b-thinker-q4_k.gguf", "CC-BY-NC-SA", "1.00 GiB",
         "dd3092c59380ebd4e28caac5f19ea294580ee57662f59adfa995d5ea651006cb",
         "EdgeIn-Omni-2B 24L Qwen3.5-2B Thinker Q4_K[head=Q6_K] (part 1/4 of edgein-pack)"},
        {"edgein-audio", "ArifiLabs/EdgeIn-Omni-2B-GGUF", "edgein-omni-2b-audio-q5_0.gguf", "CC-BY-NC-SA", "261.2 MiB",
         "9ee3582de0d579719b2504305038146a670082fd463bc483bb3693c76cb4cdb5",
         "EdgeIn-Omni-2B 24L causal audio encoder Q5_0 (part 2/4 of edgein-pack)"},
        {"edgein-duplex", "ArifiLabs/EdgeIn-Omni-2B-GGUF", "edgein-omni-2b-duplex-q5_0.gguf", "CC-BY-NC-SA", "191.6 MiB",
         "3fd8f1a3a536613c11886389283050115fed773c5ae45c2d99d742432abd19ef",
         "EdgeIn-Omni-2B Talker + StateHead/DecisionHead Q5_0 (part 3/4 of edgein-pack)"},
        {"edgein-decoder", "ArifiLabs/EdgeIn-Omni-2B-GGUF", "edgein-omni-2b-decoder-12hz-q8_0.gguf", "CC-BY-NC-SA", "190.4 MiB",
         "55be3674fec99933a3a8f29f1e156f1fabe96a236f93ed0a0b6e8e34633a4818",
         "EdgeIn-Omni-2B stateful 12.5 Hz -> 24 kHz CodecStream decoder Q8_0 (part 4/4 of edgein-pack)"},
        {"higgs-dac", "ArifiLabs/Higgs-Audio-V2-Codec-GGUF", "higgs-dac-decoder-f16.gguf", "Boson-Comm", "42.7 MiB",
         "4e1a72caa3ef410054fa6af89a5dcfadc74738cd5521d1254cd5c9242a6a00ba",
         "Higgs Audio V2 24 kHz DAC vocoder F16 (282x RT Vulkan, required by OmniVoice & Reverb-TTS)"},
        {"higgs-dac-f32", "ArifiLabs/Higgs-Audio-V2-Codec-GGUF", "higgs-dac-decoder-f32.gguf", "Boson-Comm", "85.2 MiB",
         "549291a9e03d0d1fd30c6f955be008e4bae89e6e13a3cfcbeb39750d0a240d20",
         "Higgs Audio V2 24 kHz DAC vocoder F32 bit-exact reference"},
        {"higgs-encoder", "ArifiLabs/Higgs-Audio-V2-Codec-GGUF", "higgs-codec-encoder-f16.gguf", "Boson-Comm", "316.5 MiB",
         "3e096f9c3408b0ffcd62831741f75aad99603b24b7cf69729ad23f58dddc722b",
         "Higgs Audio V2 DAC + HuBERT semantic RVQ encoder F16 for zero-shot .voice cloning"},
        {"kale-nano", "ArifiLabs/Kale-TTS-1-Nano-GGUF", "kale-nano.gguf", "Apache-2.0", "22.6 MiB",
         "5cebbf01a6584ec02a3da837a4cd71c7ee3a938e4db3204aa244874df6424da3",
         "Kale-TTS-1-Nano all-in-one pure-CPU TTS (10 US/UK voices + CMUdict + KG2P, 118.5x RT, 0 VRAM)"},
        {"sidechat", "ArifiLabs/Sidechat-GGUF", "sidechat.gguf", "BSD-2", "37.3 MiB",
         "bde1eaa9568ed585f5b2eafcba049536a5213b3a0f94f6a83bfe26469ad78f99",
         "Pipecat Sidechat Ettin-32M ambient chatter vs direct-command classifier (0 MiB VRAM)"},
        {"reverb-tts", "ArifiLabs/Reverb-TTS-GGUF", "reverb-tts-q8_0.gguf", "CC-BY-NC", "311.2 MiB",
         "3db42bdd738ac0f78476332f5c9407c6735d10610b3c884e4a397cecf8dcb9c8",
         "Reverb-TTS Q8_0 masked-diffusion multilingual voice-cloning TTS (12x RT Vulkan, shares HiggsDAC)"},
        {"reverb-tts-q5", "ArifiLabs/Reverb-TTS-GGUF", "reverb-tts-q5_0.gguf", "CC-BY-NC", "227.9 MiB",
         "5a0baf338aa629ff56136b018b54144385e60c21abb99a4b69667329a1fe7073",
         "Reverb-TTS Q5_0 compact masked-diffusion multilingual TTS (shares HiggsDAC)"},
        {"reverb-tts-f16", "ArifiLabs/Reverb-TTS-GGUF", "reverb-tts-f16.gguf", "CC-BY-NC", "569.1 MiB",
         "3ca2cf64d1c89fafa0488f2ef37cd6a20183e2675952c66c58b9d5f752dd2188",
         "Reverb-TTS F16 unquantized reference weights (shares HiggsDAC)"},
        {"moonshine", "ArifiLabs/Moonshine-Streaming-Medium-GGUF", "moonshine-streaming-medium-q8_0.gguf", "MIT", "282.1 MiB",
         "83434a61ccf27fa4c786f8e81ac095c1fcc87f318436942d335176ffa182d47b",
         "Moonshine Streaming Medium 266M English streaming Conformer STT Q8_0 (30-36x RT Vulkan)"},
        {"moonshine-q5", "ArifiLabs/Moonshine-Streaming-Medium-GGUF", "moonshine-streaming-medium-q5_0.gguf", "MIT", "199.9 MiB",
         "d1274c851ffc741e4367f2c2e07aa513edbf881b23160355466ffe8f787901c1",
         "Moonshine Streaming Medium 266M compact Q5_0 English streaming STT"},
    };
    return kPresets;
}

// Pure C++20 FIPS-180-4 SHA-256 (zero OpenSSL dependency) for model integrity verification
inline std::string sha256_file(const std::filesystem::path & path) {
    static constexpr std::array<uint32_t, 64> K = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    auto rotr = [](uint32_t x, unsigned n) -> uint32_t { return (x >> n) | (x << (32u - n)); };
    uint32_t H[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    auto compress = [&](const uint8_t blk[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(blk[4 * i]) << 24) |
                   (static_cast<uint32_t>(blk[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(blk[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(blk[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = H[0], b = H[1], c = H[2], d = H[3], e = H[4], f = H[5], g = H[6], h = H[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        H[0] += a; H[1] += b; H[2] += c; H[3] += d;
        H[4] += e; H[5] += f; H[6] += g; H[7] += h;
    };

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return {};
    uint8_t buf[65536];
    uint8_t tail[64];
    size_t tail_len = 0;
    uint64_t total_bytes = 0;
    while (ifs) {
        ifs.read(reinterpret_cast<char *>(buf), sizeof(buf));
        const size_t got = static_cast<size_t>(ifs.gcount());
        if (got == 0) break;
        total_bytes += got;
        size_t off = 0;
        if (tail_len > 0) {
            const size_t take = std::min(64u - tail_len, got);
            std::memcpy(tail + tail_len, buf, take);
            tail_len += take;
            off += take;
            if (tail_len == 64) { compress(tail); tail_len = 0; }
        }
        while (off + 64 <= got) {
            compress(buf + off);
            off += 64;
        }
        if (off < got) {
            tail_len = got - off;
            std::memcpy(tail, buf + off, tail_len);
        }
    }
    tail[tail_len++] = 0x80u;
    if (tail_len > 56) {
        std::memset(tail + tail_len, 0, 64 - tail_len);
        compress(tail);
        tail_len = 0;
    }
    std::memset(tail + tail_len, 0, 56 - tail_len);
    const uint64_t total_bits = total_bytes * 8ULL;
    for (int i = 0; i < 8; ++i) {
        tail[56 + i] = static_cast<uint8_t>((total_bits >> (56 - 8 * i)) & 0xffu);
    }
    compress(tail);
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (uint32_t x : H) oss << std::setw(8) << x;
    return oss.str();
}

inline bool is_safe_hf_token(const std::string & s) {
    if (s.empty() || s.find("..") != std::string::npos) return false;
    for (unsigned char c : s) {
        if (!(std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '/')) return false;
    }
    return true;
}

inline bool run_curl_download(const std::string & url, const std::filesystem::path & dst_part, std::string * err = nullptr) {
    std::vector<std::string> args = {
        "curl", "-fSL", "--retry", "3", "--retry-delay", "2", "-C", "-",
        "-o", dst_part.string()
    };
    if (const char * tok = std::getenv("HF_TOKEN"); tok && tok[0] != '\0') {
        args.push_back("-H");
        args.push_back(std::string("Authorization: Bearer ") + tok);
    }
    args.push_back(url);

#ifndef _WIN32
    std::vector<char *> argv_c;
    argv_c.reserve(args.size() + 1);
    for (auto & a : args) argv_c.push_back(a.data());
    argv_c.push_back(nullptr);
    pid_t pid = ::fork();
    if (pid < 0) {
        if (err) *err = "fork() failed while launching curl";
        return false;
    }
    if (pid == 0) {
        ::execvp("curl", argv_c.data());
        std::_Exit(127);
    }
    int status = 0;
    if (::waitpid(pid, &status, 0) < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        if (err) *err = "curl download failed (install curl or check network/URL: " + url + ")";
        return false;
    }
    return true;
#else
    std::vector<const char *> argv_c;
    argv_c.reserve(args.size() + 1);
    for (const auto & a : args) argv_c.push_back(a.c_str());
    argv_c.push_back(nullptr);
    const intptr_t rc = ::_spawnvp(_P_WAIT, "curl.exe", argv_c.data());
    if (rc != 0) {
        if (err) *err = "curl.exe download failed for " + url;
        return false;
    }
    return true;
#endif
}

inline bool download_hf_file(
    const std::string &           repo,
    const std::string &           filename,
    const std::filesystem::path & out_dir,
    const std::string &           expected_sha256,
    std::filesystem::path *       out_path = nullptr,
    std::string *                 err      = nullptr) {
    if (!is_safe_hf_token(repo) || !is_safe_hf_token(filename)) {
        if (err) *err = "Invalid Hugging Face repo or filename";
        return false;
    }
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    const std::filesystem::path base_name = std::filesystem::path(filename).filename();
    const std::filesystem::path dst       = out_dir / base_name;
    const std::filesystem::path part      = out_dir / (base_name.string() + ".part");

    if (std::filesystem::exists(dst)) {
        if (expected_sha256.empty()) {
            std::fprintf(stderr, "[Hub] Already present: %s\n", dst.string().c_str());
            if (out_path) *out_path = dst;
            return true;
        }
        const std::string got = sha256_file(dst);
        if (got == expected_sha256) {
            std::fprintf(stderr, "[Hub] Verified cached %s (SHA-256 OK)\n", dst.string().c_str());
            if (out_path) *out_path = dst;
            return true;
        }
        std::fprintf(stderr, "[Hub] Existing %s checksum mismatch, re-downloading...\n", dst.string().c_str());
    }

    const std::string url = "https://huggingface.co/" + repo + "/resolve/main/" + filename + "?download=true";
    std::fprintf(stderr, "[Hub] Downloading %s -> %s\n", url.c_str(), dst.string().c_str());
    if (!run_curl_download(url, part, err)) {
        return false;
    }
    if (!expected_sha256.empty()) {
        const std::string got = sha256_file(part);
        if (got != expected_sha256) {
            std::filesystem::remove(part, ec);
            if (err) *err = "SHA-256 mismatch for " + filename + " (expected " + expected_sha256 + ", got " + got + ")";
            return false;
        }
        std::fprintf(stderr, "[Hub] Verified SHA-256 (%s...)\n", got.substr(0, 12).c_str());
    }
    std::filesystem::rename(part, dst, ec);
    if (ec) {
        if (err) *err = "Failed to finalize " + dst.string() + ": " + ec.message();
        return false;
    }
    if (out_path) *out_path = dst;
    return true;
}

inline void print_presets() {
    std::printf("Available pre-converted GGUF presets (from https://huggingface.co/ArifiLabs):\n\n");
    std::printf("  %-19s %-10s %-11s %s\n", "PRESET", "SIZE", "LICENSE", "DESCRIPTION");
    std::printf("  %-19s %-10s %-11s %s\n", "-------------------", "----------", "-----------", "---------------------------------------------------");
    for (const auto & p : builtin_presets()) {
        std::printf("  %-19s %-10s %-11s %s\n", p.preset, p.size_str, p.license, p.description);
    }
    std::printf("\nRecommended 3 presets (download + matching --profile <name>):\n");
    std::printf("  %-19s %-10s %-11s %s\n", "lite", "~342 MiB", "MIT/Apache",
                "Lite (8 GB CPU-only, 0 VRAM): cohere-nano-q4 + kale-nano + dpdfnet8 + silero-vad + openwakeword + wespeaker");
    std::printf("  %-19s %-10s %-11s %s\n", "balanced", "~867 MiB", "MIT/Ap/Bos",
                "Balanced (16 GB + GPU/iGPU, 0 idle VRAM): cohere-nano + kokoro-82m + omnivoice + higgs-dac + lavasr-v2 + dpdfnet8 + silero-vad + sava + openwakeword + wespeaker + voxlock");
    std::printf("  %-19s %-10s %-11s %s\n", "studio", "~2.86 GiB", "Comm-Safe",
                "Studio (32 GB+ GPU/iGPU, lazy heavy engines): balanced + higgs-encoder + qwen3-tts-1b7 + qwen3-tts-decoder + ap-bwe-24k + overtone-base + nemotron-diarizer + whisper-large-v3-turbo");
    std::printf("\nLegacy / specialized packs:\n");
    std::printf("  %-19s %-10s %-11s %s\n", "tier1-cpu", "~510 MiB", "MIT/Apache",
                "Tier 1 Lightweight CPU-only (0 MiB VRAM): cohere-nano-q4 + kokoro-82m + dpdfnet8 + silero-vad + openwakeword + wespeaker");
    std::printf("  %-19s %-10s %-11s %s\n", "tier2-allrounder", "~717 MiB", "MIT/Apache",
                "Tier 2 Daily All-Rounder (smart-home + full-duplex + VoxLock): smart-home-pack + lavasr-v2 + voxlock + srota-turn");
    std::printf("  %-19s %-10s %-11s %s\n", "tier3-studio", "~1.73 GiB", "Apache/NV",
                "Tier 3 Cinema Studio (commercial-safe, lazy 0 MiB idle): qwen3-tts-1b7 + qwen3-tts-decoder + overtone-base + lavasr-v2 + nemotron-diarizer");
    std::printf("  %-19s %-10s %-11s %s\n", "tier3-actor", "~2.01 GiB", "Breeze-NC*",
                "Tier 3 Personal/Research Actor Pack: breeze-tts-2 (arifi-q4hq) + qwen3-tts-decoder + breeze-tts-encoder + overtone-base + lavasr-v2");
    std::printf("\nTask packs:\n");
    std::printf("  %-19s %-10s %-11s %s\n", "smart-home-pack", "~552 MiB", "MIT/Apache",
                "Recommended smart-home / Wyoming stack: cohere-nano + kokoro-82m + dpdfnet8 + silero-vad + openwakeword + wespeaker");
    std::printf("  %-19s %-10s %-11s %s\n", "smart-home-cpu-pack", "~510 MiB", "MIT/Apache",
                "Alias for tier1-cpu: cohere-nano-q4 + kokoro-82m + dpdfnet8 + silero-vad + openwakeword + wespeaker");
    std::printf("  %-19s %-10s %-11s %s\n", "dictation-pack", "~1.43 GiB", "Apache-2.0",
                "Max-accuracy dictation & studio denoise: cohere-full + dpdfnet8-48khz-hr");
    std::printf("  %-19s %-10s %-11s %s\n", "dictation-lite-pack", "~319 MiB", "Apache-2.0",
                "Fast lightweight dictation & studio denoise: cohere-nano + dpdfnet8-48khz-hr");
    std::printf("  %-19s %-10s %-11s %s\n", "overtone-pack", "~39 MiB", "Apache-2.0",
                "48 kHz generative studio audio mastering: overtone-base + dpdfnet8-48khz-hr");
    std::printf("  %-19s %-10s %-11s %s\n", "starter-pack", "~275 MiB", "MIT/Apache",
                "Ultra-tiny 99-language starter stack: kokoro-82m + whisper-tiny-q5_0 + silero-vad + dpdfnet2 + wespeaker + openwakeword");
    std::printf("  %-19s %-10s %-11s %s\n", "multi-speaker-pack", "~252 MiB", "Apache/NV",
                "Multi-person home & meeting stack: voxlock + nemotron-diarizer + srota-turn (0 MiB VRAM with --aux-cpu)");
    std::printf("  %-19s %-10s %-11s %s\n", "qwen3-tts-pack", "~1.58 GiB", "Apache-2.0",
                "Engine #20 Qwen3-TTS-12Hz streaming expressive TTS: qwen3-tts-1b7 + qwen3-tts-decoder");
    std::printf("  %-19s %-10s %-11s %s\n", "actor-tts-pack", "~1.96 GiB", "Breeze-NC*",
                "Engine #21 Breeze-TTS-2 actor pack (Design/Clone/Dual-CFG): breeze-tts-2 + qwen3-tts-decoder + breeze-tts-encoder");
    std::printf("  %-19s %-10s %-11s %s\n", "ap-bwe-pack", "~101 MiB", "MIT",
                "Engine #23 AP-BWE 48 kHz speech bandwidth extension (all 3 rates): ap-bwe-8k + ap-bwe-16k + ap-bwe-24k");
    std::printf("  %-19s %-10s %-11s %s\n", "edgein-pack", "~1.63 GiB", "CC-BY-NC-SA",
                "Full-duplex EdgeIn-Omni-2B bundle (70.9 ms TTFA, 3.95x RT): edgein-thinker + edgein-audio + edgein-duplex + edgein-decoder");
    std::printf("  %-19s %-10s %-11s %s\n", "omnivoice-pack", "~456 MiB", "Apache/Bos",
                "Complete 600+ language OmniVoice TTS ready to run: omnivoice + higgs-dac");
    std::printf("  %-19s %-10s %-11s %s\n", "omnivoice-clone-pack", "~773 MiB", "Apache/Bos",
                "Complete 600+ language OmniVoice TTS + zero-shot .voice cloner: omnivoice + higgs-dac + higgs-encoder");
    std::printf("  %-19s %-10s %-11s %s\n", "reverb-pack", "~354 MiB", "CC-BY-NC*",
                "Fast masked-diffusion multilingual voice-cloning TTS: reverb-tts + higgs-dac");
    std::printf("\nUsage:\n  llama-voice-cli --download tier2-allrounder --models-dir models\n"
                "  llama-voice-server --profile smart-home --models-dir models\n"
                "  llama-voice-cli --hf <org/repo:filename.gguf> [--models-dir models]\n");
}

} // namespace llama_voice::hub
