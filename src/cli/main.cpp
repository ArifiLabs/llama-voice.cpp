#include "llama_voice/higgs_encoder.hpp"
#include "llama_voice/kale_tts.hpp"
#include "llama_voice/kokoro_tts.hpp"
#include "llama_voice/moonshine_stt.hpp"
#include "llama_voice/omni_bridge.hpp"
#include "llama_voice/platform.hpp"
#include "llama_voice/reverb_tts.hpp"
#include "llama_voice/studio_fx.hpp"
#include "llama_voice/voice_isolator.hpp"
#include "llama_voice/dpdfnet.hpp"
#include "llama_voice/gguf_quantize.hpp"
#include "llama_voice/aec.hpp"
#include "llama_voice/vad.hpp"
#include "llama_voice/wakeword.hpp"
#include "llama_voice/audio_codecs.hpp"
#include "llama_voice/wav_io.hpp"
#include "llama_voice/whisper_stt.hpp"
#include "llama_voice/cohere_asr.hpp"
#include "llama_voice/diarize_utils.hpp"
#include "llama_voice/hotwords.hpp"
#include "llama_voice/pronunciation.hpp"
#include "llama_voice/speaker_id.hpp"
#include "llama_voice/speech_restorer.hpp"
#include "llama_voice/overtone.hpp"
#include "llama_voice/ap_bwe.hpp"
#include "llama_voice/sava.hpp"
#include "llama_voice/srota_turn.hpp"
#include "llama_voice/nemotron_diarizer.hpp"
#include "llama_voice/voxlock.hpp"
#include "llama_voice/qwen3_tts.hpp"
#include "llama_voice/breeze_tts.hpp"
#include "llama_voice/model_hub.hpp"
#include "llama_voice/audiobook.hpp"
#include "llama_voice/stream_chunker.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <sstream>
#include <thread>
#include <string>

namespace {

void print_usage(const char * prog) {
    std::fprintf(stderr,
        "Usage:\n"
        "  Reverb TTS: %s --reverb <reverb.gguf> --dac <higgs-dac.gguf> --voice <profile.json|.voice> --text <str|-> [options]\n"
        "  Clone:      %s --clone-encoder <higgs-enc.gguf> --clone-wav <ref.wav> [--clone-text <str> | --stt <moonshine.gguf>] --out <speaker.voice> [options]\n"
        "  Kale TTS:   %s --kale <kale-nano.gguf> [--voice kenzie|jack|...] --text <str|-> [options]\n"
        "  Kokoro TTS: %s --kokoro <kokoro-82m.gguf> [--voice af_heart|bm_george|...] [--ipa] --text <str|-> [options]\n"
        "  Qwen3 TTS:  %s --qwen3-tts <talker.gguf> [--qwen3-dec <decoder.gguf>] [--voice ryan|serena|...] [--lang en|fr|...] [--instruct \"<style>\"] --text <str|-> --out <out.wav>\n"
        "  Breeze TTS: %s --breeze-tts <breeze.gguf> [--breeze-dec <dec.gguf>] [--breeze-enc <enc.gguf>] [--instruct \"<style>\"] [--ref-wav <ref.wav> --ref-text \"<txt>\"] [--guidance 2.0 | --guidance-ref 2.0 --guidance-ins 2.0] --text <str|-> --out <out.wav>\n"
        "  STT:        %s --stt <cohere_or_whisper.gguf> --in <audio.wav> [--in <audio2.wav> ...] [--batch-size 4] [--lang en] [--translate] [--timestamps] [--response-format text|json|srt|vtt|verbose_json]\n"
        "  Denoise:    %s --denoise <dpdfnet_or_isolator.gguf> --in <noisy.wav> --out <clean.wav> [--blend 1.0] [--attn-limit-db <dB>] [--denoise-natural]\n"
        "  Restore:    %s --restore <lavasr-v2.gguf> [--denoise <dpdfnet.gguf> --denoise-natural] --in <audio.wav> --out <48k.wav> [--restore-cutoff-hz 4000]\n"
        "  Overtone:   %s --overtone <overtone.gguf> [--denoise <dpdfnet.gguf> --denoise-natural] --in <audio> --out <48k.wav> [--overtone-steps 2] [--overtone-pause-gate] [--overtone-mono]\n"
        "  AP-BWE:     %s --ap-bwe <ap-bwe.gguf> [--denoise <dpdfnet.gguf> --denoise-natural] --in <audio> --out <48k.wav> [--ap-bwe-cutoff-hz 0|-1|Hz] [--ap-bwe-mix 1.0] [--ap-bwe-tilt-db 0] [--ap-bwe-stereo-ms] [--ap-bwe-mono]\n"
        "  AEC:        %s --aec --aec-ref <ref.wav> --in <mic.wav> --out <clean.wav> [--aec-tail-ms 160] [--aec-delay-ms 0] [--denoise <dpdfnet.gguf>]\n"
        "  Quantize:   %s --quantize <in.gguf> <out.gguf> <q8_0|q6_k|q5_0|q5_k|q4_k|q4_0|f16> [--quantize-cp <type>]\n"
        "  Omni Enc:   %s --omni <mmproj-lfm3.gguf> --in <audio.wav> [--out <emb.f32>] [options]\n"
        "  Wake Word:  %s --wake <openwakeword.gguf> --in <audio.wav> [--word <name>] [options]\n"
        "  Speaker ID: %s --speaker-id <wespeaker.gguf> --in <audio.wav> [--speaker name=ref.wav ...] [--stt <whisper.gguf> --diarize]\n"
        "  Diarizer:   %s --diarizer <nemotron-3-diarization.gguf> --in <meeting.wav> [--diarizer-preset offline|streaming|low_latency] [--out <out.rttm|.srt|.json>] [--speaker-id <wespeaker.gguf> --speaker name=ref.wav]\n"
        "  Isolate:    %s --voxlock <voxlock.gguf> --target-wav <ref.wav> --in <mix.wav> --out <isolated.wav> [--voxlock-chunk 64]\n"
        "  SAVA VAD:   %s --sava <sava.gguf> --in <audio.wav>\n"
        "  Models Hub: %s --download <lite|balanced|studio|preset> [--models-dir models] | --hf <org/repo:file.gguf> | --list-models\n"
        "Options:\n"
        "  --download <preset>      Download pre-converted GGUF or preset (lite, balanced, studio, or any individual preset via --list-models)\n"
        "  --hf <repo:file.gguf>    Download any GGUF directly from Hugging Face (e.g. ArifiLabs/llama-voice-gguf:silero-vad-v5.gguf)\n"
        "  --models-dir <dir>       Destination directory for --download / --hf (default: models)\n"
        "  --list-models            List built-in pre-converted GGUF presets & licenses\n"
        "  --text <str|->           Text to synthesize ('-' reads stdin)\n"
        "  --out <path>             Output WAV (TTS), .voice (Clone), or raw float32 embeddings (Omni)\n"
        "  --clone-encoder <gguf>   Higgs Audio V2 Codec Encoder GGUF for pure C++20 zero-Python voice cloning\n"
        "  --clone-wav <ref.wav>    Reference speaker WAV (3-10s clean speech) to enroll or clone-and-speak\n"
        "  --clone-text <str>       Exact transcript of --clone-wav (auto-transcribed via --stt if omitted)\n"
        "  --save-voice <path>      Optional path to save cloned .voice during one-shot clone-and-speak\n"
        "  --lang <code>            Language code for voice cloning (default: en)\n"
        "  --kale <kale-nano.gguf>  Kale-TTS Nano GGUF (pure C++20/ggml-cpu fast-path)\n"
        "  --kokoro <kokoro.gguf>   Kokoro-82M Multilingual TTS GGUF (54 voices, Vulkan/Metal/CPU)\n"
        "  --qwen3-tts <gguf>       Engine #20 Qwen3-TTS-12Hz Expressive Multilingual TTS Talker GGUF\n"
        "  --qwen3-dec <gguf>       Qwen3-TTS 12 Hz Speech Decoder GGUF (auto-detected in same dir if omitted)\n"
        "  --text-stream            Enable Qwen3-TTS token-by-token text streaming layout (non_streaming_mode=false)\n"
        "  --breeze-tts <gguf>      Engine #21 Breeze-TTS-2 GGUF (Voice Design, inline (laugh)/(sigh), Voice Clone & Direction)\n"
        "  --breeze-dec <gguf>      Shared 12 Hz Speech Decoder GGUF for Breeze-TTS-2 (auto-detected if omitted)\n"
        "  --breeze-enc <gguf>      Mimi 12.5 Hz Speech Encoder GGUF for zero-Python Voice Clone/Direction (auto-detected)\n"
        "  --ref-wav <wav>          Reference speaker WAV for Breeze-TTS-2 Voice Clone / Voice Direction\n"
        "  --ref-text <str>         Exact transcript of --ref-wav\n"
        "  --guidance-ref <float>   Dual CFG reference-speaker guidance scale for Breeze-TTS-2 Voice Direction\n"
        "  --guidance-ins <float>   Dual CFG instruction guidance scale for Breeze-TTS-2 Voice Direction\n"
        "  --instruct <style>       Natural-language emotion/prosody style instruction (Qwen3-TTS 1.7B / Breeze-TTS-2 / OmniVoice)\n"
        "  --ipa                    Treat --text directly as Kokoro IPA phonemes (all 9 languages)\n"
        "  --stt <gguf>             Cohere Transcribe 2.0, Moonshine Streaming, or Whisper GGUF (auto-detected) for STT\n"
        "  --stt-beam-size <int>    Prefix-shared Tree-KV beam size 1..6 for Cohere/Whisper/Moonshine (default: 1 = greedy)\n"
        "  --stt-hotwords <spec>    Dynamic domain hotwords/keyterms (CSV or JSON array) for shallow-fusion + phonetic snap\n"
        "  --stt-hotwords-file <p>  Hotwords file (CSV, newline, or weighted Voice Use vocabulary.json)\n"
        "  --stt-hotword-boost <f>  Per-token shallow-fusion boost in nats (default: 2.2, refunded on prefix abort)\n"
        "  --clean                  Clean dictation mode for Cohere Transcribe 2.0 (strips fillers/stutters; default: verbatim)\n"
        "  --word-timestamps        10 ms sub-word DP word timestamps (Cohere Transcribe 2.0)\n"
        "  --no-phonetic-snap       Disable post-decode phonetic keyterm snap (shallow-fusion Trie only)\n"
        "  --stream                 Simulate live AlignAtt + 0.32 s padded streaming in Cohere STT mode (never-revised incremental output)\n"
        "  --stream-latency <mode>  AlignAtt lookahead preset: low (0.32s) | balanced (0.64s) | accurate (1.28s)\n"
        "  --stream-step <sec>      AlignAtt streaming step interval in seconds (default: 0.50)\n"
        "  --stream-pad <sec>       AlignAtt trailing silence pad in seconds (default: 0.32; 0 disables)\n"
        "  --whisper <whisper.gguf> Alias for --stt with OpenAI Whisper GGUF (99 languages)\n"
        "  --translate              Translate speech to English (Whisper multilingual models)\n"
        "  --denoise <gguf>         Speech enhancer GGUF (auto-detects Ceva-IP DPDFNet 8/16/48 kHz CPU or Inworld Voice Isolator)\n"
        "  --blend <float>          Blend strength for --denoise (default: 1.0 = full clean)\n"
        "  --attn-limit-db <float>  Optional STFT attenuation limit in dB for DPDFNet (e.g. 12.0; default: unlimited)\n"
        "  --denoise-natural        Enable zero-metallic Gauss-Markov + MMSE-recovery studio post-filter (0 extra FFT/VRAM)\n"
        "  --denoise-floor-db <f>   Pink room-air comfort floor dB for --denoise-natural (default: -50.0; -90 disables)\n"
        "  --restore <lavasr.gguf>  Engine #15 LavaSR v2 generative 48 kHz studio speech restorer (standalone or after --denoise)\n"
        "  --restore-cutoff-hz <f>  FastLRMerge Linkwitz-Riley low-band preservation cutoff Hz (default: 4000)\n"
        "  --overtone <gguf>        Engine #22 Overtone 48 kHz stereo/mono bandwidth extender & codec restorer (standalone, after --denoise, or as 48 kHz TTS finisher)\n"
        "  --overtone-steps <int>   Overtone flow-matching Euler steps (default: 2)\n"
        "  --overtone-pause-gate    Suppress >8 kHz synthesis in silent pauses (for noisy/vintage recordings)\n"
        "  --overtone-mono          Force mono 48 kHz output even when input WAV is stereo\n"
        "  --ap-bwe <gguf>          Engine #23 MIT AP-BWE 48 kHz speech bandwidth extender (standalone, after --denoise, or as 48 kHz TTS finisher)\n"
        "  --ap-bwe-cutoff-hz <f>   Low-band lock cutoff Hz (0=model default, -1=auto-detect from input, >0=explicit Hz)\n"
        "  --ap-bwe-mix <float>     High-band synthesis wet/dry mix 0.0..1.0 (default: 1.0)\n"
        "  --ap-bwe-tilt-db <float> Optional gentle >10 kHz air tilt in dB at 20 kHz (default: 0.0)\n"
        "  --ap-bwe-pause-gate      Suppress >cutoff high-band synthesis during dead silent pauses (for noisy/vintage recordings)\n"
        "  --ap-bwe-stereo-ms       Use Mid/Side coherent stereo mode instead of dual-mono L/R batching\n"
        "  --ap-bwe-mono            Force mono 48 kHz output even when input WAV is stereo\n"
        "  --aec                    Enable native C++20 PBFDAF acoustic echo cancellation (0 VRAM, >100x RT)\n"
        "  --aec-ref <ref.wav>      Far-end playback reference audio for --aec\n"
        "  --aec-tail-ms <int>      AEC filter tail length in ms (default: 160)\n"
        "  --aec-delay-ms <int>     Fixed playback-to-mic delay in ms (default: 0 = auto GCC-PHAT lock)\n"
        "  --quantize <in> <out> <t> Zero-Python native GGUF weight quantizer (q8_0, q6_k, q5_0, q5_k, q4_k, q4_0, iq4_nl, iq4_xs, q3_k, f16)\n"
        "  --quantize-cp <type>     Optional mixed-precision quant override for CodePredictor/depth-decoder tensors (e.g. q4_k)\n"
        "  --quantize-recipe <spec> Role-aware mixed-precision overrides (e.g. attn=q6_k,cp_attn=q6_k,cp_ffn=iq4_xs,head=q8_0)\n"
        "  --omni <mmproj.gguf>     LFM3-Omni mmproj GGUF for multimodal audio embeddings\n"
        "  --wake <openwakeword.gguf> Native C++20 openWakeWord GGUF bundle\n"
        "  --wake-extra <custom.gguf> Additional standalone custom wake classifier GGUF (repeatable)\n"
        "  --wake-embed-out <path>    Export bit-exact [N,96] float32 speech embeddings from --in WAV\n"
        "  --speaker-id <gguf>      Native C++20/ggml Wespeaker ResNet34-LM speaker embedding & diarization\n"
        "  --speaker <name=audio>   Enroll reference speaker clip (repeatable) for identification/diarization\n"
        "  --diarize                Enable per-segment speaker diarization on STT output\n"
        "  --diarizer <gguf>        Engine #18 Nemotron-3-Diarization 8-speaker 10 ms overlapping diarizer GGUF\n"
        "  --diarizer-preset <mode> Nemotron diarizer mode: offline (default), streaming (1.04s), or low_latency (0.32s)\n"
        "  --rttm                   Emit RTTM format in --diarizer mode\n"
        "  --voxlock <gguf>         Engine #19 VoxLock target-speaker voice isolator GGUF (24 ms causal, 0 VRAM)\n"
        "  --target-wav <ref.wav>   Target speaker 2-5 s enrollment clip for --voxlock\n"
        "  --voxlock-chunk <int>    VoxLock streaming chunk frames (default: 64; 3 = 24 ms live chunk)\n"
        "  --sava <gguf>            Engine #24 Inworld SAVA unified streaming VAD + 4-horizon EOT GGUF (25.5M CPU, 0 VRAM)\n"
        "  --word <name>            Wake word model to scan (default: all models in bundle)\n"
        "  --threshold <float>      Wake-word detection threshold (default: 0.50)\n"
        "  --room-filter            Enable RoomNoiseFilter dual-path for wake-word scanning\n"
        "  --in <audio.wav>         Input WAV/FLAC/MP3/Opus file (repeatable in Cohere STT mode for native batching)\n"
        "  --batch-size <1..8>      Cohere STT batch size for multi-file or >35s long-audio chunk batching (default: 4)\n"
        "  --steps <int>            Reverb diffusion steps (default: 8)\n"
        "  --speed <float>          Speech speed factor (default: 1.04 Reverb / 1.0 Kale)\n"
        "  --seed <int>             Random seed (default: 42)\n"
        "  --polish-bias <float>    Reference attention bias in polish passes (default: 0.8)\n"
        "  --polish-guidance <f>    Polish guidance scale for codebooks 4-7 (default: 0.3)\n"
        "  --no-fx                  Disable StudioFxChain post-processing\n"
        "  --pronunciations-file <p> Custom TTS pronunciation lexicon ('word = /ipa/ | respelling' or JSON)\n"
        "  --batch-chapters <txt|md> Audiobook batch synthesis from chapterized .txt/.md (outputs WAV + .chapters.json)\n"
        "  --wav-format <fmt>       WAV bit depth for TTS export: pcm16 (default), pcm24 (24-bit studio), or f32 (32-bit float)\n"
        "  --chapter-pause-ms <int> Silence pause between audiobook chapters in ms (default: 650)\n"
        "  --para-pause-ms <int>    Silence pause between audiobook paragraphs in ms (default: 280)\n"
        "  --no-trim                Disable silence trimming\n"
        "  --cpu                    Force CPU backend instead of Vulkan\n"
        "  --vocoder-backend <mode> Vocoder/codec backend: auto|gpu|cpu (or GGML_ARIFI_VOCODER_BACKEND)\n"
        "  --device <int>           Vulkan GPU device index (default: 0)\n"
        "  --threads <int>          CPU thread count (default: auto physical cores, capped 2..8)\n"
        "  --warmup                 Run one tiny warmup pass before timing\n"
        "  --json-stats             Print machine-readable JSON stats to stdout\n",
        prog, prog, prog, prog, prog, prog, prog, prog, prog, prog, prog, prog, prog, prog, prog, prog, prog, prog, prog, prog);
}

double max_rss_mb() {
    return llama_voice::platform::peak_rss_mb();
}

} // namespace

int main(int argc, char ** argv) {
    llama_voice::platform::init_low_footprint_allocator();
    llama_voice::platform::set_env_default("GGML_ARIFI_GATE_UP_SWIGLU", "3");
    std::string reverb_path;
    std::string dac_path;
    std::string kale_path;
    std::string kokoro_path;
    std::string qwen3_tts_path;
    std::string qwen3_dec_path;
    std::string qwen3_instruct;
    std::string breeze_tts_path;
    std::string breeze_dec_path;
    std::string breeze_enc_path;
    std::string ref_wav_path;
    std::string ref_text;
    float       guidance_ref = 0.0f;
    float       guidance_ins = 0.0f;
    bool        guidance_set = false;
    bool        is_ipa = false;
    std::string voice_path;
    std::string stt_path;
    llama_voice::MoonshineDecodeOptions stt_decode_opts;
    std::vector<std::pair<std::string, float>> stt_hotwords;
    std::string stt_hotwords_file;
    bool        stt_clean_mode      = false;
    bool        stt_word_timestamps = false;
    bool        stt_phonetic_snap   = true;
    std::string denoise_path;
    float       denoise_blend    = 1.0f;
    float       denoise_attn_db  = -1.0f;
    bool        denoise_adaptive = false;
    llama_voice::DpdfNetNaturalOptions denoise_natural;
    bool        use_aec          = false;
    std::string aec_ref_path;
    int         aec_tail_ms      = 160;
    int         aec_delay_ms     = 0;
    std::string quant_in_path;
    std::string quant_out_path;
    std::string quant_type;
    std::string quant_cp_type;
    std::string quant_recipe;
    std::string omni_path;
    std::string wake_path;
    std::vector<std::string> wake_extra_paths;
    std::string wake_embed_out;
    std::string wake_word;
    float       wake_thresh      = 0.5f;
    bool        wake_room_filter = false;
    std::string speaker_id_path;
    std::string restore_path;
    float       restore_cutoff_hz = 4000.0f;
    std::string overtone_path;
    int         overtone_steps      = 2;
    bool        overtone_pause_gate = false;
    bool        overtone_force_mono = false;
    std::string ap_bwe_path;
    float       ap_bwe_cutoff_hz    = 0.0f;
    float       ap_bwe_mix          = 1.0f;
    float       ap_bwe_tilt_db      = 0.0f;
    bool        ap_bwe_pause_gate   = false;
    bool        ap_bwe_stereo_ms    = false;
    bool        ap_bwe_force_mono   = false;
    std::string srota_turn_path;
    std::string sava_path;
    std::string agent_wav_path;
    std::string diarizer_path;
    std::string diarizer_preset  = "offline";
    bool        out_rttm         = false;
    std::string voxlock_path;
    std::string voxlock_target_wav;
    int         voxlock_chunk    = 64;
    std::vector<std::pair<std::string, std::string>> speaker_refs;
    bool        diarize          = false;
    std::string in_wav_path;
    std::vector<std::string> in_wav_paths;
    int         stt_batch_size   = 0;
    std::string clone_enc_path;
    std::string clone_wav_path;
    std::string clone_text;
    std::string save_voice_path;
    std::string lang = "en";
    bool        stt_translate      = false;
    bool        stt_timestamps     = false;
    bool        stt_stream         = false;
    bool        qwen3_text_stream  = false;
    llama_voice::CohereAsrStreamLatency stt_stream_latency = llama_voice::CohereAsrStreamLatency::Balanced;
    float       stt_stream_step_s  = 0.50f;
    float       stt_stream_pad_s   = 0.32f;
    std::string response_fmt   = "text";
    std::string pronunciations_file;
    std::string batch_chapters_path;
    std::string wav_format_str = "pcm16";
    int         chapter_pause_ms = 650;
    int         para_pause_ms    = 280;
    std::string text;
    std::string out_path;
    std::string download_preset;
    std::string hf_spec;
    std::string models_dir = "models";
    bool        list_models = false;
    if (const char * env_md = std::getenv("LLAMA_VOICE_MODELS_DIR"); env_md && env_md[0] != '\0') {
        models_dir = env_md;
    }

    llama_voice::ReverbLoadOptions lopts;
    {
        const unsigned hw = std::thread::hardware_concurrency();
        lopts.cpu_threads = hw > 0 ? std::clamp(static_cast<int>(hw / 2), 2, 8) : 4;
    }
    std::string vocoder_backend_mode = "auto";
    if (const char * ev_vb = std::getenv("GGML_ARIFI_VOCODER_BACKEND"); ev_vb && ev_vb[0]) {
        vocoder_backend_mode = ev_vb;
    }
    llama_voice::SynthesisOptions  sopts;
    bool speed_set  = false;
    bool lang_set   = false;
    bool warmup     = false;
    bool json_stats = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--reverb" || a == "--omnivoice") && i + 1 < argc) reverb_path = argv[++i];
        else if (a == "--dac" && i + 1 < argc) dac_path = argv[++i];
        else if (a == "--kale" && i + 1 < argc) kale_path = argv[++i];
        else if (a == "--kokoro" && i + 1 < argc) kokoro_path = argv[++i];
        else if (a == "--qwen3-tts" && i + 1 < argc) qwen3_tts_path = argv[++i];
        else if (a == "--qwen3-dec" && i + 1 < argc) qwen3_dec_path = argv[++i];
        else if (a == "--text-stream") qwen3_text_stream = true;
        else if (a == "--breeze-tts" && i + 1 < argc) breeze_tts_path = argv[++i];
        else if (a == "--breeze-dec" && i + 1 < argc) breeze_dec_path = argv[++i];
        else if (a == "--breeze-enc" && i + 1 < argc) breeze_enc_path = argv[++i];
        else if (a == "--ref-wav" && i + 1 < argc) ref_wav_path = argv[++i];
        else if (a == "--ref-text" && i + 1 < argc) ref_text = argv[++i];
        else if (a == "--guidance-ref" && i + 1 < argc) guidance_ref = std::strtof(argv[++i], nullptr);
        else if (a == "--guidance-ins" && i + 1 < argc) guidance_ins = std::strtof(argv[++i], nullptr);
        else if ((a == "--instruct" || a == "--instructions") && i + 1 < argc) {
            qwen3_instruct = argv[++i];
            sopts.sampler.instruct = qwen3_instruct;
        }
        else if (a == "--ipa") is_ipa = true;
        else if (a == "--voice" && i + 1 < argc) voice_path = argv[++i];
        else if ((a == "--stt" || a == "--whisper") && i + 1 < argc) stt_path = argv[++i];
        else if (a == "--stt-beam-size" && i + 1 < argc) stt_decode_opts.beam_size = std::atoi(argv[++i]);
        else if (a == "--stt-hotword-boost" && i + 1 < argc) stt_decode_opts.hotword_boost = std::strtof(argv[++i], nullptr);
        else if (a == "--stt-hotwords" && i + 1 < argc) {
            auto parsed = llama_voice::parse_hotwords_spec(argv[++i]);
            stt_hotwords.insert(stt_hotwords.end(), parsed.begin(), parsed.end());
        }
        else if (a == "--stt-hotwords-file" && i + 1 < argc) stt_hotwords_file = argv[++i];
        else if (a == "--clean") stt_clean_mode = true;
        else if (a == "--word-timestamps") stt_word_timestamps = true;
        else if (a == "--no-phonetic-snap") stt_phonetic_snap = false;
        else if (a == "--stream") stt_stream = true;
        else if (a == "--stream-latency" && i + 1 < argc) {
            const std::string v = argv[++i];
            if (!llama_voice::parse_cohere_stream_latency(v, stt_stream_latency)) {
                std::fprintf(stderr, "Invalid --stream-latency '%s' (use low|balanced|accurate)\n", v.c_str());
                return EXIT_FAILURE;
            }
        }
        else if (a == "--stream-step" && i + 1 < argc) stt_stream_step_s = std::clamp(std::strtof(argv[++i], nullptr), 0.10f, 5.0f);
        else if (a == "--stream-pad" && i + 1 < argc) stt_stream_pad_s = std::clamp(std::strtof(argv[++i], nullptr), 0.0f, 2.0f);
        else if (a == "--translate") stt_translate = true;
        else if (a == "--timestamps") stt_timestamps = true;
        else if (a == "--response-format" && i + 1 < argc) response_fmt = argv[++i];
        else if (a == "--srt") { response_fmt = "srt"; stt_timestamps = true; }
        else if (a == "--vtt") { response_fmt = "vtt"; stt_timestamps = true; }
        else if (a == "--denoise" && i + 1 < argc) denoise_path = argv[++i];
        else if (a == "--blend" && i + 1 < argc) denoise_blend = std::strtof(argv[++i], nullptr);
        else if (a == "--attn-limit-db" && i + 1 < argc) denoise_attn_db = std::strtof(argv[++i], nullptr);
        else if (a == "--denoise-adaptive") denoise_adaptive = true;
        else if (a == "--denoise-natural") denoise_natural.enabled = true;
        else if (a == "--restore" && i + 1 < argc) restore_path = argv[++i];
        else if ((a == "--restore-cutoff" || a == "--restore-cutoff-hz") && i + 1 < argc) restore_cutoff_hz = std::strtof(argv[++i], nullptr);
        else if (a == "--overtone" && i + 1 < argc) overtone_path = argv[++i];
        else if (a == "--overtone-steps" && i + 1 < argc) overtone_steps = std::clamp(std::atoi(argv[++i]), 1, 16);
        else if (a == "--overtone-pause-gate") overtone_pause_gate = true;
        else if (a == "--overtone-mono") overtone_force_mono = true;
        else if (a == "--ap-bwe" && i + 1 < argc) ap_bwe_path = argv[++i];
        else if (a == "--ap-bwe-cutoff-hz" && i + 1 < argc) ap_bwe_cutoff_hz = std::strtof(argv[++i], nullptr);
        else if (a == "--ap-bwe-mix" && i + 1 < argc) ap_bwe_mix = std::clamp(std::strtof(argv[++i], nullptr), 0.0f, 1.0f);
        else if (a == "--ap-bwe-tilt-db" && i + 1 < argc) ap_bwe_tilt_db = std::clamp(std::strtof(argv[++i], nullptr), -12.0f, 12.0f);
        else if (a == "--ap-bwe-pause-gate") ap_bwe_pause_gate = true;
        else if (a == "--ap-bwe-no-pause-gate") ap_bwe_pause_gate = false;
        else if (a == "--ap-bwe-stereo-ms") ap_bwe_stereo_ms = true;
        else if (a == "--ap-bwe-mono") ap_bwe_force_mono = true;
        else if (a == "--srota-turn" && i + 1 < argc) srota_turn_path = argv[++i];
        else if (a == "--sava" && i + 1 < argc) sava_path = argv[++i];
        else if (a == "--agent-in" && i + 1 < argc) agent_wav_path = argv[++i];
        else if (a == "--diarizer" && i + 1 < argc) diarizer_path = argv[++i];
        else if (a == "--diarizer-preset" && i + 1 < argc) diarizer_preset = argv[++i];
        else if (a == "--rttm") out_rttm = true;
        else if (a == "--voxlock" && i + 1 < argc) voxlock_path = argv[++i];
        else if (a == "--target-wav" && i + 1 < argc) voxlock_target_wav = argv[++i];
        else if (a == "--voxlock-chunk" && i + 1 < argc) voxlock_chunk = std::clamp(std::atoi(argv[++i]), 1, 256);
        else if (a == "--denoise-floor-db" && i + 1 < argc) {
            denoise_natural.enabled = true;
            denoise_natural.comfort_floor_db = std::strtof(argv[++i], nullptr);
        }
        else if (a == "--aec") use_aec = true;
        else if (a == "--aec-ref" && i + 1 < argc) { aec_ref_path = argv[++i]; use_aec = true; }
        else if (a == "--aec-tail-ms" && i + 1 < argc) aec_tail_ms = std::clamp(std::atoi(argv[++i]), 32, 480);
        else if (a == "--aec-delay-ms" && i + 1 < argc) aec_delay_ms = std::clamp(std::atoi(argv[++i]), 0, 500);
        else if (a == "--quantize" && i + 3 < argc) {
            quant_in_path  = argv[++i];
            quant_out_path = argv[++i];
            quant_type     = argv[++i];
        }
        else if (a == "--quantize-cp" && i + 1 < argc) quant_cp_type = argv[++i];
        else if (a == "--quantize-recipe" && i + 1 < argc) quant_recipe = argv[++i];
        else if (a == "--omni" && i + 1 < argc) omni_path = argv[++i];
        else if (a == "--wake" && i + 1 < argc) wake_path = argv[++i];
        else if (a == "--wake-extra" && i + 1 < argc) wake_extra_paths.push_back(argv[++i]);
        else if (a == "--wake-embed-out" && i + 1 < argc) wake_embed_out = argv[++i];
        else if (a == "--speaker-id" && i + 1 < argc) speaker_id_path = argv[++i];
        else if (a == "--speaker" && i + 1 < argc) {
            std::string kv = argv[++i];
            auto eq = kv.find('=');
            if (eq != std::string::npos && eq > 0 && eq + 1 < kv.size()) {
                speaker_refs.emplace_back(kv.substr(0, eq), kv.substr(eq + 1));
            }
        }
        else if (a == "--diarize") diarize = true;
        else if (a == "--word" && i + 1 < argc) wake_word = argv[++i];
        else if (a == "--threshold" && i + 1 < argc) wake_thresh = std::strtof(argv[++i], nullptr);
        else if (a == "--room-filter") wake_room_filter = true;
        else if (a == "--in" && i + 1 < argc) { in_wav_path = argv[++i]; in_wav_paths.push_back(in_wav_path); }
        else if (a == "--batch-size" && i + 1 < argc) stt_batch_size = std::clamp(std::atoi(argv[++i]), 1, 8);
        else if (a == "--clone-encoder" && i + 1 < argc) clone_enc_path = argv[++i];
        else if (a == "--clone-wav" && i + 1 < argc) clone_wav_path = argv[++i];
        else if (a == "--clone-text" && i + 1 < argc) clone_text = argv[++i];
        else if (a == "--save-voice" && i + 1 < argc) save_voice_path = argv[++i];
        else if (a == "--lang" && i + 1 < argc) { lang = argv[++i]; lang_set = true; }
        else if (a == "--instruct" && i + 1 < argc) sopts.sampler.instruct = argv[++i];
        else if (a == "--guidance" && i + 1 < argc) { sopts.sampler.guidance_scale = std::strtof(argv[++i], nullptr); guidance_set = true; }
        else if (a == "--text" && i + 1 < argc) text = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--download" && i + 1 < argc) download_preset = argv[++i];
        else if (a == "--hf" && i + 1 < argc) hf_spec = argv[++i];
        else if (a == "--models-dir" && i + 1 < argc) models_dir = argv[++i];
        else if (a == "--list-models") list_models = true;
        else if (a == "--steps" && i + 1 < argc) sopts.sampler.steps = std::atoi(argv[++i]);
        else if (a == "--speed" && i + 1 < argc) { sopts.sampler.speed = std::strtof(argv[++i], nullptr); speed_set = true; }
        else if (a == "--seed" && i + 1 < argc) sopts.sampler.seed = std::atoi(argv[++i]);
        else if (a == "--polish-bias" && i + 1 < argc) sopts.sampler.polish_bias = std::strtof(argv[++i], nullptr);
        else if (a == "--polish-guidance" && i + 1 < argc) sopts.sampler.polish_guidance = std::strtof(argv[++i], nullptr);
        else if (a == "--no-fx") sopts.studio_fx = false;
        else if (a == "--pronunciations-file" && i + 1 < argc) pronunciations_file = argv[++i];
        else if (a == "--batch-chapters" && i + 1 < argc) batch_chapters_path = argv[++i];
        else if (a == "--wav-format" && i + 1 < argc) wav_format_str = argv[++i];
        else if (a == "--chapter-pause-ms" && i + 1 < argc) chapter_pause_ms = std::clamp(std::atoi(argv[++i]), 0, 10000);
        else if (a == "--para-pause-ms" && i + 1 < argc) para_pause_ms = std::clamp(std::atoi(argv[++i]), 0, 5000);
        else if (a == "--no-trim") sopts.trim_silence = false;
        else if (a == "--cpu") lopts.use_vulkan = false;
        else if (a == "--vocoder-backend" && i + 1 < argc) vocoder_backend_mode = argv[++i];
        else if (a == "--device" && i + 1 < argc) lopts.gpu_device = std::atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) lopts.cpu_threads = std::atoi(argv[++i]);
        else if (a == "--warmup") warmup = true;
        else if (a == "--json-stats") json_stats = true;
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); return EXIT_SUCCESS; }
        else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            print_usage(argv[0]);
            return EXIT_FAILURE;
        }
    }

    if (vocoder_backend_mode == "cpu" || vocoder_backend_mode == "CPU") {
        lopts.vocoder_force_cpu = true;
    } else if (vocoder_backend_mode == "gpu" || vocoder_backend_mode == "GPU" ||
               vocoder_backend_mode == "auto" || vocoder_backend_mode == "AUTO") {
        lopts.vocoder_force_cpu = false;
    } else {
        std::fprintf(stderr, "Invalid --vocoder-backend '%s' (use auto|gpu|cpu)\n", vocoder_backend_mode.c_str());
        return EXIT_FAILURE;
    }

    if (list_models) {
        llama_voice::hub::print_presets();
        return EXIT_SUCCESS;
    }

    // Engine #19: Native VoxLock target-speaker voice isolation (24 ms causal BSRNN, 0 MiB VRAM)
    if (!voxlock_path.empty()) {
        if (voxlock_target_wav.empty() || in_wav_path.empty() || out_path.empty()) {
            std::fprintf(stderr, "Error: --voxlock requires --target-wav <ref.wav> --in <mix.wav> --out <isolated.wav>\n");
            return EXIT_FAILURE;
        }
        std::vector<float> ref_audio, mix_audio;
        uint32_t ref_sr = 0, mix_sr = 0;
        if (!llama_voice::io::read_audio_file(voxlock_target_wav, ref_audio, ref_sr) || ref_audio.empty()) {
            std::fprintf(stderr, "Error reading target enrollment audio: %s\n", voxlock_target_wav.c_str());
            return EXIT_FAILURE;
        }
        if (!llama_voice::io::read_audio_file(in_wav_path, mix_audio, mix_sr) || mix_audio.empty()) {
            std::fprintf(stderr, "Error reading mixture audio: %s\n", in_wav_path.c_str());
            return EXIT_FAILURE;
        }
        llama_voice::VoxLockModel vl;
        llama_voice::VoxLockLoadOptions vopts;
        vopts.cpu_threads = lopts.cpu_threads;
        std::string err;
        if (!vl.load(voxlock_path, vopts, &err)) {
            std::fprintf(stderr, "Error loading VoxLock: %s\n", err.c_str());
            return EXIT_FAILURE;
        }
        auto enr = vl.enroll(ref_audio, static_cast<int>(ref_sr), "target");
        llama_voice::VoxLockStats st{};
        auto iso = vl.isolate(mix_audio, static_cast<int>(mix_sr), enr, &st, voxlock_chunk);
        std::vector<int16_t> pcm(iso.size());
        for (size_t i = 0; i < iso.size(); ++i) {
            pcm[i] = static_cast<int16_t>(std::lrintf(std::clamp(iso[i], -1.0f, 1.0f) * 32767.0f));
        }
        if (!llama_voice::io::write_audio_file(out_path, pcm, mix_sr)) {
            std::fprintf(stderr, "Error writing isolated audio: %s\n", out_path.c_str());
            return EXIT_FAILURE;
        }
        const double rtf = (st.total_ms / 1000.0) / std::max(1e-6, st.audio_s);
        if (json_stats) {
            std::printf("{\"engine\":\"voxlock\",\"backend\":\"%s\",\"quant\":\"%s\",\"weight_mb\":%.2f,\"audio_s\":%.4f,\"enroll_ms\":%.2f,\"infer_ms\":%.2f,\"total_ms\":%.2f,\"rtf\":%.5f,\"vram_mb\":0,\"peak_rss_mb\":%.1f}\n",
                        vl.backend_name().c_str(), vl.config().quant.c_str(),
                        static_cast<double>(vl.weight_bytes()) / (1024.0 * 1024.0),
                        st.audio_s, st.enroll_ms, st.infer_ms, st.total_ms, rtf, max_rss_mb());
        } else {
            std::fprintf(stderr, "[VoxLock %s/%s] %.1f MiB | audio=%.2fs -> %s | enroll=%.1fms total=%.1fms (%.2fx RT, vram=0MB)\n",
                         vl.backend_name().c_str(), vl.config().quant.c_str(),
                         static_cast<double>(vl.weight_bytes()) / (1024.0 * 1024.0),
                         st.audio_s, out_path.c_str(), st.enroll_ms, st.total_ms, 1.0 / std::max(1e-6, rtf));
        }
        return EXIT_SUCCESS;
    }

    // Engine #18: Native Nemotron-3-Diarization (Sortformer v3, 8 overlapping speakers at 10 ms)
    if (!diarizer_path.empty()) {
        if (in_wav_path.empty()) {
            std::fprintf(stderr, "Error: --diarizer requires --in <audio.wav>\n");
            return EXIT_FAILURE;
        }
        std::vector<float> audio;
        uint32_t sr = 0;
        if (!llama_voice::io::read_audio_file(in_wav_path, audio, sr) || audio.empty()) {
            std::fprintf(stderr, "Error reading audio file: %s\n", in_wav_path.c_str());
            return EXIT_FAILURE;
        }
        if (sr != 16000 && sr > 0) {
            audio = llama_voice::dsp::resample_sinc(audio, sr, 16000);
        }
        llama_voice::NemotronDiarizerModel diar;
        llama_voice::NemotronDiarLoadOptions dopts;
        dopts.use_vulkan  = lopts.use_vulkan;
        dopts.gpu_device  = lopts.gpu_device;
        dopts.cpu_threads = lopts.cpu_threads;
        std::string err;
        if (!diar.load(diarizer_path, dopts, &err)) {
            std::fprintf(stderr, "Error loading Nemotron-3-Diarization: %s\n", err.c_str());
            return EXIT_FAILURE;
        }
        llama_voice::NemotronDiarResult dr;
        if (diarizer_preset == "offline") {
            dr = diar.diarize_offline(audio);
        } else {
            dr = diar.diarize_streaming(audio, llama_voice::NemotronDiarGeometry::from_preset(diarizer_preset));
        }

        // Optional WeSpeaker identity bridging onto enrolled speakers
        if (!speaker_id_path.empty() && !speaker_refs.empty()) {
            llama_voice::SpeakerIdModel spkid;
            llama_voice::SpeakerIdLoadOptions sopts_id;
            sopts_id.use_vulkan  = lopts.use_vulkan;
            sopts_id.gpu_device  = lopts.gpu_device;
            sopts_id.cpu_threads = lopts.cpu_threads;
            if (spkid.load(speaker_id_path, sopts_id, &err)) {
                for (const auto & kv : speaker_refs) {
                    std::vector<float> ra;
                    uint32_t rsr = 0;
                    if (llama_voice::io::read_audio_file(kv.second, ra, rsr)) {
                        auto er = spkid.embed(ra, rsr);
                        spkid.enroll(kv.first, er.embedding);
                    }
                }
                if (spkid.gallery_size() > 0) {
                    std::map<int, std::string> id_to_name;
                    for (int sid = 0; sid < dr.num_speakers; ++sid) {
                        std::vector<float> spk_pcm;
                        for (const auto & seg : dr.segments) {
                            if (seg.speaker_id != sid) continue;
                            const size_t s0 = static_cast<size_t>(std::max(0.0, seg.start_s) * 16000.0);
                            const size_t s1 = std::min(audio.size(), static_cast<size_t>(std::max(0.0, seg.end_s) * 16000.0));
                            if (s1 > s0 && spk_pcm.size() < 16000u * 8u) {
                                const size_t take = std::min(s1 - s0, 16000u * 8u - spk_pcm.size());
                                spk_pcm.insert(spk_pcm.end(), audio.begin() + static_cast<ptrdiff_t>(s0),
                                               audio.begin() + static_cast<ptrdiff_t>(s0 + take));
                            }
                        }
                        if (spk_pcm.size() >= 16000u) {
                            auto er = spkid.embed(spk_pcm, 16000);
                            auto m  = spkid.identify(er.embedding, 0.38f, 0.06f);
                            if (m.name != "unknown") id_to_name[sid] = m.name;
                        }
                    }
                    for (auto & seg : dr.segments) {
                        auto it = id_to_name.find(seg.speaker_id);
                        if (it != id_to_name.end()) seg.label = it->second;
                    }
                }
            }
        }

        const std::string file_id = std::filesystem::path(in_wav_path).stem().string();
        std::string payload;
        const bool want_rttm = out_rttm || (out_path.size() >= 5 && out_path.ends_with(".rttm"));
        const bool want_srt  = (response_fmt == "srt") || (out_path.size() >= 4 && out_path.ends_with(".srt"));
        if (want_rttm)      payload = dr.to_rttm(file_id);
        else if (want_srt)  payload = dr.to_srt();
        else                payload = dr.to_json() + "\n";

        if (!out_path.empty()) {
            std::ofstream ofs(out_path);
            ofs << payload;
        }
        if (json_stats || want_rttm || want_srt || out_path.empty()) {
            std::fwrite(payload.data(), 1, payload.size(), stdout);
        }
        std::fprintf(stderr, "[Nemotron-3-Diarization %s/%s] %.1f MiB | audio=%.2fs in %.1f ms (%.1fx RT) | spk=%d max_conc=%d segs=%zu overlap=%.1f%%\n",
                     diar.backend_name().c_str(), diarizer_preset.c_str(),
                     static_cast<double>(diar.weight_bytes()) / (1024.0 * 1024.0),
                     dr.audio_duration_s, dr.total_ms,
                     (dr.audio_duration_s * 1000.0) / std::max(1e-3, dr.total_ms),
                     dr.detected_speakers, dr.max_concurrent_speakers, dr.segments.size(),
                     dr.overlap_ratio * 100.0);
        return EXIT_SUCCESS;
    }

    // Engine #24: Standalone Inworld SAVA unified streaming VAD + 4-horizon End-of-Turn evaluation
    if (!sava_path.empty()) {
        if (in_wav_path.empty()) {
            std::fprintf(stderr, "Error: --sava requires --in <audio.wav>\n");
            return EXIT_FAILURE;
        }
        std::vector<float> audio;
        uint32_t sr = 0;
        if (!llama_voice::io::read_audio_file(in_wav_path, audio, sr)) {
            std::fprintf(stderr, "Error reading audio: %s\n", in_wav_path.c_str());
            return EXIT_FAILURE;
        }
        if (sr != 16000 && !audio.empty()) {
            const double ratio = 16000.0 / static_cast<double>(sr);
            std::vector<float> rs(static_cast<size_t>(std::llround(static_cast<double>(audio.size()) * ratio)));
            for (size_t i = 0; i < rs.size(); ++i) {
                const double p = static_cast<double>(i) / ratio;
                const size_t i0 = std::min(audio.size() - 1, static_cast<size_t>(p));
                const size_t i1 = std::min(audio.size() - 1, i0 + 1);
                const float f = static_cast<float>(p - static_cast<double>(i0));
                rs[i] = audio[i0] * (1.0f - f) + audio[i1] * f;
            }
            audio = std::move(rs);
        }
        llama_voice::SavaModel sm;
        if (!sm.load(sava_path)) {
            std::fprintf(stderr, "Error loading SAVA GGUF: %s\n", sava_path.c_str());
            return EXIT_FAILURE;
        }
        auto r = sm.analyze(audio.data(), audio.size());
        size_t sp_cnt = 0;
        float max_sp = 0.0f;
        for (float v : r.speech) {
            if (v >= 0.5f) ++sp_cnt;
            if (v > max_sp) max_sp = v;
        }
        const double sp_pct = r.speech.empty() ? 0.0 : (100.0 * static_cast<double>(sp_cnt) / static_cast<double>(r.speech.size()));
        const float end_t0 = r.turn.empty() ? 0.0f : r.turn.back();
        const auto  end_h  = r.turn_horizons.empty() ? std::array<float, 4>{} : r.turn_horizons.back();
        std::printf("[SAVA %s] %.2f MiB | %.2fs (%zu frames) in %.1f ms (%.2f ms/frame, %.1fx RT) | speech=%.1f%% peak=%.3f | eot=[%.3f, %.3f, %.3f, %.3f] | turns=%zu\n",
                    sm.backend_name().c_str(),
                    static_cast<double>(sm.weight_bytes()) / (1024.0 * 1024.0),
                    r.audio_sec, r.speech.size(), r.total_ms,
                    r.speech.empty() ? 0.0 : r.total_ms / static_cast<double>(r.speech.size()),
                    r.rtf, sp_pct, static_cast<double>(max_sp),
                    static_cast<double>(end_t0), static_cast<double>(end_h[1]),
                    static_cast<double>(end_h[2]), static_cast<double>(end_h[3]),
                    r.turns.size());
        for (size_t i = 0; i < r.turns.size(); ++i) {
            const auto & t = r.turns[i];
            std::printf("  turn[%zu]: %.2fs .. %.2fs (speech=%dms, reason=%s, kept=%s)\n",
                        i, t.start_seconds(), t.end_seconds(), t.speech_ms,
                        t.reason.c_str(), t.kept ? "true" : "false");
        }
        return EXIT_SUCCESS;
    }

    // Engine #16: Standalone Srota-Turn stereo full-duplex turn-taking evaluation
    if (!srota_turn_path.empty()) {
        if (in_wav_path.empty()) {
            std::fprintf(stderr, "Error: --srota-turn requires --in <user.wav> [--agent-in <agent.wav>]\n");
            return EXIT_FAILURE;
        }
        std::vector<float> u_audio, a_audio;
        uint32_t u_sr = 0, a_sr = 0;
        if (!llama_voice::io::read_audio_file(in_wav_path, u_audio, u_sr)) {
            std::fprintf(stderr, "Error reading user audio: %s\n", in_wav_path.c_str());
            return EXIT_FAILURE;
        }
        if (!agent_wav_path.empty() && !llama_voice::io::read_audio_file(agent_wav_path, a_audio, a_sr)) {
            std::fprintf(stderr, "Error reading agent audio: %s\n", agent_wav_path.c_str());
            return EXIT_FAILURE;
        }
        auto to_16k = [](const std::vector<float> & in, uint32_t sr) -> std::vector<float> {
            if (in.empty() || sr == 16000) return in;
            const double ratio = 16000.0 / static_cast<double>(sr);
            std::vector<float> out(static_cast<size_t>(in.size() * ratio));
            for (size_t i = 0; i < out.size(); ++i) {
                const double p = static_cast<double>(i) / ratio;
                const size_t i0 = std::min(in.size() - 1, static_cast<size_t>(p));
                const size_t i1 = std::min(in.size() - 1, i0 + 1);
                const float f = static_cast<float>(p - static_cast<double>(i0));
                out[i] = in[i0] * (1.0f - f) + in[i1] * f;
            }
            return out;
        };
        auto u16 = to_16k(u_audio, u_sr);
        auto a16 = to_16k(a_audio, a_sr);
        llama_voice::SrotaTurnModel st;
        llama_voice::SrotaTurnLoadOptions sopts_st;
        sopts_st.use_vulkan  = lopts.use_vulkan;
        sopts_st.gpu_device  = lopts.gpu_device;
        sopts_st.cpu_threads = lopts.cpu_threads;
        std::string err;
        if (!st.load(srota_turn_path, sopts_st, &err)) {
            std::fprintf(stderr, "Error loading Srota-Turn: %s\n", err.c_str());
            return EXIT_FAILURE;
        }
        auto r = st.infer_stereo(u16, a16);
        float max_eot = 0.0f, max_int = 0.0f;
        for (float v : r.user_eot) max_eot = std::max(max_eot, v);
        for (float v : r.user_int) max_int = std::max(max_int, v);
        std::printf("[Srota-Turn %s] %.1f MiB | frames=%d (%.2fs) in %.1f ms | latest(eot=%.3f int=%.3f) peak(eot=%.3f int=%.3f)\n",
                    st.backend_name().c_str(), st.weight_bytes() / (1024.0 * 1024.0),
                    r.n_frames, r.n_frames / r.fps, r.total_ms,
                    r.latest_user_eot(), r.latest_user_int(), max_eot, max_int);
        return EXIT_SUCCESS;
    }

    // Engine #15: Generative 48 kHz Studio Speech Restoration (standalone OR coupled DPDFNet -> LavaSR v2)
    if (!restore_path.empty() && batch_chapters_path.empty()) {
        if (in_wav_path.empty() || out_path.empty()) {
            std::fprintf(stderr, "Error: --restore requires --in <audio> and --out <restored_48k.wav>\n");
            return EXIT_FAILURE;
        }
        std::vector<float> audio;
        uint32_t sr = 0;
        if (!llama_voice::io::read_audio_file(in_wav_path, audio, sr)) {
            std::fprintf(stderr, "Error reading audio: %s\n", in_wav_path.c_str());
            return EXIT_FAILURE;
        }
        std::string err;
        if (!denoise_path.empty()) {
            llama_voice::DpdfNetModel dn;
            if (!dn.load(denoise_path, &err)) {
                std::fprintf(stderr, "Error loading DPDFNet: %s\n", err.c_str());
                return EXIT_FAILURE;
            }
            audio = dn.denoise(audio, static_cast<int>(sr), denoise_attn_db, denoise_natural);
        }
        llama_voice::SpeechRestorerModel rest;
        llama_voice::SpeechRestorerLoadOptions ropts;
        ropts.use_vulkan  = lopts.use_vulkan;
        ropts.gpu_device  = lopts.gpu_device;
        ropts.cpu_threads = lopts.cpu_threads;
        if (!rest.load(restore_path, ropts, &err)) {
            std::fprintf(stderr, "Error loading Speech Restorer: %s\n", err.c_str());
            return EXIT_FAILURE;
        }
        llama_voice::SpeechRestoreOptions sopts_r;
        sopts_r.lr_cutoff_hz = restore_cutoff_hz;
        auto r = rest.restore(audio, sr, sopts_r);
        std::vector<int16_t> pcm(r.audio_48k.size());
        for (size_t i = 0; i < r.audio_48k.size(); ++i) {
            pcm[i] = static_cast<int16_t>(std::lrintf(std::clamp(r.audio_48k[i], -1.0f, 1.0f) * 32767.0f));
        }
        if (!llama_voice::io::write_wav_pcm16(out_path, pcm, r.sample_rate)) {
            std::fprintf(stderr, "Error writing %s\n", out_path.c_str());
            return EXIT_FAILURE;
        }
        std::printf("[Restore %s] %u Hz -> %u Hz | %.2fs in %.1f ms (%.1fx RT, cutoff=%.0f Hz, denoise=%d) -> %s\n",
                    rest.backend_name().c_str(), sr, r.sample_rate,
                    static_cast<double>(r.audio_48k.size()) / r.sample_rate,
                    r.total_ms, r.rtf, restore_cutoff_hz, denoise_path.empty() ? 0 : 1, out_path.c_str());
        return EXIT_SUCCESS;
    }

    // Engine #22: Overtone 48 kHz Stereo/Mono Bandwidth Extension & Codec Restoration (standalone or after --denoise)
    const bool any_tts_mode = !reverb_path.empty() || !kale_path.empty() || !kokoro_path.empty() ||
                              !qwen3_tts_path.empty() || !breeze_tts_path.empty() || !batch_chapters_path.empty();
    if (!overtone_path.empty() && !any_tts_mode) {
        if (in_wav_path.empty() || out_path.empty()) {
            std::fprintf(stderr, "Error: --overtone requires --in <audio> and --out <restored_48k.wav>\n");
            return EXIT_FAILURE;
        }
        std::vector<float> left, right;
        uint32_t sr = 0;
        int in_ch = 1;
        if (!llama_voice::io::read_wav_stereo_file(in_wav_path, left, right, sr, in_ch)) {
            if (!llama_voice::io::read_audio_file(in_wav_path, left, sr)) {
                std::fprintf(stderr, "Error reading audio: %s\n", in_wav_path.c_str());
                return EXIT_FAILURE;
            }
            right = left;
            in_ch = 1;
        }
        std::string err;
        if (!denoise_path.empty()) {
            llama_voice::DpdfNetModel dn;
            if (!dn.load(denoise_path, &err)) {
                std::fprintf(stderr, "Error loading DPDFNet: %s\n", err.c_str());
                return EXIT_FAILURE;
            }
            left = dn.denoise(left, static_cast<int>(sr), denoise_attn_db, denoise_natural);
            if (in_ch >= 2 && !overtone_force_mono) {
                right = dn.denoise(right, static_cast<int>(sr), denoise_attn_db, denoise_natural);
            } else {
                right = left;
            }
        }
        llama_voice::OvertoneModel ov;
        llama_voice::OvertoneLoadOptions olo;
        olo.use_vulkan  = lopts.use_vulkan;
        olo.gpu_device  = lopts.gpu_device;
        olo.cpu_threads = lopts.cpu_threads;
        if (!ov.load(overtone_path, olo, &err)) {
            std::fprintf(stderr, "Error loading Overtone: %s\n", err.c_str());
            return EXIT_FAILURE;
        }
        llama_voice::OvertoneOptions oopts;
        oopts.steps      = overtone_steps;
        oopts.seed       = static_cast<uint64_t>(sopts.sampler.seed);
        oopts.pause_gate = overtone_pause_gate;
        const bool keep_stereo = (in_ch >= 2) && !overtone_force_mono;
        const auto r = keep_stereo ? ov.enhance_stereo(left, right, sr, oopts)
                                   : ov.enhance_mono(left, sr, oopts);
        if (r.left_48k.empty()) {
            std::fprintf(stderr, "Error: Overtone enhancement produced empty audio\n");
            return EXIT_FAILURE;
        }
        const int bits = llama_voice::io::parse_wav_bit_depth(wav_format_str);
        bool ok = false;
        if (keep_stereo) {
            ok = llama_voice::io::write_wav_stereo(out_path, r.left_48k, r.right_48k, r.sample_rate, bits);
        } else if (bits == 24) {
            ok = llama_voice::io::write_wav_pcm24(out_path, r.left_48k, r.sample_rate);
        } else if (bits == 32) {
            ok = llama_voice::io::write_wav_f32(out_path, r.left_48k, r.sample_rate);
        } else {
            std::vector<int16_t> pcm;
            llama_voice::dsp::StudioFxChain::float_to_pcm16(r.left_48k, pcm);
            ok = llama_voice::io::write_audio_file(out_path, pcm, r.sample_rate);
        }
        if (!ok) {
            std::fprintf(stderr, "Error writing %s\n", out_path.c_str());
            return EXIT_FAILURE;
        }
        std::printf("[Overtone %s %s] %u Hz (%dch) -> %u Hz (%dch, %d-bit) | %.2fs in %.1f ms (%.2fx RT, steps=%d, chunks=%d, pause_gate=%d, denoise=%d) -> %s\n",
                    ov.config().variant.c_str(), ov.backend_name().c_str(), sr, in_ch, r.sample_rate, r.channels, bits,
                    static_cast<double>(r.left_48k.size()) / r.sample_rate,
                    r.total_ms, r.rtf, overtone_steps, r.chunks, overtone_pause_gate ? 1 : 0,
                    denoise_path.empty() ? 0 : 1, out_path.c_str());
        return EXIT_SUCCESS;
    }

    // Engine #23: AP-BWE 48 kHz Amplitude+Phase Speech Bandwidth Extension (standalone or after --denoise)
    if (!ap_bwe_path.empty() && !any_tts_mode) {
        if (in_wav_path.empty() || out_path.empty()) {
            std::fprintf(stderr, "Error: --ap-bwe requires --in <audio> and --out <restored_48k.wav>\n");
            return EXIT_FAILURE;
        }
        std::vector<float> left, right;
        uint32_t sr = 0;
        int in_ch = 1;
        if (!llama_voice::io::read_wav_stereo_file(in_wav_path, left, right, sr, in_ch)) {
            if (!llama_voice::io::read_audio_file(in_wav_path, left, sr)) {
                std::fprintf(stderr, "Error reading audio: %s\n", in_wav_path.c_str());
                return EXIT_FAILURE;
            }
            right = left;
            in_ch = 1;
        }
        std::string err;
        if (!denoise_path.empty()) {
            llama_voice::DpdfNetModel dn;
            if (!dn.load(denoise_path, &err)) {
                std::fprintf(stderr, "Error loading DPDFNet: %s\n", err.c_str());
                return EXIT_FAILURE;
            }
            left = dn.denoise(left, static_cast<int>(sr), denoise_attn_db, denoise_natural);
            if (in_ch >= 2 && !ap_bwe_force_mono) {
                right = dn.denoise(right, static_cast<int>(sr), denoise_attn_db, denoise_natural);
            } else {
                right = left;
            }
        }
        llama_voice::ApBweModel bwe;
        llama_voice::ApBweLoadOptions blo;
        blo.use_vulkan  = lopts.use_vulkan;
        blo.gpu_device  = lopts.gpu_device;
        blo.cpu_threads = lopts.cpu_threads;
        if (!bwe.load(ap_bwe_path, blo, &err)) {
            std::fprintf(stderr, "Error loading AP-BWE: %s\n", err.c_str());
            return EXIT_FAILURE;
        }
        llama_voice::ApBweOptions bopts;
        bopts.cutoff_hz       = ap_bwe_cutoff_hz;
        bopts.mix             = ap_bwe_mix;
        bopts.air_tilt_db     = ap_bwe_tilt_db;
        bopts.pause_gate      = ap_bwe_pause_gate;
        bopts.stereo_mid_side = ap_bwe_stereo_ms;
        const bool keep_stereo = (in_ch >= 2) && !ap_bwe_force_mono;
        const auto r = keep_stereo ? bwe.enhance_stereo(left, right, sr, bopts)
                                   : bwe.enhance_mono(left, sr, bopts);
        if (r.left_48k.empty()) {
            std::fprintf(stderr, "Error: AP-BWE enhancement produced empty audio\n");
            return EXIT_FAILURE;
        }
        const int bits = llama_voice::io::parse_wav_bit_depth(wav_format_str);
        bool ok = false;
        if (keep_stereo) {
            ok = llama_voice::io::write_wav_stereo(out_path, r.left_48k, r.right_48k, r.sample_rate, bits);
        } else if (bits == 24) {
            ok = llama_voice::io::write_wav_pcm24(out_path, r.left_48k, r.sample_rate);
        } else if (bits == 32) {
            ok = llama_voice::io::write_wav_f32(out_path, r.left_48k, r.sample_rate);
        } else {
            std::vector<int16_t> pcm;
            llama_voice::dsp::StudioFxChain::float_to_pcm16(r.left_48k, pcm);
            ok = llama_voice::io::write_audio_file(out_path, pcm, r.sample_rate);
        }
        if (!ok) {
            std::fprintf(stderr, "Error writing %s\n", out_path.c_str());
            return EXIT_FAILURE;
        }
        std::printf("[AP-BWE %uk->48k %s] %u Hz (%dch) -> %u Hz (%dch, %d-bit) | %.2fs in %.1f ms (%.2fx RT, stft=%.1f nn=%.1f istft=%.1f, cutoff=%.0f Hz, mix=%.2f, chunks=%d, pause_gate=%d, ms=%d, denoise=%d) -> %s\n",
                    bwe.config().lr_sample_rate / 1000u, bwe.backend_name().c_str(), sr, in_ch, r.sample_rate, r.channels, bits,
                    static_cast<double>(r.left_48k.size()) / r.sample_rate,
                    r.total_ms, r.rtf, r.stft_ms, r.neural_ms, r.istft_ms,
                    r.effective_cutoff, bopts.mix, r.chunks, bopts.pause_gate ? 1 : 0,
                    bopts.stereo_mid_side ? 1 : 0, denoise_path.empty() ? 0 : 1, out_path.c_str());
        return EXIT_SUCCESS;
    }

    if (!download_preset.empty() || !hf_spec.empty()) {
        std::string err;
        if (!hf_spec.empty()) {
            const size_t colon = hf_spec.find(':');
            if (colon == std::string::npos || colon == 0 || colon + 1 >= hf_spec.size()) {
                std::fprintf(stderr, "Error: --hf expects <org/repo:filename.gguf>\n");
                return EXIT_FAILURE;
            }
            const std::string repo = hf_spec.substr(0, colon);
            const std::string file = hf_spec.substr(colon + 1);
            std::filesystem::path saved;
            if (!llama_voice::hub::download_hf_file(repo, file, models_dir, "", &saved, &err)) {
                std::fprintf(stderr, "Error: %s\n", err.c_str());
                return EXIT_FAILURE;
            }
            std::printf("Downloaded %s\n", saved.string().c_str());
            return EXIT_SUCCESS;
        }
        std::vector<std::string> targets;
        if (download_preset == "lite") {
            targets = {"cohere-nano-q4", "kale-nano", "dpdfnet8", "silero-vad", "openwakeword", "wespeaker"};
        } else if (download_preset == "balanced") {
            targets = {"cohere-nano", "kokoro-82m", "omnivoice", "higgs-dac", "lavasr-v2",
                       "dpdfnet8", "silero-vad", "sava", "openwakeword", "wespeaker", "voxlock"};
        } else if (download_preset == "studio") {
            targets = {"cohere-nano", "kokoro-82m", "omnivoice", "higgs-dac", "higgs-encoder",
                       "lavasr-v2", "dpdfnet8", "silero-vad", "sava", "openwakeword", "wespeaker", "voxlock",
                       "qwen3-tts-1b7", "qwen3-tts-decoder", "ap-bwe-24k", "overtone-base",
                       "nemotron-diarizer", "whisper-large-v3-turbo"};
        } else if (download_preset == "tier1-cpu" || download_preset == "smart-home-cpu-pack") {
            targets = {"cohere-nano-q4", "kokoro-82m", "dpdfnet8", "silero-vad", "openwakeword", "wespeaker"};
        } else if (download_preset == "tier2-allrounder") {
            targets = {"cohere-nano", "kokoro-82m", "lavasr-v2", "dpdfnet8", "silero-vad", "openwakeword", "wespeaker", "voxlock", "srota-turn"};
        } else if (download_preset == "tier3-studio") {
            targets = {"qwen3-tts-1b7", "qwen3-tts-decoder", "overtone-base", "lavasr-v2", "nemotron-diarizer"};
        } else if (download_preset == "tier3-actor") {
            targets = {"breeze-tts-2", "qwen3-tts-decoder", "breeze-tts-encoder", "overtone-base", "lavasr-v2"};
        } else if (download_preset == "overtone-pack") {
            targets = {"overtone-base", "dpdfnet8-48khz-hr"};
        } else if (download_preset == "smart-home-pack") {
            targets = {"cohere-nano", "kokoro-82m", "dpdfnet8", "silero-vad", "openwakeword", "wespeaker"};
        } else if (download_preset == "dictation-pack") {
            targets = {"cohere-full", "dpdfnet8-48khz-hr"};
        } else if (download_preset == "dictation-lite-pack") {
            targets = {"cohere-nano", "dpdfnet8-48khz-hr"};
        } else if (download_preset == "starter-pack" || download_preset == "all") {
            targets = {"kokoro-82m", "whisper-tiny-q5_0", "silero-vad", "dpdfnet2", "wespeaker", "openwakeword"};
        } else if (download_preset == "multi-speaker-pack") {
            targets = {"voxlock", "nemotron-diarizer", "srota-turn"};
        } else if (download_preset == "qwen3-tts-pack") {
            targets = {"qwen3-tts-1b7", "qwen3-tts-decoder"};
        } else if (download_preset == "actor-tts-pack") {
            targets = {"breeze-tts-2", "qwen3-tts-decoder", "breeze-tts-encoder"};
        } else if (download_preset == "ap-bwe-pack") {
            targets = {"ap-bwe-8k", "ap-bwe-16k", "ap-bwe-24k"};
        } else if (download_preset == "edgein-pack") {
            targets = {"edgein-thinker", "edgein-audio", "edgein-duplex", "edgein-decoder"};
        } else if (download_preset == "omnivoice-pack") {
            targets = {"omnivoice", "higgs-dac"};
        } else if (download_preset == "omnivoice-clone-pack") {
            targets = {"omnivoice", "higgs-dac", "higgs-encoder"};
        } else if (download_preset == "reverb-pack") {
            targets = {"reverb-tts", "higgs-dac"};
        } else {
            targets.push_back(download_preset);
        }
        for (const auto & t : targets) {
            const llama_voice::hub::ModelPreset * found = nullptr;
            for (const auto & p : llama_voice::hub::builtin_presets()) {
                if (t == p.preset || t == p.filename) { found = &p; break; }
            }
            if (!found) {
                std::fprintf(stderr, "Unknown model preset: %s\n\n", t.c_str());
                llama_voice::hub::print_presets();
                return EXIT_FAILURE;
            }
            std::filesystem::path saved;
            if (!llama_voice::hub::download_hf_file(found->repo, found->filename, models_dir, found->sha256, &saved, &err)) {
                std::fprintf(stderr, "Error: %s\n", err.c_str());
                return EXIT_FAILURE;
            }
            std::printf("Ready: %s (%s, %s)\n", saved.string().c_str(), found->size_str, found->license);
        }
        return EXIT_SUCCESS;
    }

    if (!pronunciations_file.empty()) {
        std::string perr;
        if (!llama_voice::PronunciationLexicon::global().load_from_file(pronunciations_file, &perr)) {
            std::fprintf(stderr, "Error loading pronunciations file: %s\n", perr.c_str());
            return EXIT_FAILURE;
        }
    }

    if (text == "-") {
        std::ostringstream ss;
        ss << std::cin.rdbuf();
        text = ss.str();
    }

    const int cli_wav_bits = llama_voice::io::parse_wav_bit_depth(wav_format_str);
    auto write_cli_tts_audio = [&](const std::string & dst_path,
                                   std::span<const float> audio_f32,
                                   uint32_t sr) -> bool {
        std::vector<float> finished;
        if (!overtone_path.empty() && !audio_f32.empty()) {
            llama_voice::OvertoneModel ov;
            llama_voice::OvertoneLoadOptions olo;
            olo.use_vulkan  = lopts.use_vulkan;
            olo.gpu_device  = lopts.gpu_device;
            olo.cpu_threads = lopts.cpu_threads;
            std::string oerr;
            if (!ov.load(overtone_path, olo, &oerr)) {
                std::fprintf(stderr, "Error loading Overtone TTS finisher: %s\n", oerr.c_str());
                return false;
            }
            llama_voice::OvertoneOptions oopts;
            oopts.steps      = overtone_steps;
            oopts.seed       = static_cast<uint64_t>(sopts.sampler.seed);
            oopts.pause_gate = overtone_pause_gate;
            auto orr = ov.enhance_mono(audio_f32, sr, oopts);
            if (!orr.left_48k.empty()) {
                std::fprintf(stderr, "[Overtone TTS Finisher %s %s] %u->%u Hz in %.1f ms (%.2fx RT)\n",
                             ov.config().variant.c_str(), ov.backend_name().c_str(), sr, orr.sample_rate, orr.total_ms, orr.rtf);
                finished  = std::move(orr.left_48k);
                audio_f32 = finished;
                sr        = orr.sample_rate;
            }
        } else if (!ap_bwe_path.empty() && !audio_f32.empty()) {
            llama_voice::ApBweModel bwe;
            llama_voice::ApBweLoadOptions blo;
            blo.use_vulkan  = lopts.use_vulkan;
            blo.gpu_device  = lopts.gpu_device;
            blo.cpu_threads = lopts.cpu_threads;
            std::string berr;
            if (!bwe.load(ap_bwe_path, blo, &berr)) {
                std::fprintf(stderr, "Error loading AP-BWE TTS finisher: %s\n", berr.c_str());
                return false;
            }
            llama_voice::ApBweOptions bopts;
            bopts.cutoff_hz   = ap_bwe_cutoff_hz;
            bopts.mix         = ap_bwe_mix;
            bopts.air_tilt_db = ap_bwe_tilt_db;
            bopts.pause_gate  = ap_bwe_pause_gate;
            auto brr = bwe.enhance_mono(audio_f32, sr, bopts);
            if (!brr.left_48k.empty()) {
                std::fprintf(stderr, "[AP-BWE TTS Finisher %uk->48k %s] %u->%u Hz in %.1f ms (%.2fx RT, cutoff=%.0f Hz)\n",
                             bwe.config().lr_sample_rate / 1000u, bwe.backend_name().c_str(), sr, brr.sample_rate,
                             brr.total_ms, brr.rtf, brr.effective_cutoff);
                finished  = std::move(brr.left_48k);
                audio_f32 = finished;
                sr        = brr.sample_rate;
            }
        }
        if (cli_wav_bits == 24) {
            return llama_voice::io::write_wav_pcm24(dst_path, audio_f32, sr);
        }
        if (cli_wav_bits == 32) {
            return llama_voice::io::write_wav_f32(dst_path, audio_f32, sr);
        }
        std::vector<int16_t> pcm;
        llama_voice::dsp::StudioFxChain::float_to_pcm16(audio_f32, pcm);
        return llama_voice::io::write_audio_file(dst_path, pcm, sr);
    };

    // 0a-ab. Native Audiobook Chapter Batch Mode (--batch-chapters <file.txt|md>)
    if (!batch_chapters_path.empty()) {
        std::ifstream ifs(batch_chapters_path);
        if (!ifs) {
            std::fprintf(stderr, "Error reading chapter file: %s\n", batch_chapters_path.c_str());
            return EXIT_FAILURE;
        }
        std::ostringstream raw_ss;
        raw_ss << ifs.rdbuf();
        const auto chapters = llama_voice::parse_audiobook_chapters(raw_ss.str());
        if (chapters.empty()) {
            std::fprintf(stderr, "Error: no spoken paragraphs found in %s\n", batch_chapters_path.c_str());
            return EXIT_FAILURE;
        }
        if (out_path.empty()) out_path = "audiobook.wav";

        std::string err;
        std::string eng_name;
        uint32_t base_sr = 24000;
        std::function<bool(const std::string &, std::vector<float> &, uint32_t &)> synth_clause;

        llama_voice::KaleTtsModel kale_ab;
        llama_voice::KaleSynthOptions kale_ab_opts;
        llama_voice::KokoroTtsModel kokoro_ab;
        llama_voice::KokoroSynthOptions kokoro_ab_opts;
        llama_voice::Qwen3TtsModel qwen_ab;
        llama_voice::Qwen3TtsSynthOptions qwen_ab_opts;
        llama_voice::BreezeTtsModel breeze_ab;
        llama_voice::BreezeTtsSynthOptions breeze_ab_opts;
        llama_voice::ReverbPipeline reverb_ab;
        llama_voice::VoiceProfile reverb_ab_voice;

        if (!kale_path.empty()) {
            llama_voice::KaleLoadOptions kopts;
            kopts.cpu_threads = lopts.cpu_threads;
            if (!kale_ab.load(kale_path, kopts, &err)) {
                std::fprintf(stderr, "Error loading Kale-TTS Nano: %s\n", err.c_str());
                return EXIT_FAILURE;
            }
            kale_ab_opts.voice     = voice_path.empty() ? "kenzie" : voice_path;
            kale_ab_opts.speed     = speed_set ? sopts.sampler.speed : 1.16f;
            kale_ab_opts.rng_seed  = static_cast<uint64_t>(sopts.sampler.seed);
            kale_ab_opts.studio_fx = sopts.studio_fx;
            eng_name = "kale-nano";
            synth_clause = [&](const std::string & clause, std::vector<float> & out_f32, uint32_t & out_sr) -> bool {
                auto r = kale_ab.synthesize(clause, kale_ab_opts);
                out_f32 = std::move(r.audio);
                out_sr  = r.sample_rate;
                return !out_f32.empty();
            };
        } else if (!kokoro_path.empty()) {
            llama_voice::KokoroLoadOptions kopts;
            kopts.use_vulkan  = lopts.use_vulkan && !lopts.vocoder_force_cpu;
            kopts.gpu_device  = lopts.gpu_device;
            kopts.cpu_threads = lopts.cpu_threads;
            if (!kokoro_ab.load(kokoro_path, kopts, &err)) {
                std::fprintf(stderr, "Error loading Kokoro-82M: %s\n", err.c_str());
                return EXIT_FAILURE;
            }
            kokoro_ab_opts.voice       = voice_path.empty() ? "af_heart" : voice_path;
            kokoro_ab_opts.speed       = speed_set ? sopts.sampler.speed : 1.0f;
            kokoro_ab_opts.rng_seed    = static_cast<uint64_t>(sopts.sampler.seed);
            kokoro_ab_opts.is_phonemes = is_ipa;
            kokoro_ab_opts.studio_fx   = sopts.studio_fx;
            eng_name = "kokoro-82m";
            synth_clause = [&](const std::string & clause, std::vector<float> & out_f32, uint32_t & out_sr) -> bool {
                auto r = kokoro_ab.synthesize(clause, kokoro_ab_opts);
                out_f32 = std::move(r.audio);
                out_sr  = r.sample_rate;
                return !out_f32.empty();
            };
        } else if (!qwen3_tts_path.empty()) {
            if (qwen3_dec_path.empty()) {
                const auto parent = std::filesystem::path(qwen3_tts_path).parent_path();
                for (const char * cand : {"qwen3-tts-decoder-12hz-f16.gguf", "qwen3-tts-decoder-12hz-q8_0.gguf", "qwen3-tts-decoder-12hz-f32.gguf"}) {
                    const auto p = parent / cand;
                    if (std::filesystem::exists(p)) { qwen3_dec_path = p.string(); break; }
                }
            }
            llama_voice::Qwen3TtsLoadOptions qopts;
            qopts.use_vulkan        = lopts.use_vulkan;
            qopts.gpu_device        = lopts.gpu_device;
            qopts.cpu_threads       = lopts.cpu_threads;
            qopts.decoder_force_cpu = lopts.vocoder_force_cpu;
            if (qwen3_dec_path.empty() || !qwen_ab.load(qwen3_tts_path, qwen3_dec_path, qopts, &err)) {
                std::fprintf(stderr, "Error loading Qwen3-TTS: %s\n", err.empty() ? "missing --qwen3-dec" : err.c_str());
                return EXIT_FAILURE;
            }
            qwen_ab_opts.speaker            = voice_path.empty() ? "ryan" : voice_path;
            qwen_ab_opts.language           = lang_set ? lang : "auto";
            qwen_ab_opts.instruct           = qwen3_instruct;
            qwen_ab_opts.non_streaming_mode = !qwen3_text_stream;
            qwen_ab_opts.seed               = sopts.sampler.seed;
            qwen_ab_opts.studio_fx          = sopts.studio_fx;
            eng_name = "qwen3-tts-12hz";
            synth_clause = [&](const std::string & clause, std::vector<float> & out_f32, uint32_t & out_sr) -> bool {
                auto r = qwen_ab.synthesize(clause, qwen_ab_opts);
                out_f32 = std::move(r.audio);
                out_sr  = r.sample_rate;
                return !out_f32.empty();
            };
        } else if (!breeze_tts_path.empty()) {
            const auto parent = std::filesystem::path(breeze_tts_path).parent_path();
            if (breeze_dec_path.empty()) {
                for (const auto & p : {parent / "qwen3-tts-decoder-12hz-f16.gguf",
                                       parent / "breeze-tts-2-decoder-12hz-f16.gguf",
                                       parent.parent_path() / "qwen3-tts" / "qwen3-tts-decoder-12hz-f16.gguf"}) {
                    if (std::filesystem::exists(p)) { breeze_dec_path = p.string(); break; }
                }
            }
            const std::string eff_ref_wav  = !ref_wav_path.empty() ? ref_wav_path : clone_wav_path;
            const std::string eff_ref_text = !ref_text.empty() ? ref_text : clone_text;
            if (breeze_enc_path.empty() && !eff_ref_wav.empty()) {
                for (const char * cand : {"breeze-tts-2-encoder-12hz-f16.gguf", "qwen3-tts-encoder-12hz-f16.gguf"}) {
                    const auto p = parent / cand;
                    if (std::filesystem::exists(p)) { breeze_enc_path = p.string(); break; }
                }
            }
            llama_voice::BreezeTtsLoadOptions bopts;
            bopts.use_vulkan        = lopts.use_vulkan;
            bopts.gpu_device        = lopts.gpu_device;
            bopts.cpu_threads       = lopts.cpu_threads;
            bopts.decoder_force_cpu = lopts.vocoder_force_cpu;
            if (breeze_dec_path.empty() || !breeze_ab.load(breeze_tts_path, breeze_dec_path, breeze_enc_path, bopts, &err)) {
                std::fprintf(stderr, "Error loading Breeze-TTS-2: %s\n", err.empty() ? "missing --breeze-dec" : err.c_str());
                return EXIT_FAILURE;
            }
            breeze_ab_opts.speaker            = voice_path.empty() ? "S0" : voice_path;
            breeze_ab_opts.instruct           = qwen3_instruct;
            breeze_ab_opts.ref_wav_path       = eff_ref_wav;
            breeze_ab_opts.ref_text           = eff_ref_text;
            breeze_ab_opts.guidance_scale     = guidance_set ? sopts.sampler.guidance_scale : 2.0f;
            breeze_ab_opts.guidance_scale_ref = guidance_ref;
            breeze_ab_opts.guidance_scale_ins = guidance_ins;
            breeze_ab_opts.seed               = static_cast<uint32_t>(sopts.sampler.seed);
            breeze_ab_opts.studio_fx          = sopts.studio_fx;
            eng_name = "breeze-tts-2";
            synth_clause = [&](const std::string & clause, std::vector<float> & out_f32, uint32_t & out_sr) -> bool {
                auto r = breeze_ab.synthesize(clause, breeze_ab_opts);
                out_f32 = std::move(r.audio);
                out_sr  = r.sample_rate;
                return !out_f32.empty();
            };
        } else if (!reverb_path.empty() && !dac_path.empty()) {
            const bool zero_ref = (voice_path.empty() || voice_path == "none" || voice_path == "auto" || voice_path == "design");
            if (!zero_ref) {
                if (!reverb_ab_voice.load_auto(voice_path, &err)) {
                    std::fprintf(stderr, "Error loading voice: %s\n", err.c_str());
                    return EXIT_FAILURE;
                }
            } else {
                reverb_ab_voice.name     = voice_path.empty() ? "voice_design" : voice_path;
                reverb_ab_voice.language = lang_set ? lang : "en";
            }
            if (lang_set) sopts.language = lang;
            if (!reverb_ab.load(reverb_path, dac_path, lopts, &err)) {
                std::fprintf(stderr, "Error loading Reverb/OmniVoice pipeline: %s\n", err.c_str());
                return EXIT_FAILURE;
            }
            eng_name = reverb_ab.acoustic_model().is_omnivoice() ? "omnivoice" : "reverb-tts";
            synth_clause = [&](const std::string & clause, std::vector<float> & out_f32, uint32_t & out_sr) -> bool {
                auto r = reverb_ab.synthesize(clause, reverb_ab_voice, sopts);
                out_f32 = std::move(r.audio_f32);
                out_sr  = r.sample_rate;
                return !out_f32.empty();
            };
        } else {
            std::fprintf(stderr, "Error: --batch-chapters requires a TTS model (--kale, --kokoro, --qwen3-tts, --breeze-tts, or --reverb/--omnivoice + --dac)\n");
            return EXIT_FAILURE;
        }

        llama_voice::SpeechRestorerModel ab_restorer;
        bool use_ab_restore = false;
        if (!restore_path.empty()) {
            llama_voice::SpeechRestorerLoadOptions ropts;
            ropts.use_vulkan  = lopts.use_vulkan;
            ropts.gpu_device  = lopts.gpu_device;
            ropts.cpu_threads = lopts.cpu_threads;
            if (!ab_restorer.load(restore_path, ropts, &err)) {
                std::fprintf(stderr, "Error loading LavaSR v2 restorer: %s\n", err.c_str());
                return EXIT_FAILURE;
            }
            use_ab_restore = true;
        }

        const auto t_ab0 = std::chrono::steady_clock::now();
        std::vector<float> full_audio;
        uint32_t final_sr = 0;
        std::vector<llama_voice::AudiobookChapterTiming> timings;
        timings.reserve(chapters.size());

        for (size_t ci = 0; ci < chapters.size(); ++ci) {
            const auto & ch = chapters[ci];
            std::vector<float> ch_audio;
            uint32_t ch_sr = base_sr;
            size_t ch_chars = 0;
            for (size_t pi = 0; pi < ch.paragraphs.size(); ++pi) {
                const auto clauses = llama_voice::StreamChunker::split_for_synthesis(ch.paragraphs[pi], {}, false);
                for (size_t ki = 0; ki < clauses.size(); ++ki) {
                    if (clauses[ki].empty()) continue;
                    ch_chars += clauses[ki].size();
                    std::vector<float> seg;
                    uint32_t seg_sr = 24000;
                    if (!synth_clause(clauses[ki], seg, seg_sr)) continue;
                    ch_sr = seg_sr;
                    if (!ch_audio.empty()) {
                        // Gentle 80 ms inter-clause pause inside a paragraph
                        ch_audio.insert(ch_audio.end(), static_cast<size_t>(ch_sr * 80 / 1000), 0.0f);
                    }
                    ch_audio.insert(ch_audio.end(), seg.begin(), seg.end());
                }
                if (pi + 1 < ch.paragraphs.size() && !ch_audio.empty() && para_pause_ms > 0) {
                    ch_audio.insert(ch_audio.end(), static_cast<size_t>(ch_sr * para_pause_ms / 1000), 0.0f);
                }
            }
            if (use_ab_restore && !ch_audio.empty()) {
                llama_voice::SpeechRestoreOptions ro;
                ro.lr_cutoff_hz = restore_cutoff_hz;
                auto rr = ab_restorer.restore(ch_audio, ch_sr, ro);
                if (!rr.audio_48k.empty()) {
                    ch_audio = std::move(rr.audio_48k);
                    ch_sr    = rr.sample_rate;
                }
            }
            if (final_sr == 0) final_sr = ch_sr;
            if (ci > 0 && !full_audio.empty() && chapter_pause_ms > 0) {
                full_audio.insert(full_audio.end(), static_cast<size_t>(final_sr * chapter_pause_ms / 1000), 0.0f);
            }
            const double start_s = static_cast<double>(full_audio.size()) / std::max<uint32_t>(1, final_sr);
            full_audio.insert(full_audio.end(), ch_audio.begin(), ch_audio.end());
            const double end_s = static_cast<double>(full_audio.size()) / std::max<uint32_t>(1, final_sr);
            llama_voice::AudiobookChapterTiming tm;
            tm.index      = ch.index;
            tm.title      = ch.title;
            tm.start_s    = start_s;
            tm.end_s      = end_s;
            tm.duration_s = end_s - start_s;
            tm.char_count = ch_chars;
            timings.push_back(std::move(tm));
            std::fprintf(stderr, "[Audiobook] Chapter %d/%zu \"%s\": %.2fs (%.2f..%.2fs, %zu chars)\n",
                         ch.index, chapters.size(), ch.title.c_str(),
                         timings.back().duration_s, start_s, end_s, ch_chars);
        }

        if (full_audio.empty() || final_sr == 0) {
            std::fprintf(stderr, "Error: audiobook synthesis produced empty audio\n");
            return EXIT_FAILURE;
        }
        if (!write_cli_tts_audio(out_path, full_audio, final_sr)) {
            std::fprintf(stderr, "Error writing audiobook audio: %s\n", out_path.c_str());
            return EXIT_FAILURE;
        }
        const double total_s = static_cast<double>(full_audio.size()) / final_sr;
        const std::string chapters_json_path = out_path + ".chapters.json";
        const std::string chapters_json = llama_voice::format_audiobook_chapters_json(
            timings, total_s, final_sr, std::filesystem::path(out_path).filename().string());
        {
            std::ofstream ofs(chapters_json_path, std::ios::binary);
            if (!ofs || !(ofs << chapters_json)) {
                std::fprintf(stderr, "Error writing chapters JSON: %s\n", chapters_json_path.c_str());
                return EXIT_FAILURE;
            }
        }
        const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ab0).count();
        const double rtf = (wall_ms / 1000.0) / std::max(1e-6, total_s);
        if (json_stats) {
            std::printf("{\"engine\":\"%s\",\"mode\":\"batch-chapters\",\"chapters\":%zu,\"wav_bits\":%d,\"sample_rate\":%u,\"restored\":%s,\"audio_s\":%.4f,\"total_ms\":%.2f,\"rtf\":%.4f,\"out\":\"%s\",\"chapters_json\":\"%s\",\"peak_rss_mb\":%.1f}\n",
                        eng_name.c_str(), timings.size(), cli_wav_bits, final_sr,
                        use_ab_restore ? "true" : "false", total_s, wall_ms, rtf,
                        out_path.c_str(), chapters_json_path.c_str(), max_rss_mb());
        } else {
            std::printf("Audiobook synthesized %s + %s (%zu chapters, %.2fs @ %uHz %d-bit, engine=%s%s, %.1f ms, RTF=%.4f, %.1fx RT)\n",
                        out_path.c_str(), chapters_json_path.c_str(), timings.size(),
                        total_s, final_sr, cli_wav_bits, eng_name.c_str(),
                        use_ab_restore ? "+lavasr" : "", wall_ms, rtf, 1.0 / std::max(1e-6, rtf));
        }
        return EXIT_SUCCESS;
    }

    // 0a-q. Native Zero-Python GGUF Quantizer (--quantize <in.gguf> <out.gguf> <type>)
    if (!quant_in_path.empty()) {
        llama_voice::GgufQuantizeOptions qopts;
        qopts.target_type    = quant_type;
        qopts.cp_target_type = quant_cp_type;
        qopts.n_threads      = lopts.cpu_threads;
        if (!quant_recipe.empty()) {
            std::string rerr;
            if (!llama_voice::apply_quantize_recipe(quant_recipe, qopts, &rerr)) {
                std::fprintf(stderr, "Error parsing --quantize-recipe: %s\n", rerr.c_str());
                return EXIT_FAILURE;
            }
        }
        auto qres = llama_voice::quantize_gguf_file(quant_in_path, quant_out_path, qopts);
        if (!qres.ok) {
            std::fprintf(stderr, "Error quantizing GGUF: %s\n", qres.error.c_str());
            return EXIT_FAILURE;
        }
        const double in_mb  = static_cast<double>(qres.input_bytes) / (1024.0 * 1024.0);
        const double out_mb = static_cast<double>(qres.output_bytes) / (1024.0 * 1024.0);
        const double pct    = (in_mb > 0.0) ? ((1.0 - out_mb / in_mb) * 100.0) : 0.0;
        std::string tlabel = quant_cp_type.empty() ? quant_type : (quant_type + "+cp:" + quant_cp_type);
        if (!quant_recipe.empty()) tlabel += "[" + quant_recipe + "]";
        if (json_stats) {
            std::printf("{\"ok\":true,\"type\":\"%s\",\"total_tensors\":%d,\"quant_tensors\":%d,\"in_mib\":%.2f,\"out_mib\":%.2f,\"reduction_pct\":%.1f,\"elapsed_ms\":%.1f}\n",
                        tlabel.c_str(), qres.total_tensors, qres.quant_tensors, in_mb, out_mb, pct, qres.elapsed_ms);
        } else {
            std::fprintf(stderr, "[Quantize] %s -> %s (%s): %d/%d tensors quantized | %.2f MiB -> %.2f MiB (-%.1f%%) in %.1f ms\n",
                         quant_in_path.c_str(), quant_out_path.c_str(), tlabel.c_str(),
                         qres.quant_tensors, qres.total_tensors, in_mb, out_mb, pct, qres.elapsed_ms);
        }
        return EXIT_SUCCESS;
    }

    // 0a-aec. Native Software Acoustic Echo Canceller (--aec --aec-ref <ref.wav> --in <mic.wav> --out <clean.wav> [--denoise <dpdfnet.gguf>])
    if (use_aec) {
        if (in_wav_path.empty() || aec_ref_path.empty() || out_path.empty()) {
            std::fprintf(stderr, "Error: --aec requires --in <mic.wav>, --aec-ref <ref.wav>, and --out <clean.wav>\n");
            return EXIT_FAILURE;
        }
        std::vector<float> mic_audio, ref_audio;
        uint32_t mic_sr = 0, ref_sr = 0;
        if (!llama_voice::io::read_audio_file(in_wav_path, mic_audio, mic_sr) ||
            !llama_voice::io::read_audio_file(aec_ref_path, ref_audio, ref_sr)) {
            std::fprintf(stderr, "Error reading AEC input or reference audio\n");
            return EXIT_FAILURE;
        }
        if (ref_sr != mic_sr && ref_sr > 0 && mic_sr > 0) {
            ref_audio = llama_voice::dsp::resample_sinc(ref_audio, ref_sr, mic_sr);
        }
        llama_voice::dsp::AecConfig acfg;
        acfg.sample_rate = 16000;
        acfg.tail_ms     = aec_tail_ms;
        acfg.delay_ms    = aec_delay_ms;
        acfg.auto_delay  = (aec_delay_ms == 0);
        llama_voice::dsp::AcousticEchoCanceller aec(acfg);
        llama_voice::dsp::AecStats ast{};
        auto clean_f = aec.cancel_offline(mic_audio, ref_audio, static_cast<int>(mic_sr), &ast);

        double dp_ms = 0.0;
        if (!denoise_path.empty() && llama_voice::DpdfNetModel::is_dpdfnet_gguf(denoise_path)) {
            llama_voice::DpdfNetModel dp;
            std::string err;
            if (!dp.load(denoise_path, &err)) {
                std::fprintf(stderr, "Error loading DPDFNet GGUF for post-AEC cascade: %s\n", err.c_str());
                return EXIT_FAILURE;
            }
            llama_voice::DpdfNetStats dst{};
            clean_f = dp.denoise(clean_f, static_cast<int>(mic_sr), denoise_attn_db, denoise_natural, &dst);
            dp_ms = dst.total_ms;
        }
        std::vector<int16_t> clean_pcm(clean_f.size());
        for (size_t i = 0; i < clean_f.size(); ++i) {
            clean_pcm[i] = static_cast<int16_t>(std::lrintf(std::clamp(clean_f[i], -1.0f, 1.0f) * 32767.0f));
        }
        if (!llama_voice::io::write_audio_file(out_path, clean_pcm, mic_sr)) {
            std::fprintf(stderr, "Error writing AEC output audio: %s\n", out_path.c_str());
            return EXIT_FAILURE;
        }
        if (json_stats) {
            std::printf("{\"engine\":\"pbfdaf_aec\",\"erle_db\":%.2f,\"detected_delay_ms\":%.1f,\"delay_conf\":%.3f,\"shadow_copies\":%d,\"shadow_resets\":%d,\"aec_ms\":%.2f,\"dpdfnet_ms\":%.2f,\"audio_s\":%.4f,\"vram_mb\":0}\n",
                        ast.erle_db, ast.detected_delay_ms, ast.delay_confidence, ast.shadow_copies, ast.shadow_resets, ast.total_ms, dp_ms, ast.audio_s);
        } else {
            std::fprintf(stderr, "[AEC] ERLE=%.2f dB delay=%.1fms (conf=%.2f) copies=%d resets=%d audio=%.2fs -> %s in %.2f ms%s (vram=0MB)\n",
                         ast.erle_db, ast.detected_delay_ms, ast.delay_confidence, ast.shadow_copies, ast.shadow_resets,
                         ast.audio_s, out_path.c_str(), ast.total_ms,
                         dp_ms > 0.0 ? (" + DPDFNet " + std::to_string(static_cast<int>(std::lround(dp_ms))) + " ms").c_str() : "");
        }
        return EXIT_SUCCESS;
    }

    // 0a. Native Speech Denoiser mode (--denoise <dpdfnet_or_isolator.gguf> --in <noisy.wav> --out <clean.wav>)
    if (!denoise_path.empty()) {
        if (in_wav_path.empty() || out_path.empty()) {
            std::fprintf(stderr, "Error: --denoise requires --in <noisy.wav> and --out <clean.wav>\n");
            return EXIT_FAILURE;
        }
        std::vector<float> audio;
        uint32_t sr = 0;
        if (!llama_voice::io::read_audio_file(in_wav_path, audio, sr)) {
            std::fprintf(stderr, "Error reading audio file: %s\n", in_wav_path.c_str());
            return EXIT_FAILURE;
        }

        if (llama_voice::DpdfNetModel::is_dpdfnet_gguf(denoise_path)) {
            llama_voice::DpdfNetModel dp;
            std::string err;
            if (!dp.load(denoise_path, &err)) {
                std::fprintf(stderr, "Error loading DPDFNet GGUF: %s\n", err.c_str());
                return EXIT_FAILURE;
            }
            llama_voice::DpdfNetStats st;
            float eff_attn_db = denoise_attn_db;
            if (eff_attn_db < 0.0f && denoise_blend < 0.999f) {
                const float alpha = std::clamp(1.0f - denoise_blend, 1e-4f, 1.0f);
                eff_attn_db = -20.0f * std::log10(alpha);
            }
            auto clean_f = denoise_adaptive
                ? dp.denoise_adaptive(audio, static_cast<int>(sr), llama_voice::DpdfNetAdaptiveOptions{}, denoise_natural, &st)
                : dp.denoise(audio, static_cast<int>(sr), eff_attn_db, denoise_natural, &st);
            std::vector<int16_t> clean_pcm(clean_f.size());
            for (size_t i = 0; i < clean_f.size(); ++i) {
                clean_pcm[i] = static_cast<int16_t>(std::lrintf(std::clamp(clean_f[i], -1.0f, 1.0f) * 32767.0f));
            }
            if (!llama_voice::io::write_audio_file(out_path, clean_pcm, sr)) {
                std::fprintf(stderr, "Error writing audio file: %s\n", out_path.c_str());
                return EXIT_FAILURE;
            }
            const double rtf = (st.total_ms / 1000.0) / (st.audio_s > 1e-6 ? st.audio_s : 1e-6);
            if (json_stats) {
                std::printf("{\"engine\":\"dpdfnet\",\"profile\":\"%s\",\"backend\":\"%s\",\"quant\":\"%s\",\"in_sr\":%u,\"model_sr\":%d,\"dprnn_blocks\":%d,\"audio_s\":%.4f,\"stft_ms\":%.2f,\"infer_ms\":%.2f,\"istft_ms\":%.2f,\"total_ms\":%.2f,\"rtf\":%.5f,\"vram_mb\":0,\"peak_rss_mb\":%.1f}\n",
                            dp.config().profile.c_str(), dp.backend_name().c_str(), dp.config().quant.c_str(),
                            sr, dp.config().sample_rate, dp.config().dprnn_blocks,
                            st.audio_s, st.stft_ms, st.infer_ms, st.istft_ms, st.total_ms, rtf, max_rss_mb());
            } else {
                std::fprintf(stderr, "[DPDFNet] backend=%s profile=%s sr=%u->%dHz dprnn=%d quant=%s audio=%.2fs -> %s in %.2f ms (RTF=%.4f, %.1fx RT, stft=%.1fms infer=%.1fms istft=%.1fms, vram=0MB, rss=%.1fMB)\n",
                             dp.backend_name().c_str(), dp.config().profile.c_str(), sr, dp.config().sample_rate,
                             dp.config().dprnn_blocks, dp.config().quant.c_str(),
                             st.audio_s, out_path.c_str(), st.total_ms, rtf, 1.0 / std::max(1e-6, rtf),
                             st.stft_ms, st.infer_ms, st.istft_ms, max_rss_mb());
            }
            return EXIT_SUCCESS;
        }

        llama_voice::VoiceIsolatorModel iso;
        llama_voice::VoiceIsolatorLoadOptions iopts;
        iopts.use_vulkan  = lopts.use_vulkan;
        iopts.gpu_device  = lopts.gpu_device;
        iopts.cpu_threads = lopts.cpu_threads;
        std::string err;
        if (!iso.load(denoise_path, iopts, &err)) {
            std::fprintf(stderr, "Error loading VoiceIsolator GGUF: %s\n", err.c_str());
            return EXIT_FAILURE;
        }
        std::vector<int16_t> in_pcm(audio.size());
        for (size_t i = 0; i < audio.size(); ++i) {
            in_pcm[i] = static_cast<int16_t>(std::lround(std::clamp(audio[i], -1.0f, 1.0f) * 32767.0f));
        }
        llama_voice::VoiceIsolatorStats st;
        auto clean_pcm = iso.isolate_pcm16(in_pcm, static_cast<int>(sr), denoise_blend, &st);
        if (!llama_voice::io::write_audio_file(out_path, clean_pcm, sr)) {
            std::fprintf(stderr, "Error writing WAV: %s\n", out_path.c_str());
            return EXIT_FAILURE;
        }
        const double rtf = (st.total_ms / 1000.0) / (st.audio_s > 1e-6 ? st.audio_s : 1e-6);
        std::fprintf(stderr, "[VoiceIsolator] backend=%s audio=%.2fs -> %s in %.1f ms (RTF=%.3f, bb=%.1fms mamba=%.1fms dec=%.1fms, blend=%.2f, rss=%.1fMB)\n",
                     iso.backend_name().c_str(), st.audio_s, out_path.c_str(), st.total_ms, rtf,
                     st.backbone_ms, st.mamba_ms, st.decode_ms, denoise_blend, max_rss_mb());
        return EXIT_SUCCESS;
    }

    // 0. Wake-Word mode (--wake [--in <audio.wav>])
    if (!wake_path.empty()) {
        llama_voice::WakeWordEngine eng;
        std::string err;
        if (!eng.load(wake_path, &err)) {
            std::fprintf(stderr, "Error loading openWakeWord GGUF: %s\n", err.c_str());
            return EXIT_FAILURE;
        }
        for (const auto & ep : wake_extra_paths) {
            if (!eng.load_extra_classifiers(ep, nullptr, &err)) {
                std::fprintf(stderr, "Error loading --wake-extra GGUF (%s): %s\n", ep.c_str(), err.c_str());
                return EXIT_FAILURE;
            }
        }
        if (in_wav_path.empty()) {
            std::printf("Loaded %s (%zu wake words):", wake_path.c_str(), eng.models().size());
            for (const auto & m : eng.models()) std::printf(" %s", m.name.c_str());
            std::printf("\n");
            return EXIT_SUCCESS;
        }
        std::vector<float> f32;
        uint32_t sr = 0;
        if (!llama_voice::io::read_audio_file(in_wav_path, f32, sr)) {
            std::fprintf(stderr, "Error reading WAV: %s\n", in_wav_path.c_str());
            return EXIT_FAILURE;
        }
        std::vector<int16_t> pcm;
        if (sr == 16000) {
            pcm.resize(f32.size());
            for (size_t i = 0; i < f32.size(); ++i) {
                pcm[i] = static_cast<int16_t>(std::lround(std::clamp(f32[i], -1.0f, 1.0f) * 32767.0f));
            }
        } else {
            const size_t out_n = std::max<size_t>(1, static_cast<size_t>((static_cast<uint64_t>(f32.size()) * 16000ULL) / std::max<uint32_t>(1, sr)));
            pcm.resize(out_n);
            for (size_t i = 0; i < out_n; ++i) {
                const double pos = (static_cast<double>(i) * static_cast<double>(sr)) / 16000.0;
                const size_t i0 = std::min(f32.size() - 1, static_cast<size_t>(pos));
                const size_t i1 = std::min(f32.size() - 1, i0 + 1);
                const double frac = pos - static_cast<double>(i0);
                const float s = static_cast<float>(f32[i0] * (1.0 - frac) + f32[i1] * frac);
                pcm[i] = static_cast<int16_t>(std::lround(std::clamp(s, -1.0f, 1.0f) * 32767.0f));
            }
        }
        if (!wake_embed_out.empty()) {
            const auto emb = eng.extract_embeddings_16k(pcm);
            std::ofstream ofs(wake_embed_out, std::ios::binary);
            if (!ofs) {
                std::fprintf(stderr, "Error opening --wake-embed-out: %s\n", wake_embed_out.c_str());
                return EXIT_FAILURE;
            }
            if (!emb.empty()) {
                ofs.write(reinterpret_cast<const char *>(emb.data()), static_cast<std::streamsize>(emb.size() * sizeof(float)));
            }
            std::printf("Wrote %zu frames (%zu floats) to %s\n", emb.size() / 96, emb.size(), wake_embed_out.c_str());
            return EXIT_SUCCESS;
        }
        std::vector<std::string> targets;
        if (!wake_word.empty()) {
            targets.push_back(wake_word);
        } else {
            for (const auto & m : eng.models()) targets.push_back(m.name);
        }
        llama_voice::WakeWordConfig wcfg;
        wcfg.threshold          = wake_thresh;
        wcfg.filtered_threshold = std::min(wake_thresh, 0.40f);
        wcfg.enable_room_filter = wake_room_filter;
        llama_voice::WakeWordSession sess(eng, targets, wcfg);

        const auto t0 = std::chrono::steady_clock::now();
        std::vector<llama_voice::WakeWordDetection> all_hits;
        for (size_t off = 0; off < pcm.size(); off += 1280) {
            const size_t n = std::min<size_t>(1280, pcm.size() - off);
            auto hits = sess.process(std::span<const int16_t>(pcm.data() + off, n));
            all_hits.insert(all_hits.end(), hits.begin(), hits.end());
        }
        const double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const double audio_s  = static_cast<double>(pcm.size()) / 16000.0;
        const double rtf      = (total_ms / 1000.0) / (audio_s > 1e-6 ? audio_s : 1e-6);

        if (json_stats) {
            std::printf("{\"engine\":\"openwakeword\",\"audio_s\":%.4f,\"total_ms\":%.2f,\"rtf\":%.5f,\"hits\":%zu,\"peak_rss_mb\":%.1f,\"peaks\":{",
                        audio_s, total_ms, rtf, all_hits.size(), max_rss_mb());
            for (size_t i = 0; i < targets.size(); ++i) {
                std::printf("%s\"%s\":%.6f", i ? "," : "", targets[i].c_str(), sess.peak_score(targets[i]));
            }
            std::printf("}}\n");
        } else {
            std::printf("[Wake CPU] audio=%.2fs in %.2f ms (%.1fx RT, hits=%zu, peak_rss=%.1fMB)\n",
                        audio_s, total_ms, 1.0 / rtf, all_hits.size(), max_rss_mb());
            for (const auto & nm : targets) {
                std::printf("  %-14s peak=%.6f%s\n", nm.c_str(), sess.peak_score(nm),
                            sess.peak_score(nm) > wake_thresh ? "  [DETECTED]" : "");
            }
        }
        return EXIT_SUCCESS;
    }

    // 0b. Standalone Speaker ID / Verification mode (--speaker-id without --stt)
    if (!speaker_id_path.empty() && stt_path.empty()) {
        if (in_wav_path.empty()) {
            std::fprintf(stderr, "Error: --speaker-id requires --in <audio>\n");
            return EXIT_FAILURE;
        }
        llama_voice::SpeakerIdModel spk;
        llama_voice::SpeakerIdLoadOptions sopts_id;
        sopts_id.use_vulkan  = lopts.use_vulkan;
        sopts_id.gpu_device  = lopts.gpu_device;
        sopts_id.cpu_threads = lopts.cpu_threads;
        std::string err;
        if (!spk.load(speaker_id_path, sopts_id, &err)) {
            std::fprintf(stderr, "Error loading Speaker ID model: %s\n", err.c_str());
            return EXIT_FAILURE;
        }
        for (const auto & kv : speaker_refs) {
            std::vector<float> ref_a;
            uint32_t ref_sr = 0;
            if (!llama_voice::io::read_audio_file(kv.second, ref_a, ref_sr)) {
                std::fprintf(stderr, "Error reading speaker ref %s: %s\n", kv.first.c_str(), kv.second.c_str());
                return EXIT_FAILURE;
            }
            auto er = spk.embed(ref_a, ref_sr);
            spk.enroll(kv.first, er.embedding);
        }
        std::vector<float> audio;
        uint32_t sr = 0;
        if (!llama_voice::io::read_audio_file(in_wav_path, audio, sr)) {
            std::fprintf(stderr, "Error reading audio file: %s\n", in_wav_path.c_str());
            return EXIT_FAILURE;
        }
        if (warmup) (void) spk.embed(audio, sr);
        auto res = spk.embed(audio, sr);
        if (!out_path.empty()) {
            std::FILE * f = std::fopen(out_path.c_str(), "wb");
            if (!f || std::fwrite(res.embedding.data(), sizeof(float), res.embedding.size(), f) != res.embedding.size()) {
                std::fprintf(stderr, "Error writing speaker embedding: %s\n", out_path.c_str());
                if (f) std::fclose(f);
                return EXIT_FAILURE;
            }
            std::fclose(f);
        }
        auto match = spk.gallery_size() > 0 ? spk.identify(res.embedding, 0.35f) : llama_voice::SpeakerMatch{"unknown", 0.0f, 0.0f, {}, -1.0f};
        if (json_stats) {
            std::printf("{\"engine\":\"wespeaker-resnet34\",\"backend\":\"%s\",\"emb_dim\":%u,\"audio_s\":%.4f,\"fbank_ms\":%.2f,\"infer_ms\":%.2f,\"total_ms\":%.2f,\"speaker\":\"%s\",\"score\":%.4f,\"peak_rss_mb\":%.1f}\n",
                        spk.backend_name().c_str(), spk.emb_dim(), res.audio_s, res.fbank_ms, res.infer_ms, res.total_ms,
                        match.name.c_str(), match.score, max_rss_mb());
        } else {
            std::printf("[SpeakerID %s] audio=%.2fs dim=%u | fbank=%.1fms infer=%.1fms TOTAL=%.1fms (%.1fx RT, peak_rss=%.1fMB)",
                        spk.backend_name().c_str(), res.audio_s, spk.emb_dim(), res.fbank_ms, res.infer_ms, res.total_ms,
                        res.audio_s / (res.total_ms / 1000.0 + 1e-9), max_rss_mb());
            if (spk.gallery_size() > 0) {
                std::printf(" | match=%s (cos=%.4f)", match.name.c_str(), match.score);
            }
            std::printf("\n");
        }
        return EXIT_SUCCESS;
    }

    // 1. STT mode (--stt / --whisper + --in, auto-detects Whisper vs Moonshine)
    if (!stt_path.empty() && clone_enc_path.empty()) {
        if (in_wav_path.empty()) { print_usage(argv[0]); return EXIT_FAILURE; }
        std::vector<float> audio;
        uint32_t sr = 0;
        if (!llama_voice::io::read_audio_file(in_wav_path, audio, sr)) {
            std::fprintf(stderr, "Error reading audio file: %s\n", in_wav_path.c_str());
            return EXIT_FAILURE;
        }
        std::string err;
        if (!stt_hotwords_file.empty()) {
            auto parsed = llama_voice::parse_hotwords_file(stt_hotwords_file);
            stt_hotwords.insert(stt_hotwords.end(), parsed.begin(), parsed.end());
        }
        auto json_esc = [](const std::string & s) -> std::string {
            std::string out;
            out.reserve(s.size() + 8);
            for (unsigned char c : s) {
                if (c == '"') out += "\\\"";
                else if (c == '\\') out += "\\\\";
                else if (c == '\n') out += "\\n";
                else if (c == '\r') out += "\\r";
                else if (c == '\t') out += "\\t";
                else if (c >= 0x20) out.push_back(static_cast<char>(c));
            }
            return out;
        };
        if (llama_voice::CohereAsrModel::is_cohere_asr_gguf(stt_path)) {
            const bool want_diar = !speaker_id_path.empty() && (diarize || !speaker_refs.empty());
            const bool want_wts  = stt_word_timestamps || stt_timestamps || want_diar ||
                                   (response_fmt == "srt" || response_fmt == "vtt" || response_fmt == "verbose_json");
            llama_voice::CohereAsrModel cohere;
            llama_voice::CohereAsrLoadOptions copts;
            copts.use_vulkan  = lopts.use_vulkan;
            copts.gpu_device  = lopts.gpu_device;
            copts.cpu_threads = lopts.cpu_threads;
            copts.load_align  = want_wts; // skips alignment head (~20-55 MiB) when word timestamps aren't requested!
            if (!cohere.load(stt_path, copts, &err)) {
                std::fprintf(stderr, "Error loading Cohere Transcribe 2.0 STT: %s\n", err.c_str());
                return EXIT_FAILURE;
            }
            if (!stt_hotwords.empty()) cohere.set_weighted_hotwords(stt_hotwords);
            llama_voice::CohereAsrDecodeOptions dopts;
            dopts.language        = lang;
            dopts.clean_mode      = stt_clean_mode;
            dopts.word_timestamps = want_wts;
            dopts.beam_size       = stt_decode_opts.beam_size;
            dopts.hotword_boost   = stt_decode_opts.hotword_boost;
            dopts.phonetic_snap   = stt_phonetic_snap;
            dopts.long_batch_size = stt_batch_size;

            if (in_wav_paths.size() >= 2) {
                const int eff_bs = (stt_batch_size > 0) ? stt_batch_size : 4;
                std::vector<std::vector<float>> audios(in_wav_paths.size());
                std::vector<uint32_t>           srs(in_wav_paths.size(), 16000);
                audios[0] = std::move(audio);
                srs[0]    = sr;
                for (size_t fi = 1; fi < in_wav_paths.size(); ++fi) {
                    if (!llama_voice::io::read_audio_file(in_wav_paths[fi], audios[fi], srs[fi])) {
                        std::fprintf(stderr, "Error reading audio file: %s\n", in_wav_paths[fi].c_str());
                        return EXIT_FAILURE;
                    }
                }
                std::vector<llama_voice::CohereAsrBatchItem> items;
                items.reserve(in_wav_paths.size());
                for (size_t fi = 0; fi < in_wav_paths.size(); ++fi) {
                    items.push_back({audios[fi], srs[fi], dopts});
                }
                if (warmup) (void) cohere.transcribe_batch(items, eff_bs);
                const auto tb0 = std::chrono::steady_clock::now();
                auto bres = cohere.transcribe_batch(items, eff_bs);
                const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
                double total_audio_s = 0.0;
                for (const auto & r : bres) total_audio_s += r.audio_s;
                const double speed_rt = (wall_ms > 1e-6) ? (total_audio_s / (wall_ms / 1000.0)) : 0.0;

                if (response_fmt == "json" || response_fmt == "verbose_json" || json_stats) {
                    std::printf("{\"object\":\"list\",\"engine\":\"cohere_asr_v2\",\"backend\":\"%s\",\"count\":%zu,\"batch_size\":%d,\"audio_s\":%.4f,\"total_ms\":%.2f,\"speed_realtime\":%.2f,\"results\":[",
                                cohere.backend_name().c_str(), bres.size(), eff_bs, total_audio_s, wall_ms, speed_rt);
                    for (size_t fi = 0; fi < bres.size(); ++fi) {
                        std::printf("%s{\"index\":%zu,\"file\":\"%s\",\"audio_s\":%.4f,\"total_ms\":%.2f,\"text\":\"%s\"}",
                                    fi ? "," : "", fi, json_esc(in_wav_paths[fi]).c_str(),
                                    bres[fi].audio_s, bres[fi].total_ms, json_esc(bres[fi].text).c_str());
                    }
                    std::printf("]}\n");
                } else {
                    for (size_t fi = 0; fi < bres.size(); ++fi) {
                        std::printf("[%zu] %s: %s\n", fi, in_wav_paths[fi].c_str(), bres[fi].text.c_str());
                    }
                    std::fprintf(stderr, "Cohere Batch STT (%s, count=%zu, batch=%d): audio=%.2fs in %.1f ms (%.1fx RT)\n",
                                 cohere.backend_name().c_str(), bres.size(), eff_bs, total_audio_s, wall_ms, speed_rt);
                }
                return EXIT_SUCCESS;
            }

            if (stt_stream) {
                llama_voice::CohereAsrStreamOptions s_opts;
                s_opts.language      = lang;
                s_opts.clean_mode    = stt_clean_mode;
                s_opts.set_latency(stt_stream_latency);
                s_opts.step_s        = stt_stream_step_s;
                s_opts.pad_s         = stt_stream_pad_s;
                s_opts.wait_steps    = 2;
                s_opts.phonetic_snap = stt_phonetic_snap && !stt_hotwords.empty();

                auto run_stream_once = [&](bool print_live) {
                    llama_voice::CohereAsrStreamState sst;
                    sst.reset(s_opts);
                    const size_t chunk_n = std::max<size_t>(1, static_cast<size_t>(sr) / 10u); // 100 ms chunks
                    std::vector<llama_voice::CohereAsrStreamUpdate> all_u;
                    for (size_t off = 0; off < audio.size(); off += chunk_n) {
                        const size_t n = std::min(chunk_n, audio.size() - off);
                        auto us = cohere.stream_push(sst, std::span<const float>(audio.data() + off, n), sr);
                        for (auto & u : us) {
                            if (print_live && !json_stats && response_fmt != "json" && !u.new_text.empty()) {
                                std::printf("%5.2fs  [+%.0fms] %s\n", u.audio_time_s, u.compute_ms, u.text.c_str());
                                std::fflush(stdout);
                            }
                            all_u.push_back(std::move(u));
                        }
                    }
                    auto fin = cohere.stream_finish(sst);
                    if (print_live && !json_stats && response_fmt != "json") {
                        std::printf("%5.2fs  [FINAL %.0fms] %s\n", fin.audio_time_s, fin.compute_ms, fin.text.c_str());
                        std::fflush(stdout);
                    }
                    all_u.push_back(std::move(fin));
                    return all_u;
                };

                if (warmup) (void) run_stream_once(false);
                auto updates = run_stream_once(true);
                const auto & fin = updates.back();
                double max_step_ms = 0.0, sum_step_ms = 0.0;
                double first_commit_s = -1.0;
                for (const auto & u : updates) {
                    max_step_ms = std::max(max_step_ms, u.compute_ms);
                    sum_step_ms += u.compute_ms;
                    if (first_commit_s < 0.0 && !u.text.empty()) first_commit_s = u.audio_time_s;
                }
                const double mean_step_ms = updates.empty() ? 0.0 : (sum_step_ms / static_cast<double>(updates.size()));
                const double rtf = (fin.audio_time_s > 1e-6) ? ((fin.total_compute_ms / 1000.0) / fin.audio_time_s) : 0.0;

                if (json_stats || response_fmt == "json") {
                    std::printf("{\"engine\":\"cohere_asr_v2_alignatt\",\"backend\":\"%s\",\"latency\":\"%s\",\"threshold_s\":%.2f,"
                                "\"step_s\":%.2f,\"pad_s\":%.2f,\"audio_s\":%.4f,\"steps\":%zu,\"window_slides\":%d,"
                                "\"first_commit_s\":%.2f,\"mean_step_ms\":%.2f,\"max_step_ms\":%.2f,\"total_compute_ms\":%.2f,"
                                "\"rtf\":%.4f,\"speed_realtime\":%.2f,\"text\":\"%s\"}\n",
                                cohere.backend_name().c_str(),
                                llama_voice::cohere_stream_latency_name(stt_stream_latency),
                                static_cast<double>(s_opts.threshold_s),
                                static_cast<double>(s_opts.step_s),
                                static_cast<double>(s_opts.pad_s),
                                fin.audio_time_s, updates.size(), fin.window_slides,
                                first_commit_s, mean_step_ms, max_step_ms, fin.total_compute_ms,
                                rtf, (rtf > 1e-6) ? (1.0 / rtf) : 0.0, json_esc(fin.text).c_str());
                } else {
                    std::fprintf(stderr, "Cohere AlignAtt Stream (%s, %s thr=%.2fs pad=%.2fs): audio=%.2fs steps=%zu slides=%d first=%.2fs mean=%.1fms max=%.1fms total=%.1fms (%.1fx RT)\n",
                                 cohere.backend_name().c_str(),
                                 llama_voice::cohere_stream_latency_name(stt_stream_latency),
                                 static_cast<double>(s_opts.threshold_s),
                                 static_cast<double>(s_opts.pad_s),
                                 fin.audio_time_s, updates.size(), fin.window_slides,
                                 first_commit_s, mean_step_ms, max_step_ms, fin.total_compute_ms,
                                 (rtf > 1e-6) ? (1.0 / rtf) : 0.0);
                }
                return EXIT_SUCCESS;
            }

            if (warmup) (void) cohere.transcribe(audio, sr, dopts);
            auto res = cohere.transcribe(audio, sr, dopts);
            const double rtf = (res.total_ms / 1000.0) / (res.audio_s > 1e-6 ? res.audio_s : 1e-6);

            auto raw_turns = llama_voice::group_cohere_words_into_turns(res.words, res.text, res.audio_s);
            if (want_diar) {
                llama_voice::SpeakerIdModel spk;
                llama_voice::SpeakerIdLoadOptions sopts_id;
                sopts_id.use_vulkan  = lopts.use_vulkan;
                sopts_id.gpu_device  = lopts.gpu_device;
                sopts_id.cpu_threads = lopts.cpu_threads;
                if (!spk.load(speaker_id_path, sopts_id, &err)) {
                    std::fprintf(stderr, "Error loading Speaker ID model: %s\n", err.c_str());
                    return EXIT_FAILURE;
                }
                for (const auto & kv : speaker_refs) {
                    std::vector<float> ref_a;
                    uint32_t ref_sr = 0;
                    if (llama_voice::io::read_audio_file(kv.second, ref_a, ref_sr)) {
                        spk.enroll(kv.first, spk.embed(ref_a, ref_sr).embedding);
                    }
                }
                // Fallback to pause-based turn segmentation if model has no alignment head
                if (raw_turns.size() <= 1 && res.words.empty()) {
                    const auto spans = llama_voice::split_audio_speech_turns(audio, sr);
                    if (spans.size() >= 2) {
                        raw_turns.clear();
                        for (const auto & [s0, s1] : spans) {
                            auto sub = cohere.transcribe(std::span<const float>(audio.data() + s0, s1 - s0), sr, dopts);
                            if (!sub.text.empty()) {
                                raw_turns.emplace_back(static_cast<double>(s0) / sr, static_cast<double>(s1) / sr, sub.text);
                            }
                        }
                    }
                }
                auto dsegs = llama_voice::merge_adjacent_same_speaker(spk.diarize(audio, sr, raw_turns, 0.45f));
                if (response_fmt == "srt" || response_fmt == "vtt") {
                    std::vector<llama_voice::WhisperSegment> wsegs;
                    wsegs.reserve(dsegs.size());
                    for (const auto & d : dsegs) {
                        wsegs.push_back({d.start_s, d.end_s, d.speaker + ": " + d.text, {}});
                    }
                    const std::string out_s = (response_fmt == "srt")
                        ? llama_voice::WhisperSttModel::format_srt(wsegs)
                        : llama_voice::WhisperSttModel::format_vtt(wsegs);
                    std::printf("%s", out_s.c_str());
                } else if (response_fmt == "json" || response_fmt == "verbose_json" || json_stats) {
                    std::printf("{\"engine\":\"cohere_asr_v2+wespeaker\",\"audio_s\":%.4f,\"total_ms\":%.2f,\"segments\":[",
                                res.audio_s, res.total_ms);
                    for (size_t i = 0; i < dsegs.size(); ++i) {
                        std::printf("%s{\"start\":%.2f,\"end\":%.2f,\"speaker\":\"%s\",\"score\":%.4f,\"text\":\"%s\"}",
                                    i ? "," : "", dsegs[i].start_s, dsegs[i].end_s,
                                    json_esc(dsegs[i].speaker).c_str(), dsegs[i].score, json_esc(dsegs[i].text).c_str());
                    }
                    std::printf("]}\n");
                } else {
                    for (const auto & d : dsegs) {
                        std::printf("[%.2f -> %.2f] %s: %s\n", d.start_s, d.end_s, d.speaker.c_str(), d.text.c_str());
                    }
                }
                return EXIT_SUCCESS;
            }

            if (response_fmt == "srt" || response_fmt == "vtt") {
                std::vector<llama_voice::WhisperSegment> segs;
                for (const auto & [s0, s1, txt] : raw_turns) {
                    segs.push_back({s0, s1, txt, {}});
                }
                const std::string out_s = (response_fmt == "srt")
                    ? llama_voice::WhisperSttModel::format_srt(segs)
                    : llama_voice::WhisperSttModel::format_vtt(segs);
                std::printf("%s", out_s.c_str());
            } else if (json_stats || response_fmt == "json" || response_fmt == "verbose_json") {
                std::printf("{\"engine\":\"cohere_asr_v2\",\"backend\":\"%s\",\"mode\":\"%s\",\"audio_s\":%.4f,"
                            "\"mel_ms\":%.2f,\"encode_ms\":%.2f,\"decode_ms\":%.2f,\"align_ms\":%.2f,\"total_ms\":%.2f,"
                            "\"rtf\":%.4f,\"tokens\":%zu,\"avg_logprob\":%.4f,\"peak_rss_mb\":%.1f,\"text\":\"%s\"",
                            cohere.backend_name().c_str(), dopts.clean_mode ? "clean" : "verbatim",
                            res.audio_s, res.mel_ms, res.encode_ms, res.decode_ms, res.align_ms, res.total_ms, rtf,
                            res.tokens.size(), res.avg_logprob, max_rss_mb(), json_esc(res.text).c_str());
                if (!res.words.empty()) {
                    std::printf(",\"words\":[");
                    for (size_t wi = 0; wi < res.words.size(); ++wi) {
                        std::printf("%s{\"word\":\"%s\",\"start\":%.2f,\"end\":%.2f}",
                                    wi ? "," : "", json_esc(res.words[wi].word).c_str(),
                                    res.words[wi].start_s, res.words[wi].end_s);
                    }
                    std::printf("]");
                }
                std::printf("}\n");
            } else {
                std::printf("%s\n", res.text.c_str());
                if (stt_word_timestamps && !res.words.empty()) {
                    for (const auto & w : res.words) {
                        std::fprintf(stderr, "  [%.2f -> %.2f] %s\n", w.start_s, w.end_s, w.word.c_str());
                    }
                }
                std::fprintf(stderr, "[CohereASR %s %s] audio=%.2fs | mel=%.1fms enc=%.1fms dec=%.1fms align=%.1fms (%zu tok, %zu words) | TOTAL=%.1fms (RTF=%.4f, %.1fx RT, peak_rss=%.1fMB)\n",
                             cohere.backend_name().c_str(), dopts.clean_mode ? "clean" : "verbatim",
                             res.audio_s, res.mel_ms, res.encode_ms, res.decode_ms, res.align_ms,
                             res.tokens.size(), res.words.size(), res.total_ms, rtf, 1.0 / (rtf + 1e-9), max_rss_mb());
            }
            return EXIT_SUCCESS;
        }
        if (llama_voice::WhisperSttModel::is_whisper_gguf(stt_path)) {
            llama_voice::WhisperSttModel whisper;
            llama_voice::WhisperLoadOptions wopts;
            wopts.use_vulkan  = lopts.use_vulkan;
            wopts.gpu_device  = lopts.gpu_device;
            wopts.cpu_threads = lopts.cpu_threads;
            if (!whisper.load(stt_path, wopts, &err)) {
                std::fprintf(stderr, "Error loading Whisper STT: %s\n", err.c_str());
                return EXIT_FAILURE;
            }
            if (!stt_hotwords.empty()) whisper.set_weighted_hotwords(stt_hotwords);
            llama_voice::WhisperTranscribeOptions topts;
            topts.language      = lang;
            topts.translate     = stt_translate;
            topts.timestamps    = stt_timestamps || diarize || !speaker_id_path.empty() ||
                                  (response_fmt == "srt" || response_fmt == "vtt" || response_fmt == "verbose_json");
            topts.beam_size     = stt_decode_opts.beam_size;
            topts.hotword_boost = stt_decode_opts.hotword_boost;
            topts.phonetic_snap = stt_phonetic_snap;
            if (warmup) (void) whisper.transcribe(audio, sr, topts);
            auto res = whisper.transcribe(audio, sr, topts);
            const double rtf = (res.total_ms / 1000.0) / (res.audio_s > 1e-6 ? res.audio_s : 1e-6);

            if (!speaker_id_path.empty() && (diarize || !speaker_refs.empty())) {
                llama_voice::SpeakerIdModel spk;
                llama_voice::SpeakerIdLoadOptions sopts_id;
                sopts_id.use_vulkan  = lopts.use_vulkan;
                sopts_id.gpu_device  = lopts.gpu_device;
                sopts_id.cpu_threads = lopts.cpu_threads;
                if (!spk.load(speaker_id_path, sopts_id, &err)) {
                    std::fprintf(stderr, "Error loading Speaker ID model: %s\n", err.c_str());
                    return EXIT_FAILURE;
                }
                for (const auto & kv : speaker_refs) {
                    std::vector<float> ref_a;
                    uint32_t ref_sr = 0;
                    if (llama_voice::io::read_audio_file(kv.second, ref_a, ref_sr)) {
                        spk.enroll(kv.first, spk.embed(ref_a, ref_sr).embedding);
                    }
                }
                std::vector<std::tuple<double, double, std::string>> raw_segs;
                if (!res.segments.empty()) {
                    for (const auto & sg : res.segments) {
                        raw_segs.emplace_back(sg.start_s, sg.end_s, sg.text);
                    }
                } else {
                    raw_segs.emplace_back(0.0, res.audio_s, res.text);
                }
                auto dsegs = spk.diarize(audio, sr, raw_segs, 0.45f);
                if (response_fmt == "json" || response_fmt == "verbose_json" || json_stats) {
                    std::printf("{\"engine\":\"whisper+wespeaker\",\"audio_s\":%.4f,\"segments\":[", res.audio_s);
                    for (size_t i = 0; i < dsegs.size(); ++i) {
                        std::printf("%s{\"start\":%.2f,\"end\":%.2f,\"speaker\":\"%s\",\"score\":%.4f,\"text\":\"%s\"}",
                                    i ? "," : "", dsegs[i].start_s, dsegs[i].end_s,
                                    dsegs[i].speaker.c_str(), dsegs[i].score, dsegs[i].text.c_str());
                    }
                    std::printf("]}\n");
                } else {
                    for (const auto & d : dsegs) {
                        std::printf("[%.2f -> %.2f] %s: %s\n", d.start_s, d.end_s, d.speaker.c_str(), d.text.c_str());
                    }
                }
                return EXIT_SUCCESS;
            }
            if (response_fmt == "srt") {
                std::printf("%s", llama_voice::WhisperSttModel::format_srt(res.segments).c_str());
            } else if (response_fmt == "vtt") {
                std::printf("%s", llama_voice::WhisperSttModel::format_vtt(res.segments).c_str());
            } else if (response_fmt == "verbose_json") {
                std::printf("%s\n", llama_voice::WhisperSttModel::format_verbose_json(res, lang).c_str());
            } else if (json_stats || response_fmt == "json") {
                std::printf("{\"engine\":\"whisper\",\"backend\":\"%s\",\"audio_s\":%.4f,\"mel_ms\":%.2f,\"encode_ms\":%.2f,\"decode_ms\":%.2f,\"total_ms\":%.2f,\"rtf\":%.4f,\"tokens\":%zu,\"segments\":%zu,\"peak_rss_mb\":%.1f,\"text\":\"%s\"}\n",
                            whisper.backend_name().c_str(), res.audio_s, res.mel_ms, res.encode_ms, res.decode_ms, res.total_ms, rtf,
                            res.tokens.size(), res.segments.size(), max_rss_mb(), res.text.c_str());
            } else {
                std::printf("%s\n", res.text.c_str());
                std::fprintf(stderr, "[Whisper %s] audio=%.2fs | mel=%.1fms enc=%.1fms dec=%.1fms (%zu tok, %zu seg) | TOTAL=%.1fms (RTF=%.4f, %.1fx RT, peak_rss=%.1fMB)\n",
                             whisper.backend_name().c_str(), res.audio_s, res.mel_ms, res.encode_ms, res.decode_ms, res.tokens.size(), res.segments.size(),
                             res.total_ms, rtf, 1.0 / (rtf + 1e-9), max_rss_mb());
            }
            return EXIT_SUCCESS;
        }
        llama_voice::MoonshineSttModel stt;
        llama_voice::MoonshineLoadOptions mopts;
        mopts.use_vulkan  = lopts.use_vulkan;
        mopts.gpu_device  = lopts.gpu_device;
        mopts.cpu_threads = lopts.cpu_threads;
        if (!stt.load(stt_path, mopts, &err)) {
            std::fprintf(stderr, "Error loading STT: %s\n", err.c_str());
            return EXIT_FAILURE;
        }
        stt.set_decode_options(stt_decode_opts);
        if (!stt_hotwords.empty()) {
            std::vector<std::string> plain_hw;
            plain_hw.reserve(stt_hotwords.size());
            for (const auto & [term, _] : stt_hotwords) plain_hw.push_back(term);
            stt.set_hotwords(plain_hw);
        }
        if (warmup) (void) stt.transcribe(audio, sr);
        auto res = stt.transcribe(audio, sr);
        if (stt_phonetic_snap && !stt_hotwords.empty() && !res.text.empty()) {
            res.text = llama_voice::apply_phonetic_keyterm_snap(res.text, stt_hotwords);
        }
        const double rtf = (res.total_ms / 1000.0) / (res.audio_s > 1e-6 ? res.audio_s : 1e-6);
        if (json_stats) {
            std::printf("{\"engine\":\"moonshine\",\"backend\":\"%s\",\"audio_s\":%.4f,\"encode_ms\":%.2f,\"decode_ms\":%.2f,\"total_ms\":%.2f,\"rtf\":%.4f,\"tokens\":%zu,\"peak_rss_mb\":%.1f,\"text\":\"%s\"}\n",
                        stt.backend_name().c_str(), res.audio_s, res.encode_ms, res.decode_ms, res.total_ms, rtf,
                        res.tokens.size(), max_rss_mb(), res.text.c_str());
        } else {
            std::printf("%s\n", res.text.c_str());
            std::fprintf(stderr, "[STT %s] audio=%.2fs | enc=%.1fms dec=%.1fms (%zu tok) | TOTAL=%.1fms (RTF=%.4f, %.1fx RT, peak_rss=%.1fMB)\n",
                         stt.backend_name().c_str(), res.audio_s, res.encode_ms, res.decode_ms, res.tokens.size(),
                         res.total_ms, rtf, 1.0 / rtf, max_rss_mb());
        }
        return EXIT_SUCCESS;
    }

    // 2. Omni Audio Encoder mode (--omni + --in)
    if (!omni_path.empty()) {
        if (in_wav_path.empty()) { print_usage(argv[0]); return EXIT_FAILURE; }
        std::vector<float> audio;
        uint32_t sr = 0;
        if (!llama_voice::io::read_audio_file(in_wav_path, audio, sr)) {
            std::fprintf(stderr, "Error reading audio file: %s\n", in_wav_path.c_str());
            return EXIT_FAILURE;
        }
        llama_voice::OmniAudioEncoder omni;
        llama_voice::OmniLoadOptions oopts;
        oopts.use_vulkan  = lopts.use_vulkan;
        oopts.gpu_device  = lopts.gpu_device;
        oopts.cpu_threads = lopts.cpu_threads;
        std::string err;
        if (!omni.load(omni_path, oopts, &err)) {
            std::fprintf(stderr, "Error loading Omni encoder: %s\n", err.c_str());
            return EXIT_FAILURE;
        }
        if (warmup) (void) omni.encode(audio, sr);
        auto res = omni.encode(audio, sr);
        if (!out_path.empty()) {
            std::FILE * f = std::fopen(out_path.c_str(), "wb");
            if (!f || std::fwrite(res.embeddings.data(), sizeof(float), res.embeddings.size(), f) != res.embeddings.size()) {
                std::fprintf(stderr, "Error writing embeddings: %s\n", out_path.c_str());
                if (f) std::fclose(f);
                return EXIT_FAILURE;
            }
            std::fclose(f);
        }
        double rms = 0.0;
        for (float x : res.embeddings) rms += static_cast<double>(x) * x;
        rms = std::sqrt(rms / std::max<size_t>(1, res.embeddings.size()));
        const double rtf = (res.total_ms / 1000.0) / (res.audio_s > 1e-6 ? res.audio_s : 1e-6);
        if (json_stats) {
            std::printf("{\"backend\":\"%s\",\"audio_s\":%.4f,\"n_tokens\":%d,\"proj_dim\":%d,\"mel_ms\":%.2f,\"encode_ms\":%.2f,\"total_ms\":%.2f,\"rtf\":%.4f,\"rms\":%.5f,\"peak_rss_mb\":%.1f}\n",
                        omni.backend_name().c_str(), res.audio_s, res.n_tokens, res.proj_dim,
                        res.mel_ms, res.encode_ms, res.total_ms, rtf, rms, max_rss_mb());
        } else {
            std::printf("[Omni %s] audio=%.2fs -> [%d x %d] emb (rms=%.4f) | mel=%.1fms enc=%.1fms TOTAL=%.1fms (%.1fx RT, peak_rss=%.1fMB)\n",
                        omni.backend_name().c_str(), res.audio_s, res.n_tokens, res.proj_dim, rms,
                        res.mel_ms, res.encode_ms, res.total_ms, 1.0 / rtf, max_rss_mb());
        }
        return EXIT_SUCCESS;
    }

    // 3. Kale-TTS Nano CPU fast-path mode (--kale + --text)
    if (!kale_path.empty()) {
        if (text.empty()) { print_usage(argv[0]); return EXIT_FAILURE; }
        if (out_path.empty()) out_path = "out.wav";
        llama_voice::KaleTtsModel kale;
        llama_voice::KaleLoadOptions kopts;
        kopts.cpu_threads = lopts.cpu_threads;
        std::string err;
        if (!kale.load(kale_path, kopts, &err)) {
            std::fprintf(stderr, "Error loading Kale-TTS Nano: %s\n", err.c_str());
            return EXIT_FAILURE;
        }
        llama_voice::KaleSynthOptions ks;
        ks.voice     = voice_path.empty() ? "kenzie" : voice_path;
        ks.speed     = speed_set ? sopts.sampler.speed : 1.16f;
        ks.rng_seed  = static_cast<uint64_t>(sopts.sampler.seed);
        ks.studio_fx = sopts.studio_fx;
        if (warmup) (void) kale.synthesize("Ready.", ks);
        auto res = kale.synthesize(text, ks);
        if (!write_cli_tts_audio(out_path, res.audio, res.sample_rate)) {
            std::fprintf(stderr, "Error writing WAV: %s\n", out_path.c_str());
            return EXIT_FAILURE;
        }
        const double audio_s = static_cast<double>(res.audio.size()) / res.sample_rate;
        const double rtf     = (res.total_ms / 1000.0) / (audio_s > 1e-6 ? audio_s : 1e-6);
        if (json_stats) {
            std::printf("{\"engine\":\"kale-nano\",\"backend\":\"CPU\",\"voice\":\"%s\",\"frames\":%d,\"audio_s\":%.4f,\"frontend_ms\":%.2f,\"bert_ms\":%.2f,\"pred_ms\":%.2f,\"dec_ms\":%.2f,\"vocoder_ms\":%.2f,\"total_ms\":%.2f,\"rtf\":%.4f,\"peak_rss_mb\":%.1f,\"out\":\"%s\"}\n",
                        ks.voice.c_str(), res.num_frames, audio_s, res.frontend_ms, res.bert_ms,
                        res.pred_ms, res.dec_ms, res.vocoder_ms, res.total_ms, rtf, max_rss_mb(), out_path.c_str());
        } else {
            std::printf("Synthesized %s (%.2fs @ %uHz, engine=kale-nano, backend=CPU, voice=%s, frames=%d)\n"
                        "  fe=%.2fms  bert=%.1fms  pred=%.1fms  dec=%.1fms  voc=%.1fms  |  TOTAL=%.1fms (RTF=%.4f, %.1fx RT, peak_rss=%.1fMB)\n",
                        out_path.c_str(), audio_s, res.sample_rate, ks.voice.c_str(), res.num_frames,
                        res.frontend_ms, res.bert_ms, res.pred_ms, res.dec_ms, res.vocoder_ms,
                        res.total_ms, rtf, 1.0 / rtf, max_rss_mb());
        }
        return EXIT_SUCCESS;
    }

    // 3b. Kokoro-82M Multilingual TTS mode (--kokoro + --text)
    if (!kokoro_path.empty()) {
        if (text.empty()) { print_usage(argv[0]); return EXIT_FAILURE; }
        if (out_path.empty()) out_path = "out.wav";
        llama_voice::KokoroTtsModel kokoro;
        llama_voice::KokoroLoadOptions kopts;
        kopts.use_vulkan  = lopts.use_vulkan && !lopts.vocoder_force_cpu;
        kopts.gpu_device  = lopts.gpu_device;
        kopts.cpu_threads = lopts.cpu_threads;
        std::string err;
        if (!kokoro.load(kokoro_path, kopts, &err)) {
            std::fprintf(stderr, "Error loading Kokoro-82M: %s\n", err.c_str());
            return EXIT_FAILURE;
        }
        llama_voice::KokoroSynthOptions ks;
        ks.voice       = voice_path.empty() ? "af_heart" : voice_path;
        ks.speed       = speed_set ? sopts.sampler.speed : 1.0f;
        ks.rng_seed    = static_cast<uint64_t>(sopts.sampler.seed);
        ks.is_phonemes = is_ipa;
        ks.studio_fx   = sopts.studio_fx;
        if (warmup) (void) kokoro.synthesize("Ready.", ks);
        auto res = kokoro.synthesize(text, ks);
        if (!write_cli_tts_audio(out_path, res.audio, res.sample_rate)) {
            std::fprintf(stderr, "Error writing audio file: %s\n", out_path.c_str());
            return EXIT_FAILURE;
        }
        const double audio_s = static_cast<double>(res.audio.size()) / res.sample_rate;
        const double rtf     = (res.total_ms / 1000.0) / (audio_s > 1e-6 ? audio_s : 1e-6);
        if (json_stats) {
            std::printf("{\"engine\":\"kokoro-82m\",\"backend\":\"%s\",\"voice\":\"%s\",\"frames\":%d,\"audio_s\":%.4f,\"frontend_ms\":%.2f,\"bert_ms\":%.2f,\"pred_ms\":%.2f,\"dec_ms\":%.2f,\"istft_ms\":%.2f,\"total_ms\":%.2f,\"rtf\":%.4f,\"peak_rss_mb\":%.1f,\"out\":\"%s\"}\n",
                        kokoro.backend_name().c_str(), ks.voice.c_str(), res.num_frames, audio_s,
                        res.frontend_ms, res.bert_ms, res.pred_ms, res.dec_ms, res.istft_ms,
                        res.total_ms, rtf, max_rss_mb(), out_path.c_str());
        } else {
            std::printf("Synthesized %s (%.2fs @ %uHz, engine=kokoro-82m, backend=%s, voice=%s, frames=%d)\n"
                        "  fe=%.2fms  bert=%.1fms  pred=%.1fms  dec=%.1fms  istft=%.1fms  |  TOTAL=%.1fms (RTF=%.4f, %.1fx RT, peak_rss=%.1fMB)\n",
                        out_path.c_str(), audio_s, res.sample_rate, kokoro.backend_name().c_str(), ks.voice.c_str(), res.num_frames,
                        res.frontend_ms, res.bert_ms, res.pred_ms, res.dec_ms, res.istft_ms,
                        res.total_ms, rtf, 1.0 / (rtf + 1e-9), max_rss_mb());
        }
        return EXIT_SUCCESS;
    }

    // 3c. Engine #20: Qwen3-TTS-12Hz Expressive Multilingual TTS (--qwen3-tts + --text)
    if (!qwen3_tts_path.empty()) {
        if (text.empty()) { print_usage(argv[0]); return EXIT_FAILURE; }
        if (out_path.empty()) out_path = "out.wav";
        if (qwen3_dec_path.empty()) {
            const auto parent = std::filesystem::path(qwen3_tts_path).parent_path();
            for (const char * cand : {"qwen3-tts-decoder-12hz-f16.gguf", "qwen3-tts-decoder-12hz-q8_0.gguf", "qwen3-tts-decoder-12hz-f32.gguf"}) {
                const auto p = parent / cand;
                if (std::filesystem::exists(p)) { qwen3_dec_path = p.string(); break; }
            }
        }
        if (qwen3_dec_path.empty()) {
            std::fprintf(stderr, "Error: --qwen3-tts requires --qwen3-dec <qwen3-tts-decoder-12hz-*.gguf>\n");
            return EXIT_FAILURE;
        }
        llama_voice::Qwen3TtsModel qwen;
        llama_voice::Qwen3TtsLoadOptions qopts;
        qopts.use_vulkan        = lopts.use_vulkan;
        qopts.gpu_device        = lopts.gpu_device;
        qopts.cpu_threads       = lopts.cpu_threads;
        qopts.decoder_force_cpu = lopts.vocoder_force_cpu;
        std::string err;
        if (!qwen.load(qwen3_tts_path, qwen3_dec_path, qopts, &err)) {
            std::fprintf(stderr, "Error loading Qwen3-TTS: %s\n", err.c_str());
            return EXIT_FAILURE;
        }
        llama_voice::Qwen3TtsSynthOptions qs;
        qs.speaker            = voice_path.empty() ? "ryan" : voice_path;
        qs.language           = lang_set ? lang : "auto";
        qs.instruct           = qwen3_instruct;
        qs.non_streaming_mode = !qwen3_text_stream;
        qs.seed               = sopts.sampler.seed;
        qs.studio_fx          = sopts.studio_fx;
        if (warmup) (void) qwen.synthesize("Ready.", qs);
        auto res = qwen.synthesize(text, qs);
        if (!write_cli_tts_audio(out_path, res.audio, res.sample_rate)) {
            std::fprintf(stderr, "Error writing audio file: %s\n", out_path.c_str());
            return EXIT_FAILURE;
        }
        const double audio_s = static_cast<double>(res.audio.size()) / res.sample_rate;
        const double rtf     = (res.total_ms / 1000.0) / (audio_s > 1e-6 ? audio_s : 1e-6);
        if (json_stats) {
            std::printf("{\"engine\":\"qwen3-tts-12hz\",\"model_size\":\"%s\",\"quant\":\"%s\",\"backend\":\"%s\",\"vocoder_backend\":\"%s\",\"voice\":\"%s\",\"language\":\"%s\",\"frames\":%d,\"audio_s\":%.4f,\"prefill_ms\":%.2f,\"talker_ms\":%.2f,\"cp_ms\":%.2f,\"decode_ms\":%.2f,\"total_ms\":%.2f,\"rtf\":%.4f,\"peak_rss_mb\":%.1f,\"out\":\"%s\"}\n",
                        qwen.config().model_size.c_str(), qwen.config().quant.c_str(),
                        qwen.backend_name().c_str(), qwen.decoder_backend_name().c_str(),
                        res.speaker.c_str(), res.language.c_str(),
                        res.n_frames, audio_s, res.prefill_ms, res.talker_ms, res.cp_ms,
                        res.decode_ms, res.total_ms, rtf, max_rss_mb(), out_path.c_str());
        } else {
            std::printf("Synthesized %s (%.2fs @ %uHz, engine=qwen3-tts-12hz, quant=%s, backend=%s, vocoder=%s, voice=%s, lang=%s, frames=%d)\n"
                        "  prefill=%.1fms  talker=%.1fms  cp=%.1fms  dec=%.1fms  |  TOTAL=%.1fms (RTF=%.4f, %.2fx RT, peak_rss=%.1fMB)\n",
                        out_path.c_str(), audio_s, res.sample_rate, qwen.config().quant.c_str(),
                        qwen.backend_name().c_str(), qwen.decoder_backend_name().c_str(),
                        res.speaker.c_str(), res.language.c_str(), res.n_frames,
                        res.prefill_ms, res.talker_ms, res.cp_ms, res.decode_ms,
                        res.total_ms, rtf, 1.0 / (rtf + 1e-9), max_rss_mb());
        }
        return EXIT_SUCCESS;
    }

    // 3d. Engine #21: Breeze-TTS-2 Expressive Voice Design / Clone / Direction (--breeze-tts + --text)
    if (!breeze_tts_path.empty()) {
        if (text.empty()) { print_usage(argv[0]); return EXIT_FAILURE; }
        if (out_path.empty()) out_path = "out.wav";
        const auto parent = std::filesystem::path(breeze_tts_path).parent_path();
        if (breeze_dec_path.empty()) {
            const std::vector<std::filesystem::path> dec_cands = {
                parent / "qwen3-tts-decoder-12hz-f16.gguf",
                parent / "breeze-tts-2-decoder-12hz-f16.gguf",
                parent.parent_path() / "qwen3-tts" / "qwen3-tts-decoder-12hz-f16.gguf",
                parent / "qwen3-tts-decoder-12hz-q8_0.gguf",
            };
            for (const auto & p : dec_cands) {
                if (std::filesystem::exists(p)) { breeze_dec_path = p.string(); break; }
            }
        }
        if (breeze_dec_path.empty()) {
            std::fprintf(stderr, "Error: --breeze-tts requires --breeze-dec <qwen3-tts-decoder-12hz-*.gguf>\n");
            return EXIT_FAILURE;
        }
        const std::string eff_ref_wav  = !ref_wav_path.empty() ? ref_wav_path : clone_wav_path;
        const std::string eff_ref_text = !ref_text.empty() ? ref_text : clone_text;
        if (breeze_enc_path.empty() && !eff_ref_wav.empty()) {
            for (const char * cand : {"breeze-tts-2-encoder-12hz-f16.gguf", "qwen3-tts-encoder-12hz-f16.gguf"}) {
                const auto p = parent / cand;
                if (std::filesystem::exists(p)) { breeze_enc_path = p.string(); break; }
            }
        }
        llama_voice::BreezeTtsModel breeze;
        llama_voice::BreezeTtsLoadOptions bopts;
        bopts.use_vulkan        = lopts.use_vulkan;
        bopts.gpu_device        = lopts.gpu_device;
        bopts.cpu_threads       = lopts.cpu_threads;
        bopts.decoder_force_cpu = lopts.vocoder_force_cpu;
        std::string berr;
        if (!breeze.load(breeze_tts_path, breeze_dec_path, breeze_enc_path, bopts, &berr)) {
            std::fprintf(stderr, "Error loading Breeze-TTS-2: %s\n", berr.c_str());
            return EXIT_FAILURE;
        }
        llama_voice::BreezeTtsSynthOptions bs;
        bs.speaker            = voice_path.empty() ? "S0" : voice_path;
        bs.instruct           = qwen3_instruct;
        bs.ref_wav_path       = eff_ref_wav;
        bs.ref_text           = eff_ref_text;
        bs.guidance_scale     = guidance_set ? sopts.sampler.guidance_scale : 2.0f;
        bs.guidance_scale_ref = guidance_ref;
        bs.guidance_scale_ins = guidance_ins;
        bs.seed               = static_cast<uint32_t>(sopts.sampler.seed);
        bs.studio_fx          = sopts.studio_fx;
        if (warmup) {
            llama_voice::BreezeTtsSynthOptions ws = bs;
            ws.max_new_tokens = 32;
            (void) breeze.synthesize("Ready.", ws);
        }
        auto res = breeze.synthesize(text, bs);
        if (res.audio.empty()) {
            std::fprintf(stderr, "Error: Breeze-TTS-2 produced empty audio (mode=%s)\n", res.mode.c_str());
            return EXIT_FAILURE;
        }
        if (!write_cli_tts_audio(out_path, res.audio, res.sample_rate)) {
            std::fprintf(stderr, "Error writing audio file: %s\n", out_path.c_str());
            return EXIT_FAILURE;
        }
        const double audio_s = static_cast<double>(res.audio.size()) / res.sample_rate;
        const double rtf     = (res.total_ms / 1000.0) / (audio_s > 1e-6 ? audio_s : 1e-6);
        if (json_stats) {
            std::printf("{\"engine\":\"breeze-tts-2\",\"quant\":\"%s\",\"backend\":\"%s\",\"vocoder_backend\":\"%s\",\"mode\":\"%s\",\"cfg_branches\":%d,\"frames\":%d,\"audio_s\":%.4f,\"text_enc_ms\":%.2f,\"ref_enc_ms\":%.2f,\"prefill_ms\":%.2f,\"backbone_ms\":%.2f,\"depth_ms\":%.2f,\"decode_ms\":%.2f,\"total_ms\":%.2f,\"rtf\":%.4f,\"peak_rss_mb\":%.1f,\"out\":\"%s\"}\n",
                        breeze.config().quant.c_str(), breeze.backend_name().c_str(),
                        breeze.decoder_backend_name().c_str(), res.mode.c_str(),
                        res.cfg_branches, res.n_frames, audio_s, res.text_enc_ms, res.ref_enc_ms,
                        res.prefill_ms, res.backbone_ms, res.depth_ms, res.decode_ms, res.total_ms,
                        rtf, max_rss_mb(), out_path.c_str());
        } else {
            std::printf("Synthesized %s (%.2fs @ %uHz, engine=breeze-tts-2, quant=%s, backend=%s, vocoder=%s, mode=%s, cfg=%dB, frames=%d)\n"
                        "  te=%.1fms  ref_enc=%.1fms  prefill=%.1fms  bb=%.1fms  dd=%.1fms  dec=%.1fms  |  TOTAL=%.1fms (RTF=%.4f, %.2fx RT, peak_rss=%.1fMB)\n",
                        out_path.c_str(), audio_s, res.sample_rate, breeze.config().quant.c_str(),
                        breeze.backend_name().c_str(), breeze.decoder_backend_name().c_str(),
                        res.mode.c_str(), res.cfg_branches, res.n_frames,
                        res.text_enc_ms, res.ref_enc_ms, res.prefill_ms, res.backbone_ms, res.depth_ms,
                        res.decode_ms, res.total_ms, rtf, 1.0 / (rtf + 1e-9), max_rss_mb());
        }
        return EXIT_SUCCESS;
    }

    // 4. Native Voice Cloning (--clone-encoder + --clone-wav) & Reverb-TTS mode
    llama_voice::VoiceProfile voice;
    bool have_cloned_voice = false;
    std::string err;

    if (!clone_enc_path.empty() || !clone_wav_path.empty()) {
        if (clone_enc_path.empty() || clone_wav_path.empty()) {
            std::fprintf(stderr, "Error: --clone-encoder and --clone-wav must both be provided\n");
            return EXIT_FAILURE;
        }
        std::vector<float> ref_audio;
        uint32_t ref_sr = 0;
        if (!llama_voice::io::read_audio_file(clone_wav_path, ref_audio, ref_sr)) {
            std::fprintf(stderr, "Error reading reference WAV: %s\n", clone_wav_path.c_str());
            return EXIT_FAILURE;
        }
        if (clone_text.empty()) {
            if (stt_path.empty()) {
                std::fprintf(stderr, "Error: provide --clone-text <transcript> or --stt <moonshine.gguf> to auto-transcribe\n");
                return EXIT_FAILURE;
            }
            llama_voice::MoonshineSttModel stt_auto;
            llama_voice::MoonshineLoadOptions sop;
            sop.use_vulkan  = lopts.use_vulkan;
            sop.gpu_device  = lopts.gpu_device;
            sop.cpu_threads = lopts.cpu_threads;
            if (!stt_auto.load(stt_path, sop, &err)) {
                std::fprintf(stderr, "Error loading STT for auto-transcribe: %s\n", err.c_str());
                return EXIT_FAILURE;
            }
            clone_text = stt_auto.transcribe(ref_audio, ref_sr).text;
            std::fprintf(stderr, "[Clone] Auto-transcribed reference WAV: \"%s\"\n", clone_text.c_str());
        }

        llama_voice::HiggsCodecEncoder enc;
        llama_voice::HiggsEncoderLoadOptions eopts;
        eopts.use_vulkan  = lopts.use_vulkan;
        eopts.gpu_device  = lopts.gpu_device;
        eopts.cpu_threads = lopts.cpu_threads;
        if (!enc.load(clone_enc_path, eopts, &err)) {
            std::fprintf(stderr, "Error loading Higgs encoder: %s\n", err.c_str());
            return EXIT_FAILURE;
        }
        llama_voice::HiggsEncodeStats estats;
        voice = enc.enroll(ref_audio, static_cast<int>(ref_sr), clone_text, "cloned", lang, true, &estats);
        have_cloned_voice = true;

        const bool standalone_clone = reverb_path.empty();
        const std::string voice_out = standalone_clone ? (out_path.empty() ? "cloned.voice" : out_path) : save_voice_path;
        if (!voice_out.empty()) {
            if (!voice.save_binary(voice_out, &err)) {
                std::fprintf(stderr, "Error saving .voice profile: %s\n", err.c_str());
                return EXIT_FAILURE;
            }
        }

        if (standalone_clone) {
            if (json_stats) {
                std::printf("{\"engine\":\"higgs-encoder\",\"backend\":\"%s\",\"frames\":%d,\"speech_frames\":%d,"
                            "\"resample_ms\":%.2f,\"semantic_ms\":%.2f,\"acoustic_ms\":%.2f,\"rvq_ms\":%.2f,"
                            "\"total_ms\":%.2f,\"peak_rss_mb\":%.1f,\"out\":\"%s\"}\n",
                            enc.backend_name().c_str(), estats.n_frames, estats.speech_frames,
                            estats.resample_ms, estats.semantic_ms, estats.acoustic_ms, estats.rvq_ms,
                            estats.total_ms, max_rss_mb(), voice_out.c_str());
            } else {
                std::printf("Enrolled %s (%.2fs, frames=%d, speech_frames=%d, backend=%s)\n"
                            "  resamp=%.1fms  sem=%.1fms  ac=%.1fms  rvq=%.1fms  |  TOTAL=%.1fms (peak_rss=%.1fMB)\n",
                            voice_out.c_str(), static_cast<double>(estats.n_frames) / 25.0,
                            estats.n_frames, estats.speech_frames, enc.backend_name().c_str(),
                            estats.resample_ms, estats.semantic_ms, estats.acoustic_ms, estats.rvq_ms,
                            estats.total_ms, max_rss_mb());
            }
            return EXIT_SUCCESS;
        }
        // Release encoder VRAM before loading Reverb + DAC for one-shot clone-and-speak
        enc.unload();
    }

    const bool zero_ref_voice = (voice_path == "none" || voice_path == "auto" || voice_path == "design");
    if (reverb_path.empty() || dac_path.empty() || text.empty() ||
        (!have_cloned_voice && voice_path.empty() && sopts.sampler.instruct.empty() && !zero_ref_voice)) {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }
    if (out_path.empty()) out_path = "out.wav";

    if (!have_cloned_voice && !voice_path.empty() && !zero_ref_voice) {
        if (!voice.load_auto(voice_path, &err)) {
            std::fprintf(stderr, "Error loading voice: %s\n", err.c_str());
            return EXIT_FAILURE;
        }
    } else if (!have_cloned_voice) {
        voice.name     = zero_ref_voice ? voice_path : "voice_design";
        voice.language = lang_set ? lang : "en";
    }
    if (lang_set) {
        sopts.language = lang;
    }

    llama_voice::ReverbPipeline pipe;
    if (!pipe.load(reverb_path, dac_path, lopts, &err)) {
        std::fprintf(stderr, "Error loading pipeline: %s\n", err.c_str());
        return EXIT_FAILURE;
    }

    if (warmup) {
        llama_voice::SynthesisOptions w = sopts;
        w.sampler.steps = 1;
        // Warm all 3 Vulkan Q8_0 GEMM tile buckets (<=32, 33..47, >=48 coopmat1) so zero lazy RADV stalls occur.
        (void) pipe.synthesize("Ready.", voice, w);
        (void) pipe.synthesize("Systems are online now.", voice, w);
        (void) pipe.synthesize("The quick brown fox jumps over the lazy dog and settles quietly.", voice, w);
    }

    auto res = pipe.synthesize(text, voice, sopts);
    if (!write_cli_tts_audio(out_path, res.audio_f32, res.sample_rate)) {
        std::fprintf(stderr, "Error writing WAV: %s\n", out_path.c_str());
        return EXIT_FAILURE;
    }

    const double audio_s = static_cast<double>(res.audio_f32.size()) / res.sample_rate;
    const double rtf     = (res.total_ms / 1000.0) / (audio_s > 1e-6 ? audio_s : 1e-6);
    const char * eng_name = pipe.acoustic_model().is_omnivoice() ? "omnivoice" : "reverb-tts";

    if (json_stats) {
        std::printf(
            "{\"engine\":\"%s\",\"backend\":\"%s\",\"vocoder_backend\":\"%s\",\"voice\":\"%s\",\"steps\":%d,\"frames\":%d,\"audio_s\":%.4f,"
            "\"prefill_ms\":%.2f,\"main_steps_ms\":%.2f,\"polish_ms\":%.2f,\"dac_ms\":%.2f,"
            "\"dsp_ms\":%.2f,\"total_ms\":%.2f,\"rtf\":%.4f,\"peak_rss_mb\":%.1f,\"out\":\"%s\"}\n",
            eng_name,
            pipe.acoustic_model().backend_name().c_str(),
            pipe.vocoder().backend_name().c_str(),
            voice.name.c_str(),
            res.llm_stats.steps,
            res.llm_stats.target_frames,
            audio_s,
            res.llm_stats.prefill_ms,
            res.llm_stats.main_steps_ms,
            res.llm_stats.polish_ms,
            res.dac_stats.total_ms,
            res.dsp_ms,
            res.total_ms,
            rtf,
            max_rss_mb(),
            out_path.c_str());
    } else {
        std::printf(
            "Synthesized %s (%.2fs @ %uHz, engine=%s, backend=%s, vocoder=%s, steps=%d, frames=%d)\n"
            "  prefill=%.1fms  main=%.1fms  polish=%.1fms  dac=%.1fms  dsp=%.2fms  |  TOTAL=%.1fms (RTF=%.4f, %.1fx RT, peak_rss=%.1fMB)\n",
            out_path.c_str(),
            audio_s,
            res.sample_rate,
            eng_name,
            pipe.acoustic_model().backend_name().c_str(),
            pipe.vocoder().backend_name().c_str(),
            res.llm_stats.steps,
            res.llm_stats.target_frames,
            res.llm_stats.prefill_ms,
            res.llm_stats.main_steps_ms,
            res.llm_stats.polish_ms,
            res.dac_stats.total_ms,
            res.dsp_ms,
            res.total_ms,
            rtf,
            1.0 / rtf,
            max_rss_mb());
    }
    return EXIT_SUCCESS;
}
