#!/usr/bin/env python3
"""Read-only stage-level profiler and golden reference generator for Reverb-TTS + Higgs Audio V2 DAC.

Measures exact wall time & RSS per pipeline stage without disturbing any live service:
  1. Model load (ReverbModel int8 -> bf16/fp32 + HiggsAudioV2TokenizerModel)
  2. Reference speaker encoding (codec.encode on a reference waveform)
  3. Acoustic token generation:
       - Prefix KV prefill (text + reference audio codes)
       - Main masked-diffusion steps (codebooks 0-1, 8-step and 12-step presets)
       - Polish passes 1 & 2 (codebooks 2-7)
  4. Higgs Audio V2 DAC decode (RVQ decode + fc2 + acoustic_decoder)
  5. Post-processing / PCM16 (raw vs ffmpeg studio FX)

Optionally dumps golden FP32 reference artifacts (input_ids, ref_codes, gen_codes, raw_audio,
and wav files) into a git-ignored directory (default: data/golden/) for C++20/ggml-vulkan parity gates.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from reverb_tts import TTS
from reverb_tts.model import CODEBOOKS, CODES, MASK
from reverb_tts.sampler import Batch, Prompt, SamplerConfig, sample
from reverb_tts.text import estimate_frames, prepare_text
from reverb_tts.tts import END_CUT, FRAME_RATE, _prompt
from reverb_tts.audio import trim_silence

STUDIO_AF = "highpass=f=75,equalizer=f=240:t=q:w=1.2:g=-1.0,alimiter=limit=0.92"

TEST_UTT_SHORT = "All systems are online and operating within normal parameters."
TEST_UTT_MEDIUM = (
    "Local voice synthesis should be fast, private, and indistinguishable from studio audio. "
    "Running every transformer layer and neural vocoder stage natively on the GPU eliminates "
    "Python overhead and keeps latency low."
)


def rss_mb() -> float:
    # ru_maxrss is in KiB on Linux
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    cur_rss = max_rss
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                cur_rss = int(line.split()[1]) / 1024.0
                break
    except OSError:
        pass
    return round(cur_rss, 2)


def max_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def time_ffmpeg_studio_fx(audio: np.ndarray, sample_rate: int) -> float:
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-af",
            STUDIO_AF,
            "-f",
            "s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            "pipe:1",
        ],
        input=arr.astype("<f4", copy=False).tobytes(),
        capture_output=True,
        check=True,
        timeout=10,
    )
    _ = len(proc.stdout)
    return (time.perf_counter() - t0) * 1000.0


@torch.inference_mode()
def profile_utterance(
    tts: TTS,
    voice: Any,
    text: str,
    preset_name: str,
    sampler_cfg: SamplerConfig,
    speed: float,
    seed: int,
    save_prefix: Path | None = None,
) -> dict[str, Any]:
    t_prep0 = time.perf_counter()
    words = prepare_text(text, "en")
    frames = max(1, round(estimate_frames(words, voice.text, voice.pace_frames) / speed))
    prompt_str = _prompt(words, voice.text, "en")
    ids = tts.tokenizer(prompt_str, return_tensors="pt").input_ids[0]
    prep_ms = (time.perf_counter() - t_prep0) * 1000.0

    prompt = Prompt(ids, voice.codes, frames, seed)

    # Stage A: Prefix KV prefill
    t_prefill0 = time.perf_counter()
    batch = Batch(tts.network, [prompt], sampler_cfg.polish_bias)
    prefill_ms = (time.perf_counter() - t_prefill0) * 1000.0

    # Stage B: Main steps + Polish passes (instrumented via Batch.log_probs wrapper)
    orig_log_probs = batch.log_probs
    main_step_ms: list[float] = []
    polish_ms: list[float] = []

    def timed_log_probs(tokens: torch.Tensor, codebooks: range, polish: bool = False) -> torch.Tensor:
        t0 = time.perf_counter()
        out = orig_log_probs(tokens, codebooks, polish=polish)
        dt = (time.perf_counter() - t0) * 1000.0
        if polish:
            polish_ms.append(dt)
        else:
            main_step_ms.append(dt)
        return out

    batch.log_probs = timed_log_probs  # type: ignore[method-assign]

    t_sample0 = time.perf_counter()
    codes_list = sample(batch, [seed], sampler_cfg)
    sample_total_ms = (time.perf_counter() - t_sample0) * 1000.0
    codes = codes_list[0]  # [8, F]

    # Stage C: Higgs Audio V2 DAC decode (split RVQ + fc2 + acoustic_decoder)
    t_dac0 = time.perf_counter()
    c_in = codes[None].to(tts.device)  # [1, 8, F]
    c_t = c_in.transpose(0, 1)  # [8, 1, F]
    quantized = tts.codec.quantizer.decode(c_t)
    quantized_acoustic = tts.codec.fc2(quantized.transpose(1, 2)).transpose(1, 2)
    t_rvq_ms = (time.perf_counter() - t_dac0) * 1000.0

    t_conv0 = time.perf_counter()
    raw_audio_t = tts.codec.acoustic_decoder(quantized_acoustic)
    raw_audio = raw_audio_t[0, 0].float().cpu().numpy()
    dac_conv_ms = (time.perf_counter() - t_conv0) * 1000.0
    dac_total_ms = t_rvq_ms + dac_conv_ms

    # Stage D: End cut, trim, and DSP
    t_trim0 = time.perf_counter()
    cut_audio = raw_audio[: max(len(raw_audio) - int(END_CUT * tts.sample_rate), 0)]
    trimmed_audio = trim_silence(cut_audio, tts.sample_rate)
    trim_ms = (time.perf_counter() - t_trim0) * 1000.0

    ffmpeg_ms = time_ffmpeg_studio_fx(trimmed_audio, tts.sample_rate)

    audio_s = len(trimmed_audio) / tts.sample_rate
    raw_audio_s = len(raw_audio) / tts.sample_rate
    synth_total_ms = prep_ms + prefill_ms + sample_total_ms + dac_total_ms + trim_ms
    total_with_ffmpeg_ms = synth_total_ms + ffmpeg_ms

    if save_prefix is not None:
        save_prefix.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(save_prefix) + "_input_ids.npy", ids.cpu().numpy().astype(np.int32))
        np.save(str(save_prefix) + "_ref_codes.npy", voice.codes.cpu().numpy().astype(np.int32))
        np.save(str(save_prefix) + "_gen_codes.npy", codes.cpu().numpy().astype(np.int32))
        np.save(str(save_prefix) + "_quantized_acoustic.npy", quantized_acoustic[0].float().cpu().numpy())
        np.save(str(save_prefix) + "_raw_audio.npy", raw_audio.astype(np.float32))
        sf.write(str(save_prefix) + "_raw.wav", raw_audio, tts.sample_rate, subtype="FLOAT")
        sf.write(str(save_prefix) + "_trimmed.wav", trimmed_audio, tts.sample_rate, subtype="FLOAT")
        (Path(str(save_prefix) + "_meta.json")).write_text(
            json.dumps(
                {
                    "preset": preset_name,
                    "text": text,
                    "prepared_text": words,
                    "prompt_str": prompt_str,
                    "seed": seed,
                    "speed": speed,
                    "prefix_text_tokens": int(ids.numel()),
                    "ref_frames": int(voice.codes.size(1)),
                    "target_frames": int(frames),
                    "sample_rate": int(tts.sample_rate),
                    "sampler": sampler_cfg.__dict__,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    return {
        "preset": preset_name,
        "text_chars": len(text),
        "prefix_text_tokens": int(ids.numel()),
        "ref_frames": int(voice.codes.size(1)),
        "prefix_total_tokens": int(ids.numel() + voice.codes.size(1)),
        "target_frames": int(frames),
        "raw_audio_s": round(raw_audio_s, 3),
        "trimmed_audio_s": round(audio_s, 3),
        "stages_ms": {
            "text_prep_tokenize": round(prep_ms, 2),
            "prefix_kv_prefill": round(prefill_ms, 2),
            "main_steps_sum": round(sum(main_step_ms), 2),
            "main_steps_per_step_avg": round(sum(main_step_ms) / max(len(main_step_ms), 1), 2),
            "main_steps_count": len(main_step_ms),
            "polish_passes_sum": round(sum(polish_ms), 2),
            "polish_passes_each": [round(x, 2) for x in polish_ms],
            "sampler_overhead": round(sample_total_ms - sum(main_step_ms) - sum(polish_ms), 2),
            "dac_rvq_fc2": round(t_rvq_ms, 2),
            "dac_acoustic_decoder": round(dac_conv_ms, 2),
            "dac_total": round(dac_total_ms, 2),
            "trim_silence": round(trim_ms, 2),
            "ffmpeg_studio_fx": round(ffmpeg_ms, 2),
            "synth_total_no_ffmpeg": round(synth_total_ms, 2),
            "synth_total_with_ffmpeg": round(total_with_ffmpeg_ms, 2),
        },
        "rtf_raw_no_ffmpeg": round((synth_total_ms / 1000.0) / max(raw_audio_s, 1e-6), 4),
        "rtf_trimmed_with_ffmpeg": round((total_with_ffmpeg_ms / 1000.0) / max(audio_s, 1e-6), 4),
        "rss_mb": rss_mb(),
        "max_rss_mb": max_rss_mb(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only Reverb-TTS baseline stage profiler")
    data_dir = Path(os.environ.get("LLAMA_VOICE_DATA_DIR", "models"))
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=data_dir / "reverb-tts" / "models" / "reverb-tts",
    )
    parser.add_argument(
        "--codec-dir",
        type=Path,
        default=data_dir / "reverb-tts" / "models" / "higgs-codec",
    )
    parser.add_argument("--preset-voice", default="en_male_narrator_1", help="Built-in neutral preset voice name")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-golden-dir", type=Path, default=Path("data/golden"))
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32

    rss_start = rss_mb()
    t_load0 = time.perf_counter()
    tts = TTS.from_pretrained(
        str(args.model_dir),
        codec=str(args.codec_dir),
        variant="int8",
        device="cpu",
        dtype=dtype,
    )
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    rss_after_load = rss_mb()

    voice = tts.preset_voice(args.preset_voice)

    # Warmup one tiny utterance to stabilize allocator & threadpool
    _ = tts.generate(
        "Ready.",
        voice,
        language="en",
        seed=args.seed,
        sampler=SamplerConfig(steps=8, polish_bias=0.8, polish_guidance=0.3),
        speed=1.0,
    )

    presets = [
        ("fast_8step", SamplerConfig(steps=8, polish_bias=0.8, polish_guidance=0.3), 1.04),
        ("studio_12step", SamplerConfig(steps=12, polish_bias=0.8, polish_guidance=0.3), 1.05),
    ]

    results: list[dict[str, Any]] = []
    golden_short_wav: Path | None = None
    for pname, scfg, spd in presets:
        for utt_name, utt_text in (("short", TEST_UTT_SHORT), ("medium", TEST_UTT_MEDIUM)):
            save_prefix = None
            if args.save_golden_dir is not None and utt_name == "short":
                save_prefix = args.save_golden_dir / f"{args.dtype}_{pname}_{utt_name}"
                if golden_short_wav is None:
                    golden_short_wav = Path(str(save_prefix) + "_trimmed.wav")
            rec = profile_utterance(
                tts,
                voice,
                utt_text,
                f"{pname}_{utt_name}",
                scfg,
                spd,
                args.seed,
                save_prefix=save_prefix,
            )
            results.append(rec)

    # Benchmark reference speaker encoding (codec.encode + HuBERT) using the neutral generated WAV
    encode_info: dict[str, Any] = {}
    if golden_short_wav is not None and golden_short_wav.is_file():
        t_enc0 = time.perf_counter()
        enrolled = tts.voice(str(golden_short_wav), text=TEST_UTT_SHORT, language="en")
        enc_ms = (time.perf_counter() - t_enc0) * 1000.0
        encode_info = {
            "ref_audio_s": round(enrolled.duration, 3),
            "ref_frames": int(enrolled.codes.size(1)),
            "encode_ms": round(enc_ms, 2),
            "encode_rtf": round((enc_ms / 1000.0) / max(enrolled.duration, 1e-6), 4),
        }

    report = {
        "config": {
            "dtype": args.dtype,
            "threads": args.threads,
            "seed": args.seed,
            "preset_voice": args.preset_voice,
            "voice_ref_frames": int(voice.codes.size(1)),
            "voice_pace_frames": int(voice.pace_frames),
        },
        "load_ms": round(load_ms, 2),
        "rss_start_mb": rss_start,
        "rss_after_load_mb": rss_after_load,
        "max_rss_mb": max_rss_mb(),
        "speaker_encode": encode_info,
        "utterances": results,
    }

    print(json.dumps(report, indent=2))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
