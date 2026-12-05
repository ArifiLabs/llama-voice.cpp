#!/usr/bin/env python3
"""Offline voice enrollment helper: encode any reference WAV + transcript into a .voice or .json profile.

Once enrolled, llama-voice-cli and llama-voice-server load the .voice/.json profile in pure C++20
with zero Python or HuBERT/encoder overhead at runtime.

Example:
    python3 tools/enroll_voice.py \
        --wav reference.wav \
        --text "Exact transcript of the reference recording." \
        --language en \
        --out my_voice.voice
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch

from reverb_tts import TTS

VOICE_MAGIC = b"LVOICE01"


def save_binary_voice(path: Path, codes: np.ndarray, transcript: str, language: str, speech_frames: int) -> None:
    assert codes.ndim == 2 and codes.shape[0] == 8, f"Expected [8, F] codes, got {codes.shape}"
    n_cb, n_frames = codes.shape
    lang_b = language.encode("utf-8")
    text_b = transcript.encode("utf-8")
    packed = np.ascontiguousarray(codes, dtype="<i2").tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(VOICE_MAGIC)
        f.write(struct.pack("<IIIII", n_cb, n_frames, speech_frames, len(lang_b), len(text_b)))
        f.write(lang_b)
        f.write(text_b)
        f.write(packed)


def main() -> int:
    import os
    data_dir = Path(os.environ.get("LLAMA_VOICE_DATA_DIR", "models"))
    parser = argparse.ArgumentParser(description="Enroll any speaker WAV into a llama-voice.cpp .voice/.json profile")
    parser.add_argument("--wav", type=Path, required=True, help="Reference speaker WAV (3-10 s clean speech)")
    parser.add_argument("--text", required=True, help="Exact transcript of the reference WAV (or @path/to/file.txt)")
    parser.add_argument("--language", default="en", help="Language code (en, de, es, fr, it, pl, pt)")
    parser.add_argument("--out", type=Path, required=True, help="Output .voice (binary) or .json path")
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
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    text = args.text
    if text.startswith("@"):
        text = Path(text[1:]).read_text(encoding="utf-8").strip()

    torch.set_num_threads(args.threads)
    tts = TTS.from_pretrained(str(args.model_dir), codec=str(args.codec_dir), variant="int8", device="cpu")
    voice = tts.voice(str(args.wav), text=text, language=args.language)
    codes = voice.codes.cpu().numpy().astype(np.int32)
    speech_frames = int(voice.pace_frames)

    if args.out.suffix == ".json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {
                    "language": voice.language,
                    "transcript": voice.text,
                    "speech_frames": speech_frames,
                    "codes": codes.reshape(-1).tolist(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    else:
        save_binary_voice(args.out, codes, voice.text, voice.language, speech_frames)

    print(
        f"Enrolled {args.out} ({args.out.stat().st_size} bytes): "
        f"frames={codes.shape[1]} ({codes.shape[1]/25.0:.2f}s), speech_frames={speech_frames}, lang={voice.language}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
