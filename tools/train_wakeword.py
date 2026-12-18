#!/usr/bin/env python3
"""Offline zero-PyTorch custom wake-word trainer for llama-voice.cpp.

Trains a compact (~160-220 KB) openWakeWord-compatible 2-layer MLP classifier head
on top of llama-voice.cpp's frozen Google Speech Embedding backbone using bit-exact
C++ embeddings from `llama-voice-cli --wake-embed-out`, and writes a standalone
`.gguf` loadable via `--wake-extra <custom.gguf>` in llama-voice-cli / llama-voice-server.

Example:
    python3 tools/train_wakeword.py \
        --cli ./build/llama-voice-cli \
        --wake-gguf models/openwakeword.gguf \
        --name hey_atlas \
        --pos-dir /tmp/atlas_pos \
        --neg-dir /tmp/atlas_neg \
        --out /tmp/hey_atlas.gguf
"""
from __future__ import annotations

import argparse
import os
import struct
import subprocess
import tempfile
import wave
from pathlib import Path
import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGML_TYPE_F32 = 0


class GgufWriter:
    def __init__(self) -> None:
        self.kvs: list[tuple[str, int, object]] = []
        self.tensors: list[tuple[str, np.ndarray]] = []

    def add_str(self, k: str, v: str) -> None:
        self.kvs.append((k, GGUF_TYPE_STRING, v))

    def add_u32(self, k: str, v: int) -> None:
        self.kvs.append((k, GGUF_TYPE_UINT32, int(v)))

    def add_bool(self, k: str, v: bool) -> None:
        self.kvs.append((k, GGUF_TYPE_BOOL, bool(v)))

    def add_str_array(self, k: str, vals: list[str]) -> None:
        self.kvs.append((k, GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, list(vals))))

    def add_tensor(self, name: str, arr: np.ndarray) -> None:
        self.tensors.append((name, np.ascontiguousarray(arr, dtype=np.float32)))

    @staticmethod
    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def write(self, path: Path) -> None:
        align = 32
        buf = bytearray()
        buf += GGUF_MAGIC
        buf += struct.pack("<IQQ", GGUF_VERSION, len(self.tensors), len(self.kvs))
        for k, vt, val in self.kvs:
            buf += self._pack_str(k)
            buf += struct.pack("<I", vt)
            if vt == GGUF_TYPE_STRING:
                buf += self._pack_str(str(val))
            elif vt == GGUF_TYPE_UINT32:
                buf += struct.pack("<I", int(val))
            elif vt == GGUF_TYPE_BOOL:
                buf += struct.pack("<B", 1 if val else 0)
            elif vt == GGUF_TYPE_ARRAY:
                et, items = val  # type: ignore[misc]
                buf += struct.pack("<IQ", et, len(items))
                for it in items:
                    buf += self._pack_str(str(it))
        off = 0
        for name, arr in self.tensors:
            buf += self._pack_str(name)
            dims = list(reversed(arr.shape))
            buf += struct.pack("<I", len(dims))
            for d in dims:
                buf += struct.pack("<Q", int(d))
            buf += struct.pack("<IQ", GGML_TYPE_F32, off)
            nbytes = arr.nbytes
            off += ((nbytes + align - 1) // align) * align
        pad = (align - (len(buf) % align)) % align
        buf += b"\x00" * pad
        for _, arr in self.tensors:
            raw = arr.tobytes()
            buf += raw
            tpad = (align - (len(raw) % align)) % align
            buf += b"\x00" * tpad
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(buf))


def extract_cpp_embeddings(cli: Path, wake_gguf: Path, wav_path: Path) -> np.ndarray:
    """Return [N_frames, 96] float32 embeddings computed by C++ WakeWordEngine."""
    with tempfile.NamedTemporaryFile(suffix=".f32", delete=False) as tf:
        tmp = Path(tf.name)
    try:
        subprocess.run(
            [str(cli), "--wake", str(wake_gguf), "--in", str(wav_path), "--wake-embed-out", str(tmp)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        raw = np.fromfile(tmp, dtype=np.float32)
        if raw.size < 96:
            return np.zeros((0, 96), dtype=np.float32)
        return raw[: (raw.size // 96) * 96].reshape(-1, 96)
    finally:
        tmp.unlink(missing_ok=True)


def extract_windows_from_embs(embs: np.ndarray, is_pos: bool, stride: int = 1) -> np.ndarray:
    """Convert [N, 96] embeddings to [M, 1536] sliding 16-frame windows matching WakeWordSession."""
    n = embs.shape[0]
    if n < 16:
        if n == 0:
            return np.zeros((0, 1536), dtype=np.float32)
        pad = np.repeat(embs[:1], 16 - n, axis=0)
        embs = np.concatenate([pad, embs], axis=0)
        n = 16
    if is_pos:
        # For positive short wake clips, take the final 3 aligned windows covering the end of the wake word
        # (matching openWakeWord's peak alignment right after the final syllable).
        idxs = list(range(max(0, n - 18), n - 15))
        return np.stack([embs[i : i + 16].reshape(-1) for i in idxs], axis=0)
    idxs = list(range(0, n - 15, max(1, stride)))
    return np.stack([embs[i : i + 16].reshape(-1) for i in idxs], axis=0)


def layernorm_fwd(x: np.ndarray, g: np.ndarray, b: np.ndarray):
    mean = x.mean(axis=1, keepdims=True)
    xc = x - mean
    var = (xc * xc).mean(axis=1, keepdims=True)
    inv = 1.0 / np.sqrt(var + 1e-5)
    xn = xc * inv
    y = xn * g + b
    return y, (xc, inv, xn, g)


def layernorm_bwd(dy: np.ndarray, cache):
    xc, inv, xn, g = cache
    d = xc.shape[1]
    dg = (dy * xn).sum(axis=0)
    db = dy.sum(axis=0)
    dxn = dy * g
    dx = (inv / d) * (d * dxn - dxn.sum(axis=1, keepdims=True) - xn * (dxn * xn).sum(axis=1, keepdims=True))
    return dx, dg, db


def train_mlp(
    X_pos: np.ndarray,
    X_neg: np.ndarray,
    hidden: int = 96,
    epochs: int = 60,
    lr: float = 2.5e-3,
    neg_weight: float = 4.0,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    in_dim = 1536
    p: dict[str, np.ndarray] = {
        "fc1_w": (rng.standard_normal((hidden, in_dim)) * np.sqrt(2.0 / in_dim)).astype(np.float32),
        "fc1_b": np.zeros(hidden, dtype=np.float32),
        "ln1_w": np.ones(hidden, dtype=np.float32),
        "ln1_b": np.zeros(hidden, dtype=np.float32),
        "fc2_w": (rng.standard_normal((hidden, hidden)) * np.sqrt(2.0 / hidden)).astype(np.float32),
        "fc2_b": np.zeros(hidden, dtype=np.float32),
        "ln2_w": np.ones(hidden, dtype=np.float32),
        "ln2_b": np.zeros(hidden, dtype=np.float32),
        "fc3_w": (rng.standard_normal((1, hidden)) * np.sqrt(1.0 / hidden)).astype(np.float32),
        "fc3_b": np.array([-2.0], dtype=np.float32),
    }
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(val) for k, val in p.items()}

    X = np.concatenate([X_pos, X_neg], axis=0).astype(np.float32)
    y = np.concatenate([np.ones(len(X_pos), dtype=np.float32), np.zeros(len(X_neg), dtype=np.float32)])
    # Balance positive/negative total gradient mass, then apply extra false-positive penalty `neg_weight`
    pos_w = (len(X_neg) / max(1, len(X_pos)))
    w_sample = np.where(y > 0.5, pos_w, neg_weight).astype(np.float32)
    w_sample /= w_sample.mean()

    bs = min(256, len(X))
    step = 0
    for ep in range(epochs):
        perm = rng.permutation(len(X))
        ep_lr = lr * 0.5 * (1.0 + np.cos(np.pi * ep / max(1, epochs)))
        for s0 in range(0, len(X), bs):
            idx = perm[s0 : s0 + bs]
            xb = X[idx]
            yb = y[idx]
            wb = w_sample[idx]
            if ep < epochs - 8:
                xb = xb + rng.normal(0.0, 0.03, size=xb.shape).astype(np.float32)

            z1 = xb @ p["fc1_w"].T + p["fc1_b"]
            ln1, c1 = layernorm_fwd(z1, p["ln1_w"], p["ln1_b"])
            a1 = np.maximum(ln1, 0.0)
            z2 = a1 @ p["fc2_w"].T + p["fc2_b"]
            ln2, c2 = layernorm_fwd(z2, p["ln2_w"], p["ln2_b"])
            a2 = np.maximum(ln2, 0.0)
            logits = (a2 @ p["fc3_w"].T + p["fc3_b"]).reshape(-1)
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

            # Weighted BCE gradient
            dlog = ((probs - yb) * wb / len(idx)).astype(np.float32)[:, None]
            g: dict[str, np.ndarray] = {}
            g["fc3_w"] = dlog.T @ a2 + 2e-4 * p["fc3_w"]
            g["fc3_b"] = dlog.sum(axis=0)
            da2 = dlog @ p["fc3_w"]
            dln2 = da2 * (ln2 > 0.0)
            dz2, g["ln2_w"], g["ln2_b"] = layernorm_bwd(dln2, c2)
            g["fc2_w"] = dz2.T @ a1 + 2e-4 * p["fc2_w"]
            g["fc2_b"] = dz2.sum(axis=0)
            da1 = dz2 @ p["fc2_w"]
            dln1 = da1 * (ln1 > 0.0)
            dz1, g["ln1_w"], g["ln1_b"] = layernorm_bwd(dln1, c1)
            g["fc1_w"] = dz1.T @ xb + 2e-4 * p["fc1_w"]
            g["fc1_b"] = dz1.sum(axis=0)

            step += 1
            b1c = 1.0 - 0.9 ** step
            b2c = 1.0 - 0.999 ** step
            for k in p:
                m[k] = 0.9 * m[k] + 0.1 * g[k]
                v[k] = 0.999 * v[k] + 0.001 * (g[k] * g[k])
                p[k] -= ep_lr * (m[k] / b1c) / (np.sqrt(v[k] / b2c) + 1e-8)
    return p


def export_classifier_gguf(name: str, params: dict[str, np.ndarray], out_path: Path) -> None:
    hidden = int(params["fc1_w"].shape[0])
    pfx = f"oww.{name}"
    w = GgufWriter()
    w.add_str("general.architecture", "openwakeword")
    w.add_str("general.name", f"ArifiLabs Custom Wake Classifier ({name})")
    w.add_str_array("oww.models", [name])
    w.add_u32(f"{pfx}.in_dim", 1536)
    w.add_u32(f"{pfx}.hidden", hidden)
    w.add_bool(f"{pfx}.has_ln", True)
    w.add_bool(f"{pfx}.has_stage2", False)
    for k in ("fc1", "fc2", "fc3"):
        w.add_tensor(f"{pfx}.{k}.weight", params[f"{k}_w"])
        w.add_tensor(f"{pfx}.{k}.bias", params[f"{k}_b"])
    for k in ("ln1", "ln2"):
        w.add_tensor(f"{pfx}.{k}.weight", params[f"{k}_w"])
        w.add_tensor(f"{pfx}.{k}.bias", params[f"{k}_b"])
    w.write(out_path)


def main() -> int:
    ap = argparse.ArgumentParser(description="Train a standalone custom openWakeWord GGUF classifier head")
    ap.add_argument("--cli", type=Path, required=True, help="Path to llama-voice-cli")
    ap.add_argument("--wake-gguf", type=Path, required=True, help="Path to base openwakeword.gguf")
    ap.add_argument("--name", required=True, help="Model ID (e.g. hey_atlas)")
    ap.add_argument("--pos-dir", type=Path, required=True, help="Directory of positive 16 kHz WAV clips")
    ap.add_argument("--neg-dir", type=Path, required=True, help="Directory of negative 16 kHz WAV clips")
    ap.add_argument("--out", type=Path, required=True, help="Output standalone classifier GGUF path")
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--neg-weight", type=float, default=4.0)
    args = ap.parse_args()

    pos_wavs = sorted(args.pos_dir.glob("*.wav"))
    neg_wavs = sorted(args.neg_dir.glob("*.wav"))
    assert pos_wavs, f"No positive WAVs in {args.pos_dir}"
    assert neg_wavs, f"No negative WAVs in {args.neg_dir}"

    pos_wins = [extract_windows_from_embs(extract_cpp_embeddings(args.cli, args.wake_gguf, p), True) for p in pos_wavs]
    neg_wins = [extract_windows_from_embs(extract_cpp_embeddings(args.cli, args.wake_gguf, p), False, stride=2) for p in neg_wavs]
    X_pos = np.concatenate([w for w in pos_wins if len(w)], axis=0)
    X_neg = np.concatenate([w for w in neg_wins if len(w)], axis=0)
    print(f"[{args.name}] Extracted {len(X_pos)} pos windows ({len(pos_wavs)} wavs), {len(X_neg)} neg windows ({len(neg_wavs)} wavs)")

    params = train_mlp(X_pos, X_neg, hidden=args.hidden, epochs=args.epochs, neg_weight=args.neg_weight)
    export_classifier_gguf(args.name, params, args.out)
    print(f"Wrote {args.out} ({args.out.stat().st_size / 1024.0:.1f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
