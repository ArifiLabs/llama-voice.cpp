#!/usr/bin/env python3
"""GGUF and SafeTensors tensor census tool for llama-voice.cpp.

Dumps (name, shape, dtype/quant_type, bytes), groups footprint by module prefix,
and flags non-wave64-aligned K dims, small-M/large-K projections, and F32/BF16 hotspots.

Example:
    python3 scripts/inspect_gguf.py path/to/model.gguf
    python3 scripts/inspect_gguf.py path/to/model.safetensors --group-depth 2 --json-out census.json
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# Optionally add sibling llama.cpp gguf-py to sys.path when system gguf is not installed
_LOCAL_GGUF_PY = Path(__file__).resolve().parents[2] / "llama.cpp" / "source" / "gguf-py"
if _LOCAL_GGUF_PY.is_dir() and str(_LOCAL_GGUF_PY) not in sys.path:
    sys.path.append(str(_LOCAL_GGUF_PY))

SAFETENSORS_DTYPE_BYTES = {
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "I8": 1,
    "U8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "BOOL": 1,
}


def inspect_safetensors(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    with path.open("rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"{path}: truncated safetensors header")
        header_len = struct.unpack("<Q", header_len_bytes)[0]
        header = json.loads(f.read(header_len).decode("utf-8"))

    metadata = header.pop("__metadata__", {})
    tensors: list[dict[str, Any]] = []
    for name, info in sorted(header.items()):
        dtype = info["dtype"]
        shape = list(info["shape"])
        start, end = info["data_offsets"]
        nbytes = end - start
        numel = 1
        for d in shape:
            numel *= d
        tensors.append(
            {
                "name": name,
                "shape": shape,
                "dtype": dtype,
                "numel": numel,
                "nbytes": nbytes,
            }
        )
    return metadata, tensors


def inspect_gguf(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    try:
        from gguf import GGUFReader  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "gguf Python package not found. Install gguf (`pip install gguf`) or clone sibling llama.cpp/source/gguf-py."
        ) from exc

    reader = GGUFReader(str(path), mode="r")
    metadata: dict[str, Any] = {}
    for key, field in reader.fields.items():
        try:
            parts = [field.parts[idx] for idx in field.data]
            if len(parts) == 1 and hasattr(parts[0], "tolist"):
                val = parts[0].tolist()
                if isinstance(val, list) and len(val) == 1:
                    val = val[0]
            else:
                val = str(field.types)
            metadata[key] = val
        except Exception:
            metadata[key] = "<binary>"

    tensors: list[dict[str, Any]] = []
    for t in reader.tensors:
        shape = [int(x) for x in t.shape]
        numel = 1
        for d in shape:
            numel *= d
        tensors.append(
            {
                "name": t.name,
                "shape": shape,
                "dtype": t.tensor_type.name,
                "numel": numel,
                "nbytes": int(t.n_bytes),
            }
        )
    return metadata, tensors


def analyze_tensors(tensors: list[dict[str, Any]], is_gguf: bool, group_depth: int) -> dict[str, Any]:
    total_bytes = sum(t["nbytes"] for t in tensors)
    total_params = sum(t["numel"] for t in tensors)

    by_dtype: dict[str, dict[str, int]] = defaultdict(lambda: {"count": 0, "bytes": 0, "params": 0})
    by_group: dict[str, dict[str, int]] = defaultdict(lambda: {"count": 0, "bytes": 0, "params": 0})

    non_wave64_k: list[dict[str, Any]] = []
    f32_bf16_hotspots: list[dict[str, Any]] = []
    small_m_large_k: list[dict[str, Any]] = []

    for t in tensors:
        dtype = t["dtype"]
        shape = t["shape"]
        nbytes = t["nbytes"]
        numel = t["numel"]

        by_dtype[dtype]["count"] += 1
        by_dtype[dtype]["bytes"] += nbytes
        by_dtype[dtype]["params"] += numel

        parts = t["name"].split(".")
        grp = ".".join(parts[: min(group_depth, len(parts))])
        by_group[grp]["count"] += 1
        by_group[grp]["bytes"] += nbytes
        by_group[grp]["params"] += numel

        if len(shape) >= 2:
            # In GGUF, shape[0] is inner (K) dimension; in SafeTensors (PyTorch), shape[-1] is inner (K)
            k_dim = shape[0] if is_gguf else shape[-1]
            m_dim = shape[1] if is_gguf else shape[0]
            if k_dim >= 32 and (k_dim % 64 != 0):
                non_wave64_k.append({"name": t["name"], "shape": shape, "k_dim": k_dim, "dtype": dtype, "mb": round(nbytes / 1e6, 3)})
            if m_dim <= 64 and k_dim >= 512:
                small_m_large_k.append({"name": t["name"], "shape": shape, "m_dim": m_dim, "k_dim": k_dim, "dtype": dtype})

        if dtype in ("F32", "BF16") and nbytes >= 1_000_000:
            f32_bf16_hotspots.append({"name": t["name"], "shape": shape, "dtype": dtype, "mb": round(nbytes / 1e6, 3)})

    f32_bf16_hotspots.sort(key=lambda x: x["mb"], reverse=True)
    largest = sorted(tensors, key=lambda x: x["nbytes"], reverse=True)[:20]

    return {
        "tensor_count": len(tensors),
        "total_params": total_params,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "by_dtype": {k: dict(v) for k, v in sorted(by_dtype.items(), key=lambda kv: kv[1]["bytes"], reverse=True)},
        "by_group": {k: dict(v) for k, v in sorted(by_group.items(), key=lambda kv: kv[1]["bytes"], reverse=True)},
        "non_wave64_k_count": len(non_wave64_k),
        "non_wave64_k_sample": non_wave64_k[:25],
        "f32_bf16_hotspots_count": len(f32_bf16_hotspots),
        "f32_bf16_hotspots": f32_bf16_hotspots[:25],
        "small_m_large_k_count": len(small_m_large_k),
        "small_m_large_k": small_m_large_k[:20],
        "largest_tensors": [
            {"name": t["name"], "shape": t["shape"], "dtype": t["dtype"], "mb": round(t["nbytes"] / (1024 * 1024), 3)}
            for t in largest
        ],
    }


def print_report(path: Path, summary: dict[str, Any], tensors: list[dict[str, Any]], dump_all: bool) -> None:
    print(f"=== Tensor Census: {path.name} ===")
    print(
        f"Tensors: {summary['tensor_count']}  |  Params: {summary['total_params']:,}  |  Size: {summary['total_mb']:.2f} MiB ({summary['total_bytes']:,} bytes)"
    )

    print("\n-- By Dtype --")
    for dt, info in summary["by_dtype"].items():
        print(f"  {dt:<12}  {info['count']:>5} tensors  {info['bytes'] / (1024 * 1024):>8.2f} MiB  ({info['params']:>12,} params)")

    print("\n-- By Module Group --")
    for grp, info in list(summary["by_group"].items())[:25]:
        print(f"  {grp:<36}  {info['count']:>5} tensors  {info['bytes'] / (1024 * 1024):>8.2f} MiB")

    print("\n-- Top 15 Largest Tensors --")
    for t in summary["largest_tensors"][:15]:
        print(f"  {t['mb']:>8.3f} MiB  {t['dtype']:<6}  {str(t['shape']):<22}  {t['name']}")

    print(
        f"\n-- Flags: non-wave64 K={summary['non_wave64_k_count']}  |  F32/BF16 >=1MB={summary['f32_bf16_hotspots_count']}  |  small-M/large-K={summary['small_m_large_k_count']} --"
    )
    if summary["non_wave64_k_sample"]:
        print("  Non-wave64 K (first 15):")
        for item in summary["non_wave64_k_sample"][:15]:
            print(f"    K={item['k_dim']:<5} {item['dtype']:<6} {str(item['shape']):<22} {item['name']}")
    if summary["f32_bf16_hotspots"]:
        print("  F32/BF16 >=1MB hotspots (first 15):")
        for item in summary["f32_bf16_hotspots"][:15]:
            print(f"    {item['mb']:>7.2f} MB  {item['dtype']:<5} {str(item['shape']):<22} {item['name']}")

    if dump_all:
        print("\n-- All Tensors --")
        for t in tensors:
            print(f"  {t['dtype']:<8} {str(t['shape']):<24} {t['nbytes']:>11,}  {t['name']}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect GGUF or SafeTensors model layout and Vulkan alignment flags")
    parser.add_argument("model", type=Path, help="Path to .gguf or .safetensors file")
    parser.add_argument("--group-depth", type=int, default=2, help="Dot-prefix depth for grouping")
    parser.add_argument("--dump-all", action="store_true", help="Print every tensor")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    suffix = args.model.suffix.lower()
    if suffix == ".safetensors":
        metadata, tensors = inspect_safetensors(args.model)
        is_gguf = False
    elif suffix == ".gguf":
        metadata, tensors = inspect_gguf(args.model)
        is_gguf = True
    else:
        parser.error(f"Unsupported extension {suffix!r}; expected .gguf or .safetensors")

    summary = analyze_tensors(tensors, is_gguf=is_gguf, group_depth=args.group_depth)
    print_report(args.model, summary, tensors, dump_all=args.dump_all)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "path": str(args.model),
                    "format": "gguf" if is_gguf else "safetensors",
                    "metadata_keys": sorted(metadata.keys()),
                    "summary": summary,
                    "tensors": tensors,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
