#!/usr/bin/env python3
"""Run a command with GGML_VK_PERF_LOGGER=1 and summarize top-N GPU ops descending by total us.

Example:
    python3 scripts/profile_vk.py --top 20 -- ./build/test_ggml_vulkan
    python3 scripts/profile_vk.py --parse-log path/to/perf.log
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from gpu_lock import gpu_lock, read_system_snapshot

# Matches ggml-vulkan perf logger lines, e.g.:
#   MUL_MAT f16 m=2048 n=108 k=1024: 1 x 272.117 us = 272.117 us (1663.9 GFLOPS)
#   CONV_TRANSPOSE_1D: 1 x 697.845 us = 697.845 us
#   Total time = 2033.10 us  (excluded from per-op table)
VK_PERF_RE = re.compile(
    r"^\s*(?P<label>.+?):\s*(?P<calls>[0-9]+)\s*x\s*(?P<avg_us>[0-9]+(?:\.[0-9]+)?)\s*us\s*=\s*(?P<total_us>[0-9]+(?:\.[0-9]+)?)\s*us\b(?P<rest>.*)$"
)
GENERIC_US_RE = re.compile(
    r"^\s*(?P<label>.+?)\s*=\s*(?P<total_us>[0-9]+(?:\.[0-9]+)?)\s*us\b(?P<rest>.*)$"
)
GFLOPS_RE = re.compile(r"(?P<gflops>[0-9]+(?:\.[0-9]+)?)\s*GFLOP/?s", re.IGNORECASE)
IGNORE_LABELS = {"total time", "total"}


def parse_perf_lines(text: str, bytes_per_weight: float | None = None) -> list[dict[str, Any]]:
    """Aggregate GGML_VK_PERF_LOGGER output lines by op label and sort descending by total us."""
    agg: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"label": "", "total_us": 0.0, "calls": 0, "gflops_samples": []}
    )

    for raw in text.splitlines():
        m = VK_PERF_RE.match(raw)
        if m:
            label = " ".join(m.group("label").strip().split())
            calls = int(m.group("calls"))
            us = float(m.group("total_us"))
            rest = m.group("rest") or ""
        else:
            m = GENERIC_US_RE.match(raw)
            if not m:
                continue
            label = " ".join(m.group("label").strip().split())
            if label.lower() in IGNORE_LABELS:
                continue
            calls = 1
            us = float(m.group("total_us"))
            rest = m.group("rest") or ""

        if label.lower() in IGNORE_LABELS:
            continue

        entry = agg[label]
        entry["label"] = label
        entry["total_us"] += us
        entry["calls"] += calls

        gm = GFLOPS_RE.search(rest)
        if gm:
            entry["gflops_samples"].append(float(gm.group("gflops")))

    rows: list[dict[str, Any]] = []
    grand_total = sum(v["total_us"] for v in agg.values()) or 1.0
    for entry in agg.values():
        gflops = (
            sum(entry["gflops_samples"]) / len(entry["gflops_samples"])
            if entry["gflops_samples"]
            else None
        )
        eff_gbs = None
        if gflops is not None and bytes_per_weight is not None:
            eff_gbs = (gflops / 2.0) * bytes_per_weight
        rows.append(
            {
                "label": entry["label"],
                "total_us": round(entry["total_us"], 2),
                "pct": round(100.0 * entry["total_us"] / grand_total, 2),
                "calls": entry["calls"],
                "avg_us": round(entry["total_us"] / max(entry["calls"], 1), 2),
                "gflops": round(gflops, 2) if gflops is not None else None,
                "eff_gb_s": round(eff_gbs, 2) if eff_gbs is not None else None,
            }
        )

    rows.sort(key=lambda r: r["total_us"], reverse=True)
    return rows


def format_table(rows: list[dict[str, Any]], top: int) -> str:
    shown = rows[:top]
    lines = [
        f"{'Rank':>4}  {'Total us':>11}  {'%':>6}  {'Calls':>6}  {'Avg us':>9}  {'GFLOPS':>8}  {'Eff GB/s':>8}  Op",
        "-" * 100,
    ]
    for idx, r in enumerate(shown, 1):
        gf = f"{r['gflops']:.1f}" if r["gflops"] is not None else "-"
        bw = f"{r['eff_gb_s']:.1f}" if r["eff_gb_s"] is not None else "-"
        lines.append(
            f"{idx:>4}  {r['total_us']:>11.2f}  {r['pct']:>5.1f}%  {r['calls']:>6}  {r['avg_us']:>9.2f}  {gf:>8}  {bw:>8}  {r['label']}"
        )
    total_us = sum(r["total_us"] for r in rows)
    lines.append("-" * 100)
    lines.append(f"Total accounted GPU op time: {total_us:.2f} us ({total_us / 1000.0:.3f} ms) across {len(rows)} unique ops")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile ggml-vulkan ops via GGML_VK_PERF_LOGGER=1")
    parser.add_argument("--top", type=int, default=20, help="Number of top ops to display")
    parser.add_argument("--bytes-per-weight", type=float, default=None, help="Bytes/weight for effective GB/s estimate (e.g. 1.0625 for Q8_0, 2.0 for F16)")
    parser.add_argument("--parse-log", type=Path, default=None, help="Parse an existing perf logger output file instead of executing")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--raw-out", type=Path, default=None, help="Optional raw stdout+stderr capture path")
    parser.add_argument("--no-lock", action="store_true", help="Skip GPU exclusivity lock")
    parser.add_argument("--tag", default="profile-vk", help="GPU lock tag")
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to profile (after --)")
    args = parser.parse_args()

    if args.parse_log is not None:
        combined = args.parse_log.read_text(encoding="utf-8", errors="replace")
        returncode = 0
        before = after = None
    else:
        cmd = args.cmd
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            parser.error("Provide --parse-log or a command after --")
        env = os.environ.copy()
        env["GGML_VK_PERF_LOGGER"] = "1"
        if args.no_lock:
            before = read_system_snapshot()
            proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            after = read_system_snapshot()
        else:
            with gpu_lock(args.tag) as before:
                proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                after = read_system_snapshot()
        combined = proc.stdout or ""
        returncode = proc.returncode
        if args.raw_out is not None:
            args.raw_out.parent.mkdir(parents=True, exist_ok=True)
            args.raw_out.write_text(combined, encoding="utf-8")

    rows = parse_perf_lines(combined, bytes_per_weight=args.bytes_per_weight)
    if rows:
        print(format_table(rows, args.top))
    else:
        print("No GGML_VK_PERF_LOGGER '= <X> us' lines detected in output.", file=sys.stderr)
        if combined:
            tail = "\n".join(combined.splitlines()[-30:])
            print("--- Command output tail ---\n" + tail, file=sys.stderr)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "returncode": returncode,
                    "top_ops": rows[: args.top],
                    "all_ops_count": len(rows),
                    "total_us": round(sum(r["total_us"] for r in rows), 2),
                    "before": before,
                    "after": after,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
