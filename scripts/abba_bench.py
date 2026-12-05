#!/usr/bin/env python3
"""Controlled A -> B -> B -> A benchmark harness on the exact same binary via env kill-switches.

Example:
    python3 scripts/abba_bench.py \
        --env-a GGML_ARIFI_SNAKE_FUSE=0 \
        --env-b GGML_ARIFI_SNAKE_FUSE=1 \
        --metric-regex "total_ms=([0-9.]+)" \
        --lower-is-better \
        -- ./build/bench_higgs_dac
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from gpu_lock import gpu_lock, read_system_snapshot


def parse_env_pairs(pairs: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"Expected KEY=VAL env spec, got: {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def extract_metric(output: str, elapsed_ms: float, metric_regex: str | None, metric_json_key: str | None) -> float:
    if metric_json_key:
        for line in reversed(output.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                data = json.loads(line)
                cur: Any = data
                for part in metric_json_key.split("."):
                    cur = cur[part]
                return float(cur)
        raise ValueError(f"Could not find JSON object with key {metric_json_key!r} in output")
    if metric_regex:
        matches = re.findall(metric_regex, output)
        if not matches:
            raise ValueError(f"Metric regex {metric_regex!r} did not match output")
        val = matches[-1]
        if isinstance(val, tuple):
            val = val[0]
        return float(val)
    return elapsed_ms


def run_once(
    cmd: list[str],
    extra_env: dict[str, str],
    unset_env: list[str],
    metric_regex: str | None,
    metric_json_key: str | None,
) -> dict[str, Any]:
    env = os.environ.copy()
    for k in unset_env:
        env.pop(k, None)
    env.update(extra_env)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command exited with {proc.returncode} under env {extra_env}:\n{proc.stdout[-2000:]}"
        )
    metric = extract_metric(proc.stdout, elapsed_ms, metric_regex, metric_json_key)
    return {"metric": metric, "wall_ms": round(elapsed_ms, 3)}


def stats(vals: list[float]) -> dict[str, float]:
    mean = statistics.fmean(vals)
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {
        "n": len(vals),
        "mean": round(mean, 4),
        "std": round(std, 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Same-binary ABBA benchmark harness")
    parser.add_argument("--env-a", action="append", default=[], help="KEY=VAL for Arm A (repeatable)")
    parser.add_argument("--env-b", action="append", default=[], help="KEY=VAL for Arm B (repeatable)")
    parser.add_argument("--unset-a", action="append", default=[], help="Env var name to unset for Arm A (repeatable)")
    parser.add_argument("--unset-b", action="append", default=[], help="Env var name to unset for Arm B (repeatable)")
    parser.add_argument("--label-a", default="A", help="Display label for Arm A")
    parser.add_argument("--label-b", default="B", help="Display label for Arm B")
    parser.add_argument("--cycles", type=int, default=1, help="Number of ABBA cycles (each cycle runs A, B, B, A)")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs before measurement (using Arm A)")
    parser.add_argument("--metric-regex", default=None, help="Regex with one capture group extracting the metric")
    parser.add_argument("--metric-json-key", default=None, help="Dot-separated key from last JSON line in output")
    parser.add_argument("--unit", default="ms", help="Display unit for metric")
    parser.add_argument("--lower-is-better", action="store_true", help="Lower metric value is better (e.g., ms, RTF)")
    parser.add_argument("--higher-is-better", action="store_true", help="Higher metric value is better (e.g., tok/s)")
    parser.add_argument("--tag", default="abba", help="GPU lock marker tag")
    parser.add_argument("--no-lock", action="store_true", help="Skip GPU exclusivity lock")
    parser.add_argument("--json-out", type=Path, default=None, help="Write JSON summary receipt")
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to benchmark (after --)")
    args = parser.parse_args()

    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("Provide a command after --")

    lower_is_better = not args.higher_is_better
    env_a = parse_env_pairs(args.env_a)
    env_b = parse_env_pairs(args.env_b)
    schedule = ["A", "B", "B", "A"] * max(1, args.cycles)

    def execute_all() -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
        before = read_system_snapshot()
        for w in range(args.warmup):
            _ = run_once(cmd, env_a, args.unset_a, args.metric_regex, args.metric_json_key)
            print(f"[warmup {w + 1}/{args.warmup}] done", file=sys.stderr)

        runs: list[dict[str, Any]] = []
        for idx, arm in enumerate(schedule, 1):
            extra = env_a if arm == "A" else env_b
            unset = args.unset_a if arm == "A" else args.unset_b
            res = run_once(cmd, extra, unset, args.metric_regex, args.metric_json_key)
            rec = {"index": idx, "arm": arm, **res}
            runs.append(rec)
            lbl = args.label_a if arm == "A" else args.label_b
            print(f"  [{idx:>2}/{len(schedule)}] {lbl}: {res['metric']:.4f} {args.unit} (wall {res['wall_ms']:.1f} ms)")
        after = read_system_snapshot()
        return runs, before, after

    if args.no_lock:
        runs, before, after = execute_all()
    else:
        with gpu_lock(args.tag):
            runs, before, after = execute_all()

    vals_a = [r["metric"] for r in runs if r["arm"] == "A"]
    vals_b = [r["metric"] for r in runs if r["arm"] == "B"]
    st_a, st_b = stats(vals_a), stats(vals_b)

    raw_delta_pct = 100.0 * (st_b["mean"] - st_a["mean"]) / st_a["mean"] if st_a["mean"] != 0 else 0.0
    improvement_pct = -raw_delta_pct if lower_is_better else raw_delta_pct
    if lower_is_better:
        strict_win = max(vals_b) < min(vals_a)
    else:
        strict_win = min(vals_b) > max(vals_a)

    verdict = "WIN" if improvement_pct > 0 and strict_win else ("MARGINAL" if improvement_pct > 0 else "REGRESSION_OR_FLAT")

    print("\n=== ABBA Summary ===")
    print(f"  Arm {args.label_a} ({env_a}): mean={st_a['mean']:.4f} +/- {st_a['std']:.4f} {args.unit}  (min={st_a['min']:.4f}, max={st_a['max']:.4f})")
    print(f"  Arm {args.label_b} ({env_b}): mean={st_b['mean']:.4f} +/- {st_b['std']:.4f} {args.unit}  (min={st_b['min']:.4f}, max={st_b['max']:.4f})")
    print(f"  Delta (B vs A): {raw_delta_pct:+.2f}%  |  Improvement: {improvement_pct:+.2f}%  |  Verdict: {verdict}")

    summary = {
        "cmd": cmd,
        "label_a": args.label_a,
        "label_b": args.label_b,
        "env_a": env_a,
        "env_b": env_b,
        "unit": args.unit,
        "lower_is_better": lower_is_better,
        "runs": runs,
        "stats_a": st_a,
        "stats_b": st_b,
        "delta_pct": round(raw_delta_pct, 3),
        "improvement_pct": round(improvement_pct, 3),
        "strict_non_overlapping_win": strict_win,
        "verdict": verdict,
        "before": before,
        "after": after,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
