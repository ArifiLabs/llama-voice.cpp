#!/usr/bin/env python3
"""GPU exclusivity lock and Linux sysfs/meminfo telemetry snapshot helper.

Usage as a library:
    from gpu_lock import gpu_lock, read_gpu_telemetry, read_meminfo

    with gpu_lock("reverb-bench") as snap_before:
        ...

Usage as a CLI wrapper:
    python3 scripts/gpu_lock.py --tag vk-smoke -- ./build/test_ggml_vulkan
    python3 scripts/gpu_lock.py --telemetry
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import glob
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterator

DEFAULT_LOCK_DIR = Path(os.environ.get("LLAMA_VOICE_LOCK_DIR", "/tmp/llama-voice-gpu-locks"))


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _read_int(path: Path) -> int | None:
    txt = _read_text(path)
    if txt is None:
        return None
    try:
        return int(txt)
    except ValueError:
        return None


def find_amd_drm_card() -> Path | None:
    """Return the first DRM card device path exposing AMD mem_info_vram_used."""
    for card in sorted(Path("/sys/class/drm").glob("card[0-9]*/device")):
        if (card / "mem_info_vram_used").is_file() or (card / "gpu_busy_percent").is_file():
            return card
    return None


def read_gpu_telemetry() -> dict[str, Any]:
    """Read live AMD GPU sysfs telemetry (busy %, VRAM/GTT bytes, active sclk, temp C)."""
    card = find_amd_drm_card()
    if card is None:
        return {"available": False}

    vram_used = _read_int(card / "mem_info_vram_used")
    vram_total = _read_int(card / "mem_info_vram_total")
    gtt_used = _read_int(card / "mem_info_gtt_used")
    gtt_total = _read_int(card / "mem_info_gtt_total")
    busy_pct = _read_int(card / "gpu_busy_percent")

    sclk_raw = _read_text(card / "pp_dpm_sclk")
    sclk_active = None
    if sclk_raw:
        for line in sclk_raw.splitlines():
            if "*" in line:
                sclk_active = line.strip()
                break

    temp_c = None
    for temp_path in sorted(glob.glob(str(card / "hwmon/hwmon*/temp1_input"))):
        millideg = _read_int(Path(temp_path))
        if millideg is not None:
            temp_c = round(millideg / 1000.0, 1)
            break

    return {
        "available": True,
        "card": card.parent.name,
        "gpu_busy_percent": busy_pct,
        "vram_used_mb": round(vram_used / (1024 * 1024), 2) if vram_used is not None else None,
        "vram_total_mb": round(vram_total / (1024 * 1024), 2) if vram_total is not None else None,
        "gtt_used_mb": round(gtt_used / (1024 * 1024), 2) if gtt_used is not None else None,
        "gtt_total_mb": round(gtt_total / (1024 * 1024), 2) if gtt_total is not None else None,
        "sclk_active": sclk_active,
        "temp_c": temp_c,
    }


def read_meminfo() -> dict[str, float]:
    """Read MemTotal, MemFree, and MemAvailable in MB from /proc/meminfo."""
    want = {"MemTotal", "MemFree", "MemAvailable", "SwapFree"}
    out: dict[str, float] = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                key = parts[0].rstrip(":")
                if key in want:
                    out[f"{key.lower()}_mb"] = round(int(parts[1]) / 1024.0, 2)
    except OSError:
        pass
    return out


def read_system_snapshot() -> dict[str, Any]:
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hostname": socket.gethostname(),
        "gpu": read_gpu_telemetry(),
        "meminfo": read_meminfo(),
    }


@contextlib.contextmanager
def gpu_lock(
    tag: str,
    lock_dir: Path = DEFAULT_LOCK_DIR,
    timeout_s: float = 300.0,
    poll_s: float = 0.5,
) -> Iterator[dict[str, Any]]:
    """Hold a GPU-BUSY-<tag>.marker lock atomically across parallel sessions."""
    safe_tag = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in tag) or "run"
    lock_dir.mkdir(parents=True, exist_ok=True)
    master_lock = lock_dir / "GPU-BUSY.lock"
    marker_path = lock_dir / f"GPU-BUSY-{safe_tag}.marker"
    deadline = time.monotonic() + timeout_s
    acquired = False

    while True:
        try:
            fd = os.open(str(master_lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            meta = {
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "tag": safe_tag,
                "acquired_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            payload = json.dumps(meta, indent=2) + "\n"
            os.write(fd, payload.encode("utf-8"))
            os.close(fd)
            marker_path.write_text(payload, encoding="utf-8")
            acquired = True
            break
        except OSError as exc:
            if exc.errno != errno.EEXIST:
                raise
            # Check for stale lock from a dead process on the same host
            try:
                existing = json.loads(master_lock.read_text(encoding="utf-8"))
                if (
                    existing.get("host") == socket.gethostname()
                    and isinstance(existing.get("pid"), int)
                    and not _pid_alive(existing["pid"])
                ):
                    master_lock.unlink(missing_ok=True)
                    old_tag = existing.get("tag")
                    if old_tag:
                        (lock_dir / f"GPU-BUSY-{old_tag}.marker").unlink(missing_ok=True)
                    continue
            except (OSError, ValueError):
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for GPU lock at {master_lock}")
            time.sleep(poll_s)

    try:
        yield read_system_snapshot()
    finally:
        if acquired:
            marker_path.unlink(missing_ok=True)
            master_lock.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="GPU exclusivity lock and telemetry wrapper")
    parser.add_argument("--tag", default="cmd", help="Lock marker tag")
    parser.add_argument("--timeout", type=float, default=300.0, help="Lock acquire timeout seconds")
    parser.add_argument("--telemetry", action="store_true", help="Print JSON system/GPU snapshot and exit")
    parser.add_argument("--print-telemetry", action="store_true", help="Print before/after telemetry around command")
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to run (prefix with --)")
    args = parser.parse_args()

    if args.telemetry:
        print(json.dumps(read_system_snapshot(), indent=2))
        return 0

    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("Provide --telemetry or a command after --")

    with gpu_lock(args.tag, timeout_s=args.timeout) as before:
        t0 = time.monotonic()
        proc = subprocess.run(cmd)
        elapsed_s = time.monotonic() - t0
        after = read_system_snapshot()

    if args.print_telemetry:
        print(
            json.dumps(
                {
                    "tag": args.tag,
                    "returncode": proc.returncode,
                    "elapsed_s": round(elapsed_s, 4),
                    "before": before,
                    "after": after,
                },
                indent=2,
            ),
            file=sys.stderr,
        )
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
