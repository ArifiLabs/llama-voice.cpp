#!/usr/bin/env python3
"""Unified Release Publisher for ArifiLabs/llama-voice.cpp.

Runs the full single-source-of-truth release propagation chain in safe order:
  1. Product local sync: packaging/* (Scoop, Homebrew, AUR), addon/* (HA config + Dockerfile),
     4-room product website + llms.txt + capabilities.json, company manifest, HF cards dry-run,
     and full code-vs-facts + audio/visual truth lint.
  2. Cross-repo company sync: product-releases.json, arifilabs-copy.json, arifilabs.com Home + /news/.
  3. Optional GitHub Org Profile sync (ArifiLabs/ArifiLabs README).
  4. Optional Hugging Face publish (26 GGUF repo cards + Showcase Space).
  5. Optional Cloudflare Pages production deploy (enforcing [LLAMA-VOICE TRUTH GATE]).

Defaults to --dry-run (prints every command and runs read-only checks only).
Pass --execute to actually run local regenerations, and opt-in flags (--publish-hf,
--publish-github-profile, --deploy-web) for remote pushes so nothing publishes by accident.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMPANY_ROOT = ROOT.parent.parent / "company"
SITE_DIR = COMPANY_ROOT / "04-website" / "landing" / "llama-voice-cpp"
COMPANY_VENV_PY = ROOT.parent.parent / "cache" / "company-type-venv" / "bin" / "python"


def _py(prefer_company_venv: bool = False) -> str:
    if prefer_company_venv and COMPANY_VENV_PY.is_file():
        return str(COMPANY_VENV_PY)
    return sys.executable


def _run(label: str, cmd: list[str], *, execute: bool) -> None:
    pretty = " ".join(shlex.quote(c) for c in cmd)
    prefix = "[RUN]" if execute else "[DRY-RUN]"
    print(f"\n{prefix} {label}\n  $ {pretty}")
    if execute:
        subprocess.run(cmd, check=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Orchestrate full llama-voice.cpp release sync & publish.")
    ap.add_argument("--execute", action="store_true", help="Execute local sync steps (default is dry-run plan + read-only checks)")
    ap.add_argument("--sha256sums", type=Path, default=None, help="Optional SHA256SUMS.txt from GitHub Release to update packaging hashes")
    ap.add_argument("--publish-hf", action="store_true", help="Also publish 26 HF GGUF model cards and HF Showcase Space")
    ap.add_argument("--publish-github-profile", action="store_true", help="Also sync ArifiLabs/ArifiLabs GitHub org profile README")
    ap.add_argument("--deploy-web", action="store_true", help="Also deploy arifilabs.com to Cloudflare Pages")
    ap.add_argument("--bypass-llamacpp-bench-gate", action="store_true", help="Pass --bypass-benchmark-gate when unrelated llama.cpp bench data blocks deploy")
    args = ap.parse_args(argv)

    cat = json.loads((ROOT / "docs" / "product" / "catalog.json").read_text(encoding="utf-8"))
    ver = cat["current_release"]
    print(f"=== ArifiLabs llama-voice.cpp Release Publisher ({ver}) ===")
    print(f"Mode: {'EXECUTE' if args.execute else 'DRY-RUN (pass --execute to apply)'}")

    if not args.execute:
        # Read-only verification pass so dry-run already validates everything is clean
        _run("1. Check product truth, code-sync, addon, packaging & site", [
            _py(), str(ROOT / "tools" / "release_sync.py"), "--check",
            "--site-dir", str(SITE_DIR), "--company-dir", str(COMPANY_ROOT),
        ], execute=True)
        _run("2. Check cross-repo company truth manifest & copy", [
            _py(), str(COMPANY_ROOT / "01-strategy" / "sync_product_truth.py"), "--check",
        ], execute=True)
        print("\n[DRY-RUN] Planned publish commands when --execute is passed:")
        _run("Step A: Sync packaging, addon, 4-room site & HF dry-run", [
            _py(), str(ROOT / "tools" / "release_sync.py"), "--sync-local",
            "--site-dir", str(SITE_DIR), "--company-dir", str(COMPANY_ROOT),
        ], execute=False)
        _run("Step B: Sync company manifest, copy & rebuild arifilabs.com Home + /news/", [
            _py(True), str(COMPANY_ROOT / "01-strategy" / "sync_product_truth.py"),
            "--write-manifest", "--sync-copy", "--rebuild-landing",
        ], execute=False)
        if args.publish_github_profile:
            _run("Step C: Sync ArifiLabs GitHub Org Profile README", [
                _py(), str(COMPANY_ROOT / "01-strategy" / "sync_product_truth.py"), "--sync-github-profile",
            ], execute=False)
        if args.publish_hf:
            _run("Step D: Publish 26 HF GGUF cards + HF Showcase Space", [
                _py(), str(ROOT / "tools" / "release_sync.py"), "--sync-hf-cards", "--sync-hf-space",
            ], execute=False)
        if args.deploy_web:
            dcmd = [_py(), str(COMPANY_ROOT / "04-website" / "deploy_arifilabs.py")]
            if args.bypass_llamacpp_bench_gate:
                dcmd.append("--bypass-benchmark-gate")
            _run("Step E: Deploy arifilabs.com to Cloudflare Pages", dcmd, execute=False)
        print("\n[OK] Dry-run verification passed. Re-run with --execute (and desired --publish-* flags) to apply.")
        return 0

    sync_cmd = [
        _py(), str(ROOT / "tools" / "release_sync.py"), "--sync-local",
        "--site-dir", str(SITE_DIR), "--company-dir", str(COMPANY_ROOT),
    ]
    if args.sha256sums:
        sync_cmd += ["--sha256sums", str(args.sha256sums)]
    _run("Step 1/5: Sync packaging, addon, 4-room site, HF dry-run & lint", sync_cmd, execute=True)

    _run("Step 2/5: Sync company manifest, arifilabs-copy.json & rebuild Home + /news/", [
        _py(True), str(COMPANY_ROOT / "01-strategy" / "sync_product_truth.py"),
        "--write-manifest", "--sync-copy", "--rebuild-landing",
    ], execute=True)

    if args.publish_github_profile:
        _run("Step 3/5: Sync ArifiLabs GitHub Org Profile README", [
            _py(), str(COMPANY_ROOT / "01-strategy" / "sync_product_truth.py"), "--sync-github-profile",
        ], execute=True)

    if args.publish_hf:
        _run("Step 4/5: Publish 26 HF GGUF model cards + HF Showcase Space", [
            _py(), str(ROOT / "tools" / "release_sync.py"), "--sync-hf-cards", "--sync-hf-space",
        ], execute=True)

    if args.deploy_web:
        dcmd = [_py(), str(COMPANY_ROOT / "04-website" / "deploy_arifilabs.py")]
        if args.bypass_llamacpp_bench_gate:
            dcmd.append("--bypass-benchmark-gate")
        _run("Step 5/5: Deploy arifilabs.com to Cloudflare Pages", dcmd, execute=True)

    print(f"\n[PASS] Release publish flow completed cleanly for {ver}.")
    print("Next (human-approved): scaffold/update /news/ story if new, then publish X Article + LinkedIn posts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
