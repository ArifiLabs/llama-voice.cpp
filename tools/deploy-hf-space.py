#!/usr/bin/env python3
"""Deploy the ArifiLabs/llama-voice-showcase static Hugging Face Space.

Single-source-of-truth publisher: builds the live 4-room product site directly from
docs/product/{catalog.json, releases.json, scorecards/vX.Y.Z.json} via tools/build_site.py,
rewrites relative parent links for the HF Space root, generates the MITNC-1.0 Space README,
and uploads atomically to https://huggingface.co/spaces/ArifiLabs/llama-voice-showcase.

Run with huggingface_hub installed (e.g. `uv run --with huggingface_hub python3 tools/deploy-hf-space.py --dry-run`):
  python3 tools/deploy-hf-space.py --dry-run
  python3 tools/deploy-hf-space.py --publish
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "docs" / "product"
SPACE_ID = "ArifiLabs/llama-voice-showcase"
SHARED_ASSET_NAMES = (
    "ArifiSans.woff2",
    "GeistMono.woff2",
    "mascot-sister-llama.webp",
    "og-llamavoice.jpg",
)


def rewrite_html_for_hf_root(html: str) -> str:
    """Rewrite arifilabs.com subdirectory paths so the 4-room site runs cleanly at Space root."""
    return (
        html.replace("../assets/", "assets/")
        .replace('href="../"', 'href="https://arifilabs.com/"')
        .replace('href="../llama-cpp/"', 'href="https://arifilabs.com/llama-cpp/"')
        .replace('href="../news/"', 'href="https://arifilabs.com/news/"')
        .replace('href="/privacy/"', 'href="https://arifilabs.com/privacy/"')
        .replace('href="/terms/"', 'href="https://arifilabs.com/terms/"')
        .replace('href="/llms.txt"', 'href="llms.txt"')
    )


def build_space_readme(catalog: dict, scorecard: dict) -> str:
    ver = catalog["current_release"]
    eng_total = scorecard["engines_total"]
    dsp_total = scorecard["dsp_stages_total"]
    short_desc = f"{ver}: {eng_total} voice AI models + {dsp_total} DSPs in C++20"
    if len(short_desc) > 60:
        raise AssertionError(f"HF Space short_description exceeds 60 chars ({len(short_desc)}): {short_desc}")
    return f"""---
title: ArifiLabs llama-voice.cpp {ver} Interactive Showcase
emoji: 🎙️
colorFrom: yellow
colorTo: gray
sdk: static
license: other
license_name: mitnc-1.0
license_link: https://github.com/ArifiLabs/llama-voice.cpp/blob/main/LICENSE
pinned: true
short_description: "{short_desc}"
models:
  - ArifiLabs/OmniVoice-GGUF
  - ArifiLabs/Breeze-TTS-2-GGUF
  - ArifiLabs/Qwen3-TTS-12Hz-GGUF
  - ArifiLabs/EdgeIn-Omni-2B-GGUF
  - ArifiLabs/Cohere-Transcribe-2.0-Nano-GGUF
  - ArifiLabs/Nemotron-3-Diarization-GGUF
  - ArifiLabs/AP-BWE-GGUF
  - ArifiLabs/VoxLock-GGUF
---

# ArifiLabs / llama-voice.cpp ({ver}) Interactive Showcase

Static mirror of the live 4-room interactive product showcase built directly from `docs/product/` (`index.html`, `get-started.html`, `benchmarks.html`, `releases.html`, `llms.txt`, and `capabilities.json`).

- **Live Website:** {catalog['links']['website']}
- **GitHub & Prebuilt Binaries:** {catalog['links']['github']}/releases/tag/{ver}
- **HF GGUF Collection:** {catalog['links']['hf_collection']}
- **License:** MITNC-1.0 (`LicenseRef-MITNC-1.0`, see `LICENSE`)
"""


def find_default_shared_assets() -> Path | None:
    env_dir = os.environ.get("ARIFI_SITE_ASSETS_DIR")
    if env_dir:
        p = Path(env_dir)
        if p.is_dir():
            return p
    sibling = REPO_ROOT.parent.parent / "company" / "04-website" / "landing" / "assets"
    return sibling if sibling.is_dir() else None


def find_default_site_dir() -> Path | None:
    env_dir = os.environ.get("ARIFI_SITE_LLAMA_VOICE_DIR")
    if env_dir:
        p = Path(env_dir)
        if p.is_dir():
            return p
    sibling = REPO_ROOT.parent.parent / "company" / "04-website" / "landing" / "llama-voice-cpp"
    return sibling if sibling.is_dir() else None


def collect_referenced_audio(catalog: dict) -> list[str]:
    urls: set[str] = set()

    def walk(obj):
        if isinstance(obj, dict):
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)
        elif isinstance(obj, str):
            clean = obj.split("?", 1)[0]
            if clean.endswith(".wav") and (clean.startswith("demo/") or clean.startswith("ab/")):
                urls.add(clean)

    walk(catalog)
    return sorted(urls)


def stage_space(
    stage_dir: Path,
    shared_assets_dir: Path | None,
    copy_locked_assets: bool,
    audio_source_dir: Path | None = None,
    audio_relpaths: list[str] | None = None,
) -> list[Path]:
    catalog = json.loads((DATA_DIR / "catalog.json").read_text(encoding="utf-8"))
    ver = catalog["current_release"]
    scorecard = json.loads((DATA_DIR / "scorecards" / f"{ver}.json").read_text(encoding="utf-8"))

    cmd = [sys.executable, str(REPO_ROOT / "tools" / "build_site.py"), "--out-dir", str(stage_dir)]
    if copy_locked_assets:
        cmd.append("--copy-locked-assets")
    subprocess.run(cmd, check=True)

    for html_name in ("index.html", "get-started.html", "benchmarks.html", "releases.html", "capabilities.html"):
        hp = stage_dir / html_name
        rewritten = rewrite_html_for_hf_root(hp.read_text(encoding="utf-8"))
        if "../assets/" in rewritten:
            raise AssertionError(f"Unrewritten '../assets/' left in staged {html_name}")
        if "\u2014" in rewritten or "\u2013" in rewritten:
            raise AssertionError(f"Em/en dash detected in staged {html_name}")
        hp.write_text(rewritten, encoding="utf-8")

    readme_txt = build_space_readme(catalog, scorecard)
    (stage_dir / "README.md").write_text(readme_txt, encoding="utf-8")

    if shared_assets_dir and shared_assets_dir.is_dir():
        assets_out = stage_dir / "assets"
        assets_out.mkdir(parents=True, exist_ok=True)
        for fname in SHARED_ASSET_NAMES:
            src = shared_assets_dir / fname
            if src.is_file():
                shutil.copy2(src, assets_out / fname)

    if audio_source_dir and audio_relpaths:
        for rel in audio_relpaths:
            src = audio_source_dir / rel
            if src.is_file():
                dst = stage_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)

    return sorted(p for p in stage_dir.rglob("*") if p.is_file())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage or publish the 4-room llama-voice.cpp HF Showcase Space.")
    ap.add_argument("--dry-run", action="store_true", help="Stage and validate files without uploading to Hugging Face")
    ap.add_argument("--publish", action="store_true", help="Upload staged files to ArifiLabs/llama-voice-showcase")
    ap.add_argument("--html-only", action="store_true", help="Upload only HTML/JSON/TXT/README (skip assets/locked/*)")
    ap.add_argument("--shared-assets-dir", type=Path, default=None, help="Directory containing ArifiSans.woff2, GeistMono.woff2, and mascot-sister-llama.webp")
    ap.add_argument("--site-dir", type=Path, default=None, help="Optional local llama-voice-cpp site dir containing demo/*.wav and ab/audio/*.wav")
    ap.add_argument("--space-id", default=SPACE_ID, help=f"Target HF Space repo ID (default: {SPACE_ID})")
    args = ap.parse_args(argv)

    if not args.dry_run and not args.publish:
        ap.error("Pass either --dry-run (validate locally) or --publish (upload to Hugging Face).")

    shared_dir = args.shared_assets_dir or find_default_shared_assets()
    site_dir = args.site_dir or find_default_site_dir()
    if args.publish:
        lint_cmd = [sys.executable, str(REPO_ROOT / "tools" / "lint_product_truth.py"), "--code-sync"]
        if site_dir and site_dir.is_dir():
            lint_cmd += ["--site-dir", str(site_dir)]
        lint_res = subprocess.run(lint_cmd)
        if lint_res.returncode != 0:
            raise SystemExit("Blocked HF Space publish: tools/lint_product_truth.py failed. Fix reported issues first.")
    catalog = json.loads((DATA_DIR / "catalog.json").read_text(encoding="utf-8"))
    ver = catalog["current_release"]
    referenced_audio = collect_referenced_audio(catalog)

    audio_to_stage: list[str] = []
    if not args.html_only and site_dir:
        if args.publish:
            try:
                from huggingface_hub import HfApi
            except ImportError as exc:
                raise SystemExit(
                    "huggingface_hub is required for --publish. Run via:\n"
                    "  uv run --with huggingface_hub python3 tools/deploy-hf-space.py --publish"
                ) from exc
            existing = set(HfApi().list_repo_files(repo_id=args.space_id, repo_type="space"))
            audio_to_stage = [r for r in referenced_audio if r not in existing and (site_dir / r).is_file()]
        else:
            audio_to_stage = [r for r in referenced_audio if (site_dir / r).is_file()]

    with tempfile.TemporaryDirectory(prefix="lv-hf-space-") as td:
        stage_dir = Path(td)
        files = stage_space(
            stage_dir,
            None if args.html_only else shared_dir,
            copy_locked_assets=not args.html_only,
            audio_source_dir=site_dir,
            audio_relpaths=audio_to_stage,
        )
        total_bytes = sum(p.stat().st_size for p in files)
        print(f"Staged {len(files)} files ({total_bytes / 1024:.1f} KiB) for {args.space_id} ({ver})")
        for p in files[:15]:
            print(f"  - {p.relative_to(stage_dir)}")
        if len(files) > 15:
            print(f"  ... (+{len(files) - 15} more)")

        if args.dry_run:
            print("[DRY-RUN] Validation passed. Pass --publish to upload.")
            return 0

        try:
            from huggingface_hub import CommitOperationAdd, HfApi
        except ImportError as exc:
            raise SystemExit(
                "huggingface_hub is required for --publish. Run via:\n"
                "  uv run --with huggingface_hub python3 tools/deploy-hf-space.py --publish"
            ) from exc

        api = HfApi()
        ops = [
            CommitOperationAdd(path_in_repo=str(p.relative_to(stage_dir)), path_or_fileobj=str(p))
            for p in files
        ]
        res = api.create_commit(
            repo_id=args.space_id,
            repo_type="space",
            operations=ops,
            commit_message=f"Sync llama-voice.cpp {ver} 4-room showcase from docs/product/",
        )
        print(f"Published HF Space commit: {res.commit_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
