#!/usr/bin/env python3
"""Render and optionally sync all 26 ArifiLabs Hugging Face GGUF model cards from docs/product/catalog.json.

Preserves every repo's curated narrative, upstream license, live GGUF SHA-256s, and embedded audio
demos while automatically overlaying the latest measured release version, speeds, comparator link,
and MITNC-1.0 runtime metadata from docs/product/{catalog.json, scorecards/vX.Y.Z.json}.

Examples:
  # Offline validation of all 26 specs + catalog.json overlay (zero network)
  python3 tools/hf_cards/build_all_26.py --offline-dry-run

  # Fetch live HF inventory/audio blocks & preview README diffs (no upload)
  uv run --with huggingface_hub python3 tools/hf_cards/build_all_26.py --mode readme-only --fetch-live

  # Publish updated READMEs to all 26 HF GGUF repos (only uploads repos whose README changed)
  uv run --with huggingface_hub python3 tools/hf_cards/build_all_26.py --mode readme-only --fetch-live --publish
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

WORK_DIR = Path(__file__).resolve().parent
REPO_ROOT = WORK_DIR.parents[1]
PRODUCT_DIR = REPO_ROOT / "docs" / "product"

if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

import render_engine as re_mod
from specs_part1 import SPECS_PART1
from specs_part2 import SPECS_PART2


def load_truth() -> tuple[dict, dict]:
    catalog = json.loads((PRODUCT_DIR / "catalog.json").read_text(encoding="utf-8"))
    ver = catalog["current_release"]
    scorecard = json.loads((PRODUCT_DIR / "scorecards" / f"{ver}.json").read_text(encoding="utf-8"))
    return catalog, scorecard


def extract_preserved_audio_block(readme_text: str) -> str:
    """Preserve any existing playable <audio> demo section from the live HF README verbatim."""
    m = re.search(
        r"(##\s+[^\n]*(?:Audio|Demo|Sample|Listen)[^\n]*\n.*?)(?=\n##\s+|\Z)",
        readme_text,
        flags=re.S | re.I,
    )
    if m and "<audio" in m.group(1):
        return m.group(1).strip()
    return ""


def parse_yaml_scalar(yaml_text: str, key: str) -> str:
    m = re.search(rf"^{re.escape(key)}:\s*(.+?)\s*$", yaml_text, flags=re.M)
    return m.group(1).strip().strip('"').strip("'") if m else ""


def fetch_live_repo_state(api, repo_id: str) -> tuple[dict, str, str]:
    """Read live GGUF file list, SHA-256s, YAML metadata, and existing README from Hugging Face Hub."""
    info = api.model_info(repo_id, files_metadata=True)
    ggufs = []
    for sib in info.siblings or []:
        if sib.rfilename.endswith(".gguf"):
            sha = sib.lfs.sha256 if (sib.lfs and getattr(sib.lfs, "sha256", None)) else ""
            sz = sib.size or (sib.lfs.size if (sib.lfs and getattr(sib.lfs, "size", None)) else 0)
            ggufs.append({"filename": sib.rfilename, "size_bytes": int(sz or 0), "sha256": sha})

    existing_readme = ""
    try:
        lp = Path(api.hf_hub_download(repo_id=repo_id, filename="README.md", repo_type="model"))
        existing_readme = lp.read_text(encoding="utf-8", errors="replace")
    except Exception:
        existing_readme = ""

    yaml_hdr = ""
    ym = re.match(r"^---\n(.*?)\n---", existing_readme, flags=re.S)
    if ym:
        yaml_hdr = ym.group(1)

    inv_item = {
        "repo_id": repo_id,
        "license": parse_yaml_scalar(yaml_hdr, "license"),
        "license_name": parse_yaml_scalar(yaml_hdr, "license_name"),
        "license_link": parse_yaml_scalar(yaml_hdr, "license_link"),
        "base_model": parse_yaml_scalar(yaml_hdr, "base_model"),
        "pipeline_tag": parse_yaml_scalar(yaml_hdr, "pipeline_tag"),
        "ggufs": ggufs,
    }
    audio_block = extract_preserved_audio_block(existing_readme)
    return inv_item, audio_block, existing_readme


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build and optionally publish all 26 ArifiLabs HF GGUF model cards.")
    ap.add_argument("--mode", choices=("readme-only", "full"), default="readme-only", help="Render READMEs only (fast) or also re-render Hero/Story PNGs")
    ap.add_argument("--offline-dry-run", action="store_true", help="Validate all 26 catalog-synced READMEs offline without HF API calls")
    ap.add_argument("--fetch-live", action="store_true", help="Fetch live GGUF SHA-256s, licenses, and audio blocks from Hugging Face Hub")
    ap.add_argument("--publish", action="store_true", help="Upload changed READMEs (and PNGs in full mode) to Hugging Face Hub")
    ap.add_argument("--stage-dir", type=Path, default=None, help="Optional directory to write staged cards (default: temporary directory)")
    ap.add_argument("--only", nargs="*", default=None, help="Optional subset of repo IDs (e.g. ArifiLabs/OmniVoice-GGUF)")
    args = ap.parse_args(argv)

    if args.publish and not args.fetch_live:
        ap.error("--publish requires --fetch-live so live SHA-256s, upstream licenses, and <audio> blocks are preserved.")

    if args.publish:
        lint_res = subprocess.run([sys.executable, str(REPO_ROOT / "tools" / "lint_product_truth.py"), "--code-sync"])
        if lint_res.returncode != 0:
            raise SystemExit("Blocked HF card publish: tools/lint_product_truth.py failed. Fix reported issues first.")

    catalog, scorecard = load_truth()
    ver = catalog["current_release"]
    all_specs = SPECS_PART1 + SPECS_PART2
    hf_repos_total = len(all_specs)
    if args.only:
        wanted = set(args.only)
        all_specs = [s for s in all_specs if s["repo_id"] in wanted]
        if not all_specs:
            raise SystemExit(f"No matching repo_ids for --only {args.only}")

    api = None
    if args.fetch_live:
        try:
            from huggingface_hub import HfApi
        except ImportError as exc:
            raise SystemExit(
                "huggingface_hub is required for --fetch-live/--publish. Run via:\n"
                "  uv run --with huggingface_hub python3 tools/hf_cards/build_all_26.py --fetch-live ..."
            ) from exc
        api = HfApi()

    inv_by_id: dict[str, dict] = {}
    avatars: dict[str, str] = {}
    audio_blocks: dict[str, str] = {}
    if not args.fetch_live:
        if (WORK_DIR / "inventory.json").exists():
            inv_by_id = {x["repo_id"]: x for x in json.loads((WORK_DIR / "inventory.json").read_text(encoding="utf-8"))}
        if (WORK_DIR / "avatars.json").exists():
            avatars = json.loads((WORK_DIR / "avatars.json").read_text(encoding="utf-8"))
        if (WORK_DIR / "audio_blocks.json").exists():
            audio_blocks = json.loads((WORK_DIR / "audio_blocks.json").read_text(encoding="utf-8"))
    avatars["ArifiLabs"] = str(re_mod.ARIFI_ICON)

    own_tmp = args.stage_dir is None
    stage_dir = args.stage_dir or Path(tempfile.mkdtemp(prefix="lv-hf-cards-"))
    if args.stage_dir and stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    changed_count = 0
    published_count = 0
    try:
        for raw_spec in all_specs:
            spec = re_mod.overlay_catalog_truth(raw_spec, catalog, scorecard, hf_repos_total=hf_repos_total)
            rid = spec["repo_id"]
            slug = rid.split("/", 1)[1]
            rdir = stage_dir / slug
            rdir.mkdir(parents=True, exist_ok=True)

            existing_readme = ""
            if api is not None:
                inv_item, preserved_audio, existing_readme = fetch_live_repo_state(api, rid)
            else:
                inv_item = inv_by_id.get(rid, {"repo_id": rid, "ggufs": []})
                preserved_audio = audio_blocks.get(rid, "")

            if args.mode == "full":
                assets = rdir / "assets"
                assets.mkdir(parents=True, exist_ok=True)
                lk = spec.get("logo_key")
                logo_path = Path(avatars[lk]) if (lk and lk in avatars and avatars[lk]) else None
                re_mod.build_hero_v22(spec, logo_path, assets / "hero-banner.png")
                re_mod.build_story_v22(spec, assets / "before-after-story.png")

            readme = re_mod.build_readme_v22(spec, inv_item, preserved_audio)
            readme_path = rdir / "README.md"
            readme_path.write_text(readme, encoding="utf-8")

            differs = (existing_readme.strip() != readme.strip()) if existing_readme else True
            if differs:
                changed_count += 1

            status = "CHANGED" if differs else "UP-TO-DATE"
            if args.publish and api is not None and differs:
                api.upload_file(
                    path_or_fileobj=str(readme_path),
                    path_in_repo="README.md",
                    repo_id=rid,
                    repo_type="model",
                    commit_message=f"Sync model card to llama-voice.cpp {ver} from docs/product/catalog.json",
                )
                published_count += 1
                status = "PUBLISHED"

            print(
                f"{status:10s} | {rid:42s} | ggufs={len(inv_item.get('ggufs', [])):2d} | "
                f"audio={str(bool(preserved_audio)):5s} | ver={ver}"
            )

        print(
            f"\nSUMMARY ({ver}): {len(all_specs)} cards processed, {changed_count} changed, "
            f"{published_count} published (mode={args.mode}, fetch_live={args.fetch_live})."
        )
    finally:
        if own_tmp:
            shutil.rmtree(stage_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
