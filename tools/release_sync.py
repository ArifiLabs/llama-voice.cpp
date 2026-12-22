#!/usr/bin/env python3
"""Single-Source-of-Truth Release Propagator & Drift Auditor for ArifiLabs/llama-voice.cpp.

Reads docs/product/{catalog.json, releases.json, scorecards/vX.Y.Z.json} and docs/facts/latest.json
as the canonical source of truth, then checks or regenerates downstream surfaces deterministically:
  1. 4-room product website + llms.txt + capabilities.json (tools/build_site.py)
  2. Repo README.md (tools/generate_product_surfaces.py)
  3. Packaging manifests: packaging/{scoop/llama-voice.json, homebrew/llama-voice.rb, aur/PKGBUILD}
     (always preserving LicenseRef-MITNC-1.0 / MITNC-1.0)
  4. Optional Hugging Face Showcase Space sync (tools/deploy-hf-space.py)
  5. Optional company cross-repo drift check (--company-dir)

Examples:
  python3 tools/release_sync.py --check
  python3 tools/release_sync.py --check --site-dir ../path/to/llama-voice-cpp --company-dir ../path/to/company
  python3 tools/release_sync.py --sync-local --site-dir ../path/to/llama-voice-cpp --sha256sums SHA256SUMS.txt
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRODUCT_DIR = ROOT / "docs" / "product"
FACTS_PATH = ROOT / "docs" / "facts" / "latest.json"
SCOOP_PATH = ROOT / "packaging" / "scoop" / "llama-voice.json"
BREW_PATH = ROOT / "packaging" / "homebrew" / "llama-voice.rb"
AUR_PATH = ROOT / "packaging" / "aur" / "PKGBUILD"
ADDON_CFG_PATH = ROOT / "addon" / "config.yaml"
ADDON_DOCKER_PATH = ROOT / "addon" / "Dockerfile"


def parse_sha256sums(path: Path) -> dict[str, str]:
    """Parse standard sha256sum output (`<hex>  <filename>`) into {filename: hex}."""
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2 and re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
            out[Path(parts[-1]).name] = parts[0].lower()
    return out


def load_truth() -> tuple[dict, dict, dict]:
    catalog = json.loads((PRODUCT_DIR / "catalog.json").read_text(encoding="utf-8"))
    ver = catalog["current_release"]
    scorecard = json.loads((PRODUCT_DIR / "scorecards" / f"{ver}.json").read_text(encoding="utf-8"))
    releases = json.loads((PRODUCT_DIR / "releases.json").read_text(encoding="utf-8"))
    return catalog, scorecard, releases


def sync_packaging(catalog: dict, scorecard: dict, hashes: dict[str, str] | None = None) -> list[str]:
    """Update version, engine/DSP counts, and optional archive SHA-256s across Scoop, Homebrew, and AUR."""
    ver_tag = catalog["current_release"]
    ver_num = ver_tag.lstrip("v")
    eng_total = scorecard["engines_total"]
    dsp_total = scorecard["dsp_stages_total"]
    changed: list[str] = []

    win_asset = f"llama-voice-{ver_tag}-windows-x64-vulkan.zip"
    mac_asset = f"llama-voice-{ver_tag}-macos-arm64-metal.tar.gz"
    lin_asset = f"llama-voice-{ver_tag}-linux-x64-vulkan.tar.gz"

    if SCOOP_PATH.exists():
        scoop = json.loads(SCOOP_PATH.read_text(encoding="utf-8"))
        scoop["version"] = ver_num
        scoop["description"] = (
            f"Local-first pure C++20 + ggml unified voice AI engine "
            f"({eng_total} neural models + {dsp_total} CPU audio filters) with Vulkan GPU & CPU fast paths"
        )
        scoop["license"] = {
            "identifier": "LicenseRef-MITNC-1.0",
            "url": "https://github.com/ArifiLabs/llama-voice.cpp/blob/main/LICENSE",
        }
        arch64 = scoop.setdefault("architecture", {}).setdefault("64bit", {})
        arch64["url"] = f"https://github.com/ArifiLabs/llama-voice.cpp/releases/download/{ver_tag}/{win_asset}"
        arch64["extract_dir"] = f"llama-voice-{ver_tag}-windows-x64-vulkan"
        if hashes and win_asset in hashes:
            arch64["hash"] = hashes[win_asset]
        new_txt = json.dumps(scoop, indent=4, ensure_ascii=False) + "\n"
        if new_txt != SCOOP_PATH.read_text(encoding="utf-8"):
            SCOOP_PATH.write_text(new_txt, encoding="utf-8")
            changed.append(str(SCOOP_PATH.relative_to(ROOT)))

    if BREW_PATH.exists():
        txt = BREW_PATH.read_text(encoding="utf-8")
        orig = txt
        txt = re.sub(
            r'desc "Local-first pure C\+\+20 \+ ggml unified voice AI engine \([^)]+\)"',
            f'desc "Local-first pure C++20 + ggml unified voice AI engine ({eng_total} neural models + {dsp_total} CPU audio filters)"',
            txt,
        )
        txt = re.sub(r'version "[^"]+"', f'version "{ver_num}"', txt, count=1)
        if hashes:
            if mac_asset in hashes:
                txt = re.sub(
                    r'(on_macos do.*?sha256 ")([0-9a-f]{64})(")',
                    rf"\g<1>{hashes[mac_asset]}\g<3>",
                    txt,
                    count=1,
                    flags=re.S,
                )
            if lin_asset in hashes:
                txt = re.sub(
                    r'(on_linux do.*?sha256 ")([0-9a-f]{64})(")',
                    rf"\g<1>{hashes[lin_asset]}\g<3>",
                    txt,
                    count=1,
                    flags=re.S,
                )
        if "LicenseRef-MITNC-1.0" not in txt:
            raise AssertionError("packaging/homebrew/llama-voice.rb lost LicenseRef-MITNC-1.0 marker")
        if txt != orig:
            BREW_PATH.write_text(txt, encoding="utf-8")
            changed.append(str(BREW_PATH.relative_to(ROOT)))

    if AUR_PATH.exists():
        txt = AUR_PATH.read_text(encoding="utf-8")
        orig = txt
        txt = re.sub(r"^pkgver=.*$", f"pkgver={ver_num}", txt, flags=re.M)
        txt = re.sub(
            r'^pkgdesc="Local-first pure C\+\+20 \+ ggml-vulkan unified voice AI engine \([^)]+\)"$',
            f'pkgdesc="Local-first pure C++20 + ggml-vulkan unified voice AI engine ({eng_total} neural models + {dsp_total} CPU audio filters)"',
            txt,
            flags=re.M,
        )
        if hashes and lin_asset in hashes:
            txt = re.sub(r"^sha256sums=\('[0-9a-f]{64}'\)$", f"sha256sums=('{hashes[lin_asset]}')", txt, flags=re.M)
        if "LicenseRef-MITNC-1.0" not in txt:
            raise AssertionError("packaging/aur/PKGBUILD lost LicenseRef-MITNC-1.0 declaration")
        if txt != orig:
            AUR_PATH.write_text(txt, encoding="utf-8")
            changed.append(str(AUR_PATH.relative_to(ROOT)))

    if ADDON_CFG_PATH.exists():
        txt = ADDON_CFG_PATH.read_text(encoding="utf-8")
        orig = txt
        txt = re.sub(r'^version:\s*"[^"]+"$', f'version: "{ver_num}"', txt, count=1, flags=re.M)
        txt = re.sub(
            r'^description:\s*Local-first pure C\+\+20 Wyoming & OpenAI voice AI \([^)]+\)$',
            f"description: Local-first pure C++20 Wyoming & OpenAI voice AI ({eng_total} neural models + {dsp_total} CPU audio filters, zero Python)",
            txt,
            count=1,
            flags=re.M,
        )
        if txt != orig:
            ADDON_CFG_PATH.write_text(txt, encoding="utf-8")
            changed.append(str(ADDON_CFG_PATH.relative_to(ROOT)))

    if ADDON_DOCKER_PATH.exists():
        txt = ADDON_DOCKER_PATH.read_text(encoding="utf-8")
        orig = txt
        txt = re.sub(r"^ARG LLAMA_VOICE_VERSION=v[0-9]+\.[0-9]+\.[0-9]+$", f"ARG LLAMA_VOICE_VERSION={ver_tag}", txt, count=1, flags=re.M)
        if txt != orig:
            ADDON_DOCKER_PATH.write_text(txt, encoding="utf-8")
            changed.append(str(ADDON_DOCKER_PATH.relative_to(ROOT)))

    return changed


def default_site_dir() -> Path | None:
    p = ROOT.parent.parent / "company" / "04-website" / "landing" / "llama-voice-cpp"
    return p if p.is_dir() else None


def default_company_dir() -> Path | None:
    p = ROOT.parent.parent / "company"
    return p if p.is_dir() else None


def run_lint(site_dir: Path | None, company_dir: Path | None) -> int:
    cmd = [sys.executable, str(ROOT / "tools" / "lint_product_truth.py"), "--code-sync"]
    if site_dir and site_dir.is_dir():
        cmd += ["--site-dir", str(site_dir)]
    if company_dir and company_dir.is_dir():
        cmd += ["--company-dir", str(company_dir)]
    return subprocess.run(cmd).returncode


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check or synchronize all llama-voice.cpp product surfaces from docs/product/.")
    ap.add_argument("--check", action="store_true", help="Audit all surfaces for version/count/license drift (read-only)")
    ap.add_argument("--sync-local", action="store_true", help="Regenerate README, 4-room site, and packaging manifests")
    ap.add_argument("--sync-hf-space", action="store_true", help="Publish updated 4-room site to ArifiLabs/llama-voice-showcase")
    ap.add_argument("--sync-hf-cards", action="store_true", help="Sync and publish all 26 HF GGUF model card READMEs from catalog.json")
    ap.add_argument("--site-dir", type=Path, default=None, help="Path to rendered llama-voice-cpp/ website directory")
    ap.add_argument("--company-dir", type=Path, default=None, help="Optional path to company repo for cross-repo drift checks")
    ap.add_argument("--sha256sums", type=Path, default=None, help="Optional SHA256SUMS.txt to propagate archive hashes into packaging/*")
    args = ap.parse_args(argv)

    if not any((args.check, args.sync_local, args.sync_hf_space, args.sync_hf_cards)):
        args.check = True

    catalog, scorecard, _ = load_truth()
    site_dir = args.site_dir or default_site_dir()
    company_dir = args.company_dir or default_company_dir()
    ver = catalog["current_release"]
    print(f"Truth source: llama-voice.cpp {ver} ({scorecard['engines_total']} models + {scorecard['dsp_stages_total']} DSPs, {scorecard['agnosticism_and_tests']['ctest_total']} ctests)")

    if args.sync_local:
        hashes = parse_sha256sums(args.sha256sums) if args.sha256sums else None
        pkg_changed = sync_packaging(catalog, scorecard, hashes=hashes)
        print("Packaging synced:", pkg_changed or "already up to date")

        if site_dir:
            subprocess.run(
                [sys.executable, str(ROOT / "tools" / "build_site.py"), "--out-dir", str(site_dir), "--copy-locked-assets"],
                check=True,
            )

        if company_dir:
            sync_script = company_dir / "01-strategy" / "sync_product_truth.py"
            if sync_script.is_file():
                subprocess.run([sys.executable, str(sync_script), "--write-manifest"], check=True)

        subprocess.run(
            [sys.executable, str(ROOT / "tools" / "hf_cards" / "build_all_26.py"), "--offline-dry-run"],
            check=True,
        )

    if args.sync_hf_space:
        subprocess.run([sys.executable, str(ROOT / "tools" / "deploy-hf-space.py"), "--publish"], check=True)

    if args.sync_hf_cards:
        subprocess.run(
            ["uv", "run", "--with", "huggingface_hub", sys.executable, str(ROOT / "tools" / "hf_cards" / "build_all_26.py"), "--mode", "readme-only", "--fetch-live", "--publish"],
            check=True,
        )

    return run_lint(site_dir, company_dir)


if __name__ == "__main__":
    raise SystemExit(main())
