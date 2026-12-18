#!/usr/bin/env python3
"""Pre-deploy Product Truth, Visual Taste & Quantization Gate Linter.

Enforces ~/.gemini/config/rules/arifi-product-truth-and-taste.md against:
  1. docs/facts/latest.json (sync with latest vX.Y.Z.json + quantization/KV-cache policy)
  2. Public docs and embedded UI badges (README.md, include/llama_voice/web_ui.hpp, CHANGELOG.md)
  3. Optional website HTML (--website /path/to/index.html)

Zero external dependencies (Python 3 stdlib only). Exit code 0 = clean, 1 = drift/violations found.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FACTS_DIR = ROOT / "docs" / "facts"

BANNED_PHRASES = [
    (re.compile(r"\bhonest\s+memory\b", re.I), "AI-slop phrase 'honest memory' (just state the numbers plainly)"),
    (re.compile(r"/home/[a-z0-9._-]+", re.I), "Private local home path leaked into public file"),
]

# Vocoder/codec/acoustic-head roles that must never drop below Q8_0
STRICT_Q8_ROLES = {"vocoder_codec", "bwe_vocoder", "denoiser", "target_speaker_extraction", "speaker_id", "vad_eot"}
SUB_Q8_RE = re.compile(r"\b(Q4|Q3|Q2|IQ4|IQ3|IQ2|Q5_0|Q5_K)\b", re.I)
# Catch bare 'M' used for memory/disk size (e.g. '414M RAM', '28M VRAM', '414M disk'),
# without false-positives on GPU model names ('Radeon 780M') or parameter counts ('82M', '613M').
BARE_M_MEM_RE = re.compile(r"(?<![A-Za-z0-9_-])(\d+(?:\.\d+)?)M\s+(?:RAM|VRAM|disk|GGUF|memory)\b")

FORBIDDEN_DEPLOY_EXTS = {
    ".py", ".pyc", ".pyo", ".sh", ".bash", ".zsh", ".ts", ".tsx",
    ".cpp", ".cc", ".c", ".hpp", ".h", ".rs", ".go",
    ".bak", ".orig", ".tmp", ".log", ".db", ".sqlite", ".sqlite3", ".env",
}
FORBIDDEN_DEPLOY_PREFIXES = ("_preview", "_staged", "_tmp", "_v", ".env")
FORBIDDEN_DEPLOY_DIRS = {"__pycache__", ".git", ".pytest_cache", "node_modules"}


def parse_semver(name: str) -> tuple[int, ...]:
    m = re.search(r"v(\d+)\.(\d+)\.(\d+)", name)
    return tuple(int(x) for x in m.groups()) if m else (0, 0, 0)


def check_facts(errors: list[str], warnings: list[str]) -> dict:
    latest_path = FACTS_DIR / "latest.json"
    if not latest_path.exists():
        errors.append("Missing docs/facts/latest.json")
        return {}

    versioned = sorted(FACTS_DIR.glob("v*.json"), key=lambda p: parse_semver(p.name))
    if not versioned:
        errors.append("No versioned docs/facts/vX.Y.Z.json files found")
        return {}

    newest = versioned[-1]
    if latest_path.read_bytes() != newest.read_bytes():
        errors.append(f"docs/facts/latest.json is out of sync with {newest.name}")

    data = json.loads(latest_path.read_text(encoding="utf-8"))

    # Quantization & KV-cache policy checks
    gates = data.get("quantization_gates", [])
    if not gates:
        errors.append("docs/facts/latest.json missing quantization_gates[]")
    for g in gates:
        name = g.get("model", "<unknown>")
        role = g.get("role", "")
        dtype = g.get("dtype", "")
        kv = g.get("kv_cache_dtype", "")
        head = g.get("head_or_vocoder_dtype", "")
        receipt = g.get("measured_gate", "").strip()

        if not receipt:
            errors.append(f"Quantization gate missing measured_gate receipt for {name}")
        if kv and kv.lower() != "none" and kv.upper() not in {"F16", "F32", "BF16"}:
            errors.append(f"Tiny voice KV cache for {name} must stay F16/F32, found '{kv}'")
        if role in STRICT_Q8_ROLES and SUB_Q8_RE.search(dtype):
            errors.append(f"Sensitive audio/vocoder model {name} ({role}) cannot drop below Q8_0: '{dtype}'")
        if SUB_Q8_RE.search(head):
            errors.append(f"Vocoder/acoustic head for {name} cannot drop below Q8_0: '{head}'")
        if SUB_Q8_RE.search(dtype) and g.get("hf_reference_dtype", "").upper() not in {"F16", "F32", "Q8_0"}:
            errors.append(f"Sub-Q8 model {name} must declare an F16/Q8_0 HF reference dtype")

    if not data.get("ruled_out"):
        errors.append("docs/facts/latest.json missing ruled_out[] negative-results log")
    if not data.get("release_ledger"):
        errors.append("docs/facts/latest.json missing release_ledger[]")

    # Ensure zero em/en dashes inside facts.json itself
    raw = latest_path.read_text(encoding="utf-8")
    if "\u2014" in raw or "\u2013" in raw:
        errors.append("docs/facts/latest.json contains em/en dash characters (use commas, colons, or parentheses)")

    # Verify locked HTML/CSS template SHA-256 fingerprint (blocks silent AI design drift!)
    tpl_lock = ROOT / "tools" / "site_templates" / "TEMPLATE.lock"
    tpl_html = ROOT / "tools" / "site_templates" / "index.template.html"
    if tpl_lock.exists() and tpl_html.exists():
        import hashlib
        lk = json.loads(tpl_lock.read_text(encoding="utf-8"))
        actual = hashlib.sha256(tpl_html.read_bytes()).hexdigest()
        if actual != lk.get("sha256", ""):
            errors.append(
                f"TEMPLATE.lock broken: tools/site_templates/index.template.html was modified "
                f"(sha256={actual[:12]} != lock {lk.get('sha256', '')[:12]}) without updating lock after visual approval"
            )

    return data


def check_code_sync(facts: dict, errors: list[str], warnings: list[str]) -> None:
    """Verify docs/facts/latest.json stays synced with actual C++ codebase ground truth."""
    # 1. CMakeLists.txt add_test count == facts.summary.ctest_suites_total
    cm_path = ROOT / "CMakeLists.txt"
    if cm_path.exists():
        actual_tests = len(re.findall(r"add_test\s*\(\s*NAME\s+([A-Za-z0-9_.-]+)", cm_path.read_text(encoding="utf-8")))
        facts_tests = facts.get("summary", {}).get("ctest_suites_total")
        if facts_tests != actual_tests:
            errors.append(
                f"Code-vs-facts drift: CMakeLists.txt has {actual_tests} add_test() suites, "
                f"but docs/facts/latest.json reports ctest_suites_total={facts_tests}"
            )

    # 2. src/models/*.cpp == facts.codebase_ground_truth.model_sources (catches any newly added engine!)
    models_dir = ROOT / "src" / "models"
    gt = facts.get("codebase_ground_truth", {})
    tracked = set(gt.get("model_sources", []))
    if models_dir.exists():
        actual = {p.name for p in models_dir.glob("*.cpp")}
        if not tracked:
            errors.append("docs/facts/latest.json missing codebase_ground_truth.model_sources[]")
        else:
            added = sorted(actual - tracked)
            removed = sorted(tracked - actual)
            if added:
                errors.append(
                    f"Code-vs-facts drift: new model source file(s) in src/models/ not registered in docs/facts/latest.json: {added}"
                )
            if removed:
                errors.append(
                    f"Code-vs-facts drift: removed src/models/ file(s) still listed in docs/facts/latest.json: {removed}"
                )

    # 3. CHANGELOG.md top release heading == facts.target_release
    cl_path = ROOT / "CHANGELOG.md"
    if cl_path.exists():
        m = re.search(r"##\s+\[Unreleased\]\s+\(`(v\d+\.\d+\.\d+)(?:-dev)?`\)|##\s+\[(v\d+\.\d+\.\d+)\]", cl_path.read_text(encoding="utf-8"))
        if m:
            cl_ver = m.group(1) or m.group(2)
            target_ver = facts.get("target_release", "")
            if cl_ver != target_ver:
                errors.append(
                    f"Code-vs-facts drift: CHANGELOG.md top version is '{cl_ver}', "
                    f"but docs/facts/latest.json target_release is '{target_ver}'"
                )


def check_deploy_dir(deploy_dir: Path, errors: list[str]) -> None:
    """Block stray scripts (.py/.sh), temp previews, caches, or DB files from being uploaded to Cloudflare Pages."""
    if not deploy_dir.exists() or not deploy_dir.is_dir():
        errors.append(f"Deploy directory does not exist: {deploy_dir}")
        return
    bad = []
    for p in deploy_dir.rglob("*"):
        rel_parts = p.relative_to(deploy_dir).parts
        if any(part in FORBIDDEN_DEPLOY_DIRS for part in rel_parts):
            bad.append(str(p.relative_to(deploy_dir)))
            continue
        if p.is_file():
            if p.suffix.lower() in FORBIDDEN_DEPLOY_EXTS or p.name.startswith(FORBIDDEN_DEPLOY_PREFIXES):
                bad.append(str(p.relative_to(deploy_dir)))
    if bad:
        errors.append(
            f"Deploy hygiene violation in {deploy_dir}: forbidden non-web/script/temp file(s) found: {sorted(bad)[:10]} "
            "(never upload .py/.sh/_preview*/tmp files to static hosting)"
        )


def lint_text_file(path: Path, facts: dict, errors: list[str], warnings: list[str], is_public_site: bool = False) -> None:
    if not path.exists():
        warnings.append(f"Skipped missing file: {path}")
        return
    txt = path.read_text(encoding="utf-8", errors="replace")
    rel = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    target_ver = facts.get("target_release", "")
    pub_ver = facts.get("published_release", "")
    engines_total = facts.get("summary", {}).get("engines_total", 0)

    # 1. Em / en dash check on public copy & website (skip historical changelog entries unless strict)
    if is_public_site or path.name in {"README.md", "web_ui.hpp"}:
        em_cnt = txt.count("\u2014") + txt.count("\u2013")
        if em_cnt > 0:
            errors.append(f"{rel}: contains {em_cnt} em/en dash character(s) (violates writing style rule)")

    # 2. Banned phrases / private paths
    for rx, msg in BANNED_PHRASES:
        if rx.search(txt):
            errors.append(f"{rel}: {msg}")

    # 3. Bare 'M' memory unit typos (e.g. '414M RAM' instead of '414 MiB')
    bare_m = BARE_M_MEM_RE.findall(txt)
    if bare_m:
        errors.append(f"{rel}: bare 'M' memory unit(s) {bare_m[:4]} (spell 'MiB' explicitly so it is not read as million params)")

    # 4. Embedded web_ui.hpp stale header badge check
    if path.name == "web_ui.hpp":
        m = re.search(r'<span[^>]*class="[^"]*ver[^"]*"[^>]*>(v\d+\.\d+(?:\.\d+)?)</span>', txt)
        if not m:
            m = re.search(r'>llama-voice\.cpp<[^>]*>.*?(v\d+\.\d+\.\d+)', txt, re.S)
        if m and m.group(1) not in {target_ver, pub_ver}:
            errors.append(f"{rel}: stale UI header version badge '{m.group(1)}' (expected '{target_ver}' or '{pub_ver}')")

    # 5. Website / README drift check against facts.json
    if is_public_site or path.name == "README.md":
        if re.search(r"SER7", txt) and is_public_site:
            warnings.append(f"{rel}: references internal rig name 'SER7' (prefer generic CPU/GPU hardware spec on public pages)")
        # Check for outdated engine counts like "22 neural" or "17 native" when facts says 25
        for m in re.finditer(r"\b(\d{1,2})\s+(?:native\s+)?(?:C\+\+20(?:/ggml)?\s+)?(?:neural\s+)?(?:voice|audio)?\s*(?:AI\s+)?(?:engines|models)\b", txt, re.I):
            n = int(m.group(1))
            if n in {14, 17, 22} and n != engines_total:
                errors.append(f"{rel}: stale engine count '{m.group(0)}' (docs/facts/latest.json has {engines_total})")
                break
        # Check stale top release tag if target_release is newer than what page advertises
        if is_public_site and target_ver and target_ver not in txt:
            warnings.append(f"{rel}: does not mention current target_release '{target_ver}' yet")


def main() -> int:
    ap = argparse.ArgumentParser(description="Lint product truth, visual taste, code-vs-facts sync, deploy hygiene, and quantization gates.")
    ap.add_argument("--website", type=Path, default=None, help="Optional path to live/staged landing index.html")
    ap.add_argument("--homepage", type=Path, default=None, help="Optional path to company front page (arifilabs.com/index.html) to verify product version pill sync")
    ap.add_argument("--capabilities", type=Path, default=None, help="Optional path to staged capabilities.html")
    ap.add_argument("--readme", type=Path, default=None, help="Optional path to staged README.md (default: repo README.md)")
    ap.add_argument("--hf-space", type=Path, default=None, help="Optional path to staged HF Space index.html")
    ap.add_argument("--deploy-dir", type=Path, default=None, help="Optional static publish directory to scan for forbidden .py/.sh/tmp files")
    ap.add_argument("--code-sync", action="store_true", help="Run pre-push facts + TEMPLATE.lock + CMake/models/CHANGELOG code-vs-facts checks")
    ap.add_argument("--skip-web-ui", action="store_true", help="Skip checking repo include/llama_voice/web_ui.hpp")
    ap.add_argument("--facts-only", action="store_true", help="Only validate docs/facts/latest.json and quantization gates")
    args = ap.parse_args()

    errors: list[str] = []
    warnings: list[str] = []

    facts = check_facts(errors, warnings)
    if facts:
        check_code_sync(facts, errors, warnings)
    if args.deploy_dir:
        check_deploy_dir(args.deploy_dir, errors)
    if facts and not args.facts_only and not args.code_sync:
        lint_text_file(args.readme or (ROOT / "README.md"), facts, errors, warnings, is_public_site=False)
        if not args.skip_web_ui:
            lint_text_file(ROOT / "include" / "llama_voice" / "web_ui.hpp", facts, errors, warnings, is_public_site=False)
        if args.website:
            lint_text_file(args.website, facts, errors, warnings, is_public_site=True)
        if args.capabilities:
            lint_text_file(args.capabilities, facts, errors, warnings, is_public_site=True)
        if args.hf_space:
            lint_text_file(args.hf_space, facts, errors, warnings, is_public_site=True)
        if args.homepage and args.homepage.exists():
            hp = args.homepage.read_text(encoding="utf-8", errors="replace")
            tv = facts.get("target_release", "")
            if tv and tv not in hp:
                errors.append(f"{args.homepage}: company front page missing current version '{tv}' for llama-voice.cpp")

    print(f"Product Truth Linter (target={facts.get('target_release', '?')}, engines={facts.get('summary', {}).get('engines_total', '?')}):")
    for w in warnings:
        print(f"  [WARN]  {w}")
    for e in errors:
        print(f"  [FAIL]  {e}")
    if not errors:
        print("  [PASS]  All checked truth, taste, and quantization gates passed.")
        return 0
    print(f"  --> {len(errors)} violation(s) found.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
