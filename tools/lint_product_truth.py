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
import math
import re
import struct
import subprocess
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FACTS_DIR = ROOT / "docs" / "facts"
PRODUCT_DIR = ROOT / "docs" / "product"

BANNED_PHRASES = [
    (re.compile(r"\bhonest\s+memory\b", re.I), "AI-slop phrase 'honest memory' (just state the numbers plainly)"),
    (re.compile(r"/home/[a-z0-9._-]+", re.I), "Private local home path leaked into public file"),
]

NC_HEDGE_RE = re.compile(
    r"\b(?:commercial-safe|for commercial|non-commercial|breeze-nc|cc-by-nc(?:-sa)?)\b",
    re.I,
)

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

    # 2b. src/dsp/*.cpp == facts.codebase_ground_truth.dsp_sources (catches any newly added DSP module!)
    dsp_dir = ROOT / "src" / "dsp"
    tracked_dsp = set(gt.get("dsp_sources", []))
    if dsp_dir.exists():
        actual_dsp = {p.name for p in dsp_dir.glob("*.cpp")}
        if not tracked_dsp:
            errors.append("docs/facts/latest.json missing codebase_ground_truth.dsp_sources[]")
        else:
            added_dsp = sorted(actual_dsp - tracked_dsp)
            removed_dsp = sorted(tracked_dsp - actual_dsp)
            if added_dsp:
                errors.append(
                    f"Code-vs-facts drift: new DSP source file(s) in src/dsp/ not registered in docs/facts/latest.json: {added_dsp}"
                )
            if removed_dsp:
                errors.append(
                    f"Code-vs-facts drift: removed src/dsp/ file(s) still listed in docs/facts/latest.json: {removed_dsp}"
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


def check_product_catalog(facts: dict, errors: list[str], warnings: list[str], site_dir: Path | None = None, cli_path: Path | None = None) -> None:
    """Verify docs/product/{catalog.json, releases.json, scorecards/vX.Y.Z.json} code-to-registry coverage & hygiene."""
    cat_path = PRODUCT_DIR / "catalog.json"
    rel_path = PRODUCT_DIR / "releases.json"
    if not cat_path.exists() or not rel_path.exists():
        warnings.append("docs/product/catalog.json or releases.json missing; skipping v2 product catalog checks")
        return

    catalog = json.loads(cat_path.read_text(encoding="utf-8"))
    ver = catalog.get("current_release", "")
    if facts and ver != facts.get("target_release", ""):
        errors.append(f"docs/product/catalog.json current_release '{ver}' != docs/facts/latest.json '{facts.get('target_release')}'")

    sc_path = PRODUCT_DIR / "scorecards" / f"{ver}.json"
    if not sc_path.exists():
        errors.append(f"Missing docs/product/scorecards/{ver}.json")
    else:
        sc = json.loads(sc_path.read_text(encoding="utf-8"))
        if sc.get("engines_verified_count") != sc.get("engines_total") or not sc.get("engines_total"):
            errors.append(f"docs/product/scorecards/{ver}.json engines verified mismatch: {sc.get('engines_verified_count')}/{sc.get('engines_total')}")

    if not catalog.get("playbooks"):
        errors.append("docs/product/catalog.json missing playbooks[]")

    # Human-first "Which model should I pick?" guide required
    quick_picks = catalog.get("model_compare", {}).get("quick_picks", [])
    if len(quick_picks) < 3:
        errors.append("docs/product/catalog.json model_compare.quick_picks[] must provide at least 3 plain-English job picks")

    # Naming & copy consistency: top-level workflow/playbook titles use "Smart Home", no stray (v0.x.y) in audio clip titles
    for wf in catalog.get("workflows", []):
        if wf.get("name", "").strip().lower() == "home assistant":
            errors.append(f"workflows[{wf.get('id')}].name should be 'Smart Home', not 'Home Assistant'")
    for pb in catalog.get("playbooks", []):
        if pb.get("name", "").strip().lower() == "home assistant":
            errors.append(f"playbooks[{pb.get('id')}].name should be 'Smart Home', not 'Home Assistant'")
    for cat_blk in catalog.get("audio_categories", []):
        for cl in cat_blk.get("clips", []):
            if re.search(r"\(v\d+\.\d+\.\d+\)", cl.get("title", "")):
                errors.append(f"audio_categories[{cat_blk.get('id')}]: remove stale version tag from clip title '{cl.get('title')}'")

    # Zero NC license hedging inside user-facing copy/trade-offs (licenses belong strictly in 'license' metadata fields)
    def check_no_nc_hedge(val, loc: str) -> None:
        if isinstance(val, str):
            m = NC_HEDGE_RE.search(val)
            if m:
                errors.append(f"docs/product/catalog.json {loc}: NC license hedging '{m.group(0)}' in user-facing copy (keep license in 'license' field only)")
        elif isinstance(val, list):
            for idx, item in enumerate(val):
                check_no_nc_hedge(item, f"{loc}[{idx}]")

    for st in catalog.get("model_stages", []):
        for it in st.get("items", []):
            for fld in ("best_for", "ruled_out", "what_we_did", "before_after"):
                check_no_nc_hedge(it.get(fld, ""), f"model_stages.{it.get('id')}.{fld}")
    for st in catalog.get("model_compare", {}).get("stages", []):
        for mname, md in (st.get("models") or {}).items():
            for fld in ("key_skill", "strengths", "tradeoffs"):
                check_no_nc_hedge(md.get(fld, ""), f"model_compare.{st.get('id')}.{mname}.{fld}")
    for cap in catalog.get("capabilities", []):
        check_no_nc_hedge(cap.get("human", ""), f"capabilities.{cap.get('id')}.human")

    # HF card spec hygiene: no stale "llama-voice.cpp is Apache-2.0" or NC hedging in picker/boundaries
    for spec_name in ("specs_part1.py", "specs_part2.py"):
        sp_path = ROOT / "tools" / "hf_cards" / spec_name
        if sp_path.exists():
            stxt = sp_path.read_text(encoding="utf-8")
            if re.search(r"llama-voice\.cpp[^.\n]{0,60}Apache-2\.0", stxt):
                errors.append(f"tools/hf_cards/{spec_name}: stale 'llama-voice.cpp ... Apache-2.0' (runtime is MITNC-1.0)")
            for m in re.finditer(r'("picker"|"boundaries_md"|"after_wins")\s*:\s*(?:\[(.*?)\]|\((.*?)\))', stxt, re.S):
                blk = m.group(2) or m.group(3) or ""
                hm = NC_HEDGE_RE.search(blk)
                if hm:
                    errors.append(f"tools/hf_cards/{spec_name}: NC license hedging '{hm.group(0)}' inside {m.group(1)}")

    # Packaging manifests sync (version + LicenseRef-MITNC-1.0)
    ver_num = ver.lstrip("v")
    scoop_p = ROOT / "packaging" / "scoop" / "llama-voice.json"
    if scoop_p.exists():
        sp = json.loads(scoop_p.read_text(encoding="utf-8"))
        if sp.get("version") != ver_num:
            errors.append(f"packaging/scoop/llama-voice.json version '{sp.get('version')}' != '{ver_num}'")
        lic = sp.get("license")
        lic_id = lic.get("identifier", "") if isinstance(lic, dict) else str(lic or "")
        if lic_id != "LicenseRef-MITNC-1.0":
            errors.append(f"packaging/scoop/llama-voice.json license '{lic_id}' != 'LicenseRef-MITNC-1.0'")
    brew_p = ROOT / "packaging" / "homebrew" / "llama-voice.rb"
    if brew_p.exists():
        bt = brew_p.read_text(encoding="utf-8")
        if f'version "{ver_num}"' not in bt:
            errors.append(f"packaging/homebrew/llama-voice.rb missing version \"{ver_num}\"")
        if "LicenseRef-MITNC-1.0" not in bt:
            errors.append("packaging/homebrew/llama-voice.rb missing LicenseRef-MITNC-1.0 declaration")
    aur_p = ROOT / "packaging" / "aur" / "PKGBUILD"
    if aur_p.exists():
        at = aur_p.read_text(encoding="utf-8")
        if f"pkgver={ver_num}" not in at:
            errors.append(f"packaging/aur/PKGBUILD missing pkgver={ver_num}")
        if "LicenseRef-MITNC-1.0" not in at:
            errors.append("packaging/aur/PKGBUILD missing LicenseRef-MITNC-1.0 declaration")
    addon_cfg = ROOT / "addon" / "config.yaml"
    if addon_cfg.exists():
        ac = addon_cfg.read_text(encoding="utf-8")
        if f'version: "{ver_num}"' not in ac:
            errors.append(f'addon/config.yaml missing version: "{ver_num}"')
    addon_df = ROOT / "addon" / "Dockerfile"
    if addon_df.exists():
        ad = addon_df.read_text(encoding="utf-8")
        if f"ARG LLAMA_VOICE_VERSION={ver}" not in ad:
            errors.append(f"addon/Dockerfile missing ARG LLAMA_VOICE_VERSION={ver}")
    srv_ver_p = ROOT / "src" / "server" / "main.cpp"
    if srv_ver_p.exists():
        sv = srv_ver_p.read_text(encoding="utf-8")
        if f'\\"version\\":\\"{ver_num}\\"' not in sv:
            errors.append(f'src/server/main.cpp Wyoming describe missing "version":"{ver_num}"')

    # HF Space deploy script must stay single-source-of-truth & MITNC-1.0
    hf_script = ROOT / "tools" / "deploy-hf-space.py"
    if hf_script.exists():
        ht = hf_script.read_text(encoding="utf-8")
        if "license: mit" in ht.lower():
            errors.append("tools/deploy-hf-space.py still uses 'license: mit' instead of MITNC-1.0 ('license: other')")
        if "mitnc-1.0" not in ht.lower():
            errors.append("tools/deploy-hf-space.py missing MITNC-1.0 license metadata")

    # HF GGUF card renderer must pull catalog truth and never leak literal $ARIFI_ROOT or SER7 in SVG
    hf_re = ROOT / "tools" / "hf_cards" / "render_engine.py"
    if hf_re.exists():
        rt = hf_re.read_text(encoding="utf-8")
        if 'Path("$ARIFI_ROOT")' in rt:
            errors.append('tools/hf_cards/render_engine.py still has broken literal Path("$ARIFI_ROOT")')
        if "overlay_catalog_truth" not in rt:
            errors.append("tools/hf_cards/render_engine.py missing overlay_catalog_truth() single-source-of-truth hook")
        if "MITNC-1.0" not in rt:
            errors.append("tools/hf_cards/render_engine.py missing MITNC-1.0 runtime license note")

    # Hygiene on product JSON files (0 em/en dashes, 0 /home/ paths, 0 Claude refs)
    for jp in [cat_path, rel_path, sc_path]:
        if not jp.exists():
            continue
        raw = jp.read_text(encoding="utf-8")
        if "\u2014" in raw or "\u2013" in raw:
            errors.append(f"{jp.relative_to(ROOT)}: contains em/en dash")
        if re.search(r"/home/[a-z0-9._-]+", raw, re.I):
            errors.append(f"{jp.relative_to(ROOT)}: contains private /home/ path")
        if "claude" in raw.lower():
            errors.append(f"{jp.relative_to(ROOT)}: contains disallowed 'Claude' reference")

    # 100% HTTP/WS/WebRTC/MCP route coverage against src/server/main.cpp
    srv_path = ROOT / "src" / "server" / "main.cpp"
    if srv_path.exists():
        srv_src = srv_path.read_text(encoding="utf-8")
        code_routes = set(re.findall(r'(?:path\s*==\s*|path\.rfind\()"(/[^"]+)"', srv_src))
        reg_routes = {r for c in catalog.get("capabilities", []) for r in c.get("routes", [])}
        missing_routes = sorted(code_routes - reg_routes)
        if missing_routes:
            errors.append(f"Unregistered server routes in docs/product/catalog.json ({len(missing_routes)}): {missing_routes}")

    # 100% CLI mode coverage when llama-voice-cli binary is available
    eff_cli = cli_path or (ROOT / "build" / "llama-voice-cli")
    if eff_cli.exists():
        hp = subprocess.run([str(eff_cli), "--help"], capture_output=True, text=True)
        help_txt = hp.stdout + "\n" + hp.stderr
        cli_modes = set(re.findall(r"^  ([A-Z][A-Za-z0-9 \-]+?):\s+", help_txt, flags=re.M))
        reg_modes = {m for c in catalog.get("capabilities", []) for m in c.get("cli_modes", [])}
        missing_modes = sorted(cli_modes - reg_modes)
        if missing_modes:
            errors.append(f"Unregistered CLI modes in docs/product/catalog.json ({len(missing_modes)}): {missing_modes}")

    # Optional 4-room rendered site verification (--site-dir)
    if site_dir and site_dir.exists():
        for pg in ["index.html", "get-started.html", "benchmarks.html", "releases.html", "capabilities.html"]:
            p = site_dir / pg
            if not p.exists():
                errors.append(f"{site_dir}: missing rendered page {pg}")
                continue
            txt = p.read_text(encoding="utf-8")
            if "\u2014" in txt or "\u2013" in txt:
                errors.append(f"{pg}: contains em/en dash")
            if "claude" in txt.lower():
                errors.append(f"{pg}: contains disallowed 'Claude' reference")
            for req in ['rel="canonical"', 'property="og:title"', 'property="og:image"', 'name="twitter:card"', 'application/ld+json']:
                if req not in txt:
                    errors.append(f"{pg}: missing SEO tag {req}")
            if pg != "capabilities.html" and "MITNC-1.0" not in txt:
                errors.append(f"{pg}: missing MITNC-1.0 license notice")
            if ver and ver not in txt:
                errors.append(f"{pg}: missing current release {ver}")
            if pg == "get-started.html":
                reg_routes_cnt = len({r for c in catalog.get("capabilities", []) for r in c.get("routes", [])})
                reg_caps_cnt = len(catalog.get("capabilities", []))
                if f"{reg_routes_cnt} routes" not in txt:
                    errors.append(f"get-started.html: route count out of sync (expected '{reg_routes_cnt} routes')")
                if f"{reg_caps_cnt} capabilities" not in txt:
                    errors.append(f"get-started.html: capability count out of sync (expected '{reg_caps_cnt} capabilities')")
        for ai_file in ["llms.txt", "capabilities.json"]:
            p = site_dir / ai_file
            if not p.exists():
                errors.append(f"{site_dir}: missing AI export {ai_file}")
            else:
                t = p.read_text(encoding="utf-8")
                if "\u2014" in t or "\u2013" in t:
                    errors.append(f"{ai_file}: contains em/en dash")
                if "claude" in t.lower():
                    errors.append(f"{ai_file}: contains disallowed 'Claude' reference")

        # Media Truth & Audio Physics Gate (existence, cache-bust consistency, exact dur, zero clipping, real 48 kHz air)
        check_site_media(catalog, site_dir, errors)


def _parse_dur_s(dur: str) -> float | None:
    m = re.fullmatch(r"(\d+):(\d{2})", dur.strip())
    return (int(m.group(1)) * 60 + int(m.group(2))) if m else None


def check_site_media(catalog: dict, site_dir: Path, errors: list[str]) -> None:
    """Verify every referenced image & WAV in catalog.json exists, matches duration, does not clip, and has consistent cache tags."""
    tpl_assets = ROOT / "tools" / "site_templates" / "assets"
    img_versions: dict[str, set[str]] = {}
    wav_checked: set[str] = set()

    def inspect_wav(rel_url: str, ui_dur: str | None, ctx_text: str, loc: str) -> None:
        rel = rel_url.split("?", 1)[0]
        p = site_dir / rel
        if not p.exists():
            errors.append(f"Missing audio file referenced by catalog.json {loc}: {rel}")
            return
        try:
            with wave.open(str(p), "rb") as w:
                ch, sw, sr, nf = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
                raw = w.readframes(nf)
        except Exception as exc:
            errors.append(f"Unreadable WAV {rel} ({loc}): {exc}")
            return
        dur_s = nf / float(sr or 1)
        if ui_dur:
            exp_s = _parse_dur_s(ui_dur)
            if exp_s is not None and abs(dur_s - exp_s) > 0.65:
                errors.append(f"Duration badge drift at {loc}: UI says '{ui_dur}', actual {rel} is {dur_s:.2f}s (expected 0:{int(round(dur_s)):02d})")
        if rel in wav_checked or sw != 2 or nf == 0:
            return
        wav_checked.add(rel)
        # Check peak headroom (block clipping > -0.4 dBFS)
        step = max(1, ch)
        samples = struct.unpack(f"<{nf * ch}h", raw)
        max_abs = max(abs(x) for x in samples[::step]) / 32768.0
        pk_db = 20.0 * math.log10(max(max_abs, 1e-12))
        if pk_db > -0.4:
            errors.append(f"Audio peak too hot (clipping risk) in {rel} ({loc}): peak={pk_db:.2f} dBFS (must be <= -0.4 dBFS)")
        # If marketed as Overtone 48 kHz mastered, verify sample rate == 48000 and real >12 kHz air
        low_ctx = ctx_text.lower()
        if "overtone" in low_ctx and "before" not in rel.lower() and "muffled" not in low_ctx:
            if sr != 48000:
                errors.append(f"Overtone 48 kHz clip {rel} ({loc}) has sample_rate={sr} Hz (expected 48000 Hz)")
            else:
                try:
                    import numpy as np
                    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
                    if ch > 1:
                        arr = arr.reshape(-1, ch).mean(axis=1)
                    spec = np.abs(np.fft.rfft(arr * np.hanning(len(arr)))) ** 2
                    freqs = np.fft.rfftfreq(len(arr), 1.0 / sr)
                    low_e = 10.0 * math.log10(float(np.mean(spec[(freqs >= 80) & (freqs < 1000)])) + 1e-30)
                    air_e = 10.0 * math.log10(float(np.mean(spec[(freqs >= 12000) & (freqs < 20000)])) + 1e-30) - low_e
                    if air_e < -65.0:
                        errors.append(f"Fake 48 kHz audio in {rel} ({loc}): 12 to 20 kHz air is {air_e:.1f} dB (expected > -65 dB)")
                except ImportError:
                    pass

    def walk(obj, loc: str = "") -> None:
        if isinstance(obj, dict):
            ctx = " ".join(str(obj.get(k, "")) for k in ("title", "short", "sub", "meta", "label", "url", "before_url", "after_url", "audio_url"))
            for uk, dk in (("url", "dur"), ("alt_url", "alt_dur"), ("audio_url", "dur"), ("before_url", "dur"), ("after_url", "dur")):
                u = obj.get(uk)
                if isinstance(u, str) and ".wav" in u:
                    inspect_wav(u, obj.get(dk) if isinstance(obj.get(dk), str) else None, ctx, f"{loc}.{uk}")
            for ik in ("art", "visual", "img"):
                v = obj.get(ik)
                if isinstance(v, str) and (".jpg" in v or ".png" in v or ".webp" in v):
                    base_path = v.split("?", 1)[0]
                    img_versions.setdefault(base_path, set()).add(v)
                    if not (site_dir / base_path).exists():
                        errors.append(f"Missing deployed image at {loc}.{ik}: {base_path}")
                    if base_path.startswith("assets/locked/") and not (tpl_assets / Path(base_path).name).exists():
                        errors.append(f"Missing template source image in tools/site_templates/assets/ for {loc}.{ik}: {base_path}")
            for k, val in obj.items():
                walk(val, f"{loc}.{k}" if loc else k)
        elif isinstance(obj, list):
            for i, val in enumerate(obj):
                walk(val, f"{loc}[{i}]")

    walk(catalog)
    for base_path, variants in sorted(img_versions.items()):
        if len(variants) > 1:
            errors.append(f"Inconsistent image cache-bust tags for {base_path} across catalog.json: {sorted(variants)}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Lint product truth, visual taste, code-vs-facts sync, deploy hygiene, and quantization gates.")
    ap.add_argument("--website", type=Path, default=None, help="Optional path to live/staged landing index.html")
    ap.add_argument("--site-dir", type=Path, default=None, help="Optional path to rendered 4-room llama-voice-cpp/ directory")
    ap.add_argument("--cli", type=Path, default=None, help="Optional path to llama-voice-cli binary for CLI mode coverage check")
    ap.add_argument("--homepage", type=Path, default=None, help="Optional path to company front page (arifilabs.com/index.html) to verify product version pill sync")
    ap.add_argument("--company-dir", type=Path, default=None, help="Optional path to company repo to check arifilabs-copy.json and landing homepage version sync")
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
        check_product_catalog(facts, errors, warnings, site_dir=args.site_dir, cli_path=args.cli)
        if args.company_dir and args.company_dir.is_dir():
            tv = facts.get("target_release", "")
            copy_p = args.company_dir / "01-strategy" / "copy" / "arifilabs-copy.json"
            if copy_p.exists() and tv and tv not in copy_p.read_text(encoding="utf-8", errors="replace"):
                errors.append(f"{copy_p}: missing current release '{tv}' for llama-voice.cpp")
            home_p = args.company_dir / "04-website" / "landing" / "index.html"
            if home_p.exists() and tv and tv not in home_p.read_text(encoding="utf-8", errors="replace"):
                errors.append(f"{home_p}: company front page missing current release '{tv}' for llama-voice.cpp")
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
