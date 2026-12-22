# llama-voice.cpp Surface & Truth Map

This 1-page map shows **where product truth lives**, **which script updates each public surface**, and **which linter gate blocks drift**.

## 1. Canonical Truth Files (Edit Here First)

Every public version, model count, route count, test count, preset, playbook, and release change comes from one folder:

- `docs/product/catalog.json`: Models (human `best_for` / `strengths` / `tradeoffs` + engineering `what_we_did` / `cmd` / `hf_repo`), capabilities (`human` + `how` + `routes` + `cli_modes`), workflows, playbooks, presets, hardware matrix, audio demos, and side-by-side comparator specs.
- `docs/product/releases.json`: Version-by-version changelog (`title` / `summary` / `gain` + `before` / `after` + `engineering` receipts).
- `docs/product/scorecards/vX.Y.Z.json`: Measured release scorecard (`engines_total`, `dsp_stages_total`, `ctest_total`, 7 regression gates).
- `docs/facts/vX.Y.Z.json` & `docs/facts/latest.json`: Code-sync ground truth (CMake test count, `src/models/*.cpp` + `src/dsp/*.cpp` manifests, quantization parity locks).

## 2. How Every Surface Connects

| Public Surface | Generated / Synced By | Reads From | Drift Gate |
| :--- | :--- | :--- | :--- |
| **4-Room Website** (`index.html`, `get-started.html`, `benchmarks.html`, `releases.html`, `capabilities.html`) | `tools/build_site.py` | `docs/product/*` | `lint_product_truth.py --site-dir` + `node --check` + `impeccable detect` |
| **AI Agent Exports** (`llms.txt`, `capabilities.json`) | `tools/build_site.py` | `docs/product/*` | `lint_product_truth.py --site-dir` |
| **GitHub `README.md`** | Hand-curated human opener + verified numbers (never auto-overwritten) | `docs/product/*` + `docs/facts/latest.json` | `lint_product_truth.py` (checks version, engine count, zero em/en dashes, MITNC-1.0) |
| **Package Managers** (`packaging/scoop/llama-voice.json`, `packaging/homebrew/llama-voice.rb`, `packaging/aur/PKGBUILD`) | `tools/release_sync.py --sync-local --sha256sums ...` | `catalog.json` + `scorecards/vX.Y.Z.json` + `SHA256SUMS.txt` | `lint_product_truth.py --code-sync` (checks version + `LicenseRef-MITNC-1.0`) |
| **HuggingFace Showcase Space** (`ArifiLabs/llama-voice-showcase`) | `tools/deploy-hf-space.py --publish` | `tools/build_site.py` (`docs/product/*`) | `deploy-hf-space.py --dry-run` + `lint_product_truth.py` |
| **26 HF GGUF Model Cards** (`tools/hf_cards/`) | `tools/hf_cards/build_all_26.py --mode readme-only --fetch-live --publish` (or `release_sync.py --sync-hf-cards`) | `docs/product/catalog.json` + live HF SHA-256s & `<audio>` demos | `build_all_26.py --offline-dry-run` + `lint_product_truth.py` |
| **`arifilabs.com` Home, News & OG Card** (`company/04-website/`) | `company/01-strategy/sync_product_truth.py --write-manifest --sync-copy --rebuild-landing` + `deploy_arifilabs.py` | `company/01-strategy/product-releases.json` (pulled from `docs/product/*`) | `lint_product_truth.py --company-dir` + `sync_product_truth.py --check` |
| **GitHub Org Profile & `llama.cpp` Cross-Links** | `company/01-strategy/sync_product_truth.py --sync-github-profile` | `company/01-strategy/product-releases.json` | `sync_product_truth.py --check-github` |

## 3. Two Rules That Prevent Data Garbage & Site Regressions

1. **The 2-Surface Rule (No Junk Drawer):** Only put text in `catalog.json` or `releases.json` if it **changes on releases** (versions, counts, speeds, sizes, flags, hashes, playbooks) OR **appears in 2+ surfaces**. One-off page prose stays in the page template where it is easy to read.
2. **The Zero-Diff Migration Rule:** Moving a hardcoded block from code into `catalog.json` must preserve the exact approved wording and pass a before-vs-after HTML diff check so the live site never loses copy or changes visually by accident.

## 4. Standard Release Sync Commands

```bash
# 1. Audit drift across repo, packaging, site, and company copy (read-only)
python3 tools/release_sync.py --check

# 2. Regenerate README, 4-room site, and packaging manifests (optionally with SHA256SUMS.txt)
python3 tools/release_sync.py --sync-local --sha256sums SHA256SUMS.txt

# 3. Validate and publish HuggingFace Showcase Space + all 26 HF GGUF model cards
uv run --with huggingface_hub python3 tools/deploy-hf-space.py --dry-run
uv run --with huggingface_hub python3 tools/deploy-hf-space.py --publish
uv run --with huggingface_hub python3 tools/hf_cards/build_all_26.py --mode readme-only --fetch-live --publish

# 4. Sync company cross-repo manifest, Home copy, OG card, and GitHub profile checks
python3 ../../company/01-strategy/sync_product_truth.py --write-manifest --sync-copy --rebuild-landing --check-github
```
