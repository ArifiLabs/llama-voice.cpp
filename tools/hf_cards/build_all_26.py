#!/usr/bin/env python3
"""Render all 26 ArifiLabs Hugging Face v2.2 Hero Banners, Before/After Story Cards, and READMEs."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from PIL import Image

import render_engine as re_mod
from specs_part1 import SPECS_PART1
from specs_part2 import SPECS_PART2

WORK_DIR = Path("tools/hf_cards")
STAGE_DIR = WORK_DIR / "staged"


def main() -> None:
    inv_list = json.loads((WORK_DIR / "inventory.json").read_text(encoding="utf-8"))
    inv_by_id = {x["repo_id"]: x for x in inv_list}
    avatars = json.loads((WORK_DIR / "avatars.json").read_text(encoding="utf-8"))
    avatars["ArifiLabs"] = str(re_mod.ARIFI_ICON)
    audio_blocks = json.loads((WORK_DIR / "audio_blocks.json").read_text(encoding="utf-8"))

    all_specs = SPECS_PART1 + SPECS_PART2
    spec_ids = {s["repo_id"] for s in all_specs}
    inv_ids = set(inv_by_id.keys())
    assert spec_ids == inv_ids, f"Mismatch! missing={inv_ids - spec_ids}, extra={spec_ids - inv_ids}"

    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    manifest = []
    banner_paths = []
    story_paths = []

    for spec in all_specs:
        rid = spec["repo_id"]
        slug = rid.split("/", 1)[1]
        rdir = STAGE_DIR / slug
        assets = rdir / "assets"
        assets.mkdir(parents=True, exist_ok=True)

        lk = spec.get("logo_key")
        logo_path = Path(avatars[lk]) if (lk and lk in avatars and avatars[lk]) else None

        hero_png = assets / "hero-banner.png"
        story_png = assets / "before-after-story.png"
        re_mod.build_hero_v22(spec, logo_path, hero_png)
        re_mod.build_story_v22(spec, story_png)

        preserved_audio = audio_blocks.get(rid, "")
        readme = re_mod.build_readme_v22(spec, inv_by_id[rid], preserved_audio)
        (rdir / "README.md").write_text(readme, encoding="utf-8")

        banner_paths.append(hero_png)
        story_paths.append(story_png)
        manifest.append({
            "repo_id": rid,
            "stage_dir": str(rdir),
            "hero_kb": hero_png.stat().st_size // 1024,
            "story_kb": story_png.stat().st_size // 1024,
            "readme_bytes": len(readme.encode("utf-8")),
            "preserved_audio": bool(preserved_audio),
        })
        print(f"BUILT {rid:42s} | hero={hero_png.stat().st_size//1024:3d}K | story={story_png.stat().st_size//1024:3d}K | audio={bool(preserved_audio)}")

    (STAGE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Build crisp 2-column visual QA contact sheets for ALL 26 hero banners AND ALL 26 story cards!
    tw, th = 640, 224
    cols = 2
    rows = (len(banner_paths) + 1) // 2
    sheet = Image.new("RGB", (cols * tw, rows * th), (8, 11, 17))
    for i, bp in enumerate(banner_paths):
        im = Image.open(bp).resize((tw, th), Image.Resampling.LANCZOS)
        r, c = divmod(i, cols)
        sheet.paste(im, (c * tw, r * th))
    cs_path = WORK_DIR / "all_26_hero_banners_qa.png"
    sheet.save(cs_path, optimize=True)

    sw, sh = 640, 328
    s_sheet = Image.new("RGB", (cols * sw, rows * sh), (8, 12, 19))
    for i, sp in enumerate(story_paths):
        im = Image.open(sp).resize((sw, sh), Image.Resampling.LANCZOS)
        r, c = divmod(i, cols)
        s_sheet.paste(im, (c * sw, r * sh))
    sc_path = WORK_DIR / "all_26_story_cards_qa.png"
    s_sheet.save(sc_path, optimize=True)
    print(f"\nDONE: {len(manifest)} repos staged + QA sheets saved:\n  {cs_path}\n  {sc_path}")


if __name__ == "__main__":
    main()
