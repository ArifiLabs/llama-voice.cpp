#!/usr/bin/env python3
"""Sync ArifiLabs Hugging Face Collections from docs/facts/latest.json.

Default mode is --dry-run (reads docs/facts/latest.json and prints the exact 6-collection plan).
Pass --apply only when explicitly approved to create/update collections on huggingface.co/ArifiLabs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
FACTS_PATH = ROOT / "docs" / "facts" / "latest.json"


def main() -> int:
    ap = argparse.ArgumentParser(description="Sync HF Collections from docs/facts/latest.json")
    ap.add_argument("--apply", action="store_true", help="Apply collection updates to Hugging Face (default: dry-run)")
    args = ap.parse_args()

    facts = json.loads(FACTS_PATH.read_text(encoding="utf-8"))
    cols = facts.get("hf_collections", [])
    if not cols:
        print("ERROR: docs/facts/latest.json has no hf_collections[]", file=sys.stderr)
        return 1

    print(f"HF Collections plan from {FACTS_PATH.relative_to(ROOT)} ({len(cols)} collections):")
    for i, c in enumerate(cols, 1):
        print(f"  {i}. {c['title']} ({len(c['items'])} items)")
        print(f"     {c['description']}")
        for item in c["items"]:
            print(f"       - {item}")

    if not args.apply:
        print("\nDry-run only. Pass --apply after approval to sync on huggingface.co/ArifiLabs.")
        return 0

    from huggingface_hub import HfApi
    api = HfApi()
    existing = {c.title: c for c in api.list_collections(owner="ArifiLabs")}
    for c in cols:
        title = c["title"]
        if title in existing:
            col = existing[title]
            slug = col.slug
            print(f"[UPDATE] {title} ({slug})")
        else:
            col = api.create_collection(
                title=title,
                namespace="ArifiLabs",
                description=c["description"],
                private=False,
            )
            slug = col.slug
            print(f"[CREATE] {title} ({slug})")
        for item in c["items"]:
            item_type = "space" if item.startswith("spaces/") else "model"
            item_id = item.removeprefix("spaces/")
            api.add_collection_item(collection_slug=slug, item_id=item_id, item_type=item_type, exists_ok=True)
    print("Done syncing all 6 Hugging Face Collections.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
