#!/usr/bin/env python3
"""Publish staged ArifiLabs Hugging Face standalone GGUF repos, revamp the bundle README,
and curate the official ArifiLabs Local Voice AI Collection.

Run with the huggingface-hub tool Python:
  /home/ahmed/.local/share/uv/tools/huggingface-hub/bin/python tools/publish-hf-revamp.py \
      --stage-dir /path/to/hf_revamp
"""
import argparse
import json
from pathlib import Path
from huggingface_hub import CommitOperationAdd, HfApi


COLLECTION_NOTES = {
    "ArifiLabs/Cohere-Transcribe-2.0-Nano-GGUF": "Fastest edge STT: 273 MiB Q4_K at 39.5x RT on CPU, 170 ms on iGPU, 3.4% WER over -6 dB fan.",
    "ArifiLabs/Cohere-Transcribe-2.0-GGUF": "Max-accuracy 14-language dictation (6.5% WER, 3.4% name error, 10 ms timestamps).",
    "ArifiLabs/Kokoro-82M-GGUF": "54 natural voices across 9 languages (F16 + Q8_0), 160 ms lazy load, playable audio demos.",
    "ArifiLabs/DPDFNet-GGUF": "First on HF: 16 kHz & 48 kHz studio speech denoisers with Natural Mode at 0 MiB VRAM + demos.",
    "ArifiLabs/WeSpeaker-ResNet34-LM-GGUF": "12.7 MiB speaker biometrics & 37.3x real-time multi-speaker diarization (SRT/VTT/JSON).",
    "ArifiLabs/openWakeWord-GGUF": "First on HF: 4.71 MiB 5-wake bundle at 0 MiB VRAM (92.2% hard recall, 0/81 false wakes).",
    "ArifiLabs/Silero-VAD-v5-GGUF": "1.18 MiB MIT neural speech detector driving 420 ms Smart EOS & style-aware barge-in.",
    "ArifiLabs/Whisper-Tiny-GGUF": "36.9 MiB MIT 99-language fallback STT for tiny 2 to 4 GB RAM devices.",
    "ArifiLabs/llama-voice-gguf": "All-in-one turnkey download bundle powering llama-voice-cli --download <pack>.",
}


def collect_operations(stage_path: Path) -> list[CommitOperationAdd]:
    ops: list[CommitOperationAdd] = []
    for p in sorted(stage_path.rglob("*")):
        if p.is_dir():
            continue
        rel = p.relative_to(stage_path).as_posix()
        resolved = p.resolve()
        ops.append(CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(resolved)))
    return ops


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-dir", type=Path, required=True)
    ap.add_argument("--only", type=str, default="", help="Optional comma-separated repo slugs to publish")
    ap.add_argument("--collection-only", action="store_true")
    ap.add_argument("--skip-collection", action="store_true")
    args = ap.parse_args()

    manifest = json.loads((args.stage_dir / "manifest.json").read_text(encoding="utf-8"))
    only_set = {s.strip() for s in args.only.split(",") if s.strip()}

    api = HfApi()
    who = api.whoami()
    print(f"Authenticated as: {who.get('name')}")

    if not args.collection_only:
        for entry in manifest:
            repo_id = entry["repo_id"]
            slug = repo_id.split("/")[-1]
            if only_set and slug not in only_set:
                continue
            stage_path = Path(entry["stage_path"])
            is_bundle = bool(entry.get("existing_bundle_only"))

            if not is_bundle:
                api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)

            ops = collect_operations(stage_path)
            print(f"Uploading {repo_id} ({len(ops)} files)...")
            commit_msg = (
                "Revamp unified bundle README with Sister Llama / Arifi Labs crew banner, honest memory diagrams, and standalone repo directory"
                if is_bundle
                else f"Publish {repo_id} with verified GGUF weights, Arifi Labs visual cards, audio demos, and SHA-256 sums"
            )
            info = api.create_commit(
                repo_id=repo_id,
                repo_type="model",
                operations=ops,
                commit_message=commit_msg,
            )
            print(f"  OK {repo_id} -> {info.commit_url}")

    if not args.skip_collection:
        title = "Local Voice AI (GGUF)"
        desc = (
            "Pure C++20 + ggml-vulkan GGUF models for local STT, multilingual TTS, 48 kHz denoising, "
            "speaker diarization, VAD, and 24/7 wake. Zero Python."
        )
        existing = None
        for c in api.list_collections(owner="ArifiLabs"):
            if c.title == title:
                existing = c
                break
        if existing is None:
            col = api.create_collection(title=title, namespace="ArifiLabs", description=desc, private=False)
            print(f"Created collection: {col.url}")
        else:
            col = api.get_collection(existing.slug)
            api.update_collection_metadata(collection_slug=col.slug, description=desc, private=False)
            print(f"Updating existing collection: {col.url}")

        ordered_ids = [
            "ArifiLabs/Cohere-Transcribe-2.0-Nano-GGUF",
            "ArifiLabs/Cohere-Transcribe-2.0-GGUF",
            "ArifiLabs/Kokoro-82M-GGUF",
            "ArifiLabs/DPDFNet-GGUF",
            "ArifiLabs/WeSpeaker-ResNet34-LM-GGUF",
            "ArifiLabs/openWakeWord-GGUF",
            "ArifiLabs/Silero-VAD-v5-GGUF",
            "ArifiLabs/Whisper-Tiny-GGUF",
            "ArifiLabs/llama-voice-gguf",
        ]
        for rid in ordered_ids:
            api.add_collection_item(
                collection_slug=col.slug,
                item_id=rid,
                item_type="model",
                note=COLLECTION_NOTES.get(rid),
                exists_ok=True,
            )
            print(f"  + collection item: {rid}")
        print(f"Collection ready: https://huggingface.co/collections/{col.slug}")


if __name__ == "__main__":
    main()
