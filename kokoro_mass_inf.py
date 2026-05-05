#!/usr/bin/env python3
"""
tts_kokoro.py
=============
TTS pipeline using Kokoro. Two modes:

Mode 1 — Folder mode (original behaviour):
  Scans spanish_txt_* folders, reads .txt files, generates audio.
  python tts_kokoro.py --dataset-root /workspace

Mode 2 — Segment JSON mode (new):
  Reads a segment .json file, uses text_es field as input,
  saves audio in speaker_id/id.wav structure under --out-dir.
  python tts_kokoro.py --segment part_1/segment_02.json --out-dir /workspace/kokoro_out
  python tts_kokoro.py --segment part_1/segment_02.json --out-dir /workspace/kokoro_out --update-json
"""

import argparse
import json
import time
import numpy as np
import soundfile as sf
from pathlib import Path
from kokoro import KPipeline


# ─────────────────────────────────────────────
# SHARED HELPERS
# ─────────────────────────────────────────────
def run_tts(pipeline, text: str, voice: str) -> np.ndarray | None:
    """Run Kokoro TTS and return combined audio array, or None if failed."""
    generator = pipeline(text, voice=voice, split_pattern=r'\n+')
    chunks = [audio for _, _, audio in generator]
    if not chunks:
        return None
    return np.concatenate(chunks)


def save_audio(audio: np.ndarray, out_path: Path, sample_rate: int = 22050):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_path, audio, sample_rate)


# ─────────────────────────────────────────────
# MODE 1 — FOLDER MODE (original)
# ─────────────────────────────────────────────
def run_folder_mode(args, pipeline):
    dataset_root = Path(args.dataset_root)
    tts_out_root = dataset_root / "Kokoro_output"
    tts_out_root.mkdir(parents=True, exist_ok=True)

    priority_order = ["translategemma", "aya-expanse", "towerinstruct", "milmmt"]
    txt_dirs = sorted(
        dataset_root.glob("spanish_txt_*"),
        key=lambda d: next(
            (i for i, p in enumerate(priority_order) if p in d.name.lower()),
            len(priority_order)
        )
    )

    if not txt_dirs:
        print(f"No spanish_txt_* folders found in {dataset_root}")
        return

    for txt_dir in txt_dirs:
        model_name  = txt_dir.name
        out_dir     = tts_out_root / model_name
        txt_files   = sorted(txt_dir.glob("**/*.txt"))

        if not txt_files:
            continue

        print(f"\nFound {len(txt_files)} files in {model_name}")

        for txt_path in txt_files:
            rel_path    = txt_path.relative_to(txt_dir)
            output_path = out_dir / rel_path.with_suffix(".wav")

            if output_path.exists():
                print(f"  [SKIP] {output_path.name}")
                continue

            text = txt_path.read_text(encoding="utf-8").strip()
            if not text:
                print(f"  [SKIP] {txt_path.name} empty")
                continue

            print(f"  [TTS] {txt_path.name} …")
            audio = run_tts(pipeline, text, args.voice)
            if audio is None:
                print(f"  [WARN] No audio for {txt_path.name}")
                continue

            save_audio(audio, output_path)
            print(f"  [DONE] {output_path.name}")

    print("\nAll files processed.")


# ─────────────────────────────────────────────
# MODE 2 — SEGMENT JSON MODE (new)
# ─────────────────────────────────────────────
def run_segment_mode(args, pipeline):
    seg_path = Path(args.segment)
    out_dir  = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(seg_path, "r", encoding="utf-8") as f:
        entries = json.load(f)

    # Only entries that have text_es
    to_process = [e for e in entries if e.get("text_es", "").strip()]
    print(f"\nSegment  : {seg_path.name}  ({len(entries):,} total entries)")
    print(f"Has text_es : {len(to_process):,} entries")
    print(f"Output dir  : {out_dir}\n")

    id_to_idx = {e["id"]: i for i, e in enumerate(entries)}
    done, skipped, errors = 0, 0, 0
    t_start = time.time()

    for entry in to_process:
        eid     = entry["id"]
        spk     = entry["speaker_id"]
        text    = entry["text_es"].strip()

        # Output mirrors eng_txt structure: out_dir/speaker_id/id.wav
        out_path = out_dir / spk / f"{eid}.wav"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Skip if already done
        if out_path.exists() and out_path.stat().st_size > 0:
            skipped += 1
            # Still update json if requested
            if args.update_json:
                gi = id_to_idx[eid]
                entries[gi]["spa_audio"] = str(out_path.relative_to(out_dir.parent))
                entries[gi]["tts_model"] = f"kokoro ({args.voice})"
            continue

        print(f"  [TTS] {eid} …")
        t0 = time.time()
        audio = run_tts(pipeline, text, args.voice)
        inf_time = time.time() - t0

        if audio is None:
            print(f"  [WARN] No audio generated for {eid}")
            errors += 1
            continue

        save_audio(audio, out_path)

        # Get duration
        duration = len(audio) / 22050

        # Update JSON entry if requested
        if args.update_json:
            gi = id_to_idx[eid]
            entries[gi]["spa_audio"]          = str(out_path.relative_to(out_dir.parent))
            entries[gi]["spa_audio_duration"] = round(duration, 3)
            entries[gi]["tts_model"]          = f"kokoro ({args.voice})"

        print(f"  [DONE] {eid}  (Audio: {duration:.1f}s | TTS: {inf_time:.2f}s)")
        done += 1

        # Save JSON every 100 entries
        if args.update_json and done % 100 == 0:
            _save_json(entries, seg_path)
            print(f"  → JSON saved ({done} done)")

    # Final JSON save
    if args.update_json:
        _save_json(entries, seg_path)
        print(f"\nJSON updated: {seg_path}")

    elapsed = time.time() - t_start
    print(f"\n{'='*50}")
    print(f"Done    : {done:,}")
    print(f"Skipped : {skipped:,}")
    print(f"Errors  : {errors:,}")
    print(f"Total Time: {elapsed/60:.2f} min")
    print(f"Output  : {out_dir}")


def _save_json(entries: list, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kokoro TTS pipeline — folder or segment JSON mode.")

    # Mode 1 — folder
    parser.add_argument("--dataset-root", dest="dataset_root", default=None,
                        help="Root dir containing spanish_txt_* folders (folder mode)")

    # Mode 2 — segment JSON
    parser.add_argument("--segment",    default=None,
                        help="Path to segment .json file with text_es field (segment mode)")
    parser.add_argument("--out-dir",    dest="out_dir", default=None,
                        help="Output directory for audio files (segment mode)")
    parser.add_argument("--update-json", dest="update_json", action="store_true",
                        help="Write spa_audio, spa_audio_duration, tts_model back to the JSON")

    # Shared
    parser.add_argument("--voice", default="em_alex",
                        help="Kokoro voice ID alex dora and santa are available (default: em_alex)")

    args = parser.parse_args()

    # Validate
    if not args.segment and not args.dataset_root:
        parser.error("Provide either --segment (segment mode) or --dataset-root (folder mode)")
    if args.segment and not args.out_dir:
        parser.error("--segment requires --out-dir")

    # Init pipeline once
    print("Loading Kokoro pipeline …")
    pipeline = KPipeline(lang_code='e')
    print("Ready.\n")

    if args.segment:
        run_segment_mode(args, pipeline)
    else:
        run_folder_mode(args, pipeline)