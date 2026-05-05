#!/usr/bin/env python3
"""
melo_mass_inf.py
================
TTS pipeline using MeloTTS. Two modes:

Mode 1 — Folder mode (original behaviour):
  Scans spanish_txt_* folders, reads .txt files, generates audio.
  python melo_mass_inf.py --dataset-root /workspace

Mode 2 — Segment JSON mode:
  Reads a segment .json file, uses text_es field as input,
  saves audio in speaker_id/id.wav structure under --out-dir.
  python melo_mass_inf.py --segment part_1/segment_02.json --out-dir /workspace/melo_out
  python melo_mass_inf.py --segment part_1/segment_02.json --out-dir /workspace/melo_out --update-json
"""

import argparse
import json
import time
from pathlib import Path
from melo.api import TTS


# ─────────────────────────────────────────────
# SHARED HELPERS
# ─────────────────────────────────────────────
def run_tts(model, text: str, speaker_id: int, out_path: Path, speed: float = 1.0):
    """Run MeloTTS and save directly to file. Returns True on success."""
    model.tts_to_file(text, speaker_id, str(out_path), speed=speed)
    return True


def _save_json(entries: list, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────
# MODE 1 — FOLDER MODE (original)
# ─────────────────────────────────────────────
def run_folder_mode(args, model, speaker_id):
    dataset_root = Path(args.dataset_root)
    tts_out_root = dataset_root / "Melo_output"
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
        model_name = txt_dir.name
        out_dir    = tts_out_root / model_name
        txt_files  = sorted(txt_dir.glob("**/*.txt"))

        if not txt_files:
            continue

        print(f"\nFound {len(txt_files)} files in {model_name}")

        for txt_path in txt_files:
            rel_path    = txt_path.relative_to(txt_dir)
            output_path = out_dir / rel_path.with_suffix(".wav")
            output_path.parent.mkdir(parents=True, exist_ok=True)

            if output_path.exists() and output_path.stat().st_size > 0:
                print(f"  [SKIP] {output_path.name}")
                continue

            try:
                text = txt_path.read_text(encoding="utf-8").strip()
            except Exception as e:
                print(f"  [ERROR] Could not read {txt_path.name}: {e}")
                continue

            if not text:
                print(f"  [SKIP] {txt_path.name} empty")
                continue

            print(f"  [TTS] {txt_path.name} …")
            try:
                t0 = time.time()
                run_tts(model, text, speaker_id, output_path, args.speed)
                print(f"  [DONE] {output_path.name}  (TTS: {time.time()-t0:.2f}s)")
            except Exception as e:
                print(f"  [ERROR] {txt_path.name}: {e}")

    print("\nAll files processed.")


# ─────────────────────────────────────────────
# MODE 2 — SEGMENT JSON MODE
# ─────────────────────────────────────────────
def run_segment_mode(args, model, speaker_id, melo_speaker_tag: str):
    seg_path = Path(args.segment)
    out_dir  = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(seg_path, "r", encoding="utf-8") as f:
        entries = json.load(f)

    to_process = [e for e in entries if e.get("text_es", "").strip()]
    print(f"\nSegment     : {seg_path.name}  ({len(entries):,} total entries)")
    print(f"Has text_es : {len(to_process):,} entries")
    print(f"Output dir  : {out_dir}\n")

    id_to_idx = {e["id"]: i for i, e in enumerate(entries)}
    done, skipped, errors = 0, 0, 0
    t_start = time.time()

    tts_model_tag = f"melo ({melo_speaker_tag})"

    for entry in to_process:
        eid  = entry["id"]
        spk  = entry["speaker_id"]
        text = entry["text_es"].strip()

        out_path = out_dir / spk / f"{eid}.wav"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Skip if already done
        if out_path.exists() and out_path.stat().st_size > 0:
            skipped += 1
            if args.update_json:
                gi = id_to_idx[eid]
                entries[gi]["spa_audio"] = str(out_path.relative_to(out_dir.parent))
                entries[gi]["tts_model"] = tts_model_tag
            continue

        print(f"  [TTS] {eid} …")
        t0 = time.time()
        try:
            run_tts(model, text, speaker_id, out_path, args.speed)
            inf_time = time.time() - t0
        except Exception as e:
            print(f"  [ERROR] {eid}: {e}")
            errors += 1
            continue

        duration = out_path.stat().st_size / (2 * 44100)  # rough estimate; updated below
        try:
            import soundfile as sf
            info     = sf.info(str(out_path))
            duration = info.duration
        except Exception:
            pass

        if args.update_json:
            gi = id_to_idx[eid]
            entries[gi]["spa_audio"]          = str(out_path.relative_to(out_dir.parent))
            entries[gi]["spa_audio_duration"] = round(duration, 3)
            entries[gi]["tts_model"]          = tts_model_tag

        print(f"  [DONE] {eid}  (Audio: {duration:.1f}s | TTS: {inf_time:.2f}s)")
        done += 1

        if args.update_json and done % 100 == 0:
            _save_json(entries, seg_path)
            print(f"  → JSON saved ({done} done)")

    if args.update_json:
        _save_json(entries, seg_path)
        print(f"\nJSON updated: {seg_path}")

    elapsed = time.time() - t_start
    print(f"\n{'='*50}")
    print(f"Done       : {done:,}")
    print(f"Skipped    : {skipped:,}")
    print(f"Errors     : {errors:,}")
    print(f"Total Time : {elapsed/60:.2f} min")
    print(f"Output     : {out_dir}")


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MeloTTS pipeline — folder or segment JSON mode.")

    # Mode 1 — folder
    parser.add_argument("--dataset-root", dest="dataset_root", default=None,
                        help="Root dir containing spanish_txt_* folders (folder mode)")

    # Mode 2 — segment JSON
    parser.add_argument("--segment",     default=None,
                        help="Path to segment .json file with text_es field (segment mode)")
    parser.add_argument("--out-dir",     dest="out_dir", default=None,
                        help="Output directory for audio files (segment mode)")
    parser.add_argument("--update-json", dest="update_json", action="store_true",
                        help="Write spa_audio, spa_audio_duration, tts_model back to the JSON")

    # Shared
    parser.add_argument("--speaker", default="ES",
                        help="MeloTTS speaker key, e.g. ES, EN, EN-US (default: ES)")
    parser.add_argument("--speed",   type=float, default=1.0,
                        help="Speech speed multiplier (default: 1.0)")
    parser.add_argument("--device",  default="auto",
                        help="Device: auto, cpu, cuda (default: auto)")

    args = parser.parse_args()

    if not args.segment and not args.dataset_root:
        parser.error("Provide either --segment (segment mode) or --dataset-root (folder mode)")
    if args.segment and not args.out_dir:
        parser.error("--segment requires --out-dir")

    print("Loading MeloTTS model for Spanish …")
    model      = TTS(language='ES', device=args.device)
    speaker_id = model.hps.data.spk2id[args.speaker]
    print(f"Ready. Speaker: {args.speaker} (id={speaker_id})\n")

    if args.segment:
        run_segment_mode(args, model, speaker_id, args.speaker)
    else:
        run_folder_mode(args, model, speaker_id)
