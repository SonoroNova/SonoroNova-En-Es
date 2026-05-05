#!/usr/bin/env python3
"""
validate_dataset.py
===================

Validates the HiFiCascade-ES dataset before HuggingFace upload.

Checks:
  1. JSON completeness — missing/null fields per record
  2. File existence — every spa_audio and eng_text path exists on disk
  3. Duration sanity — Spanish audio duration bounds
  4. Metric completeness — how many records have all 6 metrics
  5. Summary statistics — final counts for the paper

Usage
-----
  # Validate a single JSON segment
  python validate_dataset.py --json path/to/segment_01.json --root /data

  # Validate all segments in a directory
  python validate_dataset.py --json-dir path/to/splits/ --root /data

  # JSON-only check (no file existence check)
  python validate_dataset.py --json path/to/segment_01.json --no-files

Output
------
  validation_report.txt    full report
  missing_files.txt        list of missing file paths (if any)
  invalid_records.txt      record IDs with issues (if any)
"""

from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from collections import defaultdict

try:
    import numpy as np
except ImportError:
    sys.exit("pip install numpy")

# ══════════════════════════════════════════════════════════════════════
# REQUIRED FIELDS — every record must have these non-null
# ══════════════════════════════════════════════════════════════════════

REQUIRED_FIELDS = [
    "id",
    "speaker_id",
    "text_en",           # English transcript (inline)
    "text_es",           # Spanish translation (inline)
    "eng_duration_sec",  # English clip duration
    "spa_audio_duration",
    "tts_model",
    "ttt_model",
    "source_url",        # LibriVox chapter URL
]

METRIC_FIELDS = [
    "comet_kiwi",
    "dnsmos_ovrl",
    "tts_wer",
    "tts_cer",
    "blaser_ttt",
    "blaser_tts",
]

FILE_FIELDS = [
    # (json_field_name, required)
    # required=True  → missing file is a BLOCKER, remove the record
    # required=False → missing file is a WARNING, keep the record
    ("es_audio_path",  True),   # Spanish audio WAV — required
    ("spa_text_path",  True),   # Spanish text file — required
    ("eng_text_path",  False),  # English text file — optional (text_en is inline)
    ("eng_audio_path", False),  # English audio — optional (not generated yet)
]

# ══════════════════════════════════════════════════════════════════════
# VALIDATION FUNCTIONS
# ══════════════════════════════════════════════════════════════════════

def validate_records(records: list[dict]) -> dict:
    """Check JSON completeness for all records."""
    issues = defaultdict(list)
    missing_required = defaultdict(int)
    missing_metrics  = defaultdict(int)
    null_file_paths  = defaultdict(int)

    for rec in records:
        uid = rec.get("id", "UNKNOWN")

        # Required fields
        for field in REQUIRED_FIELDS:
            if rec.get(field) is None or rec.get(field) == "":
                missing_required[field] += 1
                issues[uid].append(f"missing_required:{field}")

        # Metric fields
        for field in METRIC_FIELDS:
            if rec.get(field) is None:
                missing_metrics[field] += 1
                issues[uid].append(f"missing_metric:{field}")

        # File path fields — check non-null for required ones
        for field, required in FILE_FIELDS:
            if rec.get(field) is None and required:
                # Only flag if the inline text fallback is also missing
                if field == "eng_text_path" and rec.get("text_en"):
                    continue  # have inline text, fine
                if field == "spa_text_path" and rec.get("text_es"):
                    continue  # have inline text, fine
                issues[uid].append(f"null_required_path:{field}")

        # Duration sanity
        eng_dur = rec.get("eng_duration_sec")
        spa_dur = rec.get("spa_audio_duration")
        if eng_dur and (float(eng_dur) < 3.0 or float(eng_dur) > 20.0):
            issues[uid].append(f"eng_dur_out_of_range:{eng_dur}")
        if spa_dur and float(spa_dur) > 60.0:
            issues[uid].append(f"spa_dur_extreme:{spa_dur}")
        if eng_dur and spa_dur and float(eng_dur) > 0:
            ratio = float(spa_dur) / float(eng_dur)
            if ratio > 3.0:
                issues[uid].append(f"spa_eng_ratio_suspicious:{ratio:.1f}x")

    return {
        "issues":          dict(issues),
        "missing_required": dict(missing_required),
        "missing_metrics":  dict(missing_metrics),
        "null_file_paths":  dict(null_file_paths),
    }


def validate_files(records: list[dict], root: Path) -> dict:
    """Check that every required file path referenced in JSON exists on disk."""
    missing_required = []
    missing_optional = []
    found   = 0
    skipped = 0  # null paths

    # Two sets: all referenced paths, and required-only (for orphan check)
    referenced_paths: set[str] = set()
    required_referenced_paths: set[str] = set()

    for rec in records:
        uid = rec.get("id", "UNKNOWN")

        for field, required in FILE_FIELDS:
            rel_path = rec.get(field)
            if rel_path is None:
                skipped += 1
                continue

            full = str(root / rel_path)
            referenced_paths.add(full)
            if required:
                required_referenced_paths.add(full)

            full_path = root / rel_path
            if full_path.exists():
                found += 1
            else:
                entry = {
                    "id":       uid,
                    "field":    field,
                    "path":     str(full_path),
                    "required": required,
                }
                if required:
                    missing_required.append(entry)
                else:
                    missing_optional.append(entry)

    return {
        "found":                     found,
        "missing":                   missing_required,
        "missing_optional":          missing_optional,
        "skipped":                   skipped,
        "referenced_paths":          referenced_paths,
        "required_referenced_paths": required_referenced_paths,  # for orphan check
    }


def find_orphan_files(root: Path, required_referenced_paths: set[str]) -> list[str]:
    """
    Find files on disk that are NOT referenced as required files in any JSON record.

    Only scans the directories actually used by required fields (es_audio_path,
    spa_text_path). Optional fields (eng_text_path, eng_audio_path) are excluded
    so their files never show up as orphans.
    """
    # Derive unique bucket directories from the required referenced paths
    # e.g. root/data/es_audio  and  root/data/es_text
    scan_dirs: set[Path] = set()
    for p in required_referenced_paths:
        # Go up 2 levels: speaker_dir -> bucket_dir (e.g. data/es_audio)
        scan_dirs.add(Path(p).parent.parent)

    orphans = []
    for scan_dir in sorted(scan_dirs):
        if not scan_dir.exists():
            continue
        print(f"  Scanning {scan_dir}...")
        for f in scan_dir.rglob("*"):
            if f.is_file() and str(f) not in required_referenced_paths:
                orphans.append(str(f))

    return orphans



def compute_stats(records: list[dict]) -> dict:
    """Compute summary statistics for the paper."""
    eng_durs = [float(r["eng_duration_sec"]) for r in records if r.get("eng_duration_sec")]
    spa_durs = [float(r["spa_audio_duration"]) for r in records if r.get("spa_audio_duration")]
    speakers = set(r["speaker_id"] for r in records if r.get("speaker_id"))

    all_metrics_present = sum(
        1 for r in records
        if all(r.get(f) is not None for f in METRIC_FIELDS)
    )

    tts_models = {}
    ttt_models = {}
    for r in records:
        tts = r.get("tts_model", "unknown")
        ttt = r.get("ttt_model", "unknown")
        tts_models[tts] = tts_models.get(tts, 0) + 1
        ttt_models[ttt] = ttt_models.get(ttt, 0) + 1

    return {
        "n_records":           len(records),
        "n_speakers":          len(speakers),
        "eng_hours":           sum(eng_durs) / 3600 if eng_durs else 0,
        "eng_mean_dur":        np.mean(eng_durs) if eng_durs else 0,
        "eng_min_dur":         np.min(eng_durs) if eng_durs else 0,
        "eng_max_dur":         np.max(eng_durs) if eng_durs else 0,
        "spa_mean_dur":        np.mean(spa_durs) if spa_durs else 0,
        "spa_max_dur":         np.max(spa_durs) if spa_durs else 0,
        "n_spa_over_30s":      sum(1 for d in spa_durs if d > 30),
        "all_metrics_present": all_metrics_present,
        "tts_models":          tts_models,
        "ttt_models":          ttt_models,
    }


# ══════════════════════════════════════════════════════════════════════
# REPORT GENERATION
# ══════════════════════════════════════════════════════════════════════

def print_report(stats: dict, json_check: dict, file_check: dict | None,
                 n_total: int, check_files: bool,
                 orphans: list[str] = None) -> str:
    lines = []
    add = lines.append

    add("=" * 65)
    add("HiFiCascade-ES Dataset Validation Report")
    add("=" * 65)

    # ── Statistics ────────────────────────────────────────────────────
    add("\n[1] DATASET STATISTICS")
    add(f"  Total records:        {stats['n_records']:,}")
    add(f"  Unique speakers:      {stats['n_speakers']:,}")
    add(f"  English total hours:  {stats['eng_hours']:.2f} h")
    add(f"  English mean dur:     {stats['eng_mean_dur']:.2f}s")
    add(f"  English range:        {stats['eng_min_dur']:.1f}s – {stats['eng_max_dur']:.1f}s")
    add(f"  Spanish mean dur:     {stats['spa_mean_dur']:.2f}s")
    add(f"  Spanish max dur:      {stats['spa_max_dur']:.1f}s")
    add(f"  Spanish clips >30s:   {stats['n_spa_over_30s']}")
    add(f"  Records with all 6 metrics: {stats['all_metrics_present']:,} "
        f"({100*stats['all_metrics_present']/stats['n_records']:.1f}%)")
    add(f"\n  TTT models: {stats['ttt_models']}")
    add(f"  TTS models: {stats['tts_models']}")

    # ── JSON completeness ─────────────────────────────────────────────
    add("\n[2] JSON COMPLETENESS")
    n_issues = len(json_check["issues"])
    add(f"  Records with any issue: {n_issues:,} / {n_total:,} "
        f"({100*n_issues/n_total:.1f}%)")

    if json_check["missing_required"]:
        add(f"\n  ⚠️  Missing REQUIRED fields:")
        for field, count in sorted(json_check["missing_required"].items(),
                                    key=lambda x: -x[1]):
            add(f"     {field}: {count:,} records")
    else:
        add(f"\n  ✅ All required fields present in every record")

    if json_check["missing_metrics"]:
        add(f"\n  Missing metric fields:")
        for field, count in sorted(json_check["missing_metrics"].items(),
                                    key=lambda x: -x[1]):
            pct = 100 * count / n_total
            symbol = "⚠️ " if pct > 5 else "  "
            add(f"  {symbol} {field}: {count:,} records ({pct:.1f}%)")
    else:
        add(f"  ✅ All metric fields present")

    if json_check["null_file_paths"]:
        add(f"\n  Null file path fields:")
        for field, count in json_check["null_file_paths"].items():
            add(f"     {field}: {count:,} null")

    # ── File existence ────────────────────────────────────────────────
    add("\n[3] FILE EXISTENCE CHECK")
    if not check_files:
        add("  Skipped (use --root to enable)")
    else:
        fc = file_check
        n_missing_req = len(fc["missing"])
        n_missing_opt = len(fc.get("missing_optional", []))
        add(f"  Files found:             {fc['found']:,}")
        add(f"  REQUIRED files missing:  {n_missing_req:,}  ← these records must be removed")
        add(f"  Optional files missing:  {n_missing_opt:,}  ← warnings only (eng_audio not yet generated)")
        add(f"  Paths null/skipped:      {fc['skipped']:,}")
        if fc["missing"]:
            add(f"\n  🔴 MISSING REQUIRED FILES (first 20):")
            for m in fc["missing"][:20]:
                add(f"     [{m['field']}] {m['path']}")
            if n_missing_req > 20:
                add(f"     ... and {n_missing_req-20} more (see missing_files.txt)")
        else:
            add("  ✅ All required files (es_audio, spa_text) exist on disk")
        if fc.get("missing_optional"):
            add(f"\n  ℹ️  Optional missing (eng_audio — expected, not yet generated):")
            add(f"     {n_missing_opt:,} records — no action needed until eng_audio is added")

    # ── Orphan files ──────────────────────────────────────────────────
    add("\n[4] ORPHAN FILES (on disk but NOT in any required-field JSON path)")
    if orphans is None:
        add("  Skipped (use --check-orphans to enable)")
    elif not orphans:
        add("  ✅ No orphan files found — disk and JSON are in sync")
        add("  (Only es_audio and spa_text directories were checked)")
    else:
        add(f"  ⚠️  {len(orphans):,} orphan files found (in es_audio / es_text dirs only)")
        add(f"     These files exist on disk but are not in the filtered JSON.")
        add(f"     They are likely Tier-4-filtered or other-part records.")
        add(f"\n     First 20 orphans:")
        for o in orphans[:20]:
            add(f"       {o}")
        if len(orphans) > 20:
            add(f"       ... and {len(orphans)-20} more (see orphan_files.txt)")

    # ── Verdict ───────────────────────────────────────────────────────
    add("\n[5] VERDICT")
    n_missing_files = len(file_check["missing"]) if file_check else 0
    n_missing_required = sum(json_check["missing_required"].values())

    if n_missing_required > 0:
        add(f"  🔴 BLOCKER: {n_missing_required:,} records missing required fields")
        add(f"     Fix these before uploading to HuggingFace")
    elif n_missing_files > 0:
        add(f"  🔴 BLOCKER: {n_missing_files:,} referenced files not found on disk")
        add(f"     Either regenerate missing files or remove records from JSON")
    else:
        add(f"  ✅ Dataset is clean — ready to upload to HuggingFace")
        if stats['n_spa_over_30s'] > 0:
            add(f"  ℹ️  {stats['n_spa_over_30s']} Spanish clips >30s — normal, no action needed")

    report = "\n".join(lines)
    print(report)
    return report


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

def load_jsons(json_path: str | None, json_dir: str | None) -> list[dict]:
    records = []
    paths = []

    if json_path:
        paths = [Path(json_path)]
    elif json_dir:
        paths = sorted(Path(json_dir).rglob("*.json"))
        print(f"Found {len(paths)} JSON files in {json_dir}")
    else:
        sys.exit("Provide --json or --json-dir")

    for p in paths:
        with open(p) as f:
            data = json.load(f)
        chunk = data if isinstance(data, list) else list(data.values())
        records.extend(chunk)
        print(f"  Loaded {p.name}: {len(chunk):,} records")

    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json",      default=None, help="Single JSON file")
    ap.add_argument("--json-dir",  default=None, help="Directory of JSON segment files")
    ap.add_argument("--root",      default=None,
                    help="Root directory on disk where data/ folder lives (for file checks)")
    ap.add_argument("--check-orphans", action="store_true",
                    help="Also find files on disk not referenced in any JSON (slower)")
    ap.add_argument("--no-files",  action="store_true",
                    help="Skip file existence check (faster)")
    ap.add_argument("--out",       default="validation_report.txt")
    args = ap.parse_args()

    print("Loading JSON files...")
    records = load_jsons(args.json, args.json_dir)
    print(f"Total records loaded: {len(records):,}\n")

    print("Checking JSON completeness...")
    json_check = validate_records(records)

    file_check = None
    orphans    = None  # None = check not run; [] = ran, found nothing
    if not args.no_files and args.root:
        print(f"Checking file existence under {args.root}...")
        file_check = validate_files(records, Path(args.root))
        if args.check_orphans:
            print("Checking for orphan files on disk (required fields only: es_audio, spa_text)...")
            orphans = find_orphan_files(
                Path(args.root), file_check["required_referenced_paths"]
            )
    elif not args.no_files and not args.root:
        print("Skipping file existence check (no --root provided)")

    stats = compute_stats(records)

    report = print_report(stats, json_check, file_check,
                          n_total=len(records),
                          check_files=(file_check is not None),
                          orphans=orphans)

    # Save report
    Path(args.out).write_text(report)
    print(f"\nReport saved: {args.out}")

    # Save missing files list
    if file_check and file_check["missing"]:
        missing_path = "missing_files.txt"
        with open(missing_path, "w") as f:
            for m in file_check["missing"]:
                f.write(f"{m['id']}\t{m['field']}\t{m['path']}\n")
        print(f"Missing files list saved: {missing_path}")

    # Save orphan files list
    if orphans:
        with open("orphan_files.txt", "w") as f:
            for o in orphans:
                f.write(o + "\n")
        print(f"Orphan files list saved: orphan_files.txt")

    # Save problem record IDs
    if json_check["issues"]:
        with open("invalid_records.txt", "w") as f:
            for uid, issue_list in json_check["issues"].items():
                f.write(f"{uid}\t{'; '.join(issue_list)}\n")
        print(f"Problem records saved: invalid_records.txt")


if __name__ == "__main__":
    main()