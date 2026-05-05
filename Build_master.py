#!/usr/bin/env python3
"""
build_master_index.py
======================
Step 1 of the pipeline — run this ONCE before downloading anything.

Reads HiFi-TTS-2 manifest_22khz.json + chapters_22khz.json,
applies speaker quality filters, selects N speakers, and writes:

  master_index.json   — one entry per utterance, fully structured,
                        all downstream fields present as null.
                        Used by every subsequent script as the
                        single source of truth.

  speaker_summary.csv — one row per selected speaker, for inspection.

Pipeline order
--------------
  1. build_master_index.py     ← YOU ARE HERE
  2. download_audio.py         reads master_index.json, fills eng_audio/eng_text
  3. translate_mass.py         reads master_index.json, fills spa_text
  4. tts_mass.py               reads master_index.json, fills spa_audio
  5. evaluate_pipeline.py      reads master_index.json, fills all eval fields
  6. finalize_dataset.py       computes quality_tier, writes final HF-ready version

Entry schema
------------
{
  // ── identifiers ──────────────────────────────────────────
  "id":              "2197_0003",       // speaker_id + clip_idx (4-pad)
  "speaker_id":      "2197",
  "clip_idx":        3,                 // per-speaker sequential index

  // ── source (HiFi-TTS-2 provenance) ───────────────────────
  "hifi_audio_filepath": "...",         // original manifest path
  "librivox_url":        "https://...", // chapter download URL
  "chapter_offset_sec":  12.4,          // start position in chapter
  "duration_sec":        8.4,

  // ── English content ───────────────────────────────────────
  "text_en":   "He walked away...",     // text_normalized from manifest

  // ── relative paths (filled by downstream scripts) ─────────
  "eng_audio":  null,   // "data/2197/2197_0003.wav"
  "eng_text":   null,   // "data/2197/2197_0003.txt"
  "spa_text":   null,   // "spanish_txt_<model>/2197/2197_0003.txt"
  "spa_audio":  null,   // "<tts_model>/2197/2197_0003.wav"

  // ── evaluation scores (filled by evaluate_pipeline.py) ────
  "tts_wer":      null,
  "tts_cer":      null,
  "dnsmos_ovrl":  null,
  "comet_kiwi":   null,
  "whisper_transcript": null,

  // ── final quality label (filled by finalize_dataset.py) ───
  "quality_tier": null,   // "high" | "medium" | "low"

  // ── model provenance (filled by translate/tts scripts) ────
  "ttt_model": null,
  "tts_model": null,
}
"""

import json, csv, random, hashlib
from pathlib import Path
from collections import defaultdict

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kw): return it

# ╔══════════════════════════════════════════════════════════╗
# ║                       CONFIG                             ║
# ╚══════════════════════════════════════════════════════════╝
MANIFEST_PATH = "/Users/aakashdivakar/Downloads/Idea/Translation_Dataset/manifest_22khz.json"   # JSONL
CHAPTERS_PATH = "/Users/aakashdivakar/Downloads/Idea/Translation_Dataset/chapters_22khz.json"   # JSONL
SPEAKER_STATS   = "/Users/aakashdivakar/Downloads/Idea/Translation_Dataset/hifi_dataset/hifi_speaker_stats_final.csv"  # your CSV
OUT_DIR         = Path("/Users/aakashdivakar/Downloads/Idea/Translation_Dataset/hifi_dataset/final_data")

# ── speaker selection filters ────────────────────────────────
MIN_UTTERANCES      = 150     # floor: speaker must have MORE than 50 clips (matches Excel >50)
MAX_UTTERANCES      = 500    # ceiling: exclude speakers with 500+ clips (matches Excel <500)
MIN_TOTAL_MINUTES   = 15     # floor: speaker must have at least this much audio (matches Excel D>=900sec)
MAX_UTTERANCE_CAP   = 500    # hard clip COUNT cap per speaker
MAX_SPEAKER_MIN     = None   # hard clip DURATION cap per speaker in minutes (None = no limit)
N_SPEAKERS          = 2500   # target speaker count to sample

# ── utterance quality filters (applied per clip) ─────────────
REQUIRE_SINGLE_SPEAKER = True   # skip multi-speaker utterances
MIN_CLIP_SEC           = 3.0    # skip very short clips
MAX_CLIP_SEC           = 30.0   # skip very long clips

RANDOM_SEED = 42

# ── output splits (for distributing translation work) ──────────────────
# master_index.json is divided into SPLIT_N_PARTS top-level folders
# (one per machine) each split into SPLIT_N_SEGMENTS sub-files
# (translate one segment at a time).
# To disable splitting, set SPLIT_N_PARTS = 0.
SPLIT_N_PARTS    = 3    # number of machines / top-level folders
SPLIT_N_SEGMENTS = 10   # segments per part
# ════════════════════════════════════════════════════════════


def iter_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_speaker_stats(csv_path: str) -> dict[str, dict]:
    """
    Load speaker stats CSV → {speaker_id: {stats}}.
    Falls back gracefully if file doesn't exist.
    """
    stats = {}
    p = Path(csv_path)
    if not p.exists():
        print(f"[warn] Speaker stats CSV not found: {csv_path}")
        print("       Will compute filters from manifest directly.")
        return stats
    with open(p, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            stats[str(row["speaker_id"])] = {
                "utterance_count":    int(row["utterance_count"]),
                "total_duration_min": float(row["total_duration_sec"]) / 60,
            }
    return stats


def build_utterance_map() -> dict[str, dict]:
    """
    Streams CHAPTERS_PATH → {audio_filepath: {url, offset, duration}}
    Fast O(1) lookup when iterating manifest.
    """
    umap = {}
    print("Building utterance map from chapters...")
    for ch in tqdm(iter_jsonl(CHAPTERS_PATH), unit="chapter"):
        url = ch.get("url", "")
        for u in ch.get("utterances", []):
            ap = u.get("audio_filepath")
            if ap and ap not in umap:
                umap[ap] = {
                    "url":    url,
                    "offset": float(u.get("offset", 0)),
                    "duration": float(u.get("duration", 0)),
                }
    return umap


def select_speakers(
    spk_pool: dict[str, list],
    speaker_stats: dict[str, dict],
    n: int,
) -> list[str]:
    """
    Apply quality filters and sample N speakers.

    Filters applied:
      - MIN_UTTERANCES:    speaker must have at least this many clips
      - MAX_UTTERANCES:    speaker must have fewer than this many clips
      - MIN_TOTAL_MINUTES: speaker must have enough total audio

    Filter priority:
      1. Use speaker_stats CSV if available (fast — pre-computed)
      2. Fall back to computing from spk_pool directly if no CSV

    Returns sorted list of selected speaker IDs.
    """
    eligible = []

    for spk_id, utts in spk_pool.items():
        if spk_id in speaker_stats:
            s = speaker_stats[spk_id]
            n_utts    = s["utterance_count"]
            total_min = s["total_duration_min"]
        else:
            # compute on the fly from pool (slower but works without CSV)
            n_utts    = len(utts)
            total_min = sum(u["duration"] for u in utts) / 60

        if n_utts    <  MIN_UTTERANCES:    continue
        if n_utts    >  MAX_UTTERANCES:    continue
        if total_min <  MIN_TOTAL_MINUTES: continue
        eligible.append(spk_id)

    print(f"Eligible speakers after filters: {len(eligible):,} "
          f"(from {len(spk_pool):,} with utterances)")

    random.seed(RANDOM_SEED)
    random.shuffle(eligible)
    selected = sorted(eligible[:n])
    print(f"Selected: {len(selected):,} speakers")
    return selected


def build_entries(
    spk_id: str,
    utts: list[dict],
    utt_map: dict[str, dict],
    cap: int,
    max_min: float | None = None,
) -> list[dict]:
    """
    Build index entries for one speaker.
    Applies per-clip filters, the utterance count cap, and an optional
    per-speaker duration cap (max_min, in minutes).
    Whichever limit is hit first wins.
    """
    # Sort deterministically by audio_filepath so clip_idx is stable
    sorted_utts = sorted(utts, key=lambda u: u["ap"])

    entries      = []
    clip_idx     = 0
    total_sec    = 0.0
    max_sec      = max_min * 60 if max_min is not None else None

    for u in sorted_utts:
        if clip_idx >= cap:
            break
        if max_sec is not None and total_sec >= max_sec:
            break

        ap = u["ap"]
        if ap not in utt_map:
            continue

        ch = utt_map[ap]
        dur = ch["duration"]

        # per-clip filters
        if dur < MIN_CLIP_SEC or dur > MAX_CLIP_SEC:
            continue

        stem = f"{spk_id}_{clip_idx:04d}"

        total_sec += dur
        entries.append({
            # ── identifiers ──────────────────────────────────
            "id":         stem,
            "speaker_id": spk_id,
            "clip_idx":   clip_idx,

            # ── HiFi-TTS-2 provenance ─────────────────────────
            "hifi_audio_filepath": ap,
            "librivox_url":        ch["url"],
            "chapter_offset_sec":  round(ch["offset"], 4),
            "duration_sec":        round(dur, 4),

            # ── English content ───────────────────────────────
            "text_en": u.get("text", ""),

            # ── paths (filled downstream) ─────────────────────
            "eng_audio":  None,
            "eng_text":   None,
            "spa_text":   None,
            "spa_audio":  None,

            # ── eval scores (filled downstream) ───────────────
            "tts_wer":             None,
            "tts_cer":             None,
            "dnsmos_ovrl":         None,
            "comet_kiwi":          None,
            "whisper_transcript":  None,

            # ── quality label (filled downstream) ─────────────
            "quality_tier": None,

            # ── model provenance (filled downstream) ──────────
            "ttt_model": None,
            "tts_model": None,
        })
        clip_idx += 1

    return entries


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. load speaker stats (small file, load fully) ────────
    print("Loading speaker stats (pre-computed)...")
    speaker_stats = load_speaker_stats(SPEAKER_STATS)
    print(f"  {len(speaker_stats):,} speakers in stats CSV")

    # ── 2. build utterance lookup by streaming chapters ───────
    utt_map = build_utterance_map()
    print(f"  {len(utt_map):,} utterances in chapter map")

    # ── 3. group manifest rows by speaker (streaming) ─────────
    print("Grouping manifest by speaker...")
    spk_pool: dict[str, list] = defaultdict(list)
    total_rows = 0

    for row in tqdm(iter_jsonl(MANIFEST_PATH), unit="row"):
        total_rows += 1
        # skip multi-speaker
        if REQUIRE_SINGLE_SPEAKER and int(row.get("speaker_count", 99)) != 1:
            continue

        ap = row.get("audio_filepath")
        if not ap or ap not in utt_map:
            continue

        spk = str(row["speaker"])
        txt = row.get("text_normalized", row.get("text", ""))

        spk_pool[spk].append({
            "ap":   ap,
            "text": txt,
            "duration": float(row.get("duration", 0)),
        })

    print(f"  {total_rows:,} manifest rows streamed")
    print(f"  {len(spk_pool):,} speakers with >=1 single-speaker utterance")

    # ── 4. select speakers ────────────────────────────────────
    selected_speakers = select_speakers(spk_pool, speaker_stats, N_SPEAKERS)

    # ── 5. build entries ──────────────────────────────────────
    print("Building index entries...")
    all_entries: list[dict] = []
    speaker_rows: list[dict] = []

    for spk_id in tqdm(selected_speakers, unit="speaker"):
        entries = build_entries(
            spk_id,
            spk_pool[spk_id],
            utt_map,
            MAX_UTTERANCE_CAP,
            MAX_SPEAKER_MIN,
        )
        all_entries.extend(entries)

        speaker_rows.append({
            "speaker_id":         spk_id,
            "utterances_in_pool": len(spk_pool[spk_id]),
            "utterances_capped":  len(entries),
            "total_duration_min": round(sum(e["duration_sec"] for e in entries) / 60, 2),
            "avg_duration_sec":   round(
                sum(e["duration_sec"] for e in entries) / max(len(entries), 1), 2),
        })

    print(f"\nTotal entries: {len(all_entries):,}")
    print(f"Total hours:   {sum(e['duration_sec'] for e in all_entries)/3600:.1f}h")

    # ── 6. write master_index.json ────────────────────────────
    index_path = OUT_DIR / "master_index.json"
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(all_entries, f, ensure_ascii=False, indent=2)
    print(f"\nmaster_index.json → {index_path}")
    print(f"  {len(all_entries):,} entries")

    # ── 7. write speaker_summary.csv ─────────────────────────
    summary_path = OUT_DIR / "speaker_summary.csv"
    fields = ["speaker_id", "utterances_in_pool", "utterances_capped",
              "total_duration_min", "avg_duration_sec"]
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(sorted(speaker_rows, key=lambda r: r["speaker_id"]))
    print(f"speaker_summary.csv → {summary_path}")
    print(f"  {len(speaker_rows):,} speakers")

    # ── 8. sanity check ───────────────────────────────────────
    ids = [e["id"] for e in all_entries]
    assert len(ids) == len(set(ids)), "Duplicate IDs detected!"
    null_url = sum(1 for e in all_entries if not e["librivox_url"])
    if null_url:
        print(f"[warn] {null_url} entries have no LibriVox URL")
    # ── 9. write split index files ───────────────────────────────────
    if SPLIT_N_PARTS > 0:
        splits_dir = OUT_DIR / "splits"
        splits_dir.mkdir(parents=True, exist_ok=True)
        total = len(all_entries)
        n_buckets = SPLIT_N_PARTS * SPLIT_N_SEGMENTS
        bucket_size = (total + n_buckets - 1) // n_buckets  # ceiling division
        print(f"\nWriting splits ({SPLIT_N_PARTS} parts × {SPLIT_N_SEGMENTS} segments, "
              f"~{bucket_size} entries each)...")
        for part_i in range(SPLIT_N_PARTS):
            part_dir = splits_dir / f"part_{part_i + 1}"
            part_dir.mkdir(exist_ok=True)
            for seg_i in range(SPLIT_N_SEGMENTS):
                bucket = part_i * SPLIT_N_SEGMENTS + seg_i
                start  = bucket * bucket_size
                end    = min(start + bucket_size, total)
                seg_entries = all_entries[start:end]
                seg_path = part_dir / f"segment_{seg_i + 1:02d}.json"
                with open(seg_path, "w", encoding="utf-8") as f:
                    json.dump(seg_entries, f, ensure_ascii=False, indent=2)
        print(f"  splits/ → {splits_dir}")
        print(f"  Use MASTER_INDEX_PATH = 'splits/part_X/segment_YY.json' in Hifi_mass.py")

if __name__ == "__main__":
    main()