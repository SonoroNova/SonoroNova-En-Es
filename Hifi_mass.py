#!/usr/bin/env python3
"""
HiFi-TTS-2 Mass Downloader
===========================
Downloads English audio clips + transcripts from HiFi-TTS-2 (LibriVox).

Folder structure produced
-------------------------
{OUT_DIR}/
  data/
        eng_audio/
            {speaker_id}/
                <utterance>.wav
        eng_txt/
            {speaker_id}/
                <utterance>.txt
  cache/
    <chapter audio files>               <- raw LibriVox mp3/ogg, reused
  metadata.csv                          <- one row per clip (all fields)
  index.json                            <- eng+spanish stub (filled later by translator)

index.json schema (per entry)
------------------------------
{
  "id":                    "2197_0000",
  "speaker_id":            "2197",
  "eng_audio":             "data/eng_audio/2197/2197_0000.wav",
  "eng_text":              "data/eng_txt/2197/2197_0000.txt",
  "eng_duration_sec":      4.31,
  "text_en":               "the raw english text",
  "source_url":            "https://...",

  "spa_text":              null,   # filled by translate script
  "spa_audio":             null,   # filled by TTS script
  "spa_audio_duration":    null,   # filled by TTS script

  "tts_wer":               null,   # filled by evaluation
  "tts_cer":               null,   # filled by evaluation
  "dnsmos_ovrl":           null,   # filled by evaluation
  "comet_kiwi":            null,   # filled by evaluation
  "quality_tier":          null,   # filled by evaluation

  "tts_model":             null,   # filled at inference time
  "ttt_model":             null,   # filled at inference time
  "whisper_transcription": null    # filled by evaluation
}

Naming convention
-----------------
  {speaker_id}_{clip_idx:04d}   <- zero-padded to 4 digits, e.g. 2197_0003
  Speaker dirs use the raw LibriVox speaker ID (string).

Usage
-----
  python hifi_mass_download.py
  # Edit CONFIG block below before running.
"""

import os, json, random, hashlib, subprocess, urllib.request
import concurrent.futures, fcntl, csv
from multiprocessing import Manager
from pathlib import Path
from collections import defaultdict

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kw):
        print("Tip: pip install tqdm")
        return it

# ╔══════════════════════════════════════════════════════════╗
# ║                       CONFIG                             ║
# ╚══════════════════════════════════════════════════════════╝

MANIFEST_PATH = "/Users/aakashdivakar/Downloads/Idea/Translation/manifest_22khz.json"   # JSONL
CHAPTERS_PATH = "/Users/aakashdivakar/Downloads/Idea/Translation/chapters_22khz.json"   # JSONL
MASTER_INDEX_PATH = "/Users/aakashdivakar/Downloads/Idea/Translation_Dataset/Final_data/master_index.json"  # from Build_master.py; set to None to scan manifest directly
OUT_DIR       = "/Users/aakashdivakar/Downloads/Idea/Translation_Dataset/Only_eng_audio"  # Output dataset root

N_SPEAKERS         = None         # how many speakers to sample PER SHARD (None = all eligible speakers)
DOWNLOAD_ALL_CLIPS = True         # False → only CLIPS_PER_SPEAKER clips each
CLIPS_PER_SPEAKER  = 50          # used only when DOWNLOAD_ALL_CLIPS=False
CLIP_AUDIO         = True        # False = keep entire source audio; True = cut per-utterance segments
DOWNLOAD_TEXT_ONLY = False      # True = skip all audio download; only write .txt files (no ffmpeg needed)
MAX_STORAGE_GB     = 200.0        # stop once OUT_DIR reaches this size; set to None to disable
RESUME_RUN         = True        # reuse selected speakers and existing index/metadata on rerun

# ── Sharding (for running on multiple machines simultaneously) ────────────────
# Each machine gets a disjoint slice of the eligible speaker pool.
# Set SHARD_ID to 0, 1, 2 … N_SHARDS-1 on each machine.
# All machines can share the same OUT_DIR (audio/txt folders never collide).
# Merge outputs afterwards with: python hifi_merge_shards.py
N_SHARDS           = 1           # total number of parallel machines / shards
SHARD_ID           = 0           # which shard THIS machine handles (0-indexed)

# utterance quality filters (uncomment to activate)
# MIN_UTT_SEC = 3.0
# MAX_UTT_SEC = 30.0
# MAX_WER     = 0.15
# MAX_CER     = 0.08

TARGET_SR   = None       # None = keep original sample rate; set to e.g. 16000 to resample
TARGET_CH   = 1          # mono
USE_SOXR    = False      # True if your ffmpeg has soxr resampler (only used when TARGET_SR is set)

# ── output splits (for distributing translation work across machines) ────────
# index.json is divided into SPLIT_N_PARTS top-level parts, each split into
# SPLIT_N_SEGMENTS sub-files. Translate one segment at a time.
# Set SPLIT_N_PARTS = 0 to skip splitting.
SPLIT_N_PARTS    = 3    # number of machines / top-level folders
SPLIT_N_SEGMENTS = 10   # segments per part

RANDOM_SEED  = 42
MAX_WORKERS  = max(1, (os.cpu_count() or 4) - 1)
# ════════════════════════════════════════════════════════════


# ── helpers ──────────────────────────────────────────────────────────────────

def iter_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def safe_filename(s: str, max_len: int = 180) -> str:
    s = s.replace("/", "_").replace("\\", "_").replace(":", "_")
    if len(s) <= max_len:
        return s
    h = hashlib.md5(s.encode()).hexdigest()[:10]
    return s[: max_len - 11] + "_" + h


def format_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{value:.2f} {unit}"
        value /= 1024.0


def get_tree_size(path: Path) -> int:
    if not path.exists():
        return 0

    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except FileNotFoundError:
                continue
    return total


def shard_tag() -> str:
    """Short identifier embedded in per-shard output filenames."""
    if N_SHARDS == 1:
        return ""
    return f"_shard{SHARD_ID}of{N_SHARDS}"


def load_existing_entries(index_path: Path) -> dict[str, dict]:
    if not index_path.exists() or not RESUME_RUN:
        return {}

    with open(index_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return {
        str(entry["id"]): entry
        for entry in data
        if isinstance(entry, dict) and "id" in entry
    }


def load_or_create_selected_speakers(
    out_root: Path, eligible: list[str], spk_pool: dict
) -> list[str]:
    """Return the speaker list for this shard, persisting the selection for resume.

    selected_speakers.json format (list of objects):
      [{"speaker_id": "2197", "utterance_count": 187, "total_duration_min": 23.4}, ...]
    """
    selection_path = out_root / f"selected_speakers{shard_tag()}.json"
    eligible_set = set(eligible)

    # Interleaved slice: shard i gets eligible[i], eligible[i+N_SHARDS], …
    # This distributes speakers evenly and ensures no two shards overlap.
    shard_pool = eligible[SHARD_ID::N_SHARDS]

    if RESUME_RUN and selection_path.exists():
        with open(selection_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        # support both old flat-list format and new list-of-objects format
        if raw and isinstance(raw[0], dict):
            saved = [str(item["speaker_id"]) for item in raw]
        else:
            saved = [str(s) for s in raw]

        speakers = [sid for sid in saved if sid in eligible_set]
        if speakers:
            print(f"Reusing saved speaker selection from {selection_path}")
            return speakers

        print("Saved speaker selection no longer matches eligible speakers; regenerating.")

    # Shuffle within the shard pool using a seed that is unique per shard
    # so different shards don't accidentally mirror each other's ordering.
    rng = random.Random(RANDOM_SEED + SHARD_ID)
    shuffled = shard_pool[:]
    rng.shuffle(shuffled)
    speakers = shuffled if N_SPEAKERS is None else shuffled[:N_SPEAKERS]

    # build enriched objects for each selected speaker
    records = []
    for sid in speakers:
        utts = spk_pool.get(sid, [])
        total_sec = sum(u.get("duration", 0) for u in utts)
        records.append({
            "speaker_id":        sid,
            "utterance_count":   len(utts),
            "total_duration_min": round(total_sec / 60, 2),
        })

    with open(selection_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    return speakers


def should_stop_for_storage(stop_event, storage_bytes, storage_lock, limit_bytes: int | None) -> bool:
    if limit_bytes is None:
        return False
    if stop_event.is_set():
        return True

    with storage_lock:
        if storage_bytes.value >= limit_bytes:
            stop_event.set()
            return True
    return False


def register_storage_growth(storage_bytes, storage_lock, stop_event, limit_bytes: int | None, added_bytes: int):
    if limit_bytes is None or added_bytes <= 0:
        return

    with storage_lock:
        storage_bytes.value += added_bytes
        if storage_bytes.value >= limit_bytes:
            stop_event.set()


def download(url: str, dst: Path):
    """Atomic, process-safe download with lock file."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    lock_path = dst.with_suffix(dst.suffix + ".lock")
    with open(lock_path, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            if dst.exists() and dst.stat().st_size > 0:
                return 0
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            try:
                with urllib.request.urlopen(url) as r, open(tmp, "wb") as w:
                    w.write(r.read())
                tmp.rename(dst)
                return dst.stat().st_size
            except Exception:
                if tmp.exists():
                    tmp.unlink()
                raise
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def ffmpeg_extract(src: Path, dst: Path, start: float | None = None, dur: float | None = None):
    """Convert audio, optionally clipping and optionally resampling."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
    ]
    if start is not None:
        cmd += ["-ss", f"{start:.6f}"]
    if dur is not None:
        cmd += ["-t", f"{dur:.6f}"]
    cmd += [
        "-i", str(src),
        "-vn", "-ac", str(TARGET_CH),
    ]
    if TARGET_SR is not None:
        af = f"aresample=resampler=soxr:precision=28,aresample={TARGET_SR}" if USE_SOXR \
             else f"aresample={TARGET_SR}"
        cmd += ["-af", af, "-ar", str(TARGET_SR)]
    cmd += ["-c:a", "pcm_s16le", "-y", str(dst)]
    subprocess.run(cmd, check=True)


# ── per-speaker worker ────────────────────────────────────────────────────────

def process_speaker(
    spk_id: str,
    items: list,
    out_root: Path,
    cache_root: Path,
    storage_bytes,
    storage_lock,
    stop_event,
    limit_bytes: int | None,
):
    """
    Download + extract clips for one speaker.
    Returns list of index-entry dicts (one per successfully created clip).
    """
    random.seed()  # re-seed each subprocess

    audio_dir = out_root / "data" / "eng_audio" / spk_id
    text_dir = out_root / "data" / "eng_txt" / spk_id
    audio_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)

    by_url = defaultdict(list)
    for it in items:
        by_url[it["url"]].append(it)

    clip_idx = 0
    results  = []

    for url in sorted(by_url):
        if should_stop_for_storage(stop_event, storage_bytes, storage_lock, limit_bytes):
            break

        utts = sorted(by_url[url], key=lambda x: x["offset"])

        chapter_name = safe_filename(os.path.basename(url))
        chapter_path = cache_root / chapter_name
        chapter_ok   = False

        for u in utts:
            if should_stop_for_storage(stop_event, storage_bytes, storage_lock, limit_bytes):
                return results

            if not DOWNLOAD_ALL_CLIPS and clip_idx >= CLIPS_PER_SPEAKER:
                break

            # Preserve the original HiFi-2 utterance stem for filename consistency.
            stem    = u["stem"]
            wav_dst = audio_dir / f"{stem}.wav"
            txt_dst = text_dir / f"{stem}.txt"

            en_text = u.get("text", "").strip()

            # ── text-only mode: write .txt from master_index, no download ──────
            if DOWNLOAD_TEXT_ONLY:
                if txt_dst.exists() and txt_dst.stat().st_size > 0:
                    results.append(_make_entry(stem, spk_id, out_root, None, txt_dst,
                                               en_text, u["duration"], url))
                    clip_idx += 1
                    continue
                try:
                    txt_dst.write_text(en_text, encoding="utf-8")
                    register_storage_growth(storage_bytes, storage_lock, stop_event,
                                            limit_bytes, txt_dst.stat().st_size)
                    results.append(_make_entry(stem, spk_id, out_root, None, txt_dst,
                                               en_text, u["duration"], url))
                    clip_idx += 1
                except Exception as e:
                    print(f"  [skip clip] {stem}: {e}")
                    if txt_dst.exists():
                        txt_dst.unlink()
                continue  # skip all audio-download code below

            # resume: skip if both files exist and are non-empty
            if wav_dst.exists() and wav_dst.stat().st_size > 0 \
               and txt_dst.exists() and txt_dst.stat().st_size > 0:
                results.append(_make_entry(stem, spk_id, out_root, wav_dst, txt_dst,
                                           en_text, u["duration"], url))
                clip_idx += 1
                continue

            # download chapter once per URL
            if not chapter_ok:
                try:
                    added_bytes = download(url, chapter_path)
                    register_storage_growth(storage_bytes, storage_lock, stop_event,
                                            limit_bytes, added_bytes)
                    chapter_ok = True
                except Exception as e:
                    print(f"  [skip chapter] {url}: {e}")
                    break          # skip all utts from this chapter

            try:
                if CLIP_AUDIO:
                    ffmpeg_extract(chapter_path, wav_dst, u["offset"], u["duration"])
                else:
                    ffmpeg_extract(chapter_path, wav_dst)
                txt_dst.write_text(en_text, encoding="utf-8")
                register_storage_growth(
                    storage_bytes,
                    storage_lock,
                    stop_event,
                    limit_bytes,
                    wav_dst.stat().st_size + txt_dst.stat().st_size,
                )
                results.append(_make_entry(stem, spk_id, out_root, wav_dst, txt_dst,
                                           en_text, u["duration"], url))
                clip_idx += 1
            except Exception as e:
                print(f"  [skip clip] {stem}: {e}")
                for p in (wav_dst, txt_dst):
                    if p.exists():
                        p.unlink()

    return results


def _make_entry(stem, spk_id, out_root, wav_path, txt_path, text, duration, url):
    return {
        # ── source / English ──────────────────────────────────────────
        "id":                    stem,
        "speaker_id":            spk_id,
        "eng_audio":             str(wav_path.relative_to(out_root)) if wav_path is not None else None,
        "eng_text":              str(txt_path.relative_to(out_root)),
        "eng_duration_sec":      round(duration, 4),
        "text_en":               text,
        "source_url":            url,
        # ── translation (filled by translate script) ──────────────────
        "spa_text":              None,
        # ── TTS output (filled by TTS script) ────────────────────────
        "spa_audio":             None,
        "spa_audio_duration":    None,
        # ── evaluation metrics (filled by eval script) ───────────────
        "tts_wer":               None,
        "tts_cer":               None,
        "dnsmos_ovrl":           None,
        "comet_kiwi":            None,
        "quality_tier":          None,
        # ── model provenance (filled at inference time) ───────────────
        "tts_model":             None,
        "ttt_model":             None,
        "whisper_transcription": None,
    }


def load_from_master_index(master_path: str) -> tuple[list[str], dict[str, list]]:
    """
    Load speaker pool directly from master_index.json produced by Build_master.py.
    Skips all manifest/chapter scanning — URL, offset, duration, text already present.
    Returns (sorted_eligible_speaker_ids, spk_pool).
    """
    spk_pool: dict[str, list] = defaultdict(list)

    print(f"Loading master index from {master_path} …")
    with open(master_path, "r", encoding="utf-8") as f:
        entries = json.load(f)

    for entry in entries:
        spk_id = str(entry["speaker_id"])
        spk_pool[spk_id].append({
            "stem":     str(entry["id"]),
            "url":      entry["librivox_url"],
            "offset":   float(entry["chapter_offset_sec"]),
            "duration": float(entry["duration_sec"]),
            "text":     entry.get("text_en", ""),
        })

    eligible = sorted(spk_pool.keys())
    print(f"  {len(entries):,} utterances across {len(eligible):,} speakers")
    return eligible, spk_pool


def collect_speaker_counts():
    speaker_counts: dict[str, int] = defaultdict(int)
    total_rows = 0
    usable_rows = 0

    for row in tqdm(iter_jsonl(MANIFEST_PATH), unit="utt"):
        total_rows += 1

        if int(row.get("speaker_count", 99)) != 1:
            continue

        speaker_counts[str(row["speaker"])] += 1
        usable_rows += 1

    return speaker_counts, total_rows, usable_rows


def collect_selected_manifest_rows(selected_speakers: set[str]):
    selected_rows: dict[str, dict] = {}

    for row in tqdm(iter_jsonl(MANIFEST_PATH), unit="utt"):
        if int(row.get("speaker_count", 99)) != 1:
            continue

        speaker_id = str(row["speaker"])
        if speaker_id not in selected_speakers:
            continue

        audio_filepath = row.get("audio_filepath")
        if not audio_filepath:
            continue

        text = row.get("normalized_text", row.get("text_normalized", row.get("text", "")))
        selected_rows[audio_filepath] = {
            "speaker_id": speaker_id,
            "stem": Path(audio_filepath).stem,
            "text": text,
            "duration": float(row.get("duration", 0) or 0),
        }

    return selected_rows


def collect_speaker_items(selected_rows: dict[str, dict]):
    spk_pool: dict[str, list] = defaultdict(list)
    matched_rows = 0

    for chapter in tqdm(iter_jsonl(CHAPTERS_PATH), unit="ch"):
        url = chapter.get("url", "")

        for utt in chapter.get("utterances", []):
            audio_filepath = utt.get("audio_filepath")
            if not audio_filepath or audio_filepath not in selected_rows:
                continue

            row = selected_rows.pop(audio_filepath)
            spk_pool[row["speaker_id"]].append({
                "stem": row["stem"],
                "url": url,
                "offset": float(utt["offset"]),
                "duration": float(utt["duration"]),
                "text": row["text"],
            })
            matched_rows += 1

        if not selected_rows:
            break

    return spk_pool, matched_rows, len(selected_rows)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    if not (0 <= SHARD_ID < N_SHARDS):
        print(f"ERROR: SHARD_ID={SHARD_ID} is out of range for N_SHARDS={N_SHARDS}")
        return 1

    random.seed(RANDOM_SEED)
    out_root   = Path(OUT_DIR)
    cache_root = out_root / "cache"
    tag        = shard_tag()
    index_path = out_root / f"index{tag}.json"
    meta_path  = out_root / f"metadata{tag}.csv"
    out_root.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)

    if N_SHARDS > 1:
        print(f"Shard {SHARD_ID + 1} of {N_SHARDS}  "
              f"(files: index{tag}.json / metadata{tag}.csv)")
        print(f"  speakers assigned via eligible[{SHARD_ID}::{N_SHARDS}]")

    existing_entries = load_existing_entries(index_path)
    if existing_entries:
        print(f"Loaded {len(existing_entries):,} existing entries from {index_path}")

    limit_bytes = None if MAX_STORAGE_GB is None else int(MAX_STORAGE_GB * (1024 ** 3))
    current_size = get_tree_size(out_root)
    print(f"Current output size: {format_bytes(current_size)}")
    if limit_bytes is not None:
        print(f"Storage cap: {format_bytes(limit_bytes)}")
        if current_size >= limit_bytes:
            print("Storage cap already reached before starting.")
            print("Rerun the script after freeing space to resume.")
            return 2

    # ── build speaker pool ─────────────────────────────────────
    if MASTER_INDEX_PATH:
        eligible, spk_pool = load_from_master_index(MASTER_INDEX_PATH)
    else:
        print("Scanning manifest …")
        speaker_counts, total_rows, usable_rows = collect_speaker_counts()
        print(f"  {total_rows:,} utterances")
        print(f"  {usable_rows:,} single-speaker utterances")

        eligible = sorted(
            speaker_id for speaker_id, count in speaker_counts.items()
            if DOWNLOAD_ALL_CLIPS or count >= CLIPS_PER_SPEAKER
        )

        print("Collecting selected manifest rows …")
        # speaker selection happens below; we need spk_pool after speakers are chosen
        # so we do a two-pass: first select, then collect
        _tmp_speakers = load_or_create_selected_speakers(out_root, eligible, spk_pool={})
        selected_rows = collect_selected_manifest_rows(set(_tmp_speakers))
        print(f"  {len(selected_rows):,} utterances for selected speakers")

        print("Matching selected utterances to chapters …")
        spk_pool, matched_rows, missing_rows = collect_speaker_items(selected_rows)
        print(f"  {matched_rows:,} utterances matched to chapter offsets")
        if missing_rows:
            print(f"  {missing_rows:,} selected utterances were not found in chapters")

        # use the already-selected speakers from the two-pass above
        shard_pool_size = len(eligible[SHARD_ID::N_SHARDS])
        speakers = _tmp_speakers
        print(f"Selected {len(speakers)} speakers  "
              f"(shard pool: {shard_pool_size}, total eligible: {len(eligible)})")

        if not speakers:
            print("No speakers matched the current filters.")
            return

        # skip the normal speaker selection below since we already did it
        eligible = None  # sentinel

    if eligible is not None:
        # master_index path: select speakers from the already-loaded pool
        shard_pool_size = len(eligible[SHARD_ID::N_SHARDS])
        speakers = load_or_create_selected_speakers(out_root, eligible, spk_pool)
        print(f"Selected {len(speakers)} speakers  "
              f"(shard pool: {shard_pool_size}, total eligible: {len(eligible)})")

        if not speakers:
            print("No speakers matched the current filters.")
            return

    # parallel processing
    print(f"Processing with {MAX_WORKERS} workers …\n")
    all_entries_by_id: dict[str, dict] = dict(existing_entries)

    with Manager() as manager:
        storage_bytes = manager.Value("q", current_size)
        storage_lock = manager.Lock()
        stop_event = manager.Event()

        with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
            pending: dict[concurrent.futures.Future, str] = {}
            speaker_iter = iter(speakers)

            while len(pending) < MAX_WORKERS:
                try:
                    spk = next(speaker_iter)
                except StopIteration:
                    break
                pending[ex.submit(
                    process_speaker,
                    spk,
                    spk_pool[spk],
                    out_root,
                    cache_root,
                    storage_bytes,
                    storage_lock,
                    stop_event,
                    limit_bytes,
                )] = spk

            with tqdm(total=len(speakers), unit="spk") as progress:
                while pending:
                    done, _ = concurrent.futures.wait(
                        pending,
                        return_when=concurrent.futures.FIRST_COMPLETED,
                    )
                    for fut in done:
                        spk = pending.pop(fut)
                        progress.update(1)
                        try:
                            for entry in fut.result():
                                all_entries_by_id[str(entry["id"])] = entry
                        except Exception as e:
                            print(f"  [speaker failed] {spk}: {e}")

                        if stop_event.is_set():
                            continue

                        try:
                            next_spk = next(speaker_iter)
                        except StopIteration:
                            continue
                        pending[ex.submit(
                            process_speaker,
                            next_spk,
                            spk_pool[next_spk],
                            out_root,
                            cache_root,
                            storage_bytes,
                            storage_lock,
                            stop_event,
                            limit_bytes,
                        )] = next_spk

        final_size = storage_bytes.value
        limit_reached = stop_event.is_set()

    all_entries = sorted(all_entries_by_id.values(), key=lambda entry: (entry["speaker_id"], entry["id"]))

    # ── update selected_speakers.json with actual downloaded clip counts ──────
    # Recalculate based on actual downloaded entries, not source data
    speaker_stats: dict[str, dict] = {}
    for entry in all_entries:
        spk_id = entry["speaker_id"]
        duration = entry.get("eng_duration_sec", 0)
        if spk_id not in speaker_stats:
            speaker_stats[spk_id] = {"count": 0, "total_sec": 0}
        speaker_stats[spk_id]["count"] += 1
        speaker_stats[spk_id]["total_sec"] += duration

    updated_speakers = []
    for spk_id in sorted(speakers):  # preserve original speaker order
        if spk_id in speaker_stats:
            stats = speaker_stats[spk_id]
            updated_speakers.append({
                "speaker_id": spk_id,
                "utterance_count": stats["count"],
                "total_duration_min": round(stats["total_sec"] / 60, 2),
            })

    selection_path = out_root / f"selected_speakers{tag}.json"
    with open(selection_path, "w", encoding="utf-8") as f:
        json.dump(updated_speakers, f, ensure_ascii=False, indent=2)
    print(f"\nselected_speakers{tag}.json updated with actual downloaded clip counts")

    # ── write metadata.csv ────────────────────────────────────────────────────
    csv_fields = [
        "id", "speaker_id",
        "eng_audio", "eng_text", "eng_duration_sec", "text_en", "source_url",
        "spa_text", "spa_audio", "spa_audio_duration",
        "tts_wer", "tts_cer", "dnsmos_ovrl", "comet_kiwi", "quality_tier",
        "tts_model", "ttt_model", "whisper_transcription",
    ]
    with open(meta_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        w.writerows(all_entries)
    print(f"metadata{tag}.csv → {meta_path}  ({len(all_entries):,} rows)")

    # ── write index.json ──────────────────────────────────────────────────────
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(all_entries, f, ensure_ascii=False, indent=2)
    print(f"index{tag}.json   → {index_path}  ({len(all_entries):,} entries)")

    # ── write splits ──────────────────────────────────────────────────────────
    if SPLIT_N_PARTS > 0:
        splits_dir = out_root / "splits"
        splits_dir.mkdir(exist_ok=True)
        total = len(all_entries)
        n_buckets = SPLIT_N_PARTS * SPLIT_N_SEGMENTS
        bucket_size = (total + n_buckets - 1) // n_buckets  # ceiling division
        print(f"\nWriting splits ({SPLIT_N_PARTS} parts × {SPLIT_N_SEGMENTS} segments, "
              f"~{bucket_size:,} entries each)...")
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

    if limit_bytes is not None and final_size >= limit_bytes:
        print(f"\nStopped at storage cap: {format_bytes(final_size)} / {format_bytes(limit_bytes)}")
        print("Rerun the script after freeing space to resume.")
        return 2

    print(f"\nDone!  Dataset root: {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())