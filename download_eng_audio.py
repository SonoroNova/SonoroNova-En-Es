#!/usr/bin/env python3
"""
Download English audio clips for utterances present in filtered segment JSONs
or a combined segments_manifest.json.

Cross-references each entry's ID against master_index.json to get the
librivox URL, chapter offset, and duration needed for ffmpeg extraction.
Skips clips that already exist on disk (resume-safe).

Usage
-----
    # Use the combined manifest (recommended):
    python download_filtered_audio.py \
        --manifest ../manifest.json \
        --master   ../master_index.json \
        --out      ../Only_eng_audio \
        --update-json


Outputs
-------
  {out}/data/eng_audio/{speaker_id}/{id}.wav   ← extracted WAV clips
  {out}/cache/                                  ← raw chapter MP3s (reused)

If --update-json is given, the eng_audio / eng_audio_path field in the JSON
is written back with the relative path to the downloaded WAV.
"""

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kw):
        return it

# ── audio settings ────────────────────────────────────────────────────────────
TARGET_CH = 1      # channels (1 = mono)
TARGET_SR = None   # sample rate; None = keep source rate
# Minimum size for a valid chapter MP3 — anything smaller is a server error
# response (e.g. HTML) mistakenly saved to disk.
MIN_CHAPTER_BYTES = 50_000
# ─────────────────────────────────────────────────────────────────────────────

MAX_WORKERS = max(1, (os.cpu_count() or 4) - 1)


# ── helpers ───────────────────────────────────────────────────────────────────

def safe_filename(s: str, max_len: int = 180) -> str:
    s = s.replace("/", "_").replace("\\", "_").replace(":", "_")
    if len(s) <= max_len:
        return s
    h = hashlib.md5(s.encode()).hexdigest()[:10]
    return s[: max_len - 11] + "_" + h


def download_file(url: str, dst: Path, retries: int = 4, backoff: float = 2.0) -> int:
    """Atomic, process-safe download using a lock file. Returns bytes written (0 if resumed).

    Retries on HTTP 5xx errors with exponential backoff.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    lock_path = dst.with_suffix(dst.suffix + ".lock")
    with open(lock_path, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            if dst.exists() and dst.stat().st_size >= MIN_CHAPTER_BYTES:
                return 0
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            last_exc: Exception = RuntimeError("No attempts made")
            for attempt in range(retries):
                try:
                    with urllib.request.urlopen(url) as r, open(tmp, "wb") as w:
                        w.write(r.read())
                    tmp.rename(dst)
                    return dst.stat().st_size
                except urllib.error.HTTPError as e:
                    last_exc = e
                    if e.code < 500 or attempt == retries - 1:
                        break  # non-retriable or exhausted
                    wait = backoff ** attempt
                    print(f"  [retry {attempt+1}/{retries}] HTTP {e.code} for {url} — waiting {wait:.0f}s")
                    time.sleep(wait)
                except Exception as e:
                    last_exc = e
                    break  # non-HTTP errors are not retried
                finally:
                    if tmp.exists():
                        tmp.unlink()
            raise last_exc
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def ffmpeg_extract(src: Path, dst: Path, start: float, dur: float):
    """Extract a segment from src and write a 16-bit PCM WAV to dst."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start:.6f}",
        "-t",  f"{dur:.6f}",
        "-i",  str(src),
        "-vn", "-ac", str(TARGET_CH),
    ]
    if TARGET_SR is not None:
        cmd += ["-ar", str(TARGET_SR)]
    cmd += ["-c:a", "pcm_s16le", "-y", str(dst)]
    subprocess.run(cmd, check=True)


# ── per-speaker worker ────────────────────────────────────────────────────────

def process_speaker(
    spk_id: str,
    items: list,
    out_root: Path,
    cache_root: Path,
) -> list[tuple[str, str]]:
    """
    Download + extract clips for one speaker.

    Returns a list of (stem, relative_audio_path) for every successfully
    created (or already-existing) clip.
    """
    audio_dir = out_root / "data" / "eng_audio" / spk_id
    audio_dir.mkdir(parents=True, exist_ok=True)

    by_url: dict[str, list] = defaultdict(list)
    for it in items:
        by_url[it["url"]].append(it)

    results: list[tuple[str, str]] = []

    for url in sorted(by_url):
        utts = sorted(by_url[url], key=lambda x: x["offset"])
        chapter_name = safe_filename(os.path.basename(url))
        chapter_path = cache_root / chapter_name
        chapter_ok = False

        for u in utts:
            stem    = u["stem"]
            wav_dst = audio_dir / f"{stem}.wav"

            # resume: clip already exists
            if wav_dst.exists() and wav_dst.stat().st_size > 0:
                results.append((stem, str(wav_dst.relative_to(out_root))))
                continue

            # download chapter mp3 once per URL
            if not chapter_ok:
                try:
                    download_file(url, chapter_path)
                    # Validate: server error responses (HTML) are typically tiny.
                    if chapter_path.stat().st_size < MIN_CHAPTER_BYTES:
                        chapter_path.unlink()
                        raise ValueError(
                            f"Downloaded file is only {chapter_path.stat().st_size if chapter_path.exists() else '<deleted>'} "
                            f"bytes — likely a server error response, not a valid MP3."
                        )
                    chapter_ok = True
                except Exception as e:
                    print(f"  [skip chapter] {url}: {e}")
                    break   # skip all remaining utts from this chapter

            try:
                ffmpeg_extract(chapter_path, wav_dst, u["offset"], u["duration"])
                results.append((stem, str(wav_dst.relative_to(out_root))))
            except Exception as e:
                print(f"  [skip clip] {stem}: {e}")
                if wav_dst.exists():
                    wav_dst.unlink()
                # Chapter file is likely corrupt — delete it so the next
                # run re-downloads it, then abandon remaining clips.
                if chapter_path.exists():
                    chapter_path.unlink()
                    print(f"  [deleted corrupt cache] {chapter_path.name}")
                chapter_ok = False
                break

    return results


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Download eng_audio clips for filtered segment JSON entries."
    )
    ap.add_argument(
        "--manifest", default=None,
        help="Combined segments_manifest.json (use instead of --segments).",
    )
    # ap.add_argument(
    #     "--segments", nargs="+", default=None,
    #     help="One or more individual filtered segment JSON files.",
    # )
    ap.add_argument(
        "--master", required=True,
        help="Path to master_index.json (hifi_dataset/).",
    )
    ap.add_argument(
        "--out", required=True,
        help="Output root directory (e.g. Only_eng_audio/).",
    )
    ap.add_argument(
        "--update-json", action="store_true",
        help="Write the eng_audio path back into the source JSON file(s).",
    )
    args = ap.parse_args()

    if not args.manifest and not args.segments:
        ap.error("Provide either --manifest or --segments (or both).")

    out_root   = Path(args.out)
    cache_root = out_root / "cache"
    out_root.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)

    # ── 1. collect IDs that still need audio ──────────────────────────────────
    needed_ids: set[str] = set()
    seg_data: dict[str, list] = {}   # file path → list of entries

    # helper: which field name holds the eng_audio path in this entry?
    def audio_field(entry: dict) -> str:
        return "eng_audio_path" if "eng_audio_path" in entry else "eng_audio"

    # load combined manifest
    if args.manifest:
        with open(args.manifest, "r", encoding="utf-8") as f:
            entries = json.load(f)
        seg_data[args.manifest] = entries
        # The released manifest already lists the target path for every clip,
        # so select clips by whether the WAV exists under --out, not by whether
        # the path field is empty (that would select almost nothing).
        for e in entries:
            rel = e.get(audio_field(e)) or f"data/eng_audio/{e['speaker_id']}/{e['id']}.wav"
            dst = out_root / rel
            if not (dst.exists() and dst.stat().st_size > 0):
                needed_ids.add(str(e["id"]))
        print(f"Manifest       : {args.manifest}")

    # load individual segment files (may supplement --manifest)
    # if args.segments:
    #     for seg_path_str in args.segments:
    #         seg_path = Path(seg_path_str)
    #         with open(seg_path, "r", encoding="utf-8") as f:
    #             entries = json.load(f)
    #         seg_data[str(seg_path)] = entries
    #         for e in entries:
    #             if e.get(audio_field(e)) is None:
    #                 needed_ids.add(str(e["id"]))
    #     print(f"Segment files  : {len(args.segments)}")

    print(f"Clips to fetch : {len(needed_ids):,}")

    if not needed_ids:
        print("All English clips already exist under --out — nothing to do.")
        return 0

    # ── 2. look up offset / duration / URL in master_index ───────────────────
    print(f"Loading master index: {args.master} …")
    with open(args.master, "r", encoding="utf-8") as f:
        master_entries = json.load(f)

    lookup: dict[str, dict] = {}
    for entry in master_entries:
        eid = str(entry["id"])
        if eid in needed_ids:
            lookup[eid] = {
                "stem":       eid,
                "speaker_id": str(entry["speaker_id"]),
                "url":        entry["librivox_url"],
                "offset":     float(entry["chapter_offset_sec"]),
                "duration":   float(entry["duration_sec"]),
            }

    missing_from_master = needed_ids - set(lookup.keys())
    print(f"  Matched {len(lookup)}/{len(needed_ids)} IDs in master index")
    if missing_from_master:
        print(
            f"  WARNING: {len(missing_from_master)} IDs not found in master_index "
            f"and will be skipped."
        )
        # show a sample so the user can debug
        sample = sorted(missing_from_master)[:10]
        print(f"  Sample missing IDs: {sample}")

    if not lookup:
        print("No matching IDs found in master_index. Aborting.")
        return 1

    # ── 3. group items by speaker ─────────────────────────────────────────────
    spk_pool: dict[str, list] = defaultdict(list)
    for item in lookup.values():
        spk_pool[item["speaker_id"]].append(item)

    print(f"Speakers involved: {len(spk_pool)}")
    print(f"Processing with {MAX_WORKERS} workers …\n")

    # ── 4. parallel download + extraction ─────────────────────────────────────
    stem_to_rel: dict[str, str] = {}   # stem → relative path under out_root

    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {
            ex.submit(process_speaker, spk_id, items, out_root, cache_root): spk_id
            for spk_id, items in spk_pool.items()
        }
        for fut in tqdm(
            concurrent.futures.as_completed(futures),
            total=len(futures),
            unit="spk",
            desc="Speakers",
        ):
            spk_id = futures[fut]
            try:
                for stem, rel_path in fut.result():
                    stem_to_rel[stem] = rel_path
            except Exception as e:
                print(f"  [speaker error] {spk_id}: {e}")

    print(f"\nSuccessfully downloaded/resumed: {len(stem_to_rel)} clips")

    # ── 5. optionally update segment JSONs with eng_audio paths ──────────────
    if args.update_json:
        total_updated = 0
        for seg_path_str, entries in seg_data.items():
            changed = False
            for e in entries:
                stem = str(e["id"])
                field = audio_field(e)
                if stem in stem_to_rel and e.get(field) is None:
                    e[field] = stem_to_rel[stem]
                    changed = True
                    total_updated += 1
            if changed:
                with open(seg_path_str, "w", encoding="utf-8") as f:
                    json.dump(entries, f, ensure_ascii=False, indent=2)
                print(f"  Updated: {seg_path_str}")
        print(f"\nWrote eng_audio path back into {total_updated} entries.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
