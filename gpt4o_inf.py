#!/usr/bin/env python3
"""
gpt4o_inf.py
============
Audio-to-Audio (Speech-to-Speech) translation EN→ES via OpenRouter API.

Key behaviour
-------------
  - Reads a CSV (--csv) to determine WHICH files to process.
    The CSV must have a 'File' column with stems like '2843_0067'.
  - Looks up each file's .wav (or other audio) from --input-dir (searched recursively).
  - Skips files whose output .wav already exists and is non-empty in --output-dir.
  - Saves translated audio as: <output-dir>/spanish_audio_<slug>/<stem>.wav
  - On completion writes a results CSV (same schema as input CSV but with
    Spanish_Generated transcript filled in) to --output-dir/results_<slug>.csv.

Usage
-----
  export OPENROUTER_API_KEY="sk-or-..."

  python gpt4o_inf.py \\
      --csv        /path/to/kokoro_100_utterances.csv \\
      --input-dir  /path/to/english_audio_folder \\
      --output-dir /path/to/output_folder \\
      --model      "openai/gpt-4o-audio-preview" \\
      --workers    4
"""

import argparse, base64, csv, json, os, subprocess, time, urllib.request, urllib.error
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kw): return it

# ╔══════════════════════════════════════════════════════════╗
# ║                       CONFIG                             ║
# ╚══════════════════════════════════════════════════════════╝
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")

VOICE           = "alloy"   # alloy | echo | fable | onyx | nova | shimmer
OUTPUT_FORMAT   = "pcm16"   # pcm16 required for streaming
TEMPERATURE     = 0.3
MAX_TOKENS      = 2048
REQUEST_TIMEOUT = 180
RETRY_LIMIT     = 3
RETRY_DELAY     = 2.0
MAX_WORKERS     = 4
SAVE_INTERVAL   = 25

# Audio extensions to search for in input-dir (in priority order)
AUDIO_EXTENSIONS = [".wav", ".mp3", ".flac", ".ogg", ".m4a"]
# ════════════════════════════════════════════════════════════

SYSTEM_PROMPT = (
    "You are an expert Spanish voice actor and translator. "
    "Listen to the provided English audio and translate it into Spanish. "
    "Maintain formal literary Spanish. Use 'usted' for formal address. "
    "Match the tone and emotion of the speaker. "
    "Output ONLY the spoken Spanish translation. No commentary, no labels."
)


# ── slug helpers ──────────────────────────────────────────────────────────────

def model_slug(model_name: str) -> str:
    return (model_name.split("/")[-1]
            .replace("-", "_").replace(".", "_").lower())


# ── CSV helpers ───────────────────────────────────────────────────────────────

def load_csv(csv_path: Path) -> list[dict]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_csv(rows: list[dict], path: Path, fieldnames: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


# ── file lookup: find stem audio file anywhere under input_dir ────────────────

def build_stem_to_path(input_dir: Path) -> dict[str, Path]:
    """
    Walk input_dir recursively. For each stem, keep the first audio file found
    (priority order defined by AUDIO_EXTENSIONS).
    """
    mapping: dict[str, Path] = {}
    for p in input_dir.rglob("*"):
        if p.suffix.lower() in AUDIO_EXTENSIONS and p.stem not in mapping:
            mapping[p.stem] = p
    return mapping


# ── OpenRouter audio API call ─────────────────────────────────────────────────

def call_openrouter_audio(model: str, audio_path: Path) -> tuple[str, bytes]:
    """Returns (transcript, audio_bytes). audio_bytes may be empty if model
    does not support audio output."""
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY not set.")

    with open(audio_path, "rb") as f:
        audio_b64 = base64.b64encode(f.read()).decode("utf-8")

    input_format = audio_path.suffix.lstrip(".")  # e.g. 'wav'

    payload = json.dumps({
        "model": model,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "modalities": ["text", "audio"],
        "stream": True,
        "audio": {
            "voice": VOICE,
            "format": OUTPUT_FORMAT,
        },
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text",        "text": SYSTEM_PROMPT},
                    {"type": "input_audio", "input_audio": {
                        "data":   audio_b64,
                        "format": input_format,
                    }},
                ],
            }
        ],
    }).encode("utf-8")

    req = urllib.request.Request(
        OPENROUTER_API_URL,
        data=payload,
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type":  "application/json",
            "X-Title":       "LibriHiFiS2S Translation Pipeline",
        },
        method="POST",
    )

    transcript_parts: list[str] = []
    audio_parts:      list[bytes] = []

    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
        for line in resp:
            line = line.decode("utf-8").strip()
            if not line or line == "data: [DONE]":
                continue
            if line.startswith("data: "):
                try:
                    chunk = json.loads(line[6:])
                    delta = chunk["choices"][0].get("delta", {})
                    if delta.get("content"):
                        transcript_parts.append(delta["content"])
                    if delta.get("audio", {}).get("data"):
                        audio_parts.append(base64.b64decode(delta["audio"]["data"]))
                except Exception as e:
                    print(f"\n  [warning] Stream parse error: {e}")

    return "".join(transcript_parts).strip(), b"".join(audio_parts)


def translate_audio(model: str, audio_path: Path) -> tuple[str, bytes]:
    """Wraps call_openrouter_audio with retry logic."""
    for attempt in range(1, RETRY_LIMIT + 1):
        try:
            return call_openrouter_audio(model, audio_path)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="ignore")
            if e.code == 429:
                time.sleep(RETRY_DELAY * attempt * 2)
            elif attempt == RETRY_LIMIT:
                raise RuntimeError(f"HTTP {e.code}: {body[:200]}")
            else:
                time.sleep(RETRY_DELAY * attempt)
        except Exception as e:
            if attempt == RETRY_LIMIT:
                raise RuntimeError(f"Failed after {RETRY_LIMIT} attempts: {e}")
            time.sleep(RETRY_DELAY * attempt)


# ── per-entry worker ──────────────────────────────────────────────────────────

def process_entry(
    row: dict,
    model: str,
    stem_to_path: dict[str, Path],
    out_audio_dir: Path,
) -> dict:
    """
    Translates one CSV row. Returns row with 'Spanish_Generated' (transcript) filled.
    Audio saved to out_audio_dir/<stem>.wav.
    Thread-safe: no shared mutable state.
    """
    stem = row["File"]

    # Resolve input audio file
    eng_path = stem_to_path.get(stem)
    if eng_path is None:
        print(f"\n  [skip] No input audio found for '{stem}'")
        return row

    # Output paths (flat layout under out_audio_dir)
    out_wav  = out_audio_dir / f"{stem}.wav"
    out_txt  = out_audio_dir / f"{stem}.txt"
    out_audio_dir.mkdir(parents=True, exist_ok=True)

    # ── skip if already done ──────────────────────────────────────────────────
    if out_wav.exists() and out_wav.stat().st_size > 0:
        row["Spanish_Generated"] = out_txt.read_text(encoding="utf-8").strip() if out_txt.exists() else ""
        return row

    # Call API
    try:
        transcript, audio_bytes = translate_audio(model, eng_path)
    except Exception as e:
        print(f"\n  [error] {stem}: {e}")
        return row

    if not audio_bytes:
        print(f"\n  [warning] {stem}: API returned no audio bytes.")
        return row

    # Save audio — convert pcm16 → wav via ffmpeg
    if OUTPUT_FORMAT == "pcm16":
        raw_path = out_wav.with_suffix(".raw")
        raw_path.write_bytes(audio_bytes)
        try:
            subprocess.run(
                ["ffmpeg", "-y",
                 "-f", "s16le", "-ar", "24000", "-ac", "1",
                 "-i", str(raw_path), str(out_wav)],
                check=True, capture_output=True,
            )
        finally:
            raw_path.unlink(missing_ok=True)
    else:
        out_wav.write_bytes(audio_bytes)

    # Save transcript alongside audio
    if transcript:
        out_txt.write_text(transcript, encoding="utf-8")
        row["Spanish_Generated"] = transcript

    return row


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="S2S EN→ES via OpenRouter (CSV-driven).")
    parser.add_argument("--csv",        required=True, help="Input CSV with 'File' column")
    parser.add_argument("--input-dir",  required=True, help="Root folder containing English audio files (searched recursively)")
    parser.add_argument("--output-dir", required=True, help="Root folder for Spanish audio outputs and results CSV")
    parser.add_argument("--model",      default="openai/gpt-4o-audio-preview", help="OpenRouter model ID")
    parser.add_argument("--workers",    type=int, default=MAX_WORKERS)
    parser.add_argument("--limit",      type=int, default=0, help="Process only first N rows (0 = all)")
    args = parser.parse_args()

    model         = args.model
    slug          = model_slug(model)
    input_dir     = Path(args.input_dir)
    output_dir    = Path(args.output_dir)
    out_audio_dir = output_dir / f"spanish_audio_{slug}"
    results_csv   = output_dir / f"results_{slug}.csv"

    out_audio_dir.mkdir(parents=True, exist_ok=True)

    print(f"Model      : {model}")
    print(f"CSV        : {args.csv}")
    print(f"Input dir  : {input_dir}")
    print(f"Audio out  : {out_audio_dir}")
    print(f"Workers    : {args.workers}\n")

    if not OPENROUTER_API_KEY:
        print("ERROR: OPENROUTER_API_KEY not set.")
        return

    # ── load CSV ──────────────────────────────────────────────
    rows = load_csv(Path(args.csv))
    fieldnames = list(rows[0].keys()) if rows else []
    if "Spanish_Generated" not in fieldnames:
        fieldnames.append("Spanish_Generated")
    for r in rows:
        r.setdefault("Spanish_Generated", "")

    if args.limit:
        rows = rows[:args.limit]

    # ── index audio input files ───────────────────────────────
    print(f"Indexing audio files under {input_dir} …")
    stem_to_path = build_stem_to_path(input_dir)
    print(f"Indexed {len(stem_to_path):,} audio files\n")

    # ── determine what needs doing ────────────────────────────
    todo, already = [], 0
    for row in rows:
        stem    = row["File"]
        out_wav = out_audio_dir / f"{stem}.wav"
        out_txt = out_audio_dir / f"{stem}.txt"
        if out_wav.exists() and out_wav.stat().st_size > 0:
            row["Spanish_Generated"] = out_txt.read_text(encoding="utf-8").strip() if out_txt.exists() else ""
            already += 1
        else:
            todo.append(row)

    print(f"CSV rows       : {len(rows):,}")
    print(f"Already done   : {already:,}")
    print(f"To translate   : {len(todo):,}\n")

    if not todo:
        print("Nothing to do. Saving results CSV …")
        save_csv(rows, results_csv, fieldnames)
        print(f"Results saved to: {results_csv}")
        return

    # ── parallel translation ──────────────────────────────────
    stem_to_row = {r["File"]: r for r in rows}
    done, errors = 0, 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(process_entry, row, model, stem_to_path, out_audio_dir): row["File"]
            for row in todo
        }
        for fut in tqdm(as_completed(futures), total=len(futures), unit="file"):
            stem = futures[fut]
            try:
                updated = fut.result()
                stem_to_row[stem].update(updated)
                if updated.get("Spanish_Generated"):
                    done += 1
                else:
                    errors += 1
            except Exception as e:
                print(f"\n  [error] {stem}: {e}")
                errors += 1

            if (done + errors) % SAVE_INTERVAL == 0:
                save_csv(list(stem_to_row.values()), results_csv, fieldnames)

    save_csv(list(stem_to_row.values()), results_csv, fieldnames)

    print(f"\n{'='*50}")
    print(f"Translated  : {done:,}")
    print(f"Errors      : {errors:,}")
    print(f"Audio dir   : {out_audio_dir}")
    print(f"Results CSV : {results_csv}")


if __name__ == "__main__":
    main()