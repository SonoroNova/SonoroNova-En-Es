#!/usr/bin/env python3
"""
gemini_inf.py
=============
Text-to-Text (TTT) translation EN→ES via OpenRouter API.

Key behaviour
-------------
  - Reads a CSV (--csv) to determine WHICH files to process.
    The CSV must have a 'File' column with stems like '2843_0067'.
  - Looks up each file's .txt from --input-dir (structure: <spk_id>/<stem>.txt).
  - Skips files whose output .txt already exists and is non-empty in --output-dir.
  - On completion writes a results CSV (same schema as input CSV but with
    Spanish_Generated filled in) to --output-dir/results_<slug>.csv.

Usage
-----
  export OPENROUTER_API_KEY="sk-or-..."

  python gemini_inf.py \\
      --csv        /path/to/kokoro_100_utterances.csv \\
      --input-dir  /path/to/english_txt_folder \\
      --output-dir /path/to/output_folder \\
      --model      "google/gemini-2.5-pro-preview" \\
      --workers    4
"""

import argparse, csv, json, os, re, time, urllib.request, urllib.error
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

TEMPERATURE            = 0.1
MAX_TOKENS             = 2048
REQUEST_TIMEOUT        = 60
RETRY_LIMIT            = 3
RETRY_DELAY            = 2.0
MAX_WORKERS            = 4
SAVE_INTERVAL          = 25

MAX_CHARS_PER_CHUNK    = 1200
MAX_PARAGRAPHS_PER_CHUNK = 4
CONTEXT_SENTENCES      = 2
# ════════════════════════════════════════════════════════════

SYSTEM_PROMPT = (
    "You are a professional Spanish translator working on 19th-century "
    "literary audiobook text. "
    "Rules: "
    "Translate ONLY the [TEXT TO TRANSLATE] section. "
    "Maintain formal literary Spanish throughout. Use 'usted' for formal address. "
    "Preserve the tone, style, and register of the source. "
    "Do NOT translate or alter the [PREVIOUS CONTEXT] section — it is for reference only. "
    "Output ONLY the Spanish translation of [TEXT TO TRANSLATE]. "
    "No labels, no explanations, no commentary."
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


# ── file lookup: find stem.txt anywhere under input_dir ──────────────────────

def build_stem_to_path(input_dir: Path, ext: str = ".txt") -> dict[str, Path]:
    """Walk input_dir and map stem → absolute path for every matching file."""
    mapping: dict[str, Path] = {}
    for p in input_dir.rglob(f"*{ext}"):
        mapping[p.stem] = p
    return mapping


# ── chunking ─────────────────────────────────────────────────────────────────

def split_sentences(text: str) -> list[str]:
    parts = re.split(r'(?<=[.!?¡¿])\s+', text)
    return [p.strip() for p in parts if p.strip()]


def group_units(units: list[str], max_chars: int, sep: str = " ") -> list[str]:
    chunks, current = [], ""
    for unit in units:
        candidate = (current + sep + unit).strip() if current else unit
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = "" if len(unit) > max_chars else unit
            if len(unit) > max_chars:
                chunks.append(unit)
    if current:
        chunks.append(current)
    return chunks


def chunk_text(text: str) -> list[str]:
    if len(text) <= MAX_CHARS_PER_CHUNK:
        return [text.strip()]
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
    final_chunks: list[str] = []
    i = 0
    while i < len(paragraphs):
        group = paragraphs[i: i + MAX_PARAGRAPHS_PER_CHUNK]
        group_text = "\n\n".join(group)
        if len(group_text) <= MAX_CHARS_PER_CHUNK:
            final_chunks.append(group_text)
        else:
            for para in group:
                if len(para) <= MAX_CHARS_PER_CHUNK:
                    final_chunks.append(para)
                else:
                    sents = split_sentences(para)
                    if len(sents) <= 1:
                        final_chunks.append(para)
                    else:
                        final_chunks.extend(group_units(sents, MAX_CHARS_PER_CHUNK))
        i += MAX_PARAGRAPHS_PER_CHUNK
    return final_chunks


def get_context_tail(translated_so_far: list[str]) -> str:
    if not translated_so_far:
        return ""
    sents = re.split(r'(?<=[.!?¡¿])\s+', translated_so_far[-1])
    return " ".join(sents[-CONTEXT_SENTENCES:]).strip()


def build_prompt(chunk: str, context: str) -> str:
    ctx_block = (
        f"[PREVIOUS CONTEXT (reference only — do not translate)]\n{context}\n\n"
        if context else ""
    )
    return f"{ctx_block}[TEXT TO TRANSLATE]\n{chunk}"


# ── OpenRouter API call ───────────────────────────────────────────────────────

def call_openrouter(model: str, prompt: str) -> str:
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY not set.")

    payload = json.dumps({
        "model": model,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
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
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
        data = json.loads(resp.read())
    return data["choices"][0]["message"]["content"].strip()


def translate_text(model: str, text: str) -> str:
    chunks, translated = chunk_text(text), []
    for chunk in chunks:
        context = get_context_tail(translated)
        prompt  = build_prompt(chunk, context)
        for attempt in range(1, RETRY_LIMIT + 1):
            try:
                translated.append(call_openrouter(model, prompt))
                break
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
    return "\n\n".join(translated)


# ── per-entry worker ──────────────────────────────────────────────────────────

def process_entry(
    row: dict,
    model: str,
    stem_to_path: dict[str, Path],
    out_txt_dir: Path,
) -> dict:
    """
    Translates one CSV row. Returns the row dict with 'Spanish_Generated' filled.
    Thread-safe: no shared mutable state.
    """
    stem = row["File"]

    # Resolve input text file
    eng_path = stem_to_path.get(stem)
    if eng_path is None:
        print(f"\n  [skip] No input text found for '{stem}'")
        return row

    # Output file: flat in out_txt_dir (or keep spk_id subdir if preferred)
    # Using flat layout since we're working from CSV, not directory crawl
    out_path = out_txt_dir / f"{stem}.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ── skip if already done ──────────────────────────────────────────────────
    if out_path.exists() and out_path.stat().st_size > 0:
        row["Spanish_Generated"] = out_path.read_text(encoding="utf-8").strip()
        return row

    # Read English source
    try:
        en_text = eng_path.read_text(encoding="utf-8").strip()
    except Exception as e:
        print(f"\n  [skip] Cannot read {eng_path}: {e}")
        return row

    if not en_text:
        return row

    # Translate
    try:
        es_text = translate_text(model, en_text)
    except Exception as e:
        print(f"\n  [error] {stem}: {e}")
        return row

    out_path.write_text(es_text, encoding="utf-8")
    row["Spanish_Generated"] = es_text
    return row


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="TTT EN→ES via OpenRouter (CSV-driven).")
    parser.add_argument("--csv",        required=True,  help="Input CSV with 'File' column (e.g. kokoro_100_utterances.csv)")
    parser.add_argument("--input-dir",  required=True,  help="Root folder containing English .txt files (searched recursively)")
    parser.add_argument("--output-dir", required=True,  help="Root folder for Spanish .txt outputs and results CSV")
    parser.add_argument("--model",      default="google/gemini-3.1-pro-preview", help="OpenRouter model ID")
    parser.add_argument("--workers",    type=int, default=MAX_WORKERS)
    parser.add_argument("--limit",      type=int, default=0, help="Process only first N rows (0 = all)")
    args = parser.parse_args()

    model       = args.model
    slug        = model_slug(model)
    input_dir   = Path(args.input_dir)
    output_dir  = Path(args.output_dir)
    out_txt_dir = output_dir / f"spanish_txt_{slug}"
    results_csv = output_dir / f"results_{slug}.csv"

    out_txt_dir.mkdir(parents=True, exist_ok=True)

    print(f"Model      : {model}")
    print(f"CSV        : {args.csv}")
    print(f"Input dir  : {input_dir}")
    print(f"Output dir : {out_txt_dir}")
    print(f"Workers    : {args.workers}\n")

    if not OPENROUTER_API_KEY:
        print("ERROR: OPENROUTER_API_KEY not set.")
        return

    # ── load CSV rows ─────────────────────────────────────────
    rows = load_csv(Path(args.csv))
    fieldnames = list(rows[0].keys()) if rows else []
    if "Spanish_Generated" not in fieldnames:
        fieldnames.append("Spanish_Generated")
    for r in rows:
        r.setdefault("Spanish_Generated", "")

    if args.limit:
        rows = rows[:args.limit]

    # ── index input files ─────────────────────────────────────
    print(f"Indexing text files under {input_dir} …")
    stem_to_path = build_stem_to_path(input_dir, ext=".txt")
    print(f"Indexed {len(stem_to_path):,} .txt files\n")

    # ── determine what needs doing ────────────────────────────
    todo, already = [], 0
    for row in rows:
        stem = row["File"]
        out_path = out_txt_dir / f"{stem}.txt"
        if out_path.exists() and out_path.stat().st_size > 0:
            row["Spanish_Generated"] = out_path.read_text(encoding="utf-8").strip()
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
            executor.submit(process_entry, row, model, stem_to_path, out_txt_dir): row["File"]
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
    print(f"Results CSV : {results_csv}")


if __name__ == "__main__":
    main()