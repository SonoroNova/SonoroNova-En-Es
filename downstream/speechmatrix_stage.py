"""Stage date-disjoint SpeechMatrix clips. Does not transcribe, train or score."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
from datetime import date
import gzip
import hashlib
import heapq
from io import BytesIO
import json
from pathlib import Path
import re
import struct
import threading
import time
import zlib

import numpy as np
import requests
from requests.adapters import HTTPAdapter
import soundfile as sf
from urllib3.util.retry import Retry

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "speechmatrix_followup_v1"
BASE = "https://dl.fbaipublicfiles.com/speech_matrix/"
INDEX = ("aligned_speech/en-es.tsv.gz", 41714832, '"69531336c276a6b516cd464283e3b664-5"')
ARCHIVES = {
    "en": ("audios/en_aud.zip", 667546901491, '"133a39c0ef92117ea1ea585f253d0141-9948"'),
    "es": ("audios/es_aud.zip", 501417982597, '"c615e7e33b879dfa1bdba2f528d45ce7-7472"'),
}
MEMBER = re.compile(r"(?P<session>\d{8}-[\w.-]+)_(?P<lang>en|es)_(?P<start>\d+)_(?P<end>\d+)\.ogg")
HEADER = struct.Struct("<4s5H3I2H")
LOOKBEHIND = 256
MAX_CLIP_BYTES = 2 * 1024 * 1024
MIN_DATE = date(2013, 1, 1)
HOUR_BUDGET = 105  # Audio staging surplus for later, documented text/CTC exclusions.


class Excluded(ValueError):
    """An individual pair fails data eligibility, not a transport failure."""


@dataclass(frozen=True, order=True)
class Pair:
    negative_score: float
    en: tuple[int, int]
    es: tuple[int, int]

    @property
    def id(self):
        return f"sm-en-es-{self.en[0]}-{self.es[0]}"


class RangeClient:
    def __init__(self):
        self.local = threading.local()
        self.lock = threading.Lock()
        self.requests = 0
        self.bytes = 0

    def get(self, resource, start, end):
        name, size, etag = resource
        if not 0 <= start <= end < size:
            raise ValueError(f"Invalid bounds for {name}: {start}-{end}/{size}")
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
            self.local.session.mount("https://", HTTPAdapter(max_retries=Retry(
                total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504),
                respect_retry_after_header=True,
            )))
        headers = {"Range": f"bytes={start}-{end}", "If-Match": etag, "Accept-Encoding": "identity"}
        nbytes = end - start + 1
        with self.local.session.get(BASE + name, headers=headers, stream=True, timeout=(10, 30)) as response:
            response.raise_for_status()
            if (response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"
                    or response.headers.get("ETag") != etag or response.headers.get("Content-Length") != str(nbytes)
                    or response.headers.get("Content-Encoding", "identity") != "identity"):
                raise RuntimeError(f"Unexpected byte-range response for {name}: {response.status_code}")
            with self.lock:
                self.requests += 1
            payload = response.raw.read(nbytes + 1)
            with self.lock:
                self.bytes += len(payload)
            if len(payload) != nbytes:
                raise RuntimeError(f"Range length mismatch for {name}")
            return payload


def locator(value, lang):
    name, offset, length = value.split(":")
    offset, length = int(offset), int(length)
    if (name != f"{lang}_aud.zip" or offset < HEADER.size or not 0 < length <= MAX_CLIP_BYTES
            or offset + length > ARCHIVES[lang][1]):
        raise ValueError(f"Invalid alignment locator: {value}")
    return offset, length


def ranked_pairs(index, limit):
    with gzip.open(index, "rt", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != ["score", "en_audio", "es_audio"]:
            raise ValueError(f"Unexpected columns: {reader.fieldnames}")

        def rows():
            for row in reader:
                score = float(row["score"])
                if not np.isfinite(score):
                    raise ValueError("Non-finite mining score")
                yield Pair(-score, locator(row["en_audio"], "en"), locator(row["es_audio"], "es"))

        return heapq.nsmallest(limit, rows())


def member(blob, prefix_len, payload_len, lang):
    # A real local header must end exactly at the published payload offset.
    for start in range(prefix_len - HEADER.size, -1, -1):
        if blob[start:start + 4] != b"PK\x03\x04":
            continue
        _, _, flags, method, _, _, crc, compressed, size, name_len, extra_len = HEADER.unpack_from(blob, start)
        name_start = start + HEADER.size
        if name_start + name_len + extra_len != prefix_len:
            continue
        if flags & 9 or method != 0 or compressed != payload_len or size != payload_len:
            raise RuntimeError("Unexpected ZIP storage method, flags or size")
        name = blob[name_start:name_start + name_len].decode("utf-8")
        match = MEMBER.fullmatch(name)
        if not match or match["lang"] != lang:
            raise Excluded("unrecognized_member_name")
        raw = blob[prefix_len:]
        if len(raw) != payload_len or raw[:4] != b"OggS" or zlib.crc32(raw) != crc:
            raise RuntimeError(f"ZIP member payload did not match its CRC: {name}")
        try:
            day = date.fromisoformat(f"{name[:4]}-{name[4:6]}-{name[6:8]}")
        except ValueError as error:
            raise Excluded("invalid_session_date") from error
        begin, end = int(match["start"]), int(match["end"])
        if day < MIN_DATE:
            raise Excluded("before_2013")
        try:
            wave, rate = sf.read(BytesIO(raw), dtype="float32", always_2d=True)
        except (RuntimeError, OSError) as error:
            raise Excluded("decode_error") from error
        duration = len(wave) / rate
        if not 3 <= duration <= 20:
            raise Excluded("decoded_duration")
        if end <= begin or abs(duration - (end - begin) / 1000) > 0.2:
            raise Excluded("member_duration_mismatch")
        if not np.isfinite(wave).all():
            raise Excluded("nonfinite_audio")
        return raw, {"name": name, "session": match["session"], "date": day.isoformat(),
                     "begin_ms": begin, "end_ms": end, "seconds": duration,
                     "sha256": hashlib.sha256(raw).hexdigest(),
                     "pcm_sha256": hashlib.sha256(wave.tobytes()).hexdigest()}
    raise RuntimeError(f"No matching ZIP local header within {prefix_len} bytes of payload")


def fetch_pair(client, pair, held_dates):
    clips = {}
    try:
        for lang in ("en", "es"):
            offset, length = getattr(pair, lang)
            start = max(0, offset - LOOKBEHIND)
            blob = client.get(ARCHIVES[lang], start, offset + length - 1)
            clip, fields = member(blob, offset - start, length, lang)
            if fields["date"].replace("-", "") in held_dates:
                raise Excluded("heldout_session_date")
            clips[lang] = clip, fields
    except Excluded as error:
        return str(error), {}
    return "eligible", clips


class Selected:
    def __init__(self):
        self.spans = defaultdict(list)
        self.pcm = set()

    def add(self, fields):
        insertions = []
        for lang in ("en", "es"):
            clip = fields[lang]
            spans = self.spans[lang, clip["session"]]
            start, end = clip["begin_ms"], clip["end_ms"]
            key = lang, clip["pcm_sha256"]
            i = bisect_left(spans, (start, end))
            if key in self.pcm or (i and spans[i - 1][1] > start) or (i < len(spans) and spans[i][0] < end):
                return False
            insertions.append((spans, i, start, end, key))
        for spans, i, start, end, key in insertions:
            spans.insert(i, (start, end))
            self.pcm.add(key)
        return True


def atomic(path, content):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(content)
    temp.replace(path)


def stage(args):
    client = RangeClient()
    data = args.out.resolve()
    data.mkdir(parents=True, exist_ok=True)
    held_paths = [HERE / "data" / f"epst_en_es_{split}.tsv" for split in ("dev", "test")]
    held_dates = set()
    for path in held_paths:
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                match = re.fullmatch(r"en\.(\d{8})\..+", row["speech_id"])
                if not match:
                    raise ValueError(f"Cannot parse held-out speech ID in {path}: {row['speech_id']}")
                held_dates.add(match[1])
    index = data / "en-es.tsv.gz"
    # Fetch the 42 MB metadata only, in bounded 8 MiB ranges.
    t0 = time.monotonic()
    if not index.exists():
        blocks = [client.get(INDEX, start, min(start + 2**23, INDEX[1]) - 1)
                  for start in range(0, INDEX[1], 2**23)]
        atomic(index, b"".join(blocks))
    plan = {"index_sha256": hashlib.file_digest(index.open("rb"), "sha256").hexdigest()
            if hasattr(hashlib, "file_digest") else hashlib.sha256(index.read_bytes()).hexdigest(),
            "index": INDEX, "archives": ARCHIVES, "limit": args.candidates,
            "probe": args.probe, "hours": HOUR_BUDGET,
            "stage_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "held_dates": sorted(held_dates)}
    plan_file = data / "stage_protocol.json"
    payload = json.dumps(plan, sort_keys=True, indent=2).encode() + b"\n"
    if plan_file.exists() and plan_file.read_bytes() != payload:
        raise ValueError("Staging design changed; use a fresh output directory")
    atomic(plan_file, payload)
    pairs = ranked_pairs(index, args.candidates)
    print(f"Ranked {len(pairs):,} candidate pairs; starting bounded range requests.", flush=True)
    selected = Selected()
    counts = Counter()
    seconds = Counter()
    journal = data / "stage_rows.jsonl"
    done = 0
    if journal.exists():
        with journal.open() as handle:
            for line in handle:
                entry = json.loads(line)
                if entry["id"] != pairs[done].id:
                    raise ValueError("Staging journal does not align with candidate order")
                done += 1
                counts[entry["status"]] += 1
                if entry["status"] == "selected":
                    if not selected.add(entry["clips"]):
                        raise ValueError("Staging journal contains overlapping selections")
                    for lang, fields in entry["clips"].items():
                        seconds[lang] += fields["seconds"]
    for lang in ("en", "es"):
        (data / lang).mkdir(exist_ok=True)

    def complete():
        return (args.probe and done >= args.probe) or (not args.probe and seconds["en"] >= HOUR_BUDGET * 3600)

    def fetch(pair):
        return fetch_pair(client, pair, held_dates)

    with ThreadPoolExecutor(max_workers=args.workers) as executor, journal.open("a", buffering=1) as log:
        while done < len(pairs) and not complete():
            batch = pairs[done:done + args.workers * 2]
            for pair, (status, clips) in zip(batch, executor.map(fetch, batch)):
                entry = {"id": pair.id, "score": -pair.negative_score, "status": status}
                if status == "eligible":
                    fields = {lang: meta for lang, (_, meta) in clips.items()}
                    if selected.add(fields):
                        entry.update(status="selected", clips=fields)
                        for lang, (raw, meta) in clips.items():
                            atomic(data / lang / f"{pair.id}.ogg", raw)
                            seconds[lang] += meta["seconds"]
                    else:
                        entry["status"] = "duplicate_or_overlapping_span"
                log.write(json.dumps(entry) + "\n")
                counts[entry["status"]] += 1
                done += 1
                if done % 256 == 0 or complete():
                    print(f"checked={done:,} selected={counts['selected']:,} source_h={seconds['en']/3600:.2f}", flush=True)
                if complete():
                    break
    report = {"complete": bool(complete()), "probe": bool(args.probe), "checked": done,
              "counts": dict(counts), "hours": {lang: seconds[lang] / 3600 for lang in ARCHIVES},
              "responses_this_run": client.requests, "bytes_this_run": client.bytes,
              "wall_seconds_this_run": round(time.monotonic() - t0, 2)}
    atomic(data / "stage_summary.json", (json.dumps(report, indent=2) + "\n").encode())
    print(json.dumps(report, indent=2), flush=True)
    if not complete() or not counts["selected"]:
        raise RuntimeError("Did not reach the staging target with usable clips")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA)
    parser.add_argument("--probe", type=int, default=0)
    parser.add_argument("--candidates", type=int, default=100000)
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 17))
    args = parser.parse_args()
    if not 0 <= args.probe <= args.candidates or args.candidates <= 0:
        parser.error("Require 0 <= probe <= candidates and a positive candidate limit")
    # Prevent two writers from mixing journal entries in the same directory.
    import fcntl

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".stage.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage(args)


if __name__ == "__main__":
    main()