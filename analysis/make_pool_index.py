#!/usr/bin/env python3
"""Build pool_index.csv.gz, the compact input of release_stats.py.

One row per utterance of the filtered HiFiTTS-2 pool: id, speaker, English
duration, and status (released; tier4, removed below a hard floor; untiered,
never scored). Reads the pipeline's master index and tiering logs, which are
too large for this repository, and the released manifest.

Usage: python make_pool_index.py MASTER_INDEX.json TIER_LOG_DIR MANIFEST
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

from common import POOL_INDEX, load_manifest


def main() -> None:
    master, logs, manifest = map(Path, sys.argv[1:4])
    pool = pd.DataFrame(json.loads(master.read_text()))[["id", "speaker_id", "duration_sec"]].astype(
        {"id": str, "speaker_id": str})
    tiered = sum(int(m[1].replace(",", ""))
                 for f in logs.rglob("*_tier_summary.txt")
                 if (m := re.search(r"Total utterances:\s*([\d,]+)", f.read_text(errors="replace"))))
    tier4 = {m[1] for f in logs.rglob("*tier4_paths.txt")
             for line in f.read_text(errors="replace").splitlines()
             if (m := re.search(r"(\d+_\d+)", line))}
    released = set(load_manifest(manifest).id.astype(str))

    pool["status"] = "untiered"
    pool.loc[pool.id.isin(released), "status"] = "released"
    pool.loc[pool.id.isin(tier4), "status"] = "tier4"
    counts = pool.status.value_counts()
    assert counts["released"] == len(released) and counts["tier4"] == len(tier4)
    assert counts["released"] + counts["tier4"] == tiered
    pool.to_csv(POOL_INDEX, index=False)
    print(counts.to_string())


if __name__ == "__main__":
    main()
