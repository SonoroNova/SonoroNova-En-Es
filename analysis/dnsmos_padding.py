#!/usr/bin/env python3
"""Padding exposure of the released DNSMOS scores, per TTS engine (Section 5, Inputs).

The scorer (translation_data/validate_pipeline.py) averages DNSMOS over
non-overlapping 9.01 s windows and zero-pads the last one, so part of each
scored signal is silence. This measures that share from the clip durations.

Usage: python dnsmos_padding.py [path/to/manifest.parquet|manifest.json]
"""
import sys

import numpy as np
import pandas as pd

from common import HERE, load_manifest

WINDOW_S = 144160 / 16000   # 9.01 s


def main() -> None:
    rel = load_manifest(sys.argv[1] if len(sys.argv) > 1 else None)
    dur = rel.es_audio_duration
    rel = rel[dur > 0].assign(engine=rel.tts_model.str.split(" ").str[0])
    scored = np.ceil(rel.es_audio_duration / WINDOW_S) * WINDOW_S
    rel = rel.assign(pad_pct=100 * (scored - rel.es_audio_duration) / scored,
                     under_one_window=rel.es_audio_duration < WINDOW_S)
    out = rel.groupby("engine").agg(n=("id", "size"), mean_duration_s=("es_audio_duration", "mean"),
                                    mean_padding_pct=("pad_pct", "mean"),
                                    pct_under_one_window=("under_one_window", "mean"))
    out["pct_under_one_window"] *= 100
    out = out.round(2)
    out.to_csv(HERE / "dnsmos_padding.csv")
    print(out.to_string())


if __name__ == "__main__":
    main()
