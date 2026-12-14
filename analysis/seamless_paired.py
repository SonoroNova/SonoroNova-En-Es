#!/usr/bin/env python3
"""Finding 1: each cascade vs SeamlessM4T-v2-large, paired on the benchmark items.

Two Seamless references, both with outputs trimmed to their generated length:
t2st reads the same gold English text as the cascades; s2st reads the English
audio. Holm within each (reference, metric) family of 16 cascades.
"""
import numpy as np
import pandas as pd

from common import BASELINES, HERE, add_holm_and_verdict, cascades, compare

METRICS = [("BLASER_TTS_Score", "BLASER-T2S"), ("DNSMOS_OVRL", "DNSMOS"),
           ("BLASER_TTT_Score", "BLASER-T2T")]


def main() -> None:
    rng = np.random.default_rng(42)
    rows = []
    for ref_name in ("t2st", "s2st"):
        ref = pd.read_csv(BASELINES[f"seamless_{ref_name}"])
        for ttt, tts, cdf in cascades():
            for col, label in METRICS:
                rows.append(dict(reference=ref_name, metric=label, ttt=ttt, tts=tts,
                                 **compare(ref, cdf, col, rng)))
    out = add_holm_and_verdict(pd.DataFrame(rows), ["reference", "metric"])
    out.to_csv(HERE / "seamless_paired.csv", index=False)

    pd.set_option("display.width", 240)
    for (ref_name, label), grp in out.groupby(["reference", "metric"], sort=False):
        v = grp.verdict.value_counts()
        print(f"\n=== Seamless {ref_name} | {label} | ref mean {grp.ref_mean.iloc[0]:.4f} | "
              f"cascade ahead {v.get('cascade ahead', 0)}, tied {v.get('indistinguishable', 0)}, "
              f"Seamless ahead {v.get('reference ahead', 0)} ===")
        print(grp[["ttt", "tts", "n", "cascade_mean", "delta", "ci_lo", "ci_hi",
                   "p_holm", "verdict"]].to_string(index=False))


if __name__ == "__main__":
    main()
