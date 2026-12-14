#!/usr/bin/env python3
"""Finding 4: how much quality is lost through synthesis.

COMETKiwi gap = component (TTT text) - compounded (Whisper transcript of the audio).
BLASER drop T2T -> T2S = synthesis degradation (T2T on TTT text - T2T on ASR text)
                        + encoder-modality gap (T2T on ASR text - T2S on audio).
Reads table3_canonical.csv (run table3.py first) and the per-cascade score files.
"""
import numpy as np
import pandas as pd
from scipy import stats

from common import HERE, RECOMMENDED, cascade_file, cascades


def main() -> None:
    t3 = pd.read_csv(HERE / "table3_canonical.csv")
    t3["gap"] = t3.Component_COMETKiwi_Score - t3.Compounded_COMETKiwi_Score
    rec = t3.apply(lambda r: (r.ttt, r.tts) in RECOMMENDED, axis=1)
    parler = t3.gap[t3.tts == "Parler"]
    print(f"COMETKiwi gap: max {t3.gap[rec].max():.4f} (released), "
          f"{t3.gap[t3.tts == 'Kokoro'].max():.4f} (Kokoro), "
          f"Parler {parler.min():.3f}-{parler.max():.3f}")
    print(f"r(gap, WER) = {stats.pearsonr(t3.gap, t3.TTS_WER).statistic:.3f}, "
          f"r(gap, CER) = {stats.pearsonr(t3.gap, t3.TTS_CER).statistic:.3f}")

    # Top-1 swap under the compounded metric, with a bootstrap CI over items.
    col = "Compounded_COMETKiwi_Score"
    a, b = cascade_file("translategemma-12B", "Kokoro"), cascade_file("MiLMMT-46-12B", "Kokoro")
    j = pd.DataFrame({"File": a.File, "tg": pd.to_numeric(a[col], errors="coerce")}).merge(
        pd.DataFrame({"File": b.File, "mi": pd.to_numeric(b[col], errors="coerce")}), on="File").dropna()
    d = (j.tg - j.mi).to_numpy(float)
    idx = np.random.default_rng(42).integers(0, len(d), size=(10_000, len(d)))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    print(f"translategemma x Kokoro {j.tg.mean():.4f} vs MiLMMT x Kokoro {j.mi.mean():.4f}: "
          f"diff {d.mean():+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}] (n={len(d)})")

    rows = []
    for ttt, tts, df in cascades():
        m = df[["BLASER_TTT_Score", "BLASER_T2T_ASR_Score", "BLASER_TTS_Score"]].apply(
            pd.to_numeric, errors="coerce").mean()
        rows.append(dict(ttt=ttt, tts=tts,
                         synthesis=m.BLASER_TTT_Score - m.BLASER_T2T_ASR_Score,
                         modality=m.BLASER_T2T_ASR_Score - m.BLASER_TTS_Score))
    split = pd.DataFrame(rows)
    print(f"BLASER synthesis degradation {split.synthesis.min():.3f}-{split.synthesis.max():.3f}, "
          f"encoder-modality gap {split.modality.min():.3f}-{split.modality.max():.3f}")
    print(split.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
