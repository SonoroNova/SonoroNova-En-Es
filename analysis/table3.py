#!/usr/bin/env python3
"""Table 3: mean of every metric for the 16 cascades, with its denominator n."""
import pandas as pd

from common import HERE, TTS_ORDER, TTT_ORDER, cascades

METRICS = ["Component_COMETKiwi_Score", "Compounded_COMETKiwi_Score", "BLASER_TTT_Score",
           "BLASER_TTS_Score", "DNSMOS_OVRL", "TTS_WER", "TTS_CER"]
OUT = HERE / "table3_canonical.csv"


def main() -> None:
    rows = []
    for ttt, tts, df in cascades():
        rec = {"ttt": ttt, "tts": tts, "rows": len(df)}
        for m in METRICS:
            s = pd.to_numeric(df[m], errors="coerce")
            rec[m], rec[m + "_n"] = round(float(s.mean()), 4), int(s.notna().sum())
        rows.append(rec)
    out = pd.DataFrame(rows).sort_values(
        ["ttt", "tts"], key=lambda c: c.map({**{v: i for i, v in enumerate(TTT_ORDER)},
                                             **{v: i for i, v in enumerate(TTS_ORDER)}}))
    out.to_csv(OUT, index=False)
    print(out.to_string(index=False))

    # Component metrics are computed before synthesis, so they must not vary across
    # engines within a TTT row (Piper x TowerInstruct is scored on fewer items).
    full = out[~((out.ttt == "TowerInstruct-7B") & (out.tts == "Piper"))]
    for m in ["Component_COMETKiwi_Score", "BLASER_TTT_Score"]:
        print(f"max within-TTT spread of {m}: {full.groupby('ttt')[m].agg(lambda s: s.max() - s.min()).max():.4f}")


if __name__ == "__main__":
    main()
