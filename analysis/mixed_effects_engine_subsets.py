#!/usr/bin/env python3
"""Appendix B: the Finding 2 model refitted on engine subsets."""
import pandas as pd

from common import HERE
from mixed_effects import METRICS, fit, load_long

SUBSETS = {"all": ["Kokoro", "Melo", "Parler", "Piper"], "no_Parler": ["Kokoro", "Melo", "Piper"],
           "no_Piper": ["Kokoro", "Melo", "Parler"], "released": ["Kokoro", "Melo"]}


def main() -> None:
    d = load_long()
    rows = []
    for name, engines in SUBSETS.items():
        for m in METRICS:
            rec = fit(d[d.TTS.isin(engines)], m)
            rec["ratio_TTS_over_TTT"] = round(rec["pct_TTS"] / rec["pct_TTT"], 2)
            rows.append({"subset": name, **rec})
            print(name, m, rec, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "mixed_effects_engine_subsets.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
