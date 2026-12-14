#!/usr/bin/env python3
"""Finding 2 (Table 4): variance decomposition of each metric over the 4x4 design.

    y ~ TTT * TTS + (1 | speaker) + (1 | utterance within speaker)

Every benchmark item is scored under all 16 cascades, hence the nested
utterance term. Fixed-effect shares are the variance of each term's fitted
contribution under sum-to-zero coding (orthogonal in this balanced design, so
the shares add); random-effect and residual shares are the variance components.
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from common import HERE, cascades

warnings.filterwarnings("ignore")
METRICS = ["BLASER_TTS_Score", "DNSMOS_OVRL", "TTS_WER", "TTS_CER", "Compounded_COMETKiwi_Score"]


def load_long() -> pd.DataFrame:
    frames = [pd.DataFrame({"utt": df["File"].astype(str), "TTT": ttt, "TTS": tts,
                            **{m: pd.to_numeric(df[m], errors="coerce") for m in METRICS}})
              for ttt, tts, df in cascades()]
    d = pd.concat(frames, ignore_index=True)
    d["speaker"] = d["utt"].str.split("_").str[0]
    return d


def fit(d: pd.DataFrame, metric: str) -> dict:
    sub = d[["TTT", "TTS", "speaker", "utt", metric]].dropna().rename(columns={metric: "y"})
    res = smf.mixedlm("y ~ C(TTT, Sum) * C(TTS, Sum)", data=sub, groups=sub["speaker"],
                      re_formula="1", vc_formula={"utt": "0 + C(utt)"}
                      ).fit(reml=True, method="lbfgs", maxiter=200)
    X, names, beta = res.model.exog, list(res.model.exog_names), res.fe_params.values

    def fixed(keep):
        cols = [i for i, n in enumerate(names) if keep(n)]
        return float(np.var(X[:, cols] @ beta[cols])) if cols else 0.0

    v = {"TTT": fixed(lambda n: "TTT" in n and "TTS" not in n),
         "TTS": fixed(lambda n: "TTS" in n and "TTT" not in n),
         "interaction": fixed(lambda n: "TTT" in n and "TTS" in n),
         "speaker": float(res.cov_re.iloc[0, 0]),
         "utterance": float(res.vcomp[0]),
         "residual": float(res.scale)}
    total = sum(v.values())
    rec = {"metric": metric, "n": len(sub), "converged": bool(res.converged),
           **{f"pct_{k}": round(100 * x / total, 2) for k, x in v.items()}}
    rec["ratio_TTS_over_TTT"] = round(rec["pct_TTS"] / rec["pct_TTT"], 1)
    return rec


def main() -> None:
    d = load_long()
    out = pd.DataFrame([fit(d, m) for m in METRICS])
    out.to_csv(HERE / "mixed_effects_variance.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
