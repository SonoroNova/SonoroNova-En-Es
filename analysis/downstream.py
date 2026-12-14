#!/usr/bin/env python3
"""Finding 5, Tables 5-6 and Appendix A: downstream S2S scores and paired contrasts.

Reads each run's predictions.tsv (reference, speech cluster, Whisper transcript
of the generated speech, first-pass text) and recomputes per run: lowercase and
mixed-case ASR-BLEU, ASR-chrF++ and lowercase first-pass BLEU (sacreBLEU 2.6.0).
Contrasts use the experiment's paired cluster bootstrap: seed 42, 1,000
resamples of whole Europarl-ST speeches or FLEURS sentences.

Usage: python downstream.py [results/mhubert_s2ut dir]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sacrebleu.metrics import BLEU, CHRF

from common import DOWNSTREAM, HERE

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else DOWNSTREAM
ARMS = {   # arm: (paper label, run directory)
    "scale-100h": ("SN 100h", "final_protocol/eval/61-62-63_synthetic"),
    "scale-full": ("SN full", "final_protocol/eval/61-62-63_synthetic"),
    "real100": ("SM 100h", "speechmatrix_followup_v1/eval"),
    "real100-plus-full": ("SM 100h + SN full", "speechmatrix_followup_v1/eval"),
    "real50-plus-sono50": ("SM 50h + SN 50h", "speechmatrix_followup_v1/eval"),
}
CONTRASTS = [   # (label, from arm, to arm)
    ("full pool vs 100h subset", "scale-100h", "scale-full"),
    ("add SN full to SM 100h", "real100", "real100-plus-full"),
    ("replace half of SM 100h with SN", "real100", "real50-plus-sono50"),
    ("SM 100h vs SN 100h (descriptive)", "scale-100h", "real100"),
]
SEEDS = (61, 62, 63)
TESTS = ("europarl", "fleurs")
BLEU_LC, BLEU_MC, CHRF_PP = BLEU(lowercase=True), BLEU(), CHRF(word_order=2)
KEY = ["audio", "reference", "speech_id"]


def predictions(arm, seed, test):
    path = ROOT / ARMS[arm][1] / f"seed{seed}" / arm / test / "predictions.tsv"
    return pd.read_csv(path if path.exists() else path.with_suffix(".tsv.gz"), sep="\t", keep_default_na=False)


def run_scores(df):
    refs = [df.reference.tolist()]
    hyp, p1 = df.asr_hypothesis.tolist(), df.pass1_hypothesis.tolist()
    return {"asr_bleu_lc": BLEU_LC.corpus_score(hyp, refs).score,
            "asr_bleu": BLEU_MC.corpus_score(hyp, refs).score,
            "asr_chrf2": CHRF_PP.corpus_score(hyp, refs).score,
            "pass1_bleu_lc": BLEU_LC.corpus_score(p1, refs).score, "n": len(df)}


def paired_bootstrap(a, b, n_boot=1000, seed=42):
    """BLEU(b) - BLEU(a) with a 95% CI from resampling whole clusters."""
    rng = np.random.default_rng(seed)
    members = {}
    for i, g in enumerate(a.speech_id.astype(str)):
        members.setdefault(g, []).append(i)
    clusters = list(members.values())
    refs = [a.reference.tolist()]
    sa, sb = (np.asarray(BLEU_LC._extract_corpus_statistics(d.asr_hypothesis.tolist(), refs), dtype=np.int64)
              for d in (a, b))

    def score(stats, rows=slice(None)):
        return BLEU_LC._compute_score_from_stats(stats[rows].sum(axis=0).tolist()).score

    deltas = []
    for _ in range(n_boot):
        rows = [i for c in rng.integers(0, len(clusters), size=len(clusters)) for i in clusters[c]]
        deltas.append(score(sb, rows) - score(sa, rows))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"bleu_a": score(sa), "bleu_b": score(sb), "delta": score(sb) - score(sa),
            "ci_lo": lo, "ci_hi": hi, "clusters": len(clusters)}


def main() -> None:
    preds = {(arm, s, t): predictions(arm, s, t) for arm in ARMS for s in SEEDS for t in TESTS}

    scores = pd.DataFrame([{"arm": arm, "seed": s, "test": t, **run_scores(df)}
                           for (arm, s, t), df in preds.items()])
    scores.round(4).to_csv(HERE / "downstream_scores.csv", index=False)

    rows = []
    for label, a, b in CONTRASTS:
        for t in TESTS:
            for s in SEEDS:
                da, db = preds[a, s, t], preds[b, s, t]
                if not da[KEY].equals(db[KEY]):
                    raise ValueError(f"test rows differ: {a} vs {b}, seed {s}, {t}")
                rows.append({"contrast": label, "test": t, "seed": s, **paired_bootstrap(da, db)})
    contrasts = pd.DataFrame(rows)
    contrasts.round(6).to_csv(HERE / "downstream_contrasts.csv", index=False)

    pd.set_option("display.width", 200)
    table = scores.groupby(["arm", "test"], sort=False).agg(["mean", "std"]).drop(columns=["seed", "n"])
    table.index = table.index.set_levels([ARMS[a][0] for a in table.index.levels[0]], level=0)
    print("Tables 5-6 (mean, SD over seeds)\n" + table.round(2).to_string())
    summary = contrasts.groupby(["contrast", "test"], sort=False).agg(
        mean=("delta", "mean"), sd=("delta", "std"),
        all_ci_above_0=("ci_lo", lambda x: bool((x > 0).all())))
    print("\nContrasts (lowercase ASR-BLEU)\n" + summary.round(2).to_string())


if __name__ == "__main__":
    main()
