"""Shared paths, benchmark loading and paired-test helpers for the paper analyses."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

# ---- paths: the only lines that differ between this checkout and the public repo
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                    # repository root
FIGURES = HERE / "figures"                            # Figures 1-3
EVAL_DIR = ROOT / "eval"                              # 16 per-cascade benchmark score files
BASELINES = {                                         # reference systems on the benchmark items
    "gemini": EVAL_DIR / "baselines" / "FINAL_results_gemini_3_1_pro_preview4_eval.csv",
    "gpt4o": EVAL_DIR / "baselines" / "FINAL_results_gpt_4o_audio_preview4_eval.csv",
    **{f"seamless_{m}": EVAL_DIR / "baselines" / f"eval_results_Seamless_output_{m}.csv"
       for m in ("t2st", "s2st")},                    # trimmed: text and speech input
}
POOL_INDEX = HERE / "pool_index.csv.gz"               # source pool with release status
DOWNSTREAM = ROOT / "downstream" / "results" / "mhubert_s2ut"
# ----

TTT_LABEL = {
    "MiLMMT-46-12B-v0.1": "MiLMMT-46-12B", "TowerInstruct-7B-v0.2": "TowerInstruct-7B",
    "towerInstruct-7B": "TowerInstruct-7B", "aya-expanse_8b": "aya-expanse-8B",
    "translategemma_12b": "translategemma-12B",
}
TTT_ORDER = ["MiLMMT-46-12B", "TowerInstruct-7B", "aya-expanse-8B", "translategemma-12B"]
TTS_ORDER = ["Kokoro", "Melo", "Parler", "Piper"]
RECOMMENDED = {(t, s) for t in ("MiLMMT-46-12B", "translategemma-12B") for s in ("Kokoro", "Melo")}
_EVAL_FILE = re.compile(r"eval_results_(\w+?)_output_([\w.\-]+)\.csv$")


def load_manifest(path=None) -> pd.DataFrame:
    """The released manifest (Hugging Face manifest.parquet or manifest.json).

    Most rows of the first release store the Spanish duration and text path as
    spa_audio_duration / spa_text_path; they are folded into the es_* columns.
    """
    if path is None:
        path = next(p for p in (ROOT / "manifest.parquet", ROOT / "manifest.json") if p.exists())
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_json(path, dtype={"id": str, "speaker_id": str})
    for new, old in (("es_audio_duration", "spa_audio_duration"), ("es_text_path", "spa_text_path")):
        if old in df:
            df[new] = df[new].fillna(df[old]) if new in df else df[old]
            df = df.drop(columns=old)
    return df


def cascades():
    """Yield (ttt, tts, scores) for each benchmark score file, in file-name order."""
    for path in sorted(EVAL_DIR.iterdir()):
        m = _EVAL_FILE.match(path.name)
        if m:
            yield TTT_LABEL.get(m[2], m[2]), m[1], pd.read_csv(path)


def cascade_file(ttt: str, tts: str) -> pd.DataFrame:
    """Scores of one cascade, by its display labels."""
    for t, s, df in cascades():
        if (t, s) == (ttt, tts):
            return df
    raise KeyError(f"{ttt} x {tts}")


# ---------------------------------------------------------------- paired tests
# Speaker-clustered: the 1,327 benchmark items come from 100 speakers, so
# resampling and sign flips act on whole speakers, never single utterances.

def paired(ref: pd.DataFrame, sys_: pd.DataFrame, col: str):
    """Join two systems on File. Returns diffs (system - reference), speakers,
    reference mean and system mean over the jointly scored items."""
    j = pd.DataFrame({"utt": ref["File"].astype(str), "a": pd.to_numeric(ref[col], errors="coerce")}).merge(
        pd.DataFrame({"utt": sys_["File"].astype(str), "b": pd.to_numeric(sys_[col], errors="coerce")}),
        on="utt").dropna()
    speakers = j["utt"].str.split("_").str[0].to_numpy()
    return (j["b"] - j["a"]).to_numpy(float), speakers, float(j["a"].mean()), float(j["b"].mean())


def cluster_bootstrap(diffs, speakers, rng, n_boot: int = 10_000) -> tuple[float, float]:
    """95% percentile CI of the mean difference, resampling speakers."""
    uniq = np.unique(speakers)
    by_spk = {s: diffs[speakers == s] for s in uniq}
    means = np.empty(n_boot)
    for b in range(n_boot):
        means[b] = np.concatenate([by_spk[s] for s in rng.choice(uniq, size=len(uniq))]).mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def cluster_permutation_p(diffs, speakers, rng, n_perm: int = 10_000) -> float:
    """Two-sided sign-flip test on per-speaker mean differences."""
    spk_means = np.array([diffs[speakers == s].mean() for s in np.unique(speakers)])
    observed = abs(spk_means.mean())
    hits = sum(abs((spk_means * rng.choice([-1.0, 1.0], size=len(spk_means))).mean()) >= observed
               for _ in range(n_perm))
    return (hits + 1) / (n_perm + 1)


def holm(pvals) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in input order."""
    pvals = list(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for rank, idx in enumerate(np.argsort(pvals)):
        running = max(running, (len(pvals) - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


def compare(ref: pd.DataFrame, sys_: pd.DataFrame, col: str, rng) -> dict:
    """One paired comparison: means, difference, clustered CI and raw p."""
    d, spk, ref_mean, sys_mean = paired(ref, sys_, col)
    lo, hi = cluster_bootstrap(d, spk, rng)
    return dict(n=len(d), n_speakers=len(np.unique(spk)), ref_mean=round(ref_mean, 4),
                cascade_mean=round(sys_mean, 4), delta=round(float(d.mean()), 4),
                ci_lo=round(lo, 4), ci_hi=round(hi, 4), p_raw=cluster_permutation_p(d, spk, rng))


def add_holm_and_verdict(df: pd.DataFrame, family: list[str]) -> pd.DataFrame:
    """Holm within each family; significant only if the CI excludes 0 and p_holm < 0.05."""
    for _, grp in df.groupby(family, sort=False):
        df.loc[grp.index, "p_holm"] = holm(grp["p_raw"])
    sig = ((df.ci_lo > 0) | (df.ci_hi < 0)) & (df.p_holm < 0.05)
    df["verdict"] = np.where(~sig, "indistinguishable",
                             np.where(df.delta > 0, "cascade ahead", "reference ahead"))
    return df
