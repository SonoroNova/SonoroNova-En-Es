"""
Metrics and result persistence.

Scoring conventions, stated explicitly because they are easy to get wrong:

  * The REFERENCE is always the human translation shipped with the external
    test set (Europarl-ST / FLEURS). It is never model output.
  * For the S2UT model the HYPOTHESIS is an ASR transcript of the model's
    generated Spanish audio. ASR is a readout device, not a reference.
  * For the Seamless S2T model the hypothesis is the model's text output
    directly, so no ASR step is involved.
  * Use the same ASR model for every arm. This fixes the readout, but ASR
    errors can still depend on each arm's output and need not cancel.

Absolute scores will be depressed by domain mismatch (audiobook training,
parliamentary or Wikipedia test). The result of this study is the *slope*
across arms, not any single value.
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Sequence

import sacrebleu

from config import RESULTS_DIR


# --------------------------------------------------------------------------
# Core text metrics
# --------------------------------------------------------------------------
def corpus_scores(hypotheses: Sequence[str], references: Sequence[str]) -> dict:
    """BLEU and chrF++ over a corpus.

    Uses sacrebleu with default tokenisation (13a) so numbers are comparable
    with published work. chrF++ is reported alongside because it is far less
    sensitive to tokenisation and to ASR-induced word-boundary noise, which
    matters when the hypothesis came through an ASR step.
    """
    if len(hypotheses) != len(references):
        raise ValueError(
            f"hypothesis/reference count mismatch: {len(hypotheses)} vs {len(references)}"
        )
    if not hypotheses:
        raise ValueError("empty hypothesis list")

    # Use the metric objects (not the module-level helpers) so we can record
    # the sacrebleu signature -- it pins tokenisation and version, without
    # which BLEU numbers are not comparable across papers.
    bleu_metric = sacrebleu.metrics.BLEU()
    chrf_metric = sacrebleu.metrics.CHRF(word_order=2)
    bleu = bleu_metric.corpus_score(list(hypotheses), [list(references)])
    chrf = chrf_metric.corpus_score(list(hypotheses), [list(references)])
    return {
        "bleu": round(bleu.score, 4),
        "bleu_signature": str(bleu_metric.get_signature()),
        "chrf2": round(chrf.score, 4),
        "chrf_signature": str(chrf_metric.get_signature()),
        "n": len(hypotheses),
    }


def sentence_bleu_list(
    hypotheses: Sequence[str], references: Sequence[str]
) -> list[float]:
    """Per-sentence BLEU, for paired significance testing between arms."""
    return [
        sacrebleu.sentence_bleu(h, [r]).score
        for h, r in zip(hypotheses, references)
    ]


def paired_bootstrap(
    hyp_a: Sequence[str],
    hyp_b: Sequence[str],
    references: Sequence[str],
    n_boot: int = 1000,
    seed: int = 42,
    groups: Sequence[str] | None = None,
    lowercase: bool = False,
) -> dict:
    """Paired bootstrap resampling test between two systems on the same refs.

    Returns the BLEU delta (b - a), a 95% CI, and the fraction of resamples in
    which b beats a (not a frequentist p-value). For correlated segments pass
    speech/session/speaker IDs as groups; whole groups are resampled together.
    This captures test-sample uncertainty, not training-seed variability.
    """
    import numpy as np

    n = len(references)
    if n == 0 or len(hyp_a) != n or len(hyp_b) != n:
        raise ValueError("bootstrap needs non-empty, equally sized hypotheses/references")
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    if groups is not None and len(groups) != n:
        raise ValueError("groups must have one ID per reference")
    rng = np.random.default_rng(seed)
    members: dict[str, list[int]] = {}
    if groups is not None:
        for i, group in enumerate(groups):
            if group is None or not str(group).strip() or str(group).lower() == "nan":
                raise ValueError("groups must contain non-empty IDs")
            members.setdefault(str(group), []).append(i)
        if len(members) < 2:
            raise ValueError("cluster bootstrap requires at least two distinct groups")
    clusters = list(members.values())
    # BLEU's corpus sufficient statistics are additive. Tokenize/extract each
    # sentence once, then resample those integer counts with the same draws.
    # This is mathematically equivalent to repeatedly scoring the raw texts.
    bleu_metric = sacrebleu.metrics.BLEU(lowercase=lowercase)
    stats_a = np.asarray(bleu_metric._extract_corpus_statistics(list(hyp_a), [list(references)]), dtype=np.int64)
    stats_b = np.asarray(bleu_metric._extract_corpus_statistics(list(hyp_b), [list(references)]), dtype=np.int64)

    def score(stats, row=None):
        counts = stats.sum(axis=0) if row is None else stats[row].sum(axis=0)
        return bleu_metric._compute_score_from_stats(counts.tolist()).score

    deltas = []
    for _ in range(n_boot):
        if groups is None:
            row = rng.integers(0, n, size=n).tolist()
        else:
            draws = rng.integers(0, len(clusters), size=len(clusters))
            row = [i for cluster in draws for i in clusters[cluster]]
        a, b = score(stats_a, row), score(stats_b, row)
        deltas.append(b - a)

    deltas = np.asarray(deltas)
    base_a, base_b = score(stats_a), score(stats_b)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "bleu_a": round(base_a, 4),
        "bleu_b": round(base_b, 4),
        "delta": round(base_b - base_a, 4),
        "ci_lo": round(float(lo), 4),
        "ci_hi": round(float(hi), 4),
        "p_b_better": round(float((deltas > 0).mean()), 4),
        "significant": bool(lo > 0 or hi < 0),
        "n_boot": n_boot,
        "resampling_unit": "group" if groups is not None else "utterance",
        "n_groups": len(clusters) if groups is not None else n,
        "lowercase": lowercase,
        "bootstrap_backend": "sacrebleu_sentence_sufficient_statistics",
    }


def asr_bleu(
    audio_paths: Sequence[str | Path],
    references: Sequence[str],
    transcribe: Callable[[Sequence[str | Path]], list[str]],
) -> dict:
    """ASR-BLEU: transcribe generated audio, then score against human refs.

    `transcribe` is injected so this function is testable without loading a
    real ASR model, and so the same ASR can be pinned across all arms.
    """
    if len(audio_paths) != len(references):
        raise ValueError(
            f"audio/reference count mismatch: {len(audio_paths)} vs {len(references)}"
        )
    hypotheses = transcribe(audio_paths)
    if len(hypotheses) != len(references):
        raise ValueError(
            f"ASR returned {len(hypotheses)} transcripts for {len(references)} inputs"
        )
    scores = corpus_scores(hypotheses, references)
    scores["metric"] = "asr_bleu"
    return scores, hypotheses


def resynthesis_ceiling(
    reference_audio: Sequence[str | Path],
    references: Sequence[str],
    roundtrip: Callable[[Sequence[str | Path]], list[str | Path]],
    transcribe: Callable[[Sequence[str | Path]], list[str]],
) -> dict:
    """Pipeline ceiling: push *real* target speech through units -> vocoder ->
    ASR and score it. No translation involved.

    This diagnoses reconstruction/readout loss; it is not a formal upper
    bound. Low scores warrant checking the unit stack, ASR and transcript
    alignment before interpreting translation-model results.
    """
    resynth = roundtrip(reference_audio)
    scores, hyps = asr_bleu(resynth, references, transcribe)
    scores["metric"] = "resynthesis_ceiling"
    return scores, hyps


# --------------------------------------------------------------------------
# Result persistence
# --------------------------------------------------------------------------
def _git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).parent, stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except Exception:
        return "unknown"


@dataclass
class RunResult:
    """Everything needed to interpret one arm's number later."""

    arm: str
    model: str                      # 'seamless_s2t' | 's2ut'
    test_set: str                   # 'europarl_st' | 'fleurs'
    metrics: dict
    train_hours: float | None = None
    train_utterances: int | None = None
    train_steps: int | None = None
    config_fingerprint: str = ""
    checkpoint: str = ""
    notes: str = ""
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    git_revision: str = field(default_factory=_git_revision)
    python: str = field(default_factory=lambda: sys.version.split()[0])
    platform: str = field(default_factory=platform.platform)

    def to_dict(self) -> dict:
        return asdict(self)


class ResultWriter:
    """Writes one JSON per run plus an appended row in a combined CSV.

    The combined CSV is what you read at the end; the per-run JSON keeps the
    full provenance so a number can always be traced back to its config.
    """

    def __init__(self, results_dir: Path | None = None):
        self.dir = Path(results_dir or RESULTS_DIR)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.combined = self.dir / "all_results.csv"

    def write(self, result: RunResult, hypotheses: Sequence[str] | None = None) -> Path:
        stem = f"{result.model}__{result.arm}__{result.test_set}"
        json_path = self.dir / f"{stem}.json"
        json_path.write_text(json.dumps(result.to_dict(), indent=2))

        if hypotheses is not None:
            (self.dir / f"{stem}.hyp.txt").write_text("\n".join(hypotheses))

        self._append_row(result, stem)
        return json_path

    def _append_row(self, result: RunResult, stem: str) -> None:
        import csv

        row = {
            "run": stem,
            "arm": result.arm,
            "model": result.model,
            "test_set": result.test_set,
            "train_hours": result.train_hours,
            "train_utterances": result.train_utterances,
            "train_steps": result.train_steps,
            "config_fingerprint": result.config_fingerprint,
            "timestamp": result.timestamp,
        }
        row.update({k: v for k, v in result.metrics.items()
                    if isinstance(v, (int, float, str))})

        existing = []
        if self.combined.exists():
            with open(self.combined) as fh:
                existing = list(csv.DictReader(fh))
        existing = [r for r in existing if r.get("run") != stem]  # overwrite reruns
        existing.append({k: str(v) for k, v in row.items()})

        fields: list[str] = []
        for r in existing:
            for k in r:
                if k not in fields:
                    fields.append(k)
        with open(self.combined, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
            w.writeheader()
            for r in existing:
                w.writerow(r)

    def load_all(self) -> list[dict]:
        import csv

        if not self.combined.exists():
            return []
        with open(self.combined) as fh:
            return list(csv.DictReader(fh))


def print_table(rows: Iterable[dict], reference: dict | None = None) -> None:
    """Print the comparison table across arms."""
    rows = list(rows)
    if not rows:
        print("no results yet")
        return

    cols = ["arm", "model", "test_set", "train_hours", "train_steps", "bleu", "chrf2", "n"]

    def fmt(r: dict, c: str) -> str:
        v = r.get(c, "")
        if c in ("bleu", "chrf2") and v not in ("", None):
            try:
                return f"{float(v):.2f}"
            except (TypeError, ValueError):
                return str(v)
        return str(v)

    def hours_key(r: dict) -> float:
        try:
            return float(r.get("train_hours") or 0)
        except (TypeError, ValueError):
            return 0.0

    widths = {c: max(len(c), max(len(fmt(r, c)) for r in rows)) for c in cols}

    print()
    print("  ".join(c.ljust(widths[c]) for c in cols))
    print("  ".join("-" * widths[c] for c in cols))
    for r in sorted(rows, key=lambda x: (x.get("model", ""), hours_key(x))):
        print("  ".join(fmt(r, c).ljust(widths[c]) for c in cols))

    if reference:
        print("\npublished reference points (different training setup -- context only):")
        for k, v in reference.items():
            print(f"  {k:38s} {v}")
    print()
