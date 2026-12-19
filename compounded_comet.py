#!/usr/bin/env python3
"""
compounded_comet.py
===================
Re-score the benchmark eval CSVs with a COMPOUNDED (end-to-end) COMETKiwi metric.

The COMETKiwi from eval_pipeline.py is component-level:

    component  = COMETKiwi( English_Source , Spanish_Generated )   # TTT text only

It depends only on the TTT text, so it is identical across the four TTS engines
for a given TTT model and cannot see synthesis errors. The compounded metric
scores what a listener hears, the Whisper transcript of the synthesized Spanish
audio (`Whisper_Transcription`, stored during the WER/CER pass):

    compounded = COMETKiwi( English_Source , Whisper_Transcription )

The per-cascade gap (mean component - mean compounded) measures how much the TTS
stage degrades the translation.

This is pure text re-scoring — NO audio inference, NO Whisper run. Every input
already sits in the CSVs.

Outputs
-------
* Each CSV gains two columns (written back in place unless --out-suffix given):
      Component_COMETKiwi_Score    (recomputed from this identical model run)
      Compounded_COMETKiwi_Score
  Recomputing the component here (instead of trusting the stored column) makes
  the two numbers apples-to-apples: same model version, same normalization.
* A summary CSV (--summary) with per-cascade means and the compounding gap.

Usage (any GPU machine; falls back to CPU)
------------------------------------------
    python compounded_comet.py --eval-dir eval --out-suffix _compounded \
        --summary compounded_comet_summary.csv
"""

import argparse
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_LIGHTNING_DISABLE_RICH", "1")
# COMET only needs PyTorch. Stop transformers from eagerly importing TensorFlow /
# Flax, which on Kaggle is broken against the installed protobuf
# (ImportError: cannot import name 'runtime_version' from 'google.protobuf').
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

import logging
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
logging.getLogger("lightning").setLevel(logging.ERROR)

import numpy as np
import pandas as pd


CASCADE_RE = re.compile(r"eval_results_(?P<tts>\w+?)_output_(?P<ttt>.+)\.csv$")


def parse_cascade(fname: str):
    """Return (tts_engine, ttt_model) from an eval_results_*.csv filename."""
    m = CASCADE_RE.search(fname)
    if not m:
        return None, None
    return m.group("tts"), m.group("ttt")


def load_comet(model_name: str):
    from comet import download_model, load_from_checkpoint
    import torch
    print(f"Loading COMETKiwi ({model_name}) …", flush=True)
    model = load_from_checkpoint(download_model(model_name))
    gpus = 1 if torch.cuda.is_available() else 0
    print(f"  device: {'cuda' if gpus else 'cpu'}", flush=True)
    return model, gpus


def score_pairs(model, gpus, srcs, mts, batch_size):
    """Batched COMET prediction over aligned src/mt lists. Returns a list of floats."""
    if not srcs:
        return []
    data = [{"src": s, "mt": m} for s, m in zip(srcs, mts)]
    out = model.predict(
        data,
        batch_size=batch_size,
        gpus=gpus,
        num_workers=2,
        progress_bar=False,
    )
    return list(out.scores)


def process_file(path: Path, model, gpus, batch_size, recompute_component):
    df = pd.read_csv(path)
    tts, ttt = parse_cascade(path.name)

    src = df["English_Source"].fillna("").astype(str)
    ttt_text = df["Spanish_Generated"].fillna("").astype(str)
    asr_text = df["Whisper_Transcription"].fillna("").astype(str)

    # Guard: an empty ASR transcript (silence / synthesis failure) must NOT be
    # fed to COMET as "" — it produces a garbage score. Score only valid rows,
    # leave the rest as NaN and count them.
    valid_asr = asr_text.str.strip() != ""
    n_empty = int((~valid_asr).sum())

    # --- Compounded: COMET(source, ASR transcript) on valid rows only ---
    idx_valid = np.where(valid_asr.to_numpy())[0]
    comp_scores = score_pairs(
        model, gpus,
        src.iloc[idx_valid].tolist(),
        asr_text.iloc[idx_valid].tolist(),
        batch_size,
    )
    compounded = np.full(len(df), np.nan)
    for i, s in zip(idx_valid, comp_scores):
        compounded[i] = s
    df["Compounded_COMETKiwi_Score"] = np.round(compounded, 4)

    # --- Component: recompute COMET(source, TTT text) for an exact comparison ---
    if recompute_component:
        comp_valid = ttt_text.str.strip() != ""
        idx_c = np.where(comp_valid.to_numpy())[0]
        comp_c = score_pairs(
            model, gpus,
            src.iloc[idx_c].tolist(),
            ttt_text.iloc[idx_c].tolist(),
            batch_size,
        )
        component = np.full(len(df), np.nan)
        for i, s in zip(idx_c, comp_c):
            component[i] = s
        df["Component_COMETKiwi_Score"] = np.round(component, 4)
        comp_col = "Component_COMETKiwi_Score"
    else:
        # fall back to the stored column for the summary
        comp_col = "TTT_COMETKiwi_Score"

    mean_component = float(df[comp_col].mean())
    mean_compounded = float(df["Compounded_COMETKiwi_Score"].mean())
    summary = {
        "cascade": f"{tts}__{ttt}",
        "tts_engine": tts,
        "ttt_model": ttt,
        "n_rows": len(df),
        "n_empty_transcript": n_empty,
        "mean_component": round(mean_component, 4),
        "mean_compounded": round(mean_compounded, 4),
        "gap": round(mean_component - mean_compounded, 4),
    }
    return df, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", default="eval",
                    help="Directory of eval_results_*.csv files")
    ap.add_argument("--glob", default="eval_results_*.csv",
                    help="Filename glob within --eval-dir")
    ap.add_argument("--model", default="Unbabel/wmt22-cometkiwi-da",
                    help="COMET(Kiwi) checkpoint to load")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out-suffix", default="",
                    help="If set, write to <name><suffix>.csv instead of in place")
    ap.add_argument("--summary", default="",
                    help="Path for the per-cascade summary CSV "
                         "(default: <eval-dir>/compounded_comet_summary.csv)")
    ap.add_argument("--no-recompute-component", action="store_true",
                    help="Use the stored TTT_COMETKiwi_Score instead of recomputing")
    args = ap.parse_args()

    eval_dir = Path(args.eval_dir)
    files = sorted(eval_dir.glob(args.glob))
    if not files:
        sys.exit(f"No files matching {args.glob} in {eval_dir}")

    summary_path = Path(args.summary) if args.summary \
        else eval_dir / "compounded_comet_summary.csv"

    model, gpus = load_comet(args.model)

    rows = []
    t0 = time.time()
    for i, path in enumerate(files, 1):
        print(f"\n[{i}/{len(files)}] {path.name}", flush=True)
        df, summ = process_file(
            path, model, gpus, args.batch_size,
            recompute_component=not args.no_recompute_component,
        )
        out_path = path.with_name(path.stem + args.out_suffix + ".csv") \
            if args.out_suffix else path
        df.to_csv(out_path, index=False)
        print(f"    component={summ['mean_component']:.4f}  "
              f"compounded={summ['mean_compounded']:.4f}  "
              f"gap={summ['gap']:+.4f}  "
              f"(empty transcripts: {summ['n_empty_transcript']})  → {out_path.name}",
              flush=True)
        rows.append(summ)

    summary = pd.DataFrame(rows).sort_values("gap")
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 78)
    print("PER-CASCADE SUMMARY (sorted by compounding gap, small = better)")
    print("=" * 78)
    with pd.option_context("display.max_rows", None, "display.width", 120):
        print(summary.to_string(index=False))

    print("\nHeadline numbers:")
    print(f"  max gap over all cascades : {summary['gap'].max():+.4f}  "
          f"({summary.loc[summary['gap'].idxmax(), 'cascade']})")
    print(f"  min gap over all cascades : {summary['gap'].min():+.4f}  "
          f"({summary.loc[summary['gap'].idxmin(), 'cascade']})")
    print(f"  mean gap                  : {summary['gap'].mean():+.4f}")
    print(f"\nSummary written to {summary_path}")
    print(f"Total time: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
