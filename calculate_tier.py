#!/usr/bin/env python3
"""
assign_quality_tiers.py
=======================

Assigns quality tiers (1=Gold, 2=Silver, 3=Bronze) to each utterance
in HiFiCascade-ES based on its evaluation metrics.

A clip gets the tier of its WORST metric (conservative assignment):
  Tier 1 (Gold)   — good quality on ALL axes
  Tier 2 (Silver) — one or more metrics in the acceptable range
  Tier 3 (Bronze) — at least one metric clearly below quality floor

Thresholds are derived from the p10/p25/p75 percentiles of the
MiLMMT × Kokoro test-set distribution (n=1,327 utterances).

Usage
-----
  # Single cascade eval CSV:
  python assign_quality_tiers.py --input eval_results_Kokoro_output_MiLMMT.csv

  # Master index JSON (full dataset):
  python assign_quality_tiers.py --input master_index.json --json

  # All cascade CSVs at once:
  python assign_quality_tiers.py --input eval_results_*.csv

Output
------
  {input_stem}_tiered.csv        original columns + quality_tier + speaker_utterance_count
                                   always includes es_text, es_audio when present;
                                   eng_text, eng_audio included only when present in source
  tier_summary.txt               counts and percentages per tier
"""

from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import pandas as pd
import numpy as np

# ══════════════════════════════════════════════════════════════════════
# THRESHOLDS — grounded in MiLMMT × Kokoro test-set percentiles
# ══════════════════════════════════════════════════════════════════════
#
# Derived from:
#   COMETKiwi: p10=0.70, p25=0.77, p75=0.87
#   DNSMOS:    p10=3.38, p25=3.62, p75=3.89
#   WER:       p75=0.025, p90=0.060
#   BLASER-S2T:p10=3.78, p25=3.97
#
# A clip gets the tier of its WORST individual metric.

THRESHOLDS = {
    # (column_name, direction, tier1_threshold, tier2_threshold)
    # direction: 'higher' = higher is better, 'lower' = lower is better
    "comet_kiwi":          ("higher", 0.77, 0.70),
    "TTT_COMETKiwi_Score": ("higher", 0.77, 0.70),  # CSV column name variant

    "dnsmos_ovrl":         ("higher", 3.60, 3.30),
    "DNSMOS_OVRL":         ("higher", 3.60, 3.30),

    "tts_wer":             ("lower",  0.05, 0.15),
    "TTS_WER":             ("lower",  0.05, 0.15),

    "blaser_tts":          ("higher", 3.97, 3.50),
    "BLASER_TTS_Score":    ("higher", 3.97, 3.50),
}

# ══════════════════════════════════════════════════════════════════════
# TEXT / AUDIO COLUMN POLICY
#   es_text  / es_audio  — always written to output when present
#   eng_text / eng_audio — written to output only when present in source
# ══════════════════════════════════════════════════════════════════════
REQUIRED_TEXT_COLS  = ["es_text",  "es_audio"]
OPTIONAL_TEXT_COLS  = ["eng_text", "eng_audio"]


# ══════════════════════════════════════════════════════════════════════
# SPEAKER ID HELPERS
# ══════════════════════════════════════════════════════════════════════

def _derive_speaker_id(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return df with a 'speaker_id' column, deriving it from 'File' or 'id'
    if the column is not already present (expected format: SPEAKERID_CLIPIDX).
    """
    if "speaker_id" in df.columns:
        return df
    df = df.copy()
    if "File" in df.columns:
        df["speaker_id"] = df["File"].astype(str).str.split("_").str[0]
        print("  (derived speaker_id from 'File' column)")
    elif "id" in df.columns:
        df["speaker_id"] = df["id"].astype(str).str.split("_").str[0]
        print("  (derived speaker_id from 'id' column)")
    else:
        df["speaker_id"] = "unknown"
        print("  WARNING: no id/File/speaker_id column found; speaker_id set to 'unknown'")
    return df


def add_speaker_utterance_count(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add (or overwrite) a 'speaker_utterance_count' column containing the
    total number of utterances for each speaker in df.

    Works whether speaker_id is already present or must be derived.
    The count reflects the full df passed in (e.g. all cascades together,
    or a single cascade — caller decides the scope).
    """
    df = _derive_speaker_id(df)
    df = df.copy()
    df["speaker_utterance_count"] = df.groupby("speaker_id")["speaker_id"].transform("count")
    return df


# ══════════════════════════════════════════════════════════════════════
# COLUMN ORDER HELPER — keeps output CSVs tidy
# ══════════════════════════════════════════════════════════════════════

def _reorder_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Move metadata / text / tier columns to the front; leave metric columns
    after them in their original order.

    Front group (only columns that actually exist):
      id, speaker_id, speaker_utterance_count,
      es_text, es_audio,
      eng_text, eng_audio,          ← only if present
      quality_tier,
      <everything else>
    """
    priority = [
        "id", "File",
        "speaker_id", "speaker_utterance_count",
        "es_text", "es_audio",
        "eng_text", "eng_audio",
        "quality_tier",
    ]
    front = [c for c in priority if c in df.columns]
    rest  = [c for c in df.columns if c not in set(front)]
    return df[front + rest]


# ══════════════════════════════════════════════════════════════════════
# TIER ASSIGNMENT
# ══════════════════════════════════════════════════════════════════════

def assign_tier_single(row: dict | pd.Series) -> int:
    """
    Assign quality tier to one utterance.

    Tier 1 (Gold)         — all metrics above Tier 1 thresholds
    Tier 2 (Silver)       — all metrics above Tier 2 thresholds (at least one below Tier 1)
    Tier 3 (Bronze)       — acceptable but weak on at least one axis
    Tier 4 (Unacceptable) — at least one metric below the hard floor

    A clip gets the tier of its WORST individual metric.
    """
    worst_tier = 1  # start optimistic

    for col, (direction, t1, t2) in THRESHOLDS.items():
        val = row.get(col)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            continue
        try:
            val = float(val)
        except (TypeError, ValueError):
            continue

        # Check against unacceptable floor first
        floor_val = UNACCEPTABLE_THRESHOLDS.get(col)
        if floor_val:
            _, floor = floor_val
            if direction == "higher" and val < floor:
                worst_tier = max(worst_tier, 4)
                continue
            elif direction == "lower" and val > floor:
                worst_tier = max(worst_tier, 4)
                continue

        # Check Tier 1 / 2 / 3
        if direction == "higher":
            if val >= t1:
                metric_tier = 1
            elif val >= t2:
                metric_tier = 2
            else:
                metric_tier = 3
        else:
            if val <= t1:
                metric_tier = 1
            elif val <= t2:
                metric_tier = 2
            else:
                metric_tier = 3

        if metric_tier > worst_tier:
            worst_tier = metric_tier

    return worst_tier


def assign_tiers_df(df: pd.DataFrame) -> pd.DataFrame:
    """Add quality_tier column to a DataFrame."""
    df = df.copy()
    df["quality_tier"] = df.apply(lambda row: assign_tier_single(row), axis=1)
    return df


# ══════════════════════════════════════════════════════════════════════
# SUMMARIES
# ══════════════════════════════════════════════════════════════════════

def print_tier_summary(df: pd.DataFrame, label: str = "") -> str:
    total = len(df)
    lines = [
        f"\n{'='*60}",
        f"Quality Tier Summary{' - ' + label if label else ''}",
        f"{'='*60}",
        f"Total utterances: {total:,}",
        "",
    ]

    tier_labels = {
        1: "Tier 1 - Gold        (all metrics above Tier 1 floor)",
        2: "Tier 2 - Silver      (all metrics above Tier 2 floor)",
        3: "Tier 3 - Bronze      (acceptable but weak on at least one axis)",
        4: "Tier 4 - Unacceptable(at least one metric below hard floor)",
    }

    for tier in [1, 2, 3, 4]:
        n = (df["quality_tier"] == tier).sum()
        pct = 100 * n / total if total > 0 else 0
        lines.append(f"  {tier_labels[tier]}: {n:,} ({pct:.1f}%)")

    lines.append("")
    lines.append("Metric means by tier:")
    metric_cols = [c for c in [
        "comet_kiwi", "TTT_COMETKiwi_Score",
        "dnsmos_ovrl", "DNSMOS_OVRL",
        "tts_wer",     "TTS_WER",
        "blaser_tts",  "BLASER_TTS_Score",
    ] if c in df.columns]

    for tier in [1, 2, 3, 4]:
        sub = df[df["quality_tier"] == tier]
        if len(sub) == 0:
            continue
        lines.append(f"\n  Tier {tier} (n={len(sub):,}):")
        for col in metric_cols:
            vals = pd.to_numeric(sub[col], errors='coerce').dropna()
            if len(vals) > 0:
                lines.append(f"    {col}: mean={vals.mean():.4f}")

    # ── Per-speaker utterance count distribution ───────────────────
    if "speaker_utterance_count" in df.columns:
        counts = df.drop_duplicates(subset=["speaker_id"])["speaker_utterance_count"] \
                   if "speaker_id" in df.columns \
                   else df["speaker_utterance_count"].drop_duplicates()
        lines.append("\nUtterances per speaker (across all tiers):")
        lines.append(f"  Speakers: {len(counts):,}")
        lines.append(f"  Min:      {counts.min():,}")
        lines.append(f"  Median:   {counts.median():.0f}")
        lines.append(f"  Mean:     {counts.mean():.1f}")
        lines.append(f"  Max:      {counts.max():,}")

    summary = "\n".join(lines)
    print(summary)
    return summary


# ══════════════════════════════════════════════════════════════════════
# WORST FILES
# ══════════════════════════════════════════════════════════════════════

UNACCEPTABLE_THRESHOLDS = {
    "comet_kiwi":          ("higher", 0.60),
    "TTT_COMETKiwi_Score": ("higher", 0.60),
    "dnsmos_ovrl":         ("higher", 3.00),
    "DNSMOS_OVRL":         ("higher", 3.00),
    "tts_wer":             ("lower",  0.30),
    "TTS_WER":             ("lower",  0.30),
    "blaser_tts":          ("higher", 3.00),
    "BLASER_TTS_Score":    ("higher", 3.00),
}


def get_failure_reasons(row: dict | pd.Series) -> list[str]:
    reasons = []
    for col, (direction, floor) in UNACCEPTABLE_THRESHOLDS.items():
        val = row.get(col)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            continue
        try:
            val = float(val)
        except (TypeError, ValueError):
            continue
        if direction == "higher" and val < floor:
            reasons.append(f"{col}={val:.4f} < {floor}")
        elif direction == "lower" and val > floor:
            reasons.append(f"{col}={val:.4f} > {floor}")
    return reasons


def generate_worst_files_report(df: pd.DataFrame, label: str = "",
                                 out_path: str = None,
                                 top_n: int = 100) -> str:
    lines = [
        f"\n{'='*60}",
        f"Worst Files Report{' - ' + label if label else ''}",
        f"{'='*60}",
        "Unacceptable thresholds (files failing ANY of these are flagged):",
        "  COMETKiwi < 0.60    (very poor translation quality)",
        "  DNSMOS < 3.00       (clearly bad audio quality)",
        "  WER > 0.30          (Whisper misses >30% of words)",
        "  BLASER-S2T < 3.00   (severe semantic loss in audio)",
        "",
    ]

    id_col = "id" if "id" in df.columns else (
              "File" if "File" in df.columns else None)

    flagged_rows = []
    for _, row in df.iterrows():
        reasons = get_failure_reasons(row)
        if reasons:
            uid = str(row[id_col]) if id_col else str(_)
            flagged_rows.append({
                "id":      uid,
                "reasons": reasons,
                "n_fails": len(reasons),
                "row":     row,
            })

    total_flagged = len(flagged_rows)
    pct_flagged   = 100 * total_flagged / len(df) if len(df) > 0 else 0

    lines.append(f"Total records flagged: {total_flagged:,} / {len(df):,} "
                 f"({pct_flagged:.2f}%)")
    lines.append("(These records are NOT removed — report only)\n")

    if total_flagged == 0:
        lines.append("  [OK] No records fall below the unacceptable thresholds.")
        lines.append("  Dataset is clean at the strict quality floor.")
    else:
        flagged_rows.sort(key=lambda x: x["n_fails"], reverse=True)

        lines.append("Breakdown by failing metric:")
        for col, (direction, floor) in UNACCEPTABLE_THRESHOLDS.items():
            if col not in df.columns:
                continue
            vals = pd.to_numeric(df[col], errors='coerce')
            if direction == "higher":
                n = (vals < floor).sum()
            else:
                n = (vals > floor).sum()
            if n > 0:
                pct = 100 * n / len(df)
                lines.append(f"  {col:30s}: {n:,} records ({pct:.2f}%)")

        lines.append(f"\nTop {min(top_n, total_flagged)} worst records "
                     f"(sorted by number of failing metrics):")
        lines.append(f"  {'ID':20s}  {'#Fails':>6}  Reasons")
        lines.append("  " + "-" * 70)

        for entry in flagged_rows[:top_n]:
            reason_str = "; ".join(entry["reasons"])
            lines.append(
                f"  {entry['id']:20s}  {entry['n_fails']:>6}  {reason_str}"
            )

        if total_flagged > top_n:
            lines.append(f"  ... and {total_flagged - top_n:,} more "
                         f"(see full report file)")

        lines.append("\nRecords by number of failing metrics:")
        from collections import Counter
        fail_counts = Counter(e["n_fails"] for e in flagged_rows)
        for n_fails in sorted(fail_counts.keys(), reverse=True):
            count = fail_counts[n_fails]
            lines.append(f"  Fails {n_fails} metric(s): {count:,} records")

        lines.append("\nAbsolute worst per metric:")
        for col, (direction, floor) in UNACCEPTABLE_THRESHOLDS.items():
            if col not in df.columns:
                continue
            vals = pd.to_numeric(df[col], errors='coerce')
            if vals.isna().all():
                continue
            if direction == "higher":
                worst_idx = vals.idxmin()
                worst_val = vals.min()
            else:
                worst_idx = vals.idxmax()
                worst_val = vals.max()
            uid = str(df.loc[worst_idx, id_col]) if id_col else str(worst_idx)
            lines.append(f"  {col:30s}: worst = {worst_val:.4f}  (id={uid})")

    report = "\n".join(lines)
    print(report)

    if out_path:
        full_lines = lines.copy()
        if total_flagged > top_n:
            full_lines.append(f"\n\nFull list of all {total_flagged:,} flagged records:")
            full_lines.append(f"  {'ID':20s}  {'#Fails':>6}  Reasons")
            full_lines.append("  " + "-" * 70)
            for entry in flagged_rows[top_n:]:
                reason_str = "; ".join(entry["reasons"])
                full_lines.append(
                    f"  {entry['id']:20s}  {entry['n_fails']:>6}  {reason_str}"
                )
        Path(out_path).write_text("\n".join(full_lines), encoding="utf-8")
        print(f"\nFull worst-files report saved: {out_path}")

    return report


# ══════════════════════════════════════════════════════════════════════
# SPEAKER IMPACT
# ══════════════════════════════════════════════════════════════════════

def speaker_impact_report(df: pd.DataFrame, tier_to_remove: int = 4,
                           min_utterances_warning: int = 10,
                           out_path: str = None) -> str:
    """
    Analyse the impact on speaker coverage if all records of a given tier
    are removed.  Does NOT remove anything — report only.

    Includes a full per-speaker utterance count table.
    """
    df = _derive_speaker_id(df)

    lines = [
        f"\n{'='*60}",
        f"Speaker Impact Report",
        f"  (if all Tier {tier_to_remove} records were removed)",
        f"{'='*60}",
    ]

    total_records = len(df)
    flagged       = df[df["quality_tier"] == tier_to_remove]
    n_flagged     = len(flagged)
    remaining_df  = df[df["quality_tier"] != tier_to_remove]
    n_remaining   = len(remaining_df)

    lines.append(f"\nTotal records:           {total_records:,}")
    lines.append(f"Tier {tier_to_remove} records (flagged):  {n_flagged:,} "
                 f"({100*n_flagged/total_records:.1f}%)")
    lines.append(f"Remaining after removal: {n_remaining:,}")

    total_per_spk   = df.groupby("speaker_id").size()
    flagged_per_spk = flagged.groupby("speaker_id").size()
    remain_per_spk  = remaining_df.groupby("speaker_id").size()

    all_speakers   = set(total_per_spk.index)
    affected_spk   = set(flagged_per_spk.index)
    removed_spk    = all_speakers - set(remain_per_spk.index)
    low_remain_spk = {
        s for s in remain_per_spk.index
        if remain_per_spk[s] < min_utterances_warning
    }

    lines.append(f"\nSpeaker summary:")
    lines.append(f"  Total speakers:                   {len(all_speakers):,}")
    lines.append(f"  Speakers with any Tier {tier_to_remove} records:   "
                 f"{len(affected_spk):,}")
    lines.append(f"  Speakers COMPLETELY removed:      {len(removed_spk):,}  "
                 f"(all their records are Tier {tier_to_remove})")
    lines.append(f"  Speakers below {min_utterances_warning} utterances after: "
                 f"{len(low_remain_spk):,}")
    lines.append(f"  Speakers unaffected:              "
                 f"{len(all_speakers) - len(affected_spk):,}")

    # ── Full per-speaker utterance count table ─────────────────────────
    lines.append(f"\nPer-speaker utterance counts (all {len(all_speakers):,} speakers):")
    lines.append(f"  {'Speaker':15s}  {'Total':>7}  {'Tier1':>6}  {'Tier2':>6}  "
                 f"{'Tier3':>6}  {'Tier4':>6}  {'Remaining':>9}")
    lines.append("  " + "-" * 62)

    tier_per_spk = {}
    for tier in [1, 2, 3, 4]:
        tier_per_spk[tier] = df[df["quality_tier"] == tier].groupby("speaker_id").size()

    for spk in sorted(all_speakers, key=lambda s: -total_per_spk[s]):
        total  = total_per_spk.get(spk, 0)
        t1     = tier_per_spk[1].get(spk, 0)
        t2     = tier_per_spk[2].get(spk, 0)
        t3     = tier_per_spk[3].get(spk, 0)
        t4     = tier_per_spk[4].get(spk, 0)
        remain = remain_per_spk.get(spk, 0)
        marker = " <REMOVED" if spk in removed_spk else (
                 " <LOW"     if spk in low_remain_spk else "")
        lines.append(f"  {spk:15s}  {total:>7,}  {t1:>6,}  {t2:>6,}  "
                     f"{t3:>6,}  {t4:>6,}  {remain:>9,}{marker}")

    # Distribution stats
    lines.append(f"\nUtterances-per-speaker distribution:")
    lines.append(f"  Min:    {total_per_spk.min():,}")
    lines.append(f"  Median: {total_per_spk.median():.0f}")
    lines.append(f"  Mean:   {total_per_spk.mean():.1f}")
    lines.append(f"  Max:    {total_per_spk.max():,}")

    # Speakers completely removed
    if removed_spk:
        lines.append(f"\nSpeakers that would be COMPLETELY removed ({len(removed_spk)}):")
        for spk in sorted(removed_spk):
            n = total_per_spk[spk]
            lines.append(f"  speaker {spk}: {n} records (all Tier {tier_to_remove})")
    else:
        lines.append("\n[OK] No speakers would be completely removed.")

    # Speakers that drop below warning threshold
    if low_remain_spk:
        lines.append(f"\nSpeakers dropping below {min_utterances_warning} utterances "
                     f"({len(low_remain_spk)}):")
        rows = []
        for spk in sorted(low_remain_spk):
            total  = total_per_spk.get(spk, 0)
            flag   = flagged_per_spk.get(spk, 0)
            remain = remain_per_spk.get(spk, 0)
            rows.append((remain, spk, total, flag))
        rows.sort()
        lines.append(f"  {'Speaker':12s}  {'Total':>7}  {'Flagged':>7}  "
                     f"{'Remaining':>9}  {'% lost':>7}")
        lines.append("  " + "-" * 50)
        for remain, spk, total, flag in rows:
            pct_lost = 100 * flag / total if total > 0 else 0
            lines.append(f"  {spk:12s}  {total:>7,}  {flag:>7,}  "
                         f"{remain:>9,}  {pct_lost:>6.1f}%")
    else:
        lines.append(f"\n[OK] No speakers would drop below "
                     f"{min_utterances_warning} utterances.")

    # Top 20 most affected
    lines.append(f"\nTop 20 most affected speakers (most Tier {tier_to_remove} records):")
    lines.append(f"  {'Speaker':12s}  {'Total':>7}  {'Flagged':>7}  "
                 f"{'Remaining':>9}  {'% lost':>7}")
    lines.append("  " + "-" * 50)
    top20 = flagged_per_spk.sort_values(ascending=False).head(20)
    for spk, n_flag in top20.items():
        total  = total_per_spk.get(spk, 0)
        remain = remain_per_spk.get(spk, 0)
        pct    = 100 * n_flag / total if total > 0 else 0
        marker = " <-- WOULD BE REMOVED" if spk in removed_spk else (
                 " <-- LOW"              if spk in low_remain_spk else "")
        lines.append(f"  {spk:12s}  {total:>7,}  {n_flag:>7,}  "
                     f"{remain:>9,}  {pct:>6.1f}%{marker}")

    lines.append("\nRecommendation:")
    if len(removed_spk) == 0 and len(low_remain_spk) == 0:
        lines.append(f"  Safe to remove Tier {tier_to_remove} records.")
        lines.append("  No speaker would be lost or drop critically low.")
    elif len(removed_spk) > 0:
        lines.append(f"  CAUTION: {len(removed_spk)} speaker(s) would be "
                     "completely removed.")
        lines.append("  Consider keeping at least their best records "
                     "(lowest Tier within that speaker).")
    else:
        lines.append(f"  MINOR: {len(low_remain_spk)} speaker(s) would drop "
                     f"below {min_utterances_warning} utterances.")
        lines.append("  Acceptable if those speakers have few records overall.")

    report = "\n".join(lines)
    print(report)

    if out_path:
        Path(out_path).write_text(report, encoding="utf-8")
        print(f"\nSpeaker impact report saved: {out_path}")

    return report


# ══════════════════════════════════════════════════════════════════════
# PROCESSORS
# ══════════════════════════════════════════════════════════════════════

def _select_output_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop columns that are absent from source data:
      - es_text / es_audio  : always kept when present
      - eng_text / eng_audio: kept only when present in source
    Also applies canonical column ordering.
    """
    drop = [c for c in OPTIONAL_TEXT_COLS if c not in df.columns]
    if drop:
        print(f"  (optional columns not in source, skipping: {drop})")
    return _reorder_columns(df)


def process_csv(path: str) -> None:
    df = pd.read_csv(path, encoding="utf-8")
    print(f"\nLoaded {path}: {len(df):,} rows")

    # Tier assignment
    df = assign_tiers_df(df)

    # Speaker utterance count
    df = add_speaker_utterance_count(df)

    # Column order + optional column policy
    df = _select_output_columns(df)

    out_path = Path(path).stem + "_tiered.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")

    summary = print_tier_summary(df, label=Path(path).stem)
    Path(Path(path).stem + "_tier_summary.txt").write_text(summary, encoding="utf-8")

    worst_path = Path(path).stem + "_worst_files.txt"
    generate_worst_files_report(df, label=Path(path).stem, out_path=str(worst_path))

    speaker_path = Path(path).stem + "_speaker_impact.txt"
    speaker_impact_report(df, tier_to_remove=4, out_path=str(speaker_path))


def process_json(path: str, out_folder: Path | None = None) -> None:
    """Process a master_index.json file."""
    print(f"\nLoading {path}...")
    with open(path, encoding="utf-8", errors="replace") as f:
        data = json.load(f)

    is_list           = isinstance(data, list)
    is_utterances_dict = isinstance(data, dict) and "utterances" in data

    if is_list:
        records   = data
        orig_keys = None
    elif is_utterances_dict:
        records   = data["utterances"]
        orig_keys = None
    else:
        orig_keys = list(data.keys())
        records   = list(data.values())

    print(f"Loaded {len(records):,} records")

    # ── Tier assignment ────────────────────────────────────────────
    tier_counts = {1: 0, 2: 0, 3: 0, 4: 0}
    for rec in records:
        tier = assign_tier_single(rec)
        rec["quality_tier"] = tier
        tier_counts[tier] += 1

    # ── Speaker utterance count ────────────────────────────────────
    # Build speaker_id for each record (derive if absent)
    for rec in records:
        if "speaker_id" not in rec:
            uid = rec.get("id", rec.get("File", ""))
            rec["speaker_id"] = str(uid).split("_")[0] if uid else "unknown"

    from collections import Counter
    spk_counts = Counter(rec["speaker_id"] for rec in records)
    for rec in records:
        rec["speaker_utterance_count"] = spk_counts[rec["speaker_id"]]

    # ── Text/audio field policy ────────────────────────────────────
    # Verify es_text / es_audio presence; warn if missing
    sample = records[0] if records else {}
    for col in REQUIRED_TEXT_COLS:
        if col not in sample:
            print(f"  WARNING: '{col}' not found in records — "
                  "expected for HiFiCascade-ES")
    for col in OPTIONAL_TEXT_COLS:
        if col not in sample:
            print(f"  (optional field '{col}' absent — will not be written)")

    # ── Filter out Tier 4 ──────────────────────────────────────────
    if orig_keys is not None:
        pairs            = [(k, r) for k, r in zip(orig_keys, records)
                            if r["quality_tier"] != 4]
        filtered_keys    = [p[0] for p in pairs]
        filtered_records = [p[1] for p in pairs]
    else:
        filtered_records = [r for r in records if r["quality_tier"] != 4]
        filtered_keys    = None

    n_removed = len(records) - len(filtered_records)
    print(f"Removed {n_removed:,} Tier 4 (unacceptable) records — "
          f"{len(filtered_records):,} remaining")

    # ── Determine output directory ─────────────────────────────────
    stem = Path(path).stem
    dest = out_folder if out_folder else Path(path).parent
    dest.mkdir(parents=True, exist_ok=True)

    # ── Save filtered JSON (tier added, Tier 4 removed) ────────────
    out_path = dest / (stem + "_tiered.json")
    with open(out_path, "w", encoding="utf-8") as f:
        if is_list:
            json.dump(filtered_records, f, indent=2, ensure_ascii=False)
        elif is_utterances_dict:
            data["utterances"] = filtered_records
            json.dump(data, f, indent=2, ensure_ascii=False)
        else:
            json.dump(dict(zip(filtered_keys, filtered_records)),
                      f, indent=2, ensure_ascii=False)
    print(f"Saved: {out_path}")

    # ── Summary (over ALL records for transparency) ────────────────
    total = len(records)
    print(f"\n{'='*60}")
    print(f"Quality Tier Summary - {path}")
    print(f"{'='*60}")
    print(f"Total utterances:  {total:,}")
    print(f"Kept (Tier 1-3):   {len(filtered_records):,}")
    print(f"Removed (Tier 4):  {n_removed:,}")
    tier_labels = {
        1: "Tier 1 - Gold        (all metrics above Tier 1 floor)",
        2: "Tier 2 - Silver      (all metrics above Tier 2 floor)",
        3: "Tier 3 - Bronze      (acceptable but weak on at least one axis)",
        4: "Tier 4 - Unacceptable(at least one metric below hard floor)",
    }
    summary_lines = [f"Total utterances: {total:,}",
                     f"Kept (Tier 1-3):  {len(filtered_records):,}",
                     f"Removed (Tier 4): {n_removed:,}", ""]
    for tier in [1, 2, 3, 4]:
        n = tier_counts[tier]
        pct = 100 * n / total
        line = f"  {tier_labels[tier]}: {n:,} ({pct:.1f}%)"
        print(line)
        summary_lines.append(line)

    # Per-speaker stats
    summary_lines.append("\nUtterances per speaker:")
    summary_lines.append(f"  Speakers: {len(spk_counts):,}")
    summary_lines.append(f"  Min:      {min(spk_counts.values()):,}")
    summary_lines.append(f"  Median:   {sorted(spk_counts.values())[len(spk_counts)//2]:,}")
    summary_lines.append(f"  Max:      {max(spk_counts.values()):,}")
    for line in summary_lines[-5:]:
        print(line)

    Path(dest / (stem + "_tier_summary.txt")).write_text(
        "\n".join(summary_lines), encoding="utf-8"
    )

    # ── Reports ───────────────────────────────────────────────────
    df = pd.DataFrame(records)
    worst_path = dest / (stem + "_worst_files.txt")
    generate_worst_files_report(df, label=path, out_path=str(worst_path))

    speaker_path = dest / (stem + "_speaker_impact.txt")
    speaker_impact_report(df, tier_to_remove=4, out_path=str(speaker_path))

    # ── Tier 4 file paths (for deletion by remove_tier4.py) ───────
    tier4_records = [r for r in records if r.get("quality_tier") == 4]
    tier4_paths_file = dest / (stem + "_tier4_paths.txt")
    file_fields = ["es_audio_path", "spa_text_path", "eng_text_path", "eng_audio_path"]
    with open(tier4_paths_file, "w", encoding="utf-8") as f:
        for rec in tier4_records:
            for field in file_fields:
                val = rec.get(field)
                if val:
                    f.write(val + "\n")
    print(f"Tier 4 file paths saved: {tier4_paths_file} ({len(tier4_records):,} records)")


# ══════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="+",
                    help="One or more eval CSVs, or JSON files with --json")
    ap.add_argument("--folder",
                    help="Folder of JSON files to process (implies --json)")
    ap.add_argument("--out", "--output-folder", dest="output_folder",
                    help="Directory to write output files (default: same as input)")
    ap.add_argument("--json", action="store_true",
                    help="Input is a master_index.json, not a CSV")
    ap.add_argument("--show-thresholds", action="store_true",
                    help="Print the tier thresholds and exit")
    args = ap.parse_args()

    if args.show_thresholds:
        print("\nTier thresholds:")
        print("  Tier 1 (Gold):        COMETKiwi >= 0.77  AND  DNSMOS >= 3.60  "
              "AND  WER <= 0.05  AND  BLASER-S2T >= 3.97")
        print("  Tier 2 (Silver):      COMETKiwi >= 0.70  AND  DNSMOS >= 3.30  "
              "AND  WER <= 0.15  AND  BLASER-S2T >= 3.50")
        print("  Tier 3 (Bronze):      above hard floor but fails Tier 2 on at least one metric")
        print("  Tier 4 (Unacceptable):COMETKiwi < 0.60   OR   DNSMOS < 3.00   "
              "OR   WER > 0.30   OR   BLASER-S2T < 3.00")
        print("\nAssignment rule: a clip gets the tier of its WORST individual metric.")
        print("Tier 4 = the worst ~3-5% that previously fell into Tier 3.")
        print("\nColumn policy:")
        print("  Always written: es_text, es_audio (when present in source)")
        print("  Optional:       eng_text, eng_audio (only when present in source)")
        return

    if not args.input and not args.folder:
        ap.error("Provide --input or --folder")

    out_folder = Path(args.output_folder) if args.output_folder else None
    if out_folder:
        out_folder.mkdir(parents=True, exist_ok=True)

    paths_to_process = []
    use_json = args.json

    if args.folder:
        folder = Path(args.folder)
        if not folder.is_dir():
            ap.error(f"--folder path is not a directory: {args.folder}")
        json_files = sorted(folder.glob("*.json"))
        if not json_files:
            print(f"No .json files found in {args.folder}")
            return
        print(f"Found {len(json_files)} JSON file(s) in {args.folder}")
        paths_to_process.extend(json_files)
        use_json = True

    if args.input:
        paths_to_process.extend(Path(p) for p in args.input)

    for path in paths_to_process:
        if use_json:
            process_json(str(path), out_folder=out_folder)
        else:
            process_csv(str(path))


if __name__ == "__main__":
    main()