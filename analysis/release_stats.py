#!/usr/bin/env python3
"""Table 1 and the release counts in Sections 3.4 and 4.

Inputs: the released manifest, the benchmark score files, and pool_index.csv.gz
(the filtered source pool with each utterance's release status; see
make_pool_index.py).

Usage: python release_stats.py [path/to/manifest.parquet|manifest.json]
"""
import sys

import pandas as pd

from common import EVAL_DIR, HERE, POOL_INDEX, load_manifest


def main() -> None:
    pool = pd.read_csv(POOL_INDEX, dtype={"id": str, "speaker_id": str})
    tier4 = set(pool.id[pool.status == "tier4"])
    tiered = len(pool) - (pool.status == "untiered").sum()
    rel = load_manifest(sys.argv[1] if len(sys.argv) > 1 else None)
    engine = rel.tts_model.str.split(" ").str[0]
    ratio = rel.es_audio_duration / rel.eng_duration_sec

    stats = {
        "pool_utterances": len(pool),
        "pool_speakers": pool.speaker_id.nunique(),
        "pool_hours": round(pool.duration_sec.sum() / 3600, 1),
        "never_tiered": len(pool) - tiered,
        "tier4_removed": len(tier4),
        "tier4_pct_of_tiered": round(100 * len(tier4) / tiered, 1),
        "released_utterances": len(rel),
        "released_speakers": rel.speaker_id.nunique(),
        "released_english_hours": round(rel.eng_duration_sec.sum() / 3600, 1),
        "mean_source_duration_s": round(rel.eng_duration_sec.mean(), 2),
        **{f"voice {v}": n for v, n in rel.tts_model.value_counts().items()},
        **{f"cascade {t} x {e}": n for (t, e), n in rel.groupby([rel.ttt_model, engine]).size().items()},
        "spanish_longer_pct (mean per-utterance ratio)": round(100 * (ratio.mean() - 1), 1),
        **{f"spanish_longer_pct {e}": round(100 * (r.mean() - 1), 1) for e, r in ratio.groupby(engine)},
    }
    assert stats["pool_utterances"] - stats["never_tiered"] - stats["tier4_removed"] == len(rel)

    bench = set(pd.read_csv(EVAL_DIR / "eval_results_Kokoro_output_MiLMMT-46-12B-v0.1.csv").File.astype(str))
    stats.update({
        "benchmark_utterances": len(bench),
        "benchmark_speakers": len({i.split("_")[0] for i in bench}),
        "benchmark_speakers_in_release": len({i.split("_")[0] for i in bench} & set(rel.speaker_id)),
        "benchmark_in_release": len(bench & set(rel.id)),
        "benchmark_unseen_speakers": len(bench - set(pool.id)),   # held out of the pool entirely
        "benchmark_tier4": len(bench & tier4),
    })
    out = pd.Series(stats, name="value", dtype=object)
    out.to_csv(HERE / "release_stats.csv", index_label="statistic")
    print(out.to_string())


if __name__ == "__main__":
    main()
