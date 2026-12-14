"""CPU-only full/tier feasibility audit using v1 eligibility; no training or unit extraction."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics

import pandas as pd
import soundfile as sf

from mhubert_s2ut import digest, normalized_source, write_json

HERE = Path(__file__).resolve().parent


def check(row):
    try:
        en, es = sf.info(row.eng_audio), sf.info(row.spa_audio)
    except (OSError, RuntimeError):
        return 'missing_or_unreadable', 0.
    if min(en.frames, es.frames) < 400 or not (1 <= en.duration <= 20 and .5 <= es.duration <= 26):
        return 'wave_duration', 0.
    if abs(en.duration - row.eng_duration_sec) > .2:
        return 'source_duration_mismatch', 0.
    return 'eligible', en.duration


def audit_pool():
    """Return the eligible rows with measured durations and their audit report."""
    manifest = HERE/'manifests/sonoronova_release.csv'
    data = pd.read_csv(manifest, usecols=['id','quality_tier','eng_audio','spa_audio','eng_duration_sec','spa_text','text_en'])
    if data.id.isna().any() or data.id.duplicated().any():
        raise ValueError('Non-unique input IDs')
    benchmark = pd.read_csv(HERE.parent.parent/'eval_csv_updated/eval_results_Kokoro_output_MiLMMT-46-12B-v0.1.csv', usecols=['File'])
    held = set(pd.read_csv(HERE/'data/fleurs_eval/fleurs_en_es_test.tsv', sep='\t', usecols=['text_en']).text_en.map(normalized_source))
    for split in ('dev','test'):
        path = Path.home()/f'europarl-st/v1.1/en/es/{split}/segments.en'
        held.update(map(normalized_source, path.read_text().splitlines()))
    in_bench = data.id.isin(set(benchmark.File.astype(str)))
    in_text = ~in_bench & data.text_en.fillna('').map(normalized_source).isin(held)
    eligible = (~in_bench & ~in_text & data.eng_duration_sec.between(1,20) & data.quality_tier.isin([1,2,3]) &
                data[['eng_audio','spa_audio','spa_text']].notna().all(axis=1) & data.spa_text.fillna('').str.strip().ne(''))
    frame = data.loc[eligible]; counts, durations, failed = Counter(), Counter(), Counter()
    indices, measured = [], []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for i in range(0, len(frame), 1024):
            chunk = frame.iloc[i:i+1024]
            for idx, tier, (status, sec) in zip(
                chunk.index, chunk.quality_tier, ex.map(check, chunk.itertuples(index=False))
            ):
                if status == 'eligible':
                    counts[int(tier)] += 1; durations[int(tier)] += sec
                    indices.append(idx)
                    measured.append(sec)
                else:
                    failed[status] += 1
    statsdir = HERE/'results/mhubert_s2ut/study_v1/runs'
    runs = [json.loads(p.read_text()) for p in sorted(statsdir.glob('scale-250h-seed*/train_summary.json'))]
    if len(runs)!=3 or any(r['steps']!=3600 for r in runs):
        raise ValueError('Missing v1 250h timing references')
    processed = statistics.mean(r['source_hours_seen'] for r in runs)
    seconds = statistics.mean(r['wall_seconds'] for r in runs)
    full = sum(durations.values())/3600
    report = {'scope':'v1 local canonicalized CSV and waveform headers, not a re-audit of every published artifact',
        'manifest_sha256':digest(manifest), 'local_input_rows':len(data),'overlap_benchmark':int(in_bench.sum()),
        'overlap_text_after_ids':int(in_text.sum()), 'remaining_metadata_exclusions':int((~in_bench & ~in_text & ~eligible).sum()),
        'failed_header_checks':dict(failed), 'eligible_rows_per_tier':dict(counts),
        'eligible_source_hours_per_tier':{t:s/3600 for t,s in durations.items()}, 'eligible_full_hours':full,
        'tier3_allows_150h':durations[3] >= 150*3600, 'v1_250h_logged_exposure_per_3600':processed,
        'v1_250h_wall_seconds_per_3600':seconds, 'projection_old_trainer_only':{
            'updates':43250,'source_hours_seen':processed*43250/3600,
            'eligible_full_pass_equivalents':processed*43250/3600/full,
            'h_per_run':seconds*(43250/3600)/3600,
            'exclusions':'extrapolation; excludes new unit prep and final test inference; new architecture needs own timer'}}
    if sum(counts.values())+sum(failed.values()) != len(frame):
        raise AssertionError('Eligibility accounting mismatch')
    retained = frame.loc[indices].copy()
    retained['eng_duration_sec'] = measured
    return retained, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    _, report = audit_pool()
    write_json(args.out, report)
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()