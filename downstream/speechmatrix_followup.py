"""Prepare and train the separate SpeechMatrix follow-up; never score tests."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import fcntl
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time

from faster_whisper import WhisperModel
import numpy as np

import full_pool_s2st as pool
import mhubert_s2ut as s2st
import speechmatrix_stage as stage

HERE = stage.HERE
OUT = HERE / "results" / "mhubert_s2ut" / "speechmatrix_followup_v1"
ARMS = ("real100", "real100-plus-full", "real50-plus-sono50")
SEEDS = (61, 62, 63)
CFG = replace(s2st.TrainCfg(), steps=45600, eval_every=1800)
ARCH = s2st.UnitYArch()
SYNTH_SEED = 2026
REAL_REPEATS = 10
ASR_OPTIONS = dict(task="transcribe", beam_size=1, without_timestamps=True, vad_filter=False)


def receipt(path):
    return json.loads(path.read_text())


def digest_files(paths):
    return {str(path): s2st.digest(path) for path in paths}


def inputs(data, probe):
    summary = receipt(data / "stage_summary.json")
    original = receipt(pool.DEFAULT_OUT / "protocol.json")
    pool.verified_preparation(pool.DEFAULT_DATA)
    if summary["complete"] is not True or summary["probe"] != probe:
        raise ValueError("Incomplete stage or probe/full mode does not match the staging receipt")
    if asdict(CFG) != original["training"] or asdict(ARCH) != original["architecture"]:
        raise ValueError("Training settings differ from the completed synthetic comparison")
    originals = {
        Path(s2st.__file__): original["unit_protocol"]["trainer_source"],
        s2st.HUBERT_CKPT: original["unit_protocol"]["hubert"],
        s2st.KMEANS_CKPT: original["unit_protocol"]["kmeans"],
        pool.ASR / "model.bin": original["asr_weights"],
        pool.DEFAULT_DATA / "preparation.json": original["preparation"],
        pool.DEFAULT_DATA / "spanish_units.parquet": receipt(pool.DEFAULT_OUT / "units.json")["sha256"],
    }
    for name, digest in original["vocoder"].items():
        originals[s2st.VOCODER_DIR / name] = digest
    for path, digest in originals.items():
        if s2st.digest(path) != digest:
            raise ValueError(f"Pinned synthetic-comparison input changed: {path}")
    if s2st.digest(Path(stage.__file__)) != receipt(data / "stage_protocol.json")["stage_sha256"]:
        raise ValueError("Stager code doesn't match staging receipt")
    paths = [Path(__file__), HERE / "SPEECHMATRIX_FOLLOWUP_PROPOSAL.md", data / "stage_rows.jsonl",
             data / "stage_summary.json", data / "stage_protocol.json", *held_text_paths(), *held_manifests(),
             *(p for p in sorted(pool.ASR.iterdir()) if p.is_file() and p.name != "model.bin")]
    return {"purpose": "separate exploratory follow-up; training only", "input_hashes": digest_files(paths),
            "synthetic_stack_hashes": {str(p): h for p, h in originals.items()},
            "software": {p: version(p) for p in ("torch", "torchaudio", "soundfile", "faster-whisper", "ctranslate2", "numpy", "pandas", "pyarrow")},
            "training": asdict(CFG), "architecture": asdict(ARCH), "seeds": list(SEEDS), "arms": list(ARMS),
            "asr_revision": pool.ASR.name, "asr": ASR_OPTIONS, "s50_seed": SYNTH_SEED,
            "real_repetitions_in_additive_arm": REAL_REPEATS, "probe": probe,
            "primary_contrast": "real100-plus-full minus real100 on Europarl-ST; report FLEURS as external secondary",
            "positive_interval_rule": "paired 95% cluster intervals above zero in all three seeds, separately per test",
            "training_test_scoring": False}


def held_text_paths():
    root = Path.home() / "europarl-st" / "v1.1" / "en" / "es"
    return [root / split / "segments.en" for split in ("dev", "test")]


def held_manifests():
    return [HERE / "data" / f"epst_en_es_{split}.tsv" for split in ("dev", "test")] + [
        HERE / "data" / "fleurs_eval" / "fleurs_en_es_test.tsv"]


def fingerprint(wave):
    return hashlib.sha256(wave.astype("<f4", copy=False).tobytes()).hexdigest()


def held_overlap_sets():
    manifests = [s2st.pd.read_csv(path, sep="\t") for path in held_manifests()]
    texts = {s2st.normalized_source(line) for path in held_text_paths()
             for line in path.read_text().splitlines()}
    texts.update(manifests[-1].text_en.map(s2st.normalized_source))
    texts.discard("")
    paths = set(s2st.pd.concat(manifests).audio)
    return texts, {fingerprint(s2st.load_waveform_16k(path)) for path in sorted(paths)}


def load_stage(data):
    records = []
    info = receipt(data / "stage_summary.json")
    seen = stage.Selected()
    with (data / "stage_rows.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            if row["status"] != "selected":
                continue
            if not seen.add(row["clips"]):
                raise ValueError("Staged rows contain duplicate or overlapping clips")
            en, es = (data / lang / f"{row['id']}.ogg" for lang in ("en", "es"))
            for lang, path in (("en", en), ("es", es)):
                if s2st.digest(path) != row["clips"][lang]["sha256"]:
                    raise ValueError(f"Staged audio digest changed: {path}")
            records.append({"id": row["id"], "eng_audio": str(en), "spa_audio": str(es),
                            "eng_duration_sec": row["clips"]["en"]["seconds"],
                            "spa_duration_sec": row["clips"]["es"]["seconds"], "alignment_score": row["score"],
                            "en_session": row["clips"]["en"]["session"], "es_session": row["clips"]["es"]["session"]})
    if len(records) != info["counts"]["selected"] or len({row["id"] for row in records}) != len(records):
        raise ValueError("Staged row totals or IDs are inconsistent")
    if not np.isclose(sum(row["eng_duration_sec"] for row in records) / 3600, info["hours"]["en"]):
        raise ValueError("Staged hours do not match receipt")
    return records


def transcript(model, audio, language):
    segments, info = model.transcribe(audio, language=language, **ASR_OPTIONS)
    return " ".join(s.text.strip() for s in segments if s.text.strip()), info.language


def build_transcripts(data, rows, probe):
    journal = data / "transcripts.jsonl"
    if journal.exists():
        with journal.open() as handle:
            saved = [json.loads(line) for line in handle]
    else:
        saved = []
    if len(saved) > len(rows) or any(a["id"] != b["id"] for a, b in zip(saved, rows)):
        raise ValueError("Transcript journal is not aligned with frozen ranked audio")
    if len(saved) == len(rows):
        return saved
    texts, pcm = held_overlap_sets()
    model = WhisperModel(str(pool.ASR), device="cuda", compute_type="float16", local_files_only=True)
    print(f"Transcribing {len(rows) - len(saved):,} remaining EN/ES pairs", flush=True)
    t0 = time.monotonic()
    start = len(saved)
    # Diagnostic sample is fixed in advance, and is not an eligibility signal.
    language_indices = set(np.linspace(0, len(rows) - 1, num=min(28, len(rows)), dtype=int))
    with journal.open("a", buffering=1) as log:
        for i in range(start, len(rows)):
            row = rows[i]
            wav_en, wav_es = (s2st.load_waveform_16k(row[f"{lang}_audio"]) for lang in ("eng", "spa"))
            result = {"id": row["id"], "source_samples": len(wav_en), "status": "eligible"}
            if fingerprint(wav_en) in pcm or fingerprint(wav_es) in pcm:
                result["status"] = "exact_heldout_pcm"
            else:
                text_en, _ = transcript(model, wav_en, "en")
                normalized = s2st.normalized_source(text_en)
                if not normalized:
                    result["status"] = "empty_english_asr"
                elif normalized in texts:
                    result["status"] = "exact_heldout_english_asr_text"
                else:
                    text_es, _ = transcript(model, wav_es, "es")
                    result.update(text_en=text_en, spa_text=text_es)
                    if not s2st.normalized_source(text_es):
                        result["status"] = "empty_spanish_asr"
                if i in language_indices:
                    result["language_probe"] = {lang: list(model.detect_language(audio=wave)[:2])
                                                for lang, wave in (("en", wav_en), ("es", wav_es))}
            log.write(json.dumps(result, ensure_ascii=False) + "\n")
            saved.append(result)
            if (i + 1) % (16 if probe else 512) == 0 or i + 1 == len(rows):
                print(f"  ASR: {i + 1:,}/{len(rows):,} pairs; {time.monotonic() - t0:.1f}s this session", flush=True)
    del model
    s2st.torch.cuda.empty_cache()
    return saved


def required_ctc(tokens):
    return len(tokens) + sum(a == b for a, b in zip(tokens, tokens[1:]))


def encoder_bound(hubert):
    # Fairseq's padding mask groups samples by floor(padded_samples / feature_frames).
    # Compute its largest group over all admissible padded inputs, then derive a
    # conservative per-row lower bound after both stride-2 convolutions.
    sample_counts = np.arange(3 * s2st.SAMPLE_RATE - 1, 20 * s2st.SAMPLE_RATE + 2)
    frames = sample_counts.copy()
    for layer in hubert.feature_extractor.conv_layers:
        conv = layer[0]
        if conv.padding != (0,) or conv.dilation != (1,):
            raise ValueError("Unexpected mHuBERT feature convolution")
        frames = (frames - conv.kernel_size[0]) // conv.stride[0] + 1
    return int(max(sample_counts // frames))


def eligible_rows(data, rows, transcripts):
    tokenizer = s2st.spm.SentencePieceProcessor(model_file=str(pool.DEFAULT_DATA / "spm.model"))
    hubert = s2st.load_mhubert(device="cpu")
    group = encoder_bound(hubert)
    del hubert
    counts = Counter()
    ready = []
    for row, text in zip(rows, transcripts):
        status = text["status"]
        if status == "eligible":
            tokens = tokenizer.encode(text["spa_text"].strip(), out_type=int)
            samples = text["source_samples"]
            if not tokens or len(tokens) > 180 or any(token in (s2st.PAD, s2st.BOS, s2st.EOS) for token in tokens):
                status = "invalid_or_oversized_target_tokens"
            elif not 3 * s2st.SAMPLE_RATE - 1 <= samples <= 20 * s2st.SAMPLE_RATE + 1:
                status = "source_samples_outside_bound"
            elif required_ctc(tokens) > ((samples // group) + 3) // 4:
                status = "encoder_ctc_infeasible"
            else:
                ready.append({**row, "text_en": text["text_en"], "spa_text": text["spa_text"],
                              "text_tokens": len(tokens), "source_samples": samples, "origin": "real"})
        counts[status] += 1
    if not ready:
        raise ValueError("No viable transcripts")
    frame = s2st.pd.DataFrame(ready)
    units_path = data / "real_units.parquet"
    pool.frozen_json(data / "unit_inputs.json", {
        "ids": hashlib.sha256("\n".join(frame.id).encode()).hexdigest(),
        "transcripts": s2st.digest(data / "transcripts.jsonl"), "group_bound_samples": group,
    })
    s2st.extract_spanish_units_gpu(frame, units_path, batch_size=16)
    units = s2st.pd.read_parquet(units_path)
    if units.id.duplicated().any() or set(units.id) != set(frame.id):
        raise ValueError("Missing, extra or duplicate real unit IDs")
    keep = []
    for row in frame.merge(units, on="id", validate="one_to_one", sort=False).itertuples(index=False):
        seq = [int(value) for value in row.tgt_units.split()]
        # Don't depend on which other rows happen to trigger batch interpolation.
        feasible = (bool(seq) and min(seq) >= s2st.UNIT_OFFSET and max(seq) < ARCH.vocab_units
                    and required_ctc(seq) <= ARCH.unit_upsample * (row.text_tokens + 1))
        keep.append(feasible)
        if not feasible:
            counts["unit_ctc_infeasible"] += 1
            counts["eligible"] -= 1
    return frame.loc[keep].reset_index(drop=True), units, dict(counts)


def prefix_hours(frame, hours):
    seconds = frame.eng_duration_sec.cumsum()
    if frame.empty or seconds.iloc[-1] < hours * 3600:
        raise ValueError(f"Insufficient eligible real source hours for {hours} h: {frame.eng_duration_sec.sum()/3600:.3f}")
    return frame.iloc[:1 + int(seconds.searchsorted(hours * 3600))].copy()


def gpu_batch_probe(frame, units, data):
    if frame.empty:
        raise ValueError("No rows available for the trainer compatibility probe")
    sample = frame.iloc[np.linspace(0, len(frame) - 1, num=min(24, len(frame)), dtype=int)]
    path = data / "ctc_probe.tsv"
    stage.atomic(path, sample.to_csv(sep="\t", index=False).encode())
    ds = s2st.SonoroNovaS2STDataset(path, units, pool.DEFAULT_DATA / "spm.model")
    t = s2st.torch
    hubert = s2st.load_mhubert(device="cuda")
    model = s2st.UnitYS2STModel(ARCH).to("cuda").eval()
    with t.inference_mode(), t.amp.autocast("cuda", dtype=t.bfloat16):
        for i in range(0, len(ds), 4):
            wave, pad, text_in, text_out, in_len, raw, raw_len, unit, u_len = (
                x.to("cuda") for x in s2st.collate_s2st([ds[j] for j in range(i, min(i + 4, len(ds)))])
            )
            feats, fpad = s2st.extract_hubert_multilayer(hubert, wave, pad)
            output = model(feats, fpad, text_in, in_len, min_unit_up_len=int(u_len.max()) + 8)
            for labels, lengths, outputs in ((raw, raw_len, output["enc_lengths"]),
                                              (unit, u_len, output["unit_up_lengths"])):
                for seq, n, available in zip(labels.tolist(), lengths.tolist(), outputs.tolist()):
                    if required_ctc(seq[:n]) > available:
                        raise ValueError("A sampled batch violates a CTC target length bound")
            loss, parts = s2st.compute_unity_loss(output, text_out, raw, raw_len, unit, u_len, CFG)
            if not t.isfinite(loss).item() or min(parts["enc_ctc_loss"], parts["unit_ctc_loss"]) <= 0:
                raise ValueError("A sampled batch produced a nonfinite loss or zero CTC loss")
    del hubert, model
    t.cuda.empty_cache()
    return len(sample)


def checked_outputs(data, info):
    for name, digest in info["files"].items():
        if s2st.digest(data / name) != digest:
            raise ValueError(f"Prepared follow-up artifact changed: {name}")
    return info


def replay_exposure(manifest, units_path, seed, best_step):
    ds = s2st.SonoroNovaS2STDataset(manifest, units_path, pool.DEFAULT_DATA / "spm.model")
    origin_by_id = s2st.pd.read_csv(manifest, sep="\t", usecols=["id", "eng_audio", "origin"])
    origin_by_audio = origin_by_id.drop_duplicates("eng_audio").set_index("eng_audio").origin.to_dict()
    origin = np.array([origin_by_audio[path] == "real" for path in ds.eng_paths], dtype=np.int64)
    durations = np.array(ds.durations)
    tokens = np.array([len(seq) for seq in ds.text_ids])
    units = np.array([len(seq) for seq in ds.unit_ids])
    sampler = s2st.AudioBudgetBatchSampler(ds.durations, max_batch_sec=CFG.max_batch_sec,
                                          max_utterances=CFG.max_utterances, seed=seed)
    checkpoints = {best_step * CFG.grad_accum, CFG.steps * CFG.grad_accum}
    seen = np.zeros((2, 4))
    snapshots = {}
    n = 0
    while n < max(checkpoints):
        for batch in sampler:
            kinds = origin[batch]
            for j, weights in enumerate((None, durations[batch], tokens[batch], units[batch])):
                seen[:, j] += np.bincount(kinds, weights=weights, minlength=2)
            n += 1
            if n in checkpoints:
                snapshots[str(n // CFG.grad_accum)] = {
                    name: {"utterances": int(v[0]), "manifest_source_hours": v[1] / 3600,
                           "source_16k_samples_estimated": round(v[1] * s2st.SAMPLE_RATE),
                           "spanish_text_tokens": int(v[2]), "spanish_units": int(v[3])}
                    for name, v in zip(("synthetic", "real"), seen)}
            if n >= max(checkpoints):
                break
    return {"source": "deterministic sampler replay; times use manifest duration", "updates": snapshots}


def prepare(data, probe):
    payload = inputs(data, probe)
    pool.frozen_json(data / "followup_protocol.json", payload)
    output = data / "prepared.json"
    if output.exists():
        return checked_outputs(data, receipt(output))
    rows = load_stage(data)
    transcripts = build_transcripts(data, rows, probe)
    real, units, counts = eligible_rows(data, rows, transcripts)
    print(f"Eligible after ASR and CTC: {len(real):,} pairs, {real.eng_duration_sec.sum()/3600:.3f} h; {counts}", flush=True)
    usage = {"eligible_counts": counts, "staged_rows": len(rows),
             "eligible_source_hours": float(real.eng_duration_sec.sum()) / 3600,
             "language_probe": [x["language_probe"] for x in transcripts if "language_probe" in x],
             "overlap_scope": "held-out Europarl dates at stage, exact 16 kHz PCM, exact normalized EN ASR vs human source text; no near-match or pretraining audit"}
    usage["gpu_batch_probe_rows"] = gpu_batch_probe(real, data / "real_units.parquet", data)
    if probe:
        usage["files"] = {name: s2st.digest(data / name) for name in ("transcripts.jsonl", "real_units.parquet", "ctc_probe.tsv")}
        pool.frozen_json(output, usage)
        return usage
    real100 = prefix_hours(real, 100)
    real50 = prefix_hours(real100, 50)
    synth100, synthfull = (s2st.pd.read_csv(pool.DEFAULT_DATA / f"{arm}.tsv", sep="\t").assign(origin="synthetic")
                          for arm in pool.ARMS)
    if not set(synth100.id).issubset(set(synthfull.id)) or set(real100.id) & set(synthfull.id):
        raise ValueError("Expected nested synthetic membership and disjoint real/synthetic IDs")
    synth50 = pool.matched_subset(synth100, 50, seed=SYNTH_SEED)
    full_units = s2st.pd.read_parquet(pool.DEFAULT_DATA / "spanish_units.parquet")
    all_units = s2st.pd.concat([units[units.id.isin(real100.id)], full_units], ignore_index=True)
    if all_units.id.duplicated().any() or set(all_units.id) != set(real100.id) | set(synthfull.id):
        raise ValueError("Combined unit cache does not cover unique training IDs exactly")
    tmp = data / "combined_units.tmp.parquet"
    all_units.to_parquet(tmp, index=False)
    tmp.replace(data / "combined_units.parquet")
    conditions = (real100, s2st.pd.concat([real100] * REAL_REPEATS + [synthfull], ignore_index=True),
                  s2st.pd.concat([real50, synth50], ignore_index=True))
    usage["arms"] = {}
    for arm, frame in zip(ARMS, conditions):
        # Explicit columns avoid writing artificial missing labels for synthetic rows.
        train = frame[["id", "eng_audio", "spa_audio", "eng_duration_sec", "spa_text", "origin"]]
        stage.atomic(data / f"{arm}.tsv", train.to_csv(sep="\t", index=False).encode())
        usage["arms"][arm] = {"rows": len(train),
                              "unique_hours": (train.drop_duplicates("id").groupby("origin").eng_duration_sec.sum()/3600).to_dict(),
                              "nominal_hours_with_repetitions": (train.groupby("origin").eng_duration_sec.sum()/3600).to_dict()}
    usage["real_target_hours"] = {"real100": float(real100.spa_duration_sec.sum())/3600,
                                "real50": float(real50.spa_duration_sec.sum())/3600}
    stage.atomic(data / "real100_provenance.tsv", real100.to_csv(sep="\t", index=False).encode())
    names = ["combined_units.parquet", "real100_provenance.tsv", "transcripts.jsonl", "real_units.parquet",
             *(f"{arm}.tsv" for arm in ARMS)]
    usage["files"] = {name: s2st.digest(data / name) for name in names}
    pool.frozen_json(output, usage)
    return usage


def train(data, out):
    prepared = checked_outputs(data, receipt(data / "prepared.json"))
    pool.frozen_json(out / "queue_protocol.json", {"preparation": s2st.digest(data / "prepared.json"),
                     "protocol": s2st.digest(data / "followup_protocol.json"), "arms": prepared["arms"]})
    hubert = s2st.load_mhubert(device="cuda")
    selections = []
    for arm in ARMS:
        manifest = data / f"{arm}.tsv"
        for seed in SEEDS:
            s2st.write_json(out / "status.json", {"stage": "training", "arm": arm, "seed": seed})
            summary = s2st.train_arm(arm, seed, manifest, data / "combined_units.parquet",
                                    pool.DEFAULT_DATA / "spm.model", pool.DEFAULT_DATA / "dev.tsv",
                                    out / arm / f"seed{seed}", CFG, ARCH, hubert, device="cuda")
            if (summary["steps"] != CFG.steps or summary["manifest_sha256"] != prepared["files"][manifest.name]
                    or s2st.digest(Path(summary["best_checkpoint"])) != summary["best_checkpoint_sha256"]):
                raise ValueError(f"Training or checkpoint provenance mismatch: {arm} / {seed}")
            exposure_path = out / arm / f"seed{seed}" / "exposure.json"
            if exposure_path.exists():
                exposure = receipt(exposure_path)
            else:
                exposure = replay_exposure(manifest, data / "combined_units.parquet", seed, summary["selected_best_step"])
                if sum(v["utterances"] for v in exposure["updates"][str(CFG.steps)].values()) != summary["utterances_seen"]:
                    raise ValueError(f"Sampler replay did not match recorded exposure: {arm} / {seed}")
                pool.frozen_json(exposure_path, exposure)
            selections.append(summary)
    pool.frozen_json(out / "selections.json", {"runs": selections, "test_scoring_started": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("probe", "prepare", "run"))
    parser.add_argument("--data", type=Path, default=stage.DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    data, out = args.data.resolve(), args.out.resolve()
    if not data.is_dir():
        raise FileNotFoundError(data)
    pool.require_cuda()
    s2st.torch.set_num_threads(2)
    if args.command != "probe":
        out.mkdir(parents=True, exist_ok=True)
    with (pool.DEFAULT_DATA / ".gpu.lock").open("a") as gpu, (data / ".stage.lock").open("a") as staging:
        for lock in (gpu, staging):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == "probe":
            info = prepare(data, probe=True)
            print(json.dumps(info, indent=2), flush=True)
            return
        with (out / ".queue.lock").open("a") as queue:
            fcntl.flock(queue, fcntl.LOCK_EX | fcntl.LOCK_NB)
            status = out / "status.json"
            try:
                s2st.write_json(status, {"stage": "preparing"})
                result = prepare(data, probe=False)
                print(json.dumps(result["arms"], indent=2), flush=True)
                if args.command == "run":
                    train(data, out)
                s2st.write_json(status, {"stage": "training_complete" if args.command == "run" else "prepared",
                                        "test_scoring_started": False})
            except Exception as error:
                s2st.write_json(status, {"stage": "failed", "error": str(error), "test_scoring_started": False})
                raise


if __name__ == "__main__":
    main()