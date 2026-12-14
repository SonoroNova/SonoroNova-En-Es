"""One-seed development comparison: 100 matched hours vs all eligible tiers."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import fcntl
import json
from pathlib import Path
import shutil

import mhubert_s2ut as s2st
from full_pool_preflight import audit_pool


ARMS = ("scale-100h", "scale-full")
DEFAULT_DATA = s2st.HERE / "data/mhubert_full_pool"
DEFAULT_OUT = s2st.HERE / "results/mhubert_s2ut/full_pool_dev_v1"
ASR = (Path.home() / ".cache/huggingface/hub/models--Systran--faster-whisper-large-v3"
       / "snapshots/edaa852ec7e145841d8ffdb056a99866b5f0a478")


def matched_subset(frame, hours: float, seed: int):
    """Nested subset with source hours proportional to the full pool's tiers."""
    seconds = frame.eng_duration_sec.sum()
    if not 0 < hours * 3600 <= seconds:
        raise ValueError(f"Requested {hours} h from a {seconds / 3600:.2f} h pool")
    chunks = []
    for _, tier in frame.groupby("quality_tier", sort=True):
        ordered = tier.sample(frac=1, random_state=seed)
        cutoff = hours * 3600 * ordered.eng_duration_sec.sum() / seconds
        count = (ordered.eng_duration_sec.cumsum() < cutoff).sum() + 1
        chunks.append(ordered.iloc[:count])
    return s2st.pd.concat(chunks).sort_index()


def verified_preparation(directory: Path):
    report_file = directory / "preparation.json"
    if not report_file.is_file():
        raise ValueError("Missing preparation receipt; run prepare first")
    report = json.loads(report_file.read_text())
    expected = {*[f"{arm}.tsv" for arm in ARMS], "spm.model", "dev.tsv"}
    if set(report["files"]) != expected:
        raise ValueError("Unexpected preparation receipt contents")
    for name, sha in report["files"].items():
        if s2st.digest(directory / name) != sha:
            raise ValueError(f"Prepared input changed: {name}")
    return report


def prepare(directory: Path):
    if (directory / "preparation.json").is_file():
        return verified_preparation(directory)
    full, audit = audit_pool()
    small = matched_subset(full, 100, seed=2026)
    directory.mkdir(parents=True, exist_ok=True)
    arms = dict(zip(ARMS, (small, full)))
    manifest_names = []
    for name, frame in arms.items():
        path = directory / f"{name}.tsv"
        frame.to_csv(path, sep="\t", index=False)
        manifest_names.append(path.name)
    dev = s2st.DATA_DIR / "epst_dev_probe256.tsv"
    if len(s2st.pd.read_csv(dev, sep="\t")) != 256:
        raise ValueError("Expected the existing 256-utterance Europarl dev probe")
    shutil.copyfile(dev, directory / "dev.tsv")

    # Fit once on the smaller arm so it sees no text from full-only training rows.
    s2st.spm.SentencePieceTrainer.train(
        sentence_iterator=(" ".join(text.split()) for text in small.spa_text),
        model_prefix=str(directory / "spm"), model_type="bpe", vocab_size=1024,
        character_coverage=0.9995, shuffle_input_sentence=False, num_threads=1,
        pad_id=s2st.PAD, bos_id=s2st.BOS, eos_id=s2st.EOS, unk_id=s2st.UNK,
    )
    report = {
        "audit": audit, "subset_seed": 2026, "tokenizer_fit_arm": ARMS[0],
        "arms": {name: {"rows": len(frame),
                        "tier_hours": (frame.groupby("quality_tier").eng_duration_sec.sum() / 3600).to_dict()}
                 for name, frame in arms.items()},
        "files": {name: s2st.digest(directory / name)
                  for name in (*manifest_names, "spm.model", "dev.tsv")},
    }
    s2st.write_json(directory / "preparation.json", report)
    return report


def require_cuda():
    if not s2st.torch.cuda.is_available() or not s2st.torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support is required; no CPU fallback")


def frozen_json(path: Path, payload: dict):
    if path.is_file() and json.loads(path.read_text()) != payload:
        raise ValueError(f"Pinned inputs or settings changed: {path}; use a fresh directory")
    if not path.is_file():
        s2st.write_json(path, payload)


def run(directory: Path, out: Path, seed: int, steps: int, eval_every: int):
    require_cuda()
    verified_preparation(directory)
    out.mkdir(parents=True, exist_ok=True)
    with (directory / ".gpu.lock").open("a") as lock, (out / ".queue.lock").open("a") as out_lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(out_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_locked(directory, out, seed, steps, eval_every)


def run_locked(directory: Path, out: Path, seed: int, steps: int, eval_every: int):
    from faster_whisper import WhisperModel

    arch = s2st.UnitYArch()
    cfg = replace(s2st.TrainCfg(), steps=steps, eval_every=eval_every)
    tokenizer, dev = directory / "spm.model", directory / "dev.tsv"
    units = directory / "spanish_units.parquet"
    full_tsv = directory / f"{ARMS[1]}.tsv"
    unit_spec = {
        "manifest": s2st.digest(full_tsv),
        "trainer_source": s2st.digest(Path(s2st.__file__)),
        "hubert": s2st.digest(s2st.HUBERT_CKPT), "kmeans": s2st.digest(s2st.KMEANS_CKPT),
        "batch_size": 16, "device": "cuda", "python_torch": str(s2st.torch.__version__),
    }
    unit_spec_path = directory / "unit_protocol.json"
    if not unit_spec_path.is_file() and (units.exists() or units.with_suffix(".partial.parquet").exists()):
        raise ValueError("Unit cache exists without provenance; use a fresh data directory")
    frozen_json(unit_spec_path, unit_spec)
    protocol = {
        "seed": seed, "arms": list(ARMS), "architecture": asdict(arch), "training": asdict(cfg),
        "preparation": s2st.digest(directory / "preparation.json"), "unit_protocol": unit_spec,
        "launcher": s2st.digest(Path(__file__)), "asr_revision": ASR.name,
        "asr_weights": s2st.digest(ASR / "model.bin"),
        "vocoder": {name: s2st.digest(s2st.VOCODER_DIR / name) for name in ("g_00500000", "config.json")},
        "selection": "highest lowercase Pass-1 BLEU on Europarl dev, beam 2; ties keep earlier",
        "readout": "lowercase ASR-BLEU on the same dev probe, beam 4; no test evaluation",
    }
    frozen_json(out / "protocol.json", protocol)
    status = out / "status.json"
    stage = "unit_extraction"
    try:
        s2st.write_json(status, {"state": "running", "stage": stage})
        frame = s2st.pd.read_csv(full_tsv, sep="\t", usecols=["id", "spa_audio", "eng_duration_sec"])
        unit_info = s2st.extract_spanish_units_gpu(frame, units, batch_size=16)
        if unit_info["rows"] != len(frame):
            raise ValueError("Full-pool unit count does not match the manifest")
        frozen_json(out / "units.json", {"rows": unit_info["rows"], "sha256": unit_info["sha256"]})
        del frame

        hubert = s2st.load_mhubert(device="cuda")
        runs = {}
        for arm in ARMS:
            stage = f"train:{arm}"
            s2st.write_json(status, {"state": "running", "stage": stage})
            runs[arm] = s2st.train_arm(
                arm, seed, directory / f"{arm}.tsv", units, tokenizer, dev,
                out / arm, cfg, arch, hubert=hubert, device="cuda",
            )
        s2st.torch.cuda.empty_cache()
        stage = "dev_readout"
        s2st.write_json(status, {"state": "running", "stage": stage})
        vocoder = s2st.load_spanish_vocoder(device="cuda")
        asr = WhisperModel(str(ASR), device="cuda", compute_type="float16", local_files_only=True)
        results, predictions = {}, {}
        for arm, summary in runs.items():
            dev_out = out / arm / "dev"
            checkpoint = Path(summary["best_checkpoint"])
            if s2st.digest(checkpoint) != summary["best_checkpoint_sha256"]:
                raise ValueError(f"Selected checkpoint changed: {arm}")
            results[arm] = s2st.evaluate_checkpoint_full(
                checkpoint, tokenizer, dev, "europarl_dev_probe256", dev_out,
                hubert=hubert, vocoder_tuple=vocoder, whisper_model=asr,
                beam_size=4, device="cuda",
            )
            predictions[arm] = s2st.pd.read_csv(dev_out / "predictions.tsv", sep="\t", keep_default_na=False)
        small, full = (predictions[arm] for arm in ARMS)
        shared = ["audio", "reference", "speech_id"]
        if not small[shared].equals(full[shared]):
            raise ValueError("Development predictions do not align")
        contrast = s2st.paired_bootstrap(
            small.asr_hypothesis.tolist(), full.asr_hypothesis.tolist(), small.reference.tolist(),
            groups=small.speech_id.tolist(), lowercase=True,
        )
        s2st.write_json(out / "comparison.json", {
            "scope": "exploratory one-seed development comparison; not a final test result",
            "runs": runs, "dev": results, "full_minus_100h_asr_bleu": contrast,
        })
        s2st.write_json(status, {"state": "complete", "stage": stage})
    except Exception as error:
        s2st.write_json(status, {"state": "failed", "stage": stage, "error": str(error)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "check", "run"))
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=61)
    parser.add_argument("--steps", type=int, default=45600)
    parser.add_argument("--eval-every", type=int, default=1800)
    args = parser.parse_args()
    data = args.data_dir.resolve()
    if args.command == "run":
        if min(args.steps, args.eval_every) < 1:
            parser.error("--steps and --eval-every must be positive")
        run(data, args.out.resolve(), args.seed, args.steps, args.eval_every)
    else:
        report = prepare(data) if args.command == "prepare" else verified_preparation(data)
        print(json.dumps(report["arms"], indent=2))


if __name__ == "__main__":
    main()