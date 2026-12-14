"""Frozen downstream protocol: final evaluation and real-data controls.

No command runs on import. The protocol must be committed before test scoring.
"""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import tempfile

import pandas as pd
import sacrebleu

import full_pool_s2st as pool
import mhubert_s2ut as s2st

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "FINAL_PROTOCOL.md"
OUT = HERE / "results/mhubert_s2ut/final_protocol"
SEED_OUT = {61: HERE / "results/mhubert_s2ut/full_pool_dev_v1",
            62: HERE / "results/mhubert_s2ut/full_pool_seed62",
            63: HERE / "results/mhubert_s2ut/full_pool_seed63"}
TESTS = {"europarl": (s2st.EP_TEST_TSV, 1267),
         "fleurs": (s2st.FLEURS_TEST_TSV, 643)}
ARMS = ("scale-100h", "scale-full", "real", "real-plus-sono")


def committed_protocol():
    """Require the actual protocol file to match the committed HEAD version."""
    root = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=HERE, text=True).strip())
    rel = PROTOCOL.relative_to(root).as_posix()
    try:
        version = subprocess.check_output(["git", "show", f"HEAD:{rel}"], cwd=root)
    except subprocess.CalledProcessError as exc:
        raise ValueError("FINAL_PROTOCOL.md must be committed before test scoring") from exc
    if version != PROTOCOL.read_bytes():
        raise ValueError("FINAL_PROTOCOL.md differs from the committed version")
    return subprocess.check_output(["git", "log", "-1", "--format=%H", "--", rel], cwd=root, text=True).strip()


def validated_manifest(path, expected):
    df = pd.read_csv(path, sep="\t", keep_default_na=False)
    if len(df) != expected or not {"audio", "reference", "speech_id"}.issubset(df.columns):
        raise ValueError(f"Invalid test manifest {path}")
    if df[["audio", "reference", "speech_id"]].astype(str).apply(lambda c: c.str.strip().eq("")).any().any():
        raise ValueError(f"Missing test audio/reference/cluster in {path}")
    if df.speech_id.nunique() < 2 or not all(Path(p).is_file() for p in df.audio):
        raise ValueError(f"Missing audio or insufficient test clusters in {path}")
    return df


def checkpoint(seed, arm):
    root = SEED_OUT[seed] / arm if arm.startswith("scale-") else OUT / "training" / f"seed{seed}" / arm
    summary = json.loads((root / "train_summary.json").read_text())
    path = root / "best.pt"
    if (summary["seed"] != seed or summary["arm"] != arm or summary["steps"] != 45600
            or s2st.digest(path) != summary["best_checkpoint_sha256"]):
        raise ValueError(f"Invalid selected checkpoint: {path}")
    return path, summary


def _predictions(path):
    df = pd.read_csv(path, sep="\t", keep_default_na=False)
    if not {"audio", "reference", "speech_id", "asr_hypothesis"}.issubset(df.columns):
        raise ValueError(f"Invalid predictions: {path}")
    return df


def contrast(a, b):
    a, b = _predictions(a), _predictions(b)
    if not a[["audio", "reference", "speech_id"]].equals(b[["audio", "reference", "speech_id"]]):
        raise ValueError("Prediction rows or cluster labels do not align")
    return s2st.paired_bootstrap(a.asr_hypothesis.tolist(), b.asr_hypothesis.tolist(),
                                 a.reference.tolist(), n_boot=1000, groups=a.speech_id.tolist(),
                                 lowercase=True)


def utterance_scores(predictions, path):
    df = _predictions(predictions)
    metric = sacrebleu.metrics.BLEU(lowercase=True, effective_order=True)
    df["sentence_asr_bleu_lc"] = [metric.sentence_score(h, [r]).score
                                   for h, r in zip(df.asr_hypothesis, df.reference)]
    df.to_csv(path, sep="\t", index=False)


def evaluate(seeds, arms):
    commit = committed_protocol()
    pool.require_cuda()
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("Seeds must be unique and nonempty")
    if arms != list(ARMS[:2]) and set(arms) != set(ARMS):
        raise ValueError("Evaluate both synthetic arms or all four arms together")
    if seeds != [61]:
        e1_file = OUT / "eval/61_synthetic/comparison.json"
        if not e1_file.is_file():
            raise ValueError("Score seed 61 first to apply the frozen E1 stop rule")
        e1 = json.loads(e1_file.read_text())
        if e1["protocol_commit"] != commit or e1["e1_stop_rule"] != "not triggered":
            raise ValueError("E1 stop rule was triggered or its protocol differs")
    pool.verified_preparation(pool.DEFAULT_DATA)
    reference = json.loads((SEED_OUT[61] / "protocol.json").read_text())
    if s2st.digest(Path(s2st.__file__)) != reference["unit_protocol"]["trainer_source"]:
        raise ValueError("Evaluator source differs from the seed-61 trainer; refusing mixed implementations")
    if s2st.digest(pool.ASR / "model.bin") != reference["asr_weights"]:
        raise ValueError("ASR weights differ from seed 61")
    for name, sha in reference["vocoder"].items():
        if s2st.digest(s2st.VOCODER_DIR / name) != sha:
            raise ValueError(f"Vocoder asset differs from seed 61: {name}")
    for seed in seeds:
        current = json.loads((SEED_OUT[seed] / "protocol.json").read_text())
        if current != {**reference, "seed": seed}:
            raise ValueError(f"Seed {seed} training protocol differs from seed 61")
    for path, n in TESTS.values():
        validated_manifest(path, n)
    required = {(seed, arm): checkpoint(seed, arm) for seed in seeds for arm in arms}
    if seeds == [61] and set(arms) == set(ARMS[:2]):
        if [required[61, arm][1]["selected_best_step"] for arm in arms] != [39600, 45600]:
            raise ValueError("Seed 61 checkpoint selections do not match frozen protocol")
    receipt = {"protocol_commit": commit, "protocol_sha256": s2st.digest(PROTOCOL),
               "seeds": seeds, "arms": arms,
               "checkpoints": {f"{seed}/{arm}": s2st.digest(path)
                               for (seed, arm), (path, _) in required.items()},
               "test_manifests": {k: s2st.digest(v[0]) for k, v in TESTS.items()},
               "tokenizer": s2st.digest(pool.DEFAULT_DATA / "spm.model")}
    folder = OUT / "eval" / ("-".join(map(str, seeds)) + "_" + ("all" if len(arms) == 4 else "synthetic"))
    folder.mkdir(parents=True, exist_ok=True)
    scratch = folder / "scratch"
    scratch.mkdir(exist_ok=True)
    tempfile.tempdir = str(scratch)
    pool.frozen_json(folder / "frozen_selection.json", receipt)
    with (pool.DEFAULT_DATA / ".gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        hubert = s2st.load_mhubert(device="cuda")
        vocoder = s2st.load_spanish_vocoder(device="cuda")
        from faster_whisper import WhisperModel
        asr = WhisperModel(str(pool.ASR), device="cuda", compute_type="float16", local_files_only=True)
        all_results = {}
        for seed in seeds:
            for arm in arms:
                for test, (manifest, _) in TESTS.items():
                    result_dir = folder / f"seed{seed}" / arm / test
                    scorefile = result_dir / "evaluation.json"
                    if not scorefile.is_file():
                        s2st.evaluate_checkpoint_full(required[seed, arm][0], pool.DEFAULT_DATA / "spm.model",
                                                      manifest, test, result_dir, hubert=hubert,
                                                      vocoder_tuple=vocoder, whisper_model=asr,
                                                      beam_size=4, device="cuda")
                    result = json.loads(scorefile.read_text())
                    if result["checkpoint_sha256"] != receipt["checkpoints"][f"{seed}/{arm}"] or result["test_manifest_sha256"] != receipt["test_manifests"][test]:
                        raise ValueError("Existing evaluation artifacts have different provenance")
                    utterance_scores(result_dir / "predictions.tsv", result_dir / "utterance_scores.tsv")
                    all_results[f"{seed}/{arm}/{test}"] = result
        contrasts = []
        comparisons = [("scale-100h", "scale-full")]
        if set(arms) == set(ARMS):
            comparisons.extend([("real", "real-plus-sono"), ("real", "scale-full")])
        for test in TESTS:
            for a, b in comparisons:
                per_seed = []
                for seed in seeds:
                    paths = [folder / f"seed{seed}" / arm / test / "predictions.tsv" for arm in (a, b)]
                    per_seed.append({"seed": seed, **contrast(*paths)})
                deltas = [r["delta"] for r in per_seed]
                contrasts.append({"test": test, "a": a, "b": b, "per_seed": per_seed,
                                  "mean_delta": float(s2st.np.mean(deltas)),
                                  "sd_delta": float(s2st.np.std(deltas, ddof=1)) if len(deltas) > 1 else None,
                                  "claim_rule_met": len(per_seed) == 3 and all(r["ci_lo"] > 0 for r in per_seed)})
        scores = []
        for arm in arms:
            for test in TESTS:
                entry = {"arm": arm, "test": test}
                for section, metric in (("s2st", "bleu_lc"), ("s2st", "bleu"),
                                        ("s2st", "chrf2"), ("pass1_s2t", "bleu_lc")):
                    values = [all_results[f"{seed}/{arm}/{test}"][section][metric] for seed in seeds]
                    entry[f"{section}_{metric}"] = {"values": values, "mean": float(s2st.np.mean(values)),
                        "sd": float(s2st.np.std(values, ddof=1)) if len(values) > 1 else None}
                scores.append(entry)
        e1 = next(c for c in contrasts if c["test"] == "europarl" and c["a"] == "scale-100h")
        report = {"protocol_commit": commit, "scores": scores, "contrasts": contrasts,
                  "e1_stop_rule": "skip E2" if seeds == [61] and e1["mean_delta"] <= 0 else "not triggered"}
        s2st.write_json(folder / "comparison.json", report)
        print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("evaluate",))
    parser.add_argument("--seeds", nargs="+", type=int, choices=(61, 62, 63), default=[61])
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS[:2]))
    args = parser.parse_args()
    evaluate(args.seeds, args.arms)


if __name__ == "__main__":
    main()