"""Score the nine frozen SpeechMatrix checkpoints, without training or rescoring synthetic arms."""

import argparse
from dataclasses import asdict
import fcntl
from importlib.metadata import version
from pathlib import Path
from statistics import mean, stdev

import final_downstream as frozen
import full_pool_s2st as pool
import mhubert_s2ut as s2st
import speechmatrix_followup as followup

EVAL = followup.OUT / "eval"
ARCHIVE = frozen.OUT / "eval/61-62-63_synthetic"
CLUSTERS = {"europarl": 127, "fleurs": 348}
IDENTITY = ["audio", "reference", "speech_id"]
METRICS = (("s2st", "bleu_lc"), ("s2st", "bleu"), ("s2st", "chrf2"), ("pass1_s2t", "bleu_lc"))
CONTRASTS = (("additive", "real100", "real100-plus-full"),
             ("replacement", "real100", "real50-plus-sono50"))
BEAM, BATCH, AUDIO_SAMPLES = 4, 8, 5


def load_runs(training):
    status = followup.receipt(followup.OUT / "status.json")
    selection = followup.receipt(followup.OUT / "selections.json")
    receipt = followup.receipt(followup.OUT / "queue_protocol.json")
    data = followup.stage.DATA
    prepared = followup.checked_outputs(data, followup.receipt(data / "prepared.json"))
    if (status != {"stage": "training_complete", "test_scoring_started": False}
            or selection["test_scoring_started"] is not False
            or receipt != {"preparation": s2st.digest(data / "prepared.json"),
                           "protocol": s2st.digest(data / "followup_protocol.json"), "arms": prepared["arms"]}
            or followup.inputs(data, False) != training):
        raise ValueError("Training is incomplete or its inputs differ from the frozen receipt")
    runs = {}
    for row in selection["runs"]:
        seed, arm = row["seed"], row["arm"]
        directory = followup.OUT / arm / f"seed{seed}"
        checkpoint = directory / "best.pt"
        if ((seed, arm) in runs or seed not in followup.SEEDS or arm not in followup.ARMS
                or row != followup.receipt(directory / "train_summary.json")
                or row["steps"] != followup.CFG.steps or Path(row["best_checkpoint"]) != checkpoint
                or row["manifest_sha256"] != prepared["files"][f"{arm}.tsv"]
                or s2st.digest(checkpoint) != row["best_checkpoint_sha256"]):
            raise ValueError(f"Invalid or duplicate frozen run: {arm} / {seed}")
        history = row["dev_history"]
        expected_steps = sorted(set(range(followup.CFG.eval_every, followup.CFG.steps, followup.CFG.eval_every))
                                | {followup.CFG.steps})
        selected = max(history, key=lambda x: x["bleu_lc"])
        if ([x["step"] for x in history] != expected_steps or selected["step"] != row["selected_best_step"]
                or selected["bleu_lc"] != row["best_dev_probe_bleu_lc"]):
            raise ValueError(f"Checkpoint choice disagrees with frozen dev rule: {arm} / {seed}")
        state = s2st.torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (state["arm"], state["seed"], state["step"], state["arch"]) != (arm, seed, selected["step"], asdict(followup.ARCH)):
            raise ValueError(f"Checkpoint contents disagree with receipt: {arm} / {seed}")
        runs[seed, arm] = (checkpoint, row)
    if set(runs) != {(seed, arm) for seed in followup.SEEDS for arm in followup.ARMS}:
        raise ValueError("Expected all nine frozen checkpoint selections")
    return runs


def check_result(folder, seed, arm, test, manifest, sha, step, expected):
    result = followup.receipt(folder / "evaluation.json")
    fields = {"seed": seed, "arm": arm, "test_set": test, "test_manifest_sha256": manifest,
              "checkpoint_sha256": sha, "selected_step": step, "beam_size": BEAM,
              "asr_model": "Systran/faster-whisper-large-v3"}
    if any(result.get(key) != value for key, value in fields.items()):
        raise ValueError(f"Evaluation provenance mismatch: {folder}")
    predictions = frozen._predictions(folder / "predictions.tsv")
    if not predictions[IDENTITY].equals(expected[IDENTITY]):
        raise ValueError(f"Predictions differ from the ordered test rows: {folder}")
    for section, column in (("s2st", "asr_hypothesis"), ("pass1_s2t", "pass1_hypothesis")):
        scores = s2st.extended_text_metrics(predictions[column].tolist(), predictions.reference.tolist())
        if any(result[section].get(key) != value for key, value in scores.items()):
            raise ValueError(f"Saved corpus scores or metric signatures disagree with predictions: {folder}")
    return result


def preflight():
    training = followup.receipt(followup.stage.DATA / "followup_protocol.json")
    runs = load_runs(training)
    commit = frozen.committed_protocol()
    manifest_hashes = {test: s2st.digest(path) for test, (path, _) in frozen.TESTS.items()}
    tokenizer = s2st.digest(pool.DEFAULT_DATA / "spm.model")
    archive = followup.receipt(ARCHIVE / "frozen_selection.json")
    reference = followup.receipt(frozen.SEED_OUT[61] / "protocol.json")
    if (archive["protocol_commit"] != commit or archive["protocol_sha256"] != s2st.digest(frozen.PROTOCOL)
            or archive["seeds"] != list(followup.SEEDS) or archive["arms"] != list(pool.ARMS)
            or archive["test_manifests"] != manifest_hashes or archive["tokenizer"] != tokenizer):
        raise ValueError("Archived synthetic scores used different tests, tokenizer or protocol")
    tables = {}
    for test, (path, size) in frozen.TESTS.items():
        frame = frozen.validated_manifest(path, size)
        if frame.audio.duplicated().any() or frame.speech_id.nunique() != CLUSTERS[test]:
            raise ValueError(f"Unexpected test audio IDs or cluster count: {test}")
        tables[test] = frame
    synthetic, archive_hashes = {}, {}
    for seed in followup.SEEDS:
        if followup.receipt(frozen.SEED_OUT[seed] / "protocol.json") != {**reference, "seed": seed}:
            raise ValueError(f"Inconsistent synthetic model stack for seed {seed}")
        for arm in pool.ARMS:
            _, summary = frozen.checkpoint(seed, arm)
            sha = archive["checkpoints"][f"{seed}/{arm}"]
            if summary["best_checkpoint_sha256"] != sha:
                raise ValueError(f"Synthetic evaluation did not use the frozen checkpoint: {seed}/{arm}")
            for test, table in tables.items():
                folder = ARCHIVE / f"seed{seed}" / arm / test
                synthetic[seed, arm, test] = check_result(folder, seed, arm, test, manifest_hashes[test], sha,
                                                         summary["selected_best_step"], table)
                for name in ("evaluation.json", "predictions.tsv"):
                    artifact = folder / name
                    archive_hashes[str(artifact.relative_to(ARCHIVE))] = s2st.digest(artifact)
    receipt = {"scope": "exploratory SpeechMatrix follow-up, not frozen E3", "seeds": list(followup.SEEDS),
               "arms": list(followup.ARMS), "reused_synthetic_arms": list(pool.ARMS),
               "selections_sha256": s2st.digest(followup.OUT / "selections.json"),
               "checkpoints": {f"{seed}/{arm}": row["best_checkpoint_sha256"] for (seed, arm), (_, row) in runs.items()},
               "followup_protocol_sha256": s2st.digest(followup.stage.DATA / "followup_protocol.json"),
               "reference_protocol_commit": commit, "test_manifests": manifest_hashes,
               "test_audio_sha256": {test: {audio: s2st.digest(Path(audio)) for audio in table.audio}
                                     for test, table in tables.items()},
               "clusters": CLUSTERS, "tokenizer": tokenizer, "stack": training["synthetic_stack_hashes"],
               "evaluator": followup.digest_files([Path(__file__), Path(frozen.__file__), frozen.HERE / "metrics.py"]),
               "software": {key: version(key) for key in ("torch", "torchaudio", "faster-whisper", "ctranslate2", "sacrebleu", "pandas", "numpy")},
               "synthetic_archive_sha256": s2st.digest(ARCHIVE / "frozen_selection.json"), "synthetic_files": archive_hashes,
               "beam_size": BEAM, "batch_size": BATCH, "audio_samples_per_evaluation": AUDIO_SAMPLES,
               "contrasts": [list(x) for x in CONTRASTS], "bootstrap_resamples": 1000, "primary_test": "europarl",
               "primary_metric": "lowercase ASR-BLEU", "positive_interval_rule": training["positive_interval_rule"]}
    return runs, tables, synthetic, receipt


def score(runs, tables, results, receipt, out):
    hubert = vocoder = asr = None
    completed = 0
    for arm in followup.ARMS:
        for seed in followup.SEEDS:
            checkpoint, summary = runs[seed, arm]
            for test, (manifest, _) in frozen.TESTS.items():
                folder = out / f"seed{seed}" / arm / test
                scorefile = folder / "evaluation.json"
                s2st.write_json(out / "status.json", {"stage": "scoring", "completed_evaluations": completed,
                                 "total_evaluations": 18, "arm": arm, "seed": seed, "test": test})
                print(f"[{completed + 1}/18] {arm} seed {seed} {test}", flush=True)
                if not scorefile.is_file():
                    if hubert is None:
                        hubert = s2st.load_mhubert(device="cuda")
                        vocoder = s2st.load_spanish_vocoder(device="cuda")
                        asr = followup.WhisperModel(str(pool.ASR), device="cuda", compute_type="float16", local_files_only=True)
                    s2st.evaluate_checkpoint_full(checkpoint, pool.DEFAULT_DATA / "spm.model", manifest, test, folder,
                                                  hubert=hubert, vocoder_tuple=vocoder, whisper_model=asr,
                                                  beam_size=BEAM, batch_size=BATCH, keep_samples=AUDIO_SAMPLES)
                results[seed, arm, test] = check_result(folder, seed, arm, test, receipt["test_manifests"][test],
                                                        summary["best_checkpoint_sha256"], summary["selected_best_step"], tables[test])
                frozen.utterance_scores(folder / "predictions.tsv", folder / "utterance_scores.tsv")
                completed += 1
                print(f"  lowercase ASR-BLEU: {results[seed, arm, test]['s2st']['bleu_lc']:.4f}", flush=True)
    return completed


def report(results, out):
    scores = []
    for test in frozen.TESTS:
        for arm in (*followup.ARMS, *pool.ARMS):
            entry = {"test": test, "arm": arm, "reused": arm in pool.ARMS}
            for section, metric in METRICS:
                values = [results[seed, arm, test][section][metric] for seed in followup.SEEDS]
                entry[f"{section}_{metric}"] = {"values": values, "mean": mean(values), "sd": stdev(values)}
            scores.append(entry)
    contrasts, descriptive = [], []
    for test in frozen.TESTS:
        for name, a, b in CONTRASTS:
            rows = []
            for seed in followup.SEEDS:
                paths = [out / f"seed{seed}" / arm / test / "predictions.tsv" for arm in (a, b)]
                result = frozen.contrast(*paths)
                if result["n_groups"] != CLUSTERS[test] or result["n_boot"] != 1000:
                    raise ValueError("Unexpected resampling settings in computed contrast")
                rows.append({"seed": seed, **result})
            deltas = [row["delta"] for row in rows]
            contrasts.append({"contrast": name, "test": test, "a": a, "b": b,
                              "role": "primary" if name == "additive" and test == "europarl" else "secondary",
                              "per_seed": rows, "mean_delta": mean(deltas), "sd_delta": stdev(deltas),
                              "positive_interval_rule_met": all(row["ci_lo"] > 0 for row in rows)})
        deltas = [results[seed, "real100", test]["s2st"]["bleu_lc"]
                  - results[seed, "scale-100h", test]["s2st"]["bleu_lc"] for seed in followup.SEEDS]
        descriptive.append({"test": test, "a": "scale-100h", "b": "real100", "values": deltas,
                            "mean_delta": mean(deltas), "sd_delta": stdev(deltas),
                            "interpretation": "descriptive only; domain, target voices and supervision differ"})
    payload = {"scope": "exploratory post-hoc follow-up; previously examined tests, not frozen E3",
               "receipt_sha256": s2st.digest(out / "evaluation_protocol.json"), "scores": scores,
               "contrasts": contrasts, "descriptive_real_vs_synthetic": descriptive,
               "limitations": ["Additive arms share the same real pool, not equal realized real exposure.",
                               "The 50/50 arm replaces half the real pool, rather than adding to it.",
                               "Intervals quantify test-sample uncertainty within each seed; SD measures seed variation."]}
    s2st.write_json(out / "comparison.json", payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "evaluate"))
    args = parser.parse_args()
    s2st.torch.set_num_threads(2)
    if args.command == "check":
        runs, tests, synthetic, _ = preflight()
        print(f"Verified {len(runs)} frozen checkpoints, {len(tests)} test manifests and {len(synthetic)} archived scores.")
        return
    pool.require_cuda()
    with (pool.DEFAULT_DATA / ".gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        EVAL.mkdir(parents=True, exist_ok=True)
        status = EVAL / "status.json"
        try:
            runs, tests, results, receipt = preflight()
            pool.frozen_json(EVAL / "evaluation_protocol.json", receipt)
            completed = score(runs, tests, results, receipt, EVAL)
            s2st.write_json(status, {"stage": "bootstrap", "completed_evaluations": completed})
            payload = report(results, EVAL)
            s2st.write_json(status, {"stage": "complete", "completed_evaluations": completed,
                                     "reused_evaluations": len(results) - completed,
                                     "contrast_count": len(payload["contrasts"])})
            print(f"Scored {completed} new evaluations; comparison: {EVAL / 'comparison.json'}", flush=True)
        except Exception as error:
            s2st.write_json(status, {"stage": "failed", "error": str(error)})
            raise


if __name__ == "__main__":
    main()