#!/usr/bin/env python3
"""Score seamless_inf.py outputs like the cascades and export the benchmark CSVs.

  python seamless_score.py check  --items ITEMS.csv --out seamless
  python seamless_score.py dnsmos --items ITEMS.csv --out seamless --dnsmos-model sig_bak_ovr.onnx
  python seamless_score.py blaser --items ITEMS.csv --out seamless      # SONAR environment, CUDA
  python seamless_score.py export --items ITEMS.csv --out seamless

DNSMOS is the benchmark's raw OVRL over 9.01 s windows, the last one
zero-padded; BLASER scores the Spanish text (T2T) and audio (T2S) against the
gold English transcript. export writes eval_results_Seamless_output_{t2st,s2st}.csv.
"""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
import soundfile as sf

MODES = ("t2st", "s2st")
SAMPLE_RATE = 16000
DNSMOS_WINDOW = 144160


def eval_dnsmos(session, audio_path):
    """Reproduce the legacy benchmark's uncalibrated OVRL score.

    Output WAVs are trimmed first; only the last DNSMOS inference window is
    zero-padded here, as in the cascade benchmark.
    """
    audio, rate = sf.read(audio_path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        import librosa

        audio = librosa.resample(y=audio, orig_sr=rate, target_sr=SAMPLE_RATE)
    audio = audio.astype(np.float32)
    input_name = session.get_inputs()[0].name
    scores = []
    for start in range(0, len(audio), DNSMOS_WINDOW):
        window = audio[start:start + DNSMOS_WINDOW]
        if len(window) < DNSMOS_WINDOW:
            window = np.pad(window, (0, DNSMOS_WINDOW - len(window)))
        scores.append(session.run(None, {input_name: window.reshape(1, DNSMOS_WINDOW)})[0][0][2])
    return float(np.mean(scores)) if scores else None


def read_items(path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    items = {row["File"]: row["English_Source"].strip() for row in rows}
    if len(rows) != 1327 or len(items) != len(rows) or not all(items.values()):
        raise ValueError("Expected 1,327 unique benchmark IDs with nonempty English text")
    return items


def read_outputs(root, items, modes=MODES):
    outputs = {}
    for mode in modes:
        index = json.loads((root / mode / "index.json").read_text())
        by_id = {row["id"]: row for row in index}
        if len(index) != len(by_id) or set(by_id) != set(items):
            raise ValueError(f"{mode}: generated index does not match the benchmark IDs")
        ordered = []
        for uid, gold in items.items():
            row = by_id[uid]
            path = root / mode / "es_audio" / row["speaker_id"] / f"{uid}.wav"
            info = sf.info(path)
            if (row["text_en"] != gold or not row["text_es"].strip() or row["seamless_input"] != mode
                    or info.samplerate != 16000 or info.channels != 1
                    or not 0 < info.frames == row["waveform_samples"] <= row["padded_waveform_samples"]):
                raise ValueError(f"{mode}: invalid text, audio, or trim receipt for {uid}")
            ordered.append((row, str(path)))
        outputs[mode] = ordered
    return outputs


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def dnsmos(outputs, root, model):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
    for mode, rows in outputs.items():
        scores = {}
        for i, (row, audio) in enumerate(rows, 1):
            result = eval_dnsmos(session, audio)
            if result is None or not np.isfinite(result):
                raise RuntimeError(f"No valid DNSMOS score: {mode}/{row['id']}")
            scores[row["id"]] = round(result, 4)
            if i % 100 == 0 or i == len(rows):
                print(f"DNSMOS {mode}: {i}/{len(rows)}", flush=True)
        write_json(root / mode / "dnsmos.json", scores)


def blaser(outputs, root, batch_size):
    import torch
    from sonar.inference_pipelines.speech import SpeechToEmbeddingModelPipeline
    from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline
    from sonar.models.blaser.loader import load_blaser_model

    if not torch.cuda.is_available():
        raise RuntimeError("BLASER requires CUDA for this run")
    device, cpu = torch.device("cuda"), torch.device("cpu")
    with torch.inference_mode():
        text_encoder = TextToEmbeddingModelPipeline(encoder="text_sonar_basic_encoder",
                                                    tokenizer="text_sonar_basic_encoder", device=device)
        first = next(iter(outputs.values()))
        english = text_encoder.predict([row["text_en"] for row, _ in first], source_lang="eng_Latn",
                                       batch_size=batch_size, target_device=cpu, progress_bar=True)
        spanish = {}
        for mode, rows in outputs.items():
            spanish[mode] = text_encoder.predict([row["text_es"] for row, _ in rows], source_lang="spa_Latn",
                                                 batch_size=batch_size, target_device=cpu, progress_bar=True)
        del text_encoder
        torch.cuda.empty_cache()
        head = load_blaser_model("blaser_2_0_qe").to(cpu).eval()
        speech_encoder = SpeechToEmbeddingModelPipeline(encoder="sonar_speech_encoder_spa", device=device)
        for mode, rows in outputs.items():
            scores = {}
            for start in range(0, len(rows), 48):
                chunk = rows[start:start + 48]
                src = english[start:start + len(chunk)]
                audio = speech_encoder.predict([path for _, path in chunk], batch_size=batch_size).cpu()
                text_scores = head(src=src, mt=spanish[mode][start:start + len(chunk)]).reshape(-1).tolist()
                audio_scores = head(src=src, mt=audio).reshape(-1).tolist()
                if not (len(text_scores) == len(audio_scores) == len(chunk)) or not np.isfinite(text_scores + audio_scores).all():
                    raise RuntimeError(f"Invalid BLASER scores for {mode} batch starting at {start}")
                for (row, _), ttt, tts in zip(chunk, text_scores, audio_scores):
                    scores[row["id"]] = {"blaser_ttt": round(ttt, 4), "blaser_tts": round(tts, 4)}
                print(f"BLASER {mode}: {start + len(chunk)}/{len(rows)}", flush=True)
            write_json(root / mode / "blaser.json", scores)


def export(outputs, root):
    summary = {}
    for mode, rows in outputs.items():
        dns = json.loads((root / mode / "dnsmos.json").read_text())
        blas = json.loads((root / mode / "blaser.json").read_text())
        if set(dns) != set(blas) or set(dns) != {row["id"] for row, _ in rows}:
            raise ValueError(f"{mode}: incomplete metric coverage")
        path = root / f"eval_results_Seamless_output_{mode}.csv"
        with path.with_suffix(".tmp").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("File", "English_Source", "Spanish_Generated", "DNSMOS_OVRL", "BLASER_TTT_Score", "BLASER_TTS_Score"))
            for row, _ in rows:
                uid = row["id"]
                writer.writerow((uid, row["text_en"], row["text_es"], dns[uid], blas[uid]["blaser_ttt"], blas[uid]["blaser_tts"]))
        path.with_suffix(".tmp").replace(path)
        summary[mode] = {"n": len(rows), "dnsmos_ovrl": mean(dns.values()),
                         "blaser_t2t": mean(row["blaser_ttt"] for row in blas.values()),
                         "blaser_t2s": mean(row["blaser_tts"] for row in blas.values()),
                         "clips_with_padding_removed": sum(row["waveform_samples"] < row["padded_waveform_samples"] for row, _ in rows),
                         "samples_removed": sum(row["padded_waveform_samples"] - row["waveform_samples"] for row, _ in rows)}
    write_json(root / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "dnsmos", "blaser", "export"))
    parser.add_argument("--items", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--dnsmos-model", type=Path)
    parser.add_argument("--blaser-batch-size", type=int, default=3)
    args = parser.parse_args()
    outputs = read_outputs(args.out, read_items(args.items))
    if args.command == "dnsmos":
        if not args.dnsmos_model:
            parser.error("--dnsmos-model is required for DNSMOS")
        dnsmos(outputs, args.out, args.dnsmos_model)
    elif args.command == "blaser":
        blaser(outputs, args.out, args.blaser_batch_size)
    elif args.command == "export":
        export(outputs, args.out)
    else:
        print(f"Verified {sum(map(len, outputs.values()))} trimmed benchmark WAVs", flush=True)


if __name__ == "__main__":
    main()