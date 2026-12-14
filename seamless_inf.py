#!/usr/bin/env python3
"""
seamless_inf.py
===============
SeamlessM4T-v2-large reference outputs on the 1,327 benchmark items (Finding 1).

The text-input run reads the same gold English transcripts as the cascades;
--also-s2st adds the speech-input run from the English audio. Every output
waveform is cut to its generated length (`waveform_lengths`) before saving:
batched generation pads shorter outputs with trailing zeros, which lowers
DNSMOS and changes the SONAR speech embedding.

Output, one folder per mode (t2st, s2st):
  <out>/<mode>/index.json               [{id, speaker_id, text_en, text_es, ...}]
  <out>/<mode>/es_audio/<spk>/<id>.wav  16 kHz mono

Usage (GPU):
  python seamless_inf.py --items eval/eval_results_Kokoro_output_translategemma_12b.csv \
      --out seamless --also-s2st --eng-audio-dir data/eng_audio --batch-size 4

--items is any of the 16 benchmark CSVs; only its File and English_Source
columns are read. A batch that runs out of memory is retried one item at a
time. Score the outputs with seamless_score.py.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

MODEL = "facebook/seamless-m4t-v2-large"


def load_items(path: str) -> list[dict]:
    df = pd.read_csv(path, usecols=["File", "English_Source"])
    df = df.dropna().drop_duplicates("File")
    return [{"id": r.File, "speaker_id": r.File.split("_")[0],
             "text_en": str(r.English_Source).strip()} for r in df.itertuples()]


def eng_wav(eng_audio_dir: str, e: dict) -> Path:
    return Path(eng_audio_dir) / e["speaker_id"] / f"{e['id']}.wav"


def trim(wave: torch.Tensor, lengths, i: int) -> np.ndarray:
    w = wave[i].reshape(-1)
    if lengths is None:
        raise ValueError("Seamless did not return waveform_lengths; refusing to save padded output")
    length = int(lengths[i])
    if not 0 < length <= w.numel():
        raise ValueError(f"Invalid waveform length {length} for {w.numel()} samples")
    audio = w[:length].float().cpu().numpy()
    if not np.isfinite(audio).all():
        raise ValueError("Seamless produced nonfinite waveform samples")
    return audio


@torch.inference_mode()
def generate(model, processor, batch, mode, device, eng_audio_dir):
    if mode == "t2st":
        inputs = processor(text=[e["text_en"] for e in batch], src_lang="eng",
                           return_tensors="pt", padding=True)
    else:
        import torchaudio  # resample only; soundfile reads, so no torchcodec needed
        waves = []
        for e in batch:
            w, sr = sf.read(str(eng_wav(eng_audio_dir, e)), dtype="float32", always_2d=True)
            w = torch.from_numpy(w.mean(1))
            if sr != 16000:
                w = torchaudio.functional.resample(w, sr, 16000)
            waves.append(w.numpy())
        inputs = processor(audios=waves, sampling_rate=16000,
                           return_tensors="pt", padding=True)
    inputs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
    if "input_features" in inputs:
        inputs["input_features"] = inputs["input_features"].to(model.dtype)
    out = model.generate(**inputs, tgt_lang="spa", return_intermediate_token_ids=True,
                         num_beams=5, speech_do_sample=False)
    texts = processor.batch_decode(out.sequences, skip_special_tokens=True)
    lengths = getattr(out, "waveform_lengths", None)
    return [(trim(out.waveform, lengths, i), out.waveform[i].numel()) for i in range(len(batch))], texts


def run(mode, items, model, processor, device, args):
    root = Path(args.out) / mode
    index_path = root / "index.json"
    done = {e["id"]: e for e in json.loads(index_path.read_text())} if index_path.exists() else {}
    todo = [e for e in items if e["id"] not in done]
    print(f"[{mode}] {len(done)} done, {len(todo)} to go")
    sr = model.config.sampling_rate
    for b in range(0, len(todo), args.batch_size):
        batch = todo[b: b + args.batch_size]
        try:
            waves, texts = generate(model, processor, batch, mode, device, args.eng_audio_dir)
        except Exception as ex:  # fall back to one at a time (OOM, bad file)
            print(f"  batch {b} failed ({ex}); retrying singly")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            waves, texts = [], []
            for e in batch:
                try:
                    w, t = generate(model, processor, [e], mode, device, args.eng_audio_dir)
                    waves += w
                    texts += t
                except Exception as ex2:
                    print(f"  skip {e['id']}: {ex2}")
                    waves.append(None)
                    texts.append(None)
        for e, w, t in zip(batch, waves, texts):
            if w is None or not t.strip():
                continue
            w, padded_samples = w
            wav = root / "es_audio" / e["speaker_id"] / f"{e['id']}.wav"
            wav.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(wav), w, sr)
            done[e["id"]] = {**e, "text_es": t.strip(), "seamless_input": mode,
                             "waveform_samples": len(w), "padded_waveform_samples": padded_samples,
                             "es_audio_duration": round(len(w) / sr, 3)}
        if (b // args.batch_size) % 10 == 0 or b + args.batch_size >= len(todo):
            index_path.parent.mkdir(parents=True, exist_ok=True)
            temp = index_path.with_suffix(".tmp")
            temp.write_text(json.dumps(list(done.values()), ensure_ascii=False, indent=1), encoding="utf-8")
            temp.replace(index_path)
            print(f"  [{mode}] {len(done)}/{len(items)} saved")
    missing = len(items) - len(done)
    print(f"[{mode}] finished: {len(done)} items, {missing} missing")
    if missing:
        raise RuntimeError(f"Incomplete {mode} output; rerun to retry the {missing} missing items")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--items")
    p.add_argument("--out")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--also-s2st", action="store_true")
    p.add_argument("--eng-audio-dir", default="data/eng_audio")
    p.add_argument("--model-path", type=Path, help="Load a previously downloaded checkpoint directory offline")
    args = p.parse_args()

    if not (args.items and args.out):
        p.error("--items and --out are required")
    if args.batch_size < 1:
        p.error("--batch-size must be positive")

    items = load_items(args.items)
    print(f"{len(items)} benchmark items")
    if args.also_s2st:  # fail fast, before the 2.3B-parameter model loads
        missing = [e["id"] for e in items if not eng_wav(args.eng_audio_dir, e).is_file()]
        if missing:
            raise SystemExit(f"--also-s2st: {len(missing)}/{len(items)} English clips missing under "
                             f"{args.eng_audio_dir}/<speaker>/<id>.wav, e.g. {missing[:3]}. "
                             "Fix the path or drop --also-s2st to run text input only.")
        print(f"all {len(items)} English clips found")

    from transformers import AutoProcessor, SeamlessM4Tv2Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    source = args.model_path if args.model_path is not None else MODEL
    kwargs = {"local_files_only": args.model_path is not None}
    processor = AutoProcessor.from_pretrained(source, **kwargs)
    model = SeamlessM4Tv2Model.from_pretrained(source, torch_dtype=dtype, **kwargs).to(device).eval()

    run("t2st", items, model, processor, device, args)
    if args.also_s2st:
        run("s2st", items, model, processor, device, args)


if __name__ == "__main__":
    main()
