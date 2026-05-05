#!/usr/bin/env python3
"""
eval_pipeline.py
================
Standalone evaluation pipeline for translated HiFi-TTS data.
Runs on any segment JSON or full index that already has spa_text filled.

Eval flags (all optional, mix and match):
  --eval-blaser   : SONAR/BLASER 2.0 translation quality (text-only, no audio needed)
  --eval-comet    : COMETKiwi translation quality (text-only, no audio needed)
  --eval-dnsmos   : Audio quality score (needs --spa-audio-dir and --dnsmos-model)
  --eval-tts      : Whisper WER/CER on Spanish audio (needs --spa-audio-dir)

Usage examples:
  # BLASER + COMET on a segment file
  python eval_pipeline.py \
      --index Segments/segment_01.json \
      --eval-blaser --eval-comet

  # Full eval with audio
  python eval_pipeline.py \
      --index Segments/segment_01.json \
      --eval-blaser --eval-comet \
      --eval-dnsmos --dnsmos-model /workspace/sig_bak_ovr.onnx \
      --eval-tts --spa-audio-dir /workspace/spa_audio

  # Only DNSMOS + Whisper WER
  python eval_pipeline.py \
      --index Segments/segment_01.json \
      --eval-dnsmos --dnsmos-model sig_bak_ovr.onnx \
      --eval-tts --spa-audio-dir /workspace/spa_audio
"""

import argparse
import json
import time
from pathlib import Path

# ─────────────────────────────────────────────
# EVAL FUNCTIONS  (each lazily imported)
# ─────────────────────────────────────────────
def eval_dnsmos(dnsmos_session, audio_path: str) -> float | None:
    import numpy as np
    import soundfile as sf
    import librosa
    SR = 16000
    CHUNK = 144160
    try:
        audio, sr = sf.read(audio_path)
    except Exception:
        return None
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        audio = librosa.resample(y=audio, orig_sr=sr, target_sr=SR)
    audio = audio.astype("float32")
    inp = dnsmos_session.get_inputs()[0].name
    scores = []
    for i in range(0, len(audio), CHUNK):
        c = audio[i: i + CHUNK]
        if len(c) < CHUNK:
            c = __import__("numpy").concatenate([c, __import__("numpy").zeros(CHUNK - len(c), dtype="float32")])
        out = dnsmos_session.run(None, {inp: c.reshape(1, CHUNK)})
        scores.append(out[0][0][2])
    return float(__import__("numpy").mean(scores)) if scores else None


def eval_blaser(eng_text, spa_text, spa_audio_path, sonar_text_enc, sonar_speech_enc, blaser_model, device):
    results = {}
    try:
        eng_emb = sonar_text_enc.predict([eng_text], source_lang="eng_Latn").to(device)
        spa_emb = sonar_text_enc.predict([spa_text], source_lang="spa_Latn").to(device)
        results["blaser_ttt"] = blaser_model(src=eng_emb, mt=spa_emb).item()
    except Exception as e:
        print(f"    BLASER TTT error: {e}")
    if spa_audio_path and Path(spa_audio_path).exists():
        try:
            spa_audio_emb = sonar_speech_enc.predict([spa_audio_path]).to(device)
            results["blaser_tts"] = blaser_model(src=eng_emb, mt=spa_audio_emb).item()
        except Exception as e:
            print(f"    BLASER TTS error: {e}")
    return results


def eval_comet(comet_model, eng_text, spa_text):
    import torch
    data = [{"src": eng_text, "mt": spa_text}]
    out = comet_model.predict(
        data, batch_size=32,
        gpus=1 if torch.cuda.is_available() else 0,
        num_workers=2,
    )
    return out.scores[0]


# def eval_tts(asr_model, audio_path: str, spa_text: str):
#     import jiwer
#     result = asr_model.transcribe(audio_path, language="es")
#     transcript = result["text"].strip()
#     cleaner = jiwer.Compose([jiwer.RemovePunctuation(), jiwer.ToLowerCase()])
#     ref = cleaner(spa_text)
#     hyp = cleaner(transcript)
#     if not ref:
#         return None, None, transcript
#     return jiwer.wer(ref, hyp), jiwer.cer(ref, hyp), transcript

# eval_tts with whisperx
def eval_tts(asr_model, audio_path: str, spa_text: str):
    import whisperx, jiwer
    audio = whisperx.load_audio(audio_path)
    result = asr_model.transcribe(audio, batch_size=32, language="es")
    transcript = " ".join(s["text"] for s in result["segments"]).strip()

    cleaner = jiwer.Compose([jiwer.RemovePunctuation(), jiwer.ToLowerCase()])
    ref = cleaner(spa_text)
    hyp = cleaner(transcript)
    if not ref:
        return None, None, transcript
    return jiwer.wer(ref, hyp), jiwer.cer(ref, hyp), transcript

# ─────────────────────────────────────────────
# MODEL LOADER
# ─────────────────────────────────────────────
def load_eval_models(args):
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {"device": device}

    if args.eval_dnsmos:
        import onnxruntime as ort
        print("Loading DNSMOS …")
        models["dnsmos"] = ort.InferenceSession(args.dnsmos_model)

    if args.eval_blaser:
        from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline
        from sonar.inference_pipelines.speech import SpeechToEmbeddingModelPipeline
        from sonar.models.blaser.loader import load_blaser_model
        print("Loading SONAR + BLASER …")
        models["sonar_text"] = TextToEmbeddingModelPipeline(
            encoder="text_sonar_basic_encoder",
            tokenizer="text_sonar_basic_encoder",
            device=device,
        )
        models["sonar_speech"] = SpeechToEmbeddingModelPipeline(
            encoder="sonar_speech_encoder_spa", device=device
        )
        models["blaser"] = load_blaser_model("blaser_2_0_qe").to(device).eval()

    if args.eval_comet:
        from comet import download_model, load_from_checkpoint
        print("Loading COMETKiwi …")
        models["comet"] = load_from_checkpoint(download_model("Unbabel/wmt22-cometkiwi-da"))

    if args.eval_tts:
        # import whisper
        # print("Loading Whisper large-v3 …")
        # models["whisper"] = whisper.load_model("large-v3").to(device)
        import whisperx
        print("Loading Whisper large-v3 (whisperx) …")
        models["whisper"] = whisperx.load_model(
            "large-v3", device="cuda", compute_type="float16"
        )
        
    return models


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def save_index(entries: list, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def run(args):
    index_path = Path(args.index)
    with open(index_path, "r", encoding="utf-8") as f:
        all_entries = json.load(f)

    # Filter to entries that have a Spanish translation (text_es = actual text)
    eval_entries = [e for e in all_entries if e.get("text_es", "").strip()]
    id_to_idx    = {e["id"]: i for i, e in enumerate(all_entries)}

    print(f"\nIndex         : {index_path.name}  ({len(all_entries):,} total entries)")
    print(f"Has spa_text  : {len(eval_entries):,} entries")
    print(f"Evals enabled : ", end="")
    active = [f for f, v in [
        ("BLASER", args.eval_blaser), ("COMET", args.eval_comet),
        ("DNSMOS", args.eval_dnsmos), ("Whisper-TTS", args.eval_tts),
    ] if v]
    print(", ".join(active) if active else "none — nothing to do")

    if not active:
        return

    models = load_eval_models(args)
    device = models["device"]

    done = 0
    skipped = 0
    t_start = time.time()

    for entry in eval_entries:
        eid      = entry["id"]
        spk      = entry["speaker_id"]
        en_text  = entry.get("text_en", "").strip()
        spa_text = entry.get("text_es", "").strip()
        gi       = id_to_idx[eid]

        if not en_text or not spa_text:
            continue

        # Skip if all requested evals already have scores
        # needs_eval = (
        #     (args.eval_comet   and all_entries[gi].get("comet_kiwi")  is None) or
        #     (args.eval_blaser  and all_entries[gi].get("blaser_ttt")  is None) or
        #     (args.eval_dnsmos  and all_entries[gi].get("dnsmos_ovrl") is None) or
        #     (args.eval_tts     and all_entries[gi].get("tts_wer")     is None)
        # )

        needs_eval = (
            (args.eval_comet   and all_entries[gi].get("comet_kiwi")  is None) or
            (args.eval_blaser  and (
                all_entries[gi].get("blaser_ttt") is None or 
                (args.spa_audio_dir and all_entries[gi].get("blaser_tts") is None)
            )) or
            (args.eval_dnsmos  and all_entries[gi].get("dnsmos_ovrl") is None) or
            (args.eval_tts     and all_entries[gi].get("tts_wer")     is None)
        )
        if not needs_eval:
            skipped += 1
            continue

        # Resolve optional audio
        spa_audio = None
        if args.spa_audio_dir:
            candidate = Path(args.spa_audio_dir) / spk / f"{eid}.wav"
            if candidate.exists():
                spa_audio = str(candidate)

        print(f"  [{done + 1}/{len(eval_entries)}] {eid}")

        if args.eval_comet and "comet" in models:
            try:
                score = eval_comet(models["comet"], en_text, spa_text)
                all_entries[gi]["comet_kiwi"] = round(score, 4)
                print(f"    COMETKiwi : {score:.4f}")
            except Exception as e:
                print(f"    COMETKiwi error: {e}")

        if args.eval_blaser and "blaser" in models:
            b = eval_blaser(
                en_text, spa_text, spa_audio,
                models["sonar_text"], models["sonar_speech"],
                models["blaser"], device,
            )
            if "blaser_ttt" in b:
                all_entries[gi]["blaser_ttt"] = round(b["blaser_ttt"], 4)
                print(f"    BLASER TTT: {b['blaser_ttt']:.4f}")
            if "blaser_tts" in b:
                all_entries[gi]["blaser_tts"] = round(b["blaser_tts"], 4)
                print(f"    BLASER TTS: {b['blaser_tts']:.4f}")

        if args.eval_dnsmos and "dnsmos" in models and spa_audio:
            score = eval_dnsmos(models["dnsmos"], spa_audio)
            if score is not None:
                all_entries[gi]["dnsmos_ovrl"] = round(score, 4)
                print(f"    DNSMOS    : {score:.4f}")

        if args.eval_tts and "whisper" in models and spa_audio:
            try:
                wer, cer, transcript = eval_tts(models["whisper"], spa_audio, spa_text)
                all_entries[gi]["tts_wer"]               = round(wer, 4) if wer is not None else None
                all_entries[gi]["tts_cer"]               = round(cer, 4) if cer is not None else None
                all_entries[gi]["whisper_transcription"] = transcript
                print(f"    WER: {wer:.4f}  CER: {cer:.4f}" if wer is not None else "    WER: n/a")
            except Exception as e:
                print(f"    Whisper error: {e}")

        done += 1
        # Save every 50 entries so progress isn't lost
        if done % 50 == 0:
            save_index(all_entries, index_path)
            print(f"    → Index saved ({done} evaluated)")

    save_index(all_entries, index_path)
    elapsed = time.time() - t_start
    print(f"\n{'='*50}")
    print(f"Evaluated : {done:,} entries")
    print(f"Skipped   : {skipped:,} (already scored)")
    print(f"Time      : {elapsed / 60:.1f} min")
    print(f"Index     : {index_path}")


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluation pipeline for translated HiFi-TTS data.")

    parser.add_argument("--index", required=True,
                        help="Path to segment JSON or full index with spa_text already filled")

    # Eval flags
    parser.add_argument("--eval-blaser",  action="store_true", dest="eval_blaser",
                        help="SONAR/BLASER 2.0 text quality score (no audio needed)")
    parser.add_argument("--eval-comet",   action="store_true", dest="eval_comet",
                        help="COMETKiwi translation quality score (no audio needed)")
    parser.add_argument("--eval-dnsmos",  action="store_true", dest="eval_dnsmos",
                        help="DNSMOS audio quality score (requires --spa-audio-dir and --dnsmos-model)")
    parser.add_argument("--eval-tts",     action="store_true", dest="eval_tts",
                        help="Whisper WER/CER on Spanish audio (requires --spa-audio-dir)")

    # Audio / model paths (only needed for audio-based evals)
    parser.add_argument("--spa-audio-dir", dest="spa_audio_dir",
                        help="Directory containing Spanish wav files (speaker/id.wav structure)")
    parser.add_argument("--dnsmos-model",  dest="dnsmos_model",
                        help="Path to sig_bak_ovr.onnx DNSMOS model file")

    args = parser.parse_args()

    # Validate
    if not any([args.eval_blaser, args.eval_comet, args.eval_dnsmos, args.eval_tts]):
        parser.error("Specify at least one --eval-* flag")
    if args.eval_dnsmos and not args.dnsmos_model:
        parser.error("--eval-dnsmos requires --dnsmos-model")
    if (args.eval_dnsmos or args.eval_tts) and not args.spa_audio_dir:
        parser.error("--eval-dnsmos / --eval-tts require --spa-audio-dir")

    run(args)
