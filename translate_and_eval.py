#!/usr/bin/env python3
"""
translate_and_eval.py
=====================
EN→ES translation pipeline with optional evaluation.
After each segment is translated, evaluation runs on those entries only.

Models:
  - translategemma:12b  (Ollama)
  - xiaomi-research/MiLMMT-46-12B-v0.1 (HuggingFace)

Eval flags (all optional, mix and match):
  --eval-dnsmos   : Audio quality score (needs --spa-audio-dir and --dnsmos-model)
  --eval-blaser   : Translation quality score (SONAR/BLASER 2.0)
  --eval-comet    : COMETKiwi translation quality
  --eval-tts      : Whisper WER/CER on audio

Usage examples:
  # Translation only
  python translate_and_eval.py --model translategemma --index /workspace/index.json --segment 0

  # Translation + BLASER eval
  python translate_and_eval.py --model translategemma --index /workspace/index.json --segment 0 --eval-blaser

  # Translation + DNSMOS + BLASER
  python translate_and_eval.py --model milmmt --index /workspace/index.json --segment 5 \
      --eval-dnsmos --dnsmos-model /workspace/sig_bak_ovr.onnx \
      --spa-audio-dir /workspace/spa_audio \
      --eval-blaser --zip
"""

import argparse
import json
import os
import sys
import time
import zipfile
from pathlib import Path

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
OLLAMA_URL      = "http://localhost:11434"
HF_MODEL_ID     = "xiaomi-research/MiLMMT-46-12B-v0.1"
MAX_CHUNK_CHARS = 1200
_hf_cache       = {}


# ─────────────────────────────────────────────
# CHUNKING
# ─────────────────────────────────────────────
def chunk_text(text: str) -> list:
    if len(text) <= MAX_CHUNK_CHARS:
        return [text.strip()]
    chunks, current = [], ""
    sentences = text.replace("! ", "!|").replace("? ", "?|").replace(". ", ".|").split("|")
    for sentence in sentences:
        if len(current) + len(sentence) <= MAX_CHUNK_CHARS:
            current += sentence + " "
        else:
            if current:
                chunks.append(current.strip())
            if len(sentence) > MAX_CHUNK_CHARS:
                words = sentence.split()
                temp = ""
                for word in words:
                    if len(temp) + len(word) + 1 <= MAX_CHUNK_CHARS:
                        temp += word + " "
                    else:
                        chunks.append(temp.strip())
                        temp = word + " "
                current = temp
            else:
                current = sentence + " "
    if current:
        chunks.append(current.strip())
    return chunks


# ─────────────────────────────────────────────
# TRANSLATION BACKENDS
# ─────────────────────────────────────────────
def ollama_translate(text: str) -> str:
    import urllib.request
    results = []
    for chunk in chunk_text(text):
        prompt = (
            "You are a professional Spanish translator working on 19th-century literary text. "
            "Translate ONLY the following English text to Spanish. "
            "Output ONLY the Spanish translation, no explanations, no labels.\n\n"
            f"English: {chunk}"
        )
        body = json.dumps({
            "model": "translategemma:12b",
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1}
        }).encode()
        req = urllib.request.Request(
            f"{OLLAMA_URL}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            results.append(json.loads(r.read()).get("response", "").strip())
    return " ".join(results)


def load_milmmt():
    if HF_MODEL_ID in _hf_cache:
        return _hf_cache[HF_MODEL_ID]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    os.environ["HF_HOME"] = str(Path(args.workspace) / "hf_cache")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Loading MiLMMT on {device} …")
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        HF_MODEL_ID,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    _hf_cache[HF_MODEL_ID] = (model, tokenizer, device)
    print("  MiLMMT loaded.")
    return model, tokenizer, device


def milmmt_translate(text: str) -> str:
    import torch
    model, tokenizer, device = load_milmmt()
    results = []
    for chunk in chunk_text(text):
        # prompt = f"Translate this from English to Spanish:\nEnglish: {chunk}\nSpanish:"
        prompt = (
            "You are a professional Spanish translator working on 19th-century literary text. "
            "Translate ONLY the following English text to Spanish. "
            "Output ONLY the Spanish translation, no explanations, no labels.\n\n"
            f"English: {chunk}"
        )
        inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=512, temperature=0.1, do_sample=False)
        new_tokens = outputs[0][inputs.input_ids.shape[-1]:]
        results.append(tokenizer.decode(new_tokens, skip_special_tokens=True).strip())
    return " ".join(results)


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
            c = np.concatenate([c, np.zeros(CHUNK - len(c), dtype="float32")])
        out = dnsmos_session.run(None, {inp: c.reshape(1, CHUNK)})
        scores.append(out[0][0][2])
    return float(np.mean(scores)) if scores else None


def eval_blaser(eng_text, spa_text, spa_audio_path, sonar_text_enc, sonar_speech_enc, blaser_model, device):
    import torch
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
    out = comet_model.predict(data, batch_size=1,
                              gpus=1 if torch.cuda.is_available() else 0,
                              num_workers=2)
    return out.scores[0]


def eval_tts(asr_model, audio_path, spa_text):
    import jiwer
    result = asr_model.transcribe(audio_path, language="es")
    transcript = result["text"].strip()
    cleaner = jiwer.Compose([jiwer.RemovePunctuation(), jiwer.ToLowerCase()])
    ref = cleaner(spa_text)
    hyp = cleaner(transcript)
    if not ref:
        return None, None, transcript
    return jiwer.wer(ref, hyp), jiwer.cer(ref, hyp), transcript


# ─────────────────────────────────────────────
# LAZY MODEL LOADERS FOR EVAL
# ─────────────────────────────────────────────
def load_eval_models(args):
    """Load only the eval models that were requested."""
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
            device=device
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
        import whisper
        print("Loading Whisper …")
        models["whisper"] = whisper.load_model("large-v3").to(device)

    return models


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────
def get_segment(entries, segment, total):
    n = len(entries)
    size = n // total
    start = segment * size
    end = start + size if segment < total - 1 else n
    return entries[start:end]


def is_segment_file(index_path: Path) -> bool:
    """Heuristic: if the file is inside a splits/ folder it's a pre-split segment."""
    return "splits" in index_path.parts or index_path.stem.startswith("segment_")


def save_index(entries, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)


def run(args):
    index_paths = [Path(p) for p in args.index]
    print(f"\nSegments to process: {len(index_paths)}")
    for idx, index_path in enumerate(index_paths):
        print(f"\n{'='*50}")
        print(f"[{idx+1}/{len(index_paths)}] {index_path.name}")
        run_single(index_path, args)
    print(f"\n{'='*50}")
    print(f"All {len(index_paths)} segment(s) done.")


def run_single(index_path: Path, args):
    # ── resolve model ────────────────────────────────────────
    if args.model == "translategemma":
        model_id   = "translategemma:12b"
        translate  = ollama_translate
    else:
        model_id   = HF_MODEL_ID
        translate  = milmmt_translate

    model_slug = model_id.replace("/", "_").replace("-", "_").replace(":", "_").lower()

    # ── load index ───────────────────────────────────────────
    with open(index_path, "r", encoding="utf-8") as f:
        all_entries = json.load(f)

    id_to_idx  = {e["id"]: i for i, e in enumerate(all_entries)}

    if args.segment is None or is_segment_file(index_path):
        # pre-split segment JSON passed directly — process everything in it
        segment = all_entries
        print(f"\nSegment file  : {index_path.name}  ({len(segment):,} entries)")
    else:
        segment = get_segment(all_entries, args.segment, args.total_segments)
        print(f"\nTotal entries : {len(all_entries):,}")
        print(f"Segment       : {args.segment}/{args.total_segments-1}  ({len(segment):,} entries)")
    print(f"Model         : {model_id}")    

    # ── resolve dirs ─────────────────────────────────────────
    workspace   = Path(args.workspace)
    out_dir     = Path(args.out_dir)

    # ── output dirs ──────────────────────────────────────────
    # Each segment gets its own subfolder: out_dir/<segment_stem>/spa_txt_<model>/
    seg_out_dir = out_dir / index_path.stem
    spa_txt_dir = seg_out_dir / f"spa_txt_{model_slug}"
    spa_txt_dir.mkdir(parents=True, exist_ok=True)

    # ── load eval models (only what's needed) ────────────────
    any_eval = any([args.eval_dnsmos, args.eval_blaser, args.eval_comet, args.eval_tts])
    eval_models = load_eval_models(args) if any_eval else {}

    # ── translation loop ─────────────────────────────────────
    done, skipped, errors = 0, 0, 0
    translated_ids = []  # track which we translated this run (for eval)
    t_start = time.time()

    for entry in segment:
        eid       = entry["id"]
        spk       = entry["speaker_id"]
        out_path  = spa_txt_dir / spk / f"{eid}.txt"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # ── skip if done ──────────────────────────────────────
        if out_path.exists() and out_path.stat().st_size > 0:
            skipped += 1
            gi = id_to_idx[eid]
            all_entries[gi]["text_es"]      = out_path.read_text(encoding="utf-8").strip()
            all_entries[gi]["spa_text_path"] = str(out_path.relative_to(out_dir))
            all_entries[gi]["ttt_model"]     = model_id
            continue

        # ── get english text ──────────────────────────────────
        en_text = entry.get("text_en", "").strip()
        if not en_text and entry.get("eng_text"):
            eng_file = workspace / entry["eng_text"]
            if eng_file.exists():
                en_text = eng_file.read_text(encoding="utf-8").strip()
        if not en_text:
            skipped += 1
            continue

        # ── translate ─────────────────────────────────────────
        try:
            t0 = time.time()
            es_text = translate(en_text)
            print(f"  [{done+1}] {eid}  ({time.time()-t0:.1f}s)")
        except Exception as e:
            print(f"  [error] {eid}: {e}")
            errors += 1
            continue

        # ── save ──────────────────────────────────────────────
        out_path.write_text(es_text, encoding="utf-8")
        gi = id_to_idx[eid]
        all_entries[gi]["text_es"]      = es_text
        all_entries[gi]["spa_text_path"] = str(out_path.relative_to(out_dir))
        all_entries[gi]["ttt_model"]     = model_id
        translated_ids.append(eid)
        done += 1

        if done % 100 == 0:
            save_index(all_entries, index_path)
            print(f"  → Index saved ({done} done)")

    save_index(all_entries, index_path)
    elapsed = time.time() - t_start
    print(f"\n{'='*50}")
    print(f"Translated : {done:,}  |  Skipped: {skipped:,}  |  Errors: {errors:,}")
    print(f"Time       : {elapsed/60:.1f} min")

    # ── evaluation (only on entries translated this run + skipped with spa_text) ──
    if any_eval:
        print(f"\n{'='*50}")
        print("Running evaluation …")

        # Eval all entries in this segment that have a spa_text
        eval_entries = [
            all_entries[id_to_idx[e["id"]]]
            for e in segment
            if all_entries[id_to_idx[e["id"]]].get("spa_text")
        ]
        print(f"Entries to eval: {len(eval_entries):,}")

        for entry in eval_entries:
            eid      = entry["id"]
            spk      = entry["speaker_id"]
            en_text  = entry.get("text_en", "")
            spa_text = entry.get("spa_text", "").strip()

            if not en_text or not spa_text:
                continue

            # Audio path (optional, needed for DNSMOS/TTS/BLASER-TTS)
            spa_audio = None
            if args.spa_audio_dir:
                candidate = Path(args.spa_audio_dir) / spk / f"{eid}.wav"
                if candidate.exists():
                    spa_audio = str(candidate)

            gi = id_to_idx[eid]
            print(f"  Eval: {eid}")

            if args.eval_comet and "comet" in eval_models:
                score = eval_comet(eval_models["comet"], en_text, spa_text)
                all_entries[gi]["comet_kiwi"] = round(score, 4)
                print(f"    COMETKiwi : {score:.4f}")

            if args.eval_blaser and "blaser" in eval_models:
                b = eval_blaser(en_text, spa_text, spa_audio,
                                eval_models["sonar_text"], eval_models["sonar_speech"],
                                eval_models["blaser"], eval_models["device"])
                if "blaser_ttt" in b:
                    all_entries[gi]["blaser_ttt"] = round(b["blaser_ttt"], 4)
                    print(f"    BLASER TTT: {b['blaser_ttt']:.4f}")
                if "blaser_tts" in b:
                    all_entries[gi]["blaser_tts"] = round(b["blaser_tts"], 4)
                    print(f"    BLASER TTS: {b['blaser_tts']:.4f}")

            if args.eval_dnsmos and "dnsmos" in eval_models and spa_audio:
                score = eval_dnsmos(eval_models["dnsmos"], spa_audio)
                if score is not None:
                    all_entries[gi]["dnsmos_ovrl"] = round(score, 4)
                    print(f"    DNSMOS    : {score:.4f}")

            if args.eval_tts and "whisper" in eval_models and spa_audio:
                wer, cer, transcript = eval_tts(eval_models["whisper"], spa_audio, spa_text)
                all_entries[gi]["tts_wer"]              = round(wer, 4) if wer is not None else None
                all_entries[gi]["tts_cer"]              = round(cer, 4) if cer is not None else None
                all_entries[gi]["whisper_transcription"] = transcript
                print(f"    WER: {wer:.4f}  CER: {cer:.4f}")

        save_index(all_entries, index_path)
        print("Eval complete. Index updated.")

    # ── optional zip ─────────────────────────────────────────
    if args.zip:
        zip_name = f"{index_path.stem}_{model_slug}.zip"
        zip_path = seg_out_dir / zip_name
        print(f"\nZipping → {zip_path} …")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for file in spa_txt_dir.rglob("*.txt"):
                if file.is_file():
                    zf.write(file, file.relative_to(seg_out_dir))
        print(f"Done. {zip_path.name}  ({zip_path.stat().st_size/1e6:.1f} MB)")


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EN→ES translation + optional eval pipeline.")

    # Translation
    parser.add_argument("--model",           required=True, choices=["translategemma", "milmmt"])
    parser.add_argument("--index", required=True, nargs="+",
                        help="Path(s) to segment JSON or master_index.json (space-separated for multiple)")
    parser.add_argument("--workspace",       required=True, help="Base dir where eng_txt lives (for resolving relative eng_text paths)")
    parser.add_argument("--out-dir",         required=True, dest="out_dir", help="Output root where spa_txt_<model>/ will be created")
    parser.add_argument("--segment",         type=int, default=None,
                        help="Segment index (0-9). Omit when passing a pre-split segment JSON.")
    parser.add_argument("--total-segments",  type=int, default=10, dest="total_segments")
    parser.add_argument("--zip",             action="store_true", help="Zip output after done")

    # Eval (all optional)
    parser.add_argument("--eval-dnsmos",  action="store_true", dest="eval_dnsmos")
    parser.add_argument("--eval-blaser",  action="store_true", dest="eval_blaser")
    parser.add_argument("--eval-comet",   action="store_true", dest="eval_comet")
    parser.add_argument("--eval-tts",     action="store_true", dest="eval_tts")

    # Eval dependencies
    parser.add_argument("--dnsmos-model",  dest="dnsmos_model",  help="Path to sig_bak_ovr.onnx")
    parser.add_argument("--spa-audio-dir", dest="spa_audio_dir", help="Dir with Spanish wav files")

    args = parser.parse_args()

    # Validate eval dependencies
    if args.eval_dnsmos and not args.dnsmos_model:
        parser.error("--eval-dnsmos requires --dnsmos-model")
    if (args.eval_dnsmos or args.eval_tts) and not args.spa_audio_dir:
        parser.error("--eval-dnsmos / --eval-tts require --spa-audio-dir")

    run(args)
