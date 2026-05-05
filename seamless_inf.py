#!/usr/bin/env python3
"""
seamless_s2st_inference.py
===========================
Step: S2ST baseline evaluation using SeamlessM4T-v2-large.

Reads master_index.json, runs English audio through SeamlessM4T-v2-large
for direct Speech-to-Speech translation (EN→ES), saves the output audio,
and writes results back into master_index.json under a dedicated field.

This produces your E2E cascade BASELINE for the NeurIPS paper —
the result SeamlessM4T achieves in one shot vs your
translate-gemma + Kokoro pipeline.

Output per entry
----------------
  seamless_spa_audio : "seamless_s2st/2197/2197_0003.wav"
  seamless_spa_text  : intermediate transcript (S2TT output, free)
  seamless_wer       : WER of seamless output (via Whisper)
  seamless_cer       : CER of seamless output

Usage
-----
  pip install transformers torchaudio soundfile jiwer
  python seamless_s2st_inference.py

Notes
-----
  - Uses SeamlessM4Tv2ForSpeechToSpeech (dedicated S2ST sub-model)
    which is faster and lighter than the full SeamlessM4Tv2Model.
  - Also runs S2TT in the same forward pass for free text output.
  - Resumable: skips entries where seamless_spa_audio is already set.
  - Saves output as 16kHz mono WAV (model native sample rate).
"""

import json, os, re, time
from pathlib import Path

import torch
import torchaudio
import soundfile as sf
import numpy as np

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kw): return it

# ╔══════════════════════════════════════════════════════════╗
# ║                       CONFIG                             ║
# ╚══════════════════════════════════════════════════════════╝
# Using already-downloaded data from Final_eval directory
ENG_AUDIO_DIR = Path("data/eng_audio")
ENG_TEXT_DIR  = Path("data/eng_txt")
OUT_DIR       = Path("data/output")
SEAMLESS_DIR  = OUT_DIR / "seamless_s2st"   # output audio goes here
INDEX_PATH    = OUT_DIR / "seamless_results.json"  # store results here

MODEL_NAME    = "facebook/seamless-m4t-v2-large"
SRC_LANG      = "eng"   # SeamlessM4T language code for English
TGT_LANG      = "spa"   # SeamlessM4T language code for Spanish

BATCH_SIZE    = 8        # clips per GPU batch — reduce if OOM
SAVE_INTERVAL = 50       # flush results every N clips

# WER evaluation — set to False to skip (saves time, Whisper not needed)
RUN_WER_EVAL  = True
WHISPER_MODEL = "large-v3"  # used for WER eval of seamless output
# ════════════════════════════════════════════════════════════


# ── device setup ──────────────────────────────────────────────────────────────

def get_device() -> torch.device:
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name}  |  VRAM: {props.total_memory / 1e9:.1f} GB")
    elif torch.backends.mps.is_available():
        dev = torch.device("mps")
        print("GPU: Apple MPS")
    else:
        dev = torch.device("cpu")
        print("WARNING: No GPU found — running on CPU, will be very slow")
    return dev


# ── model loading ─────────────────────────────────────────────────────────────

def load_seamless(device: torch.device):
    """
    Load the dedicated S2ST sub-model (lighter than full SeamlessM4Tv2Model).
    Also returns the processor.
    """
    from transformers import AutoProcessor, SeamlessM4Tv2ForSpeechToSpeech

    print(f"Loading {MODEL_NAME} ...")
    processor = AutoProcessor.from_pretrained(MODEL_NAME)

    # Use bfloat16 on GPU to halve VRAM usage — seamless supports it
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    model = SeamlessM4Tv2ForSpeechToSpeech.from_pretrained(
        MODEL_NAME,
        torch_dtype=dtype,
        device_map="auto" if device.type == "cuda" else None,
    )
    if device.type != "cuda":
        model = model.to(device)

    model.eval()
    print(f"Model loaded  |  dtype={dtype}  |  device={device}")
    return processor, model


def load_whisper(device: torch.device):
    """Whisper for WER evaluation of SeamlessM4T output."""
    import whisper
    print(f"Loading Whisper {WHISPER_MODEL} for eval ...")
    w = whisper.load_model(WHISPER_MODEL, device=str(device))
    return w


# ── audio helpers ─────────────────────────────────────────────────────────────

def load_audio_16k(wav_path: Path) -> torch.Tensor:
    """
    Load audio, resample to 16 kHz, convert to mono.
    Returns 1D float32 tensor.
    """
    waveform, sr = torchaudio.load(str(wav_path))
    if sr != 16_000:
        waveform = torchaudio.functional.resample(waveform, sr, 16_000)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    return waveform.squeeze(0)   # shape: (samples,)


def save_wav(audio_np: np.ndarray, sample_rate: int, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), audio_np, sample_rate)


# ── WER / CER helpers ─────────────────────────────────────────────────────────

def compute_wer_cer(reference: str, hypothesis: str) -> tuple[float, float]:
    import jiwer
    cleaner = jiwer.Compose([
        jiwer.RemovePunctuation(),
        jiwer.ToLowerCase(),
        jiwer.Strip(),
    ])
    ref = cleaner(reference)
    hyp = cleaner(hypothesis)
    if not ref:
        return 0.0, 0.0
    wer = jiwer.wer(ref, hyp)
    cer = jiwer.cer(ref, hyp)
    return round(wer, 4), round(cer, 4)


# ── inference ─────────────────────────────────────────────────────────────────

@torch.inference_mode()
def run_batch(
    processor,
    model,
    waveforms: list[torch.Tensor],   # list of 1D float32 tensors at 16kHz
    device: torch.device,
) -> tuple[list[np.ndarray], list[str]]:
    """
    Run one batch through SeamlessM4T S2ST.
    Returns:
      audio_outputs : list of numpy arrays (translated speech)
      text_outputs  : list of Spanish text strings (intermediate S2TT)
    """
    # Processor expects list of numpy arrays or list of tensors
    # padding=True handles variable-length inputs within a batch
    inputs = processor(
        audios=[w.numpy() for w in waveforms],
        sampling_rate=16_000,
        return_tensors="pt",
        padding=True,
    ).to(device)

    # Generate both speech tokens and text tokens in one pass
    # return_intermediate_token_ids=True gives us the text for free
    outputs = model.generate(
        **inputs,
        tgt_lang=TGT_LANG,
        return_intermediate_token_ids=True,   # gives text output too
        num_beams=5,
        speech_do_sample=False,
    )

    # ── decode audio ─────────────────────────────────────────
    # outputs[0] is the waveform tensor: (batch, 1, samples) or (batch, samples)
    sr = model.config.sampling_rate   # typically 16000
    speech_out = outputs.waveform     # shape (batch, 1, T) or (batch, T)
    if speech_out.dim() == 3:
        speech_out = speech_out.squeeze(1)   # → (batch, T)

    audio_arrays = [
        speech_out[i].cpu().float().numpy()
        for i in range(speech_out.shape[0])
    ]

    # ── decode text ───────────────────────────────────────────
    text_ids = outputs.sequences           # (batch, seq_len) integer token ids
    texts = processor.batch_decode(text_ids, skip_special_tokens=True)

    return audio_arrays, texts, sr


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    SEAMLESS_DIR.mkdir(parents=True, exist_ok=True)

    # ── scan existing audio files ─────────────────────────────
    print(f"Scanning existing audio from {ENG_AUDIO_DIR} ...")
    
    entries = []
    for wav_file in ENG_AUDIO_DIR.rglob("*.wav"):
        speaker_id = wav_file.parent.name
        stem = wav_file.stem
        
        # Corresponding text file
        txt_file = ENG_TEXT_DIR / speaker_id / f"{stem}.txt"
        if not txt_file.exists():
            continue
            
        entries.append({
            "id": stem,
            "speaker_id": speaker_id,
            "eng_audio": wav_file,
            "eng_text": txt_file,
            "seamless_spa_audio": None,
            "seamless_spa_text": None,
            "seamless_wer": None,
            "seamless_cer": None,
        })
    
    print(f"  Found {len(entries):,} audio+text pairs")
    
    # Load existing results if available
    results_map = {}
    if INDEX_PATH.exists():
        print(f"Loading existing results from {INDEX_PATH} ...")
        with open(INDEX_PATH, encoding="utf-8") as f:
            existing = json.load(f)
        results_map = {e["id"]: e for e in existing}
    
    # Filter to unprocessed entries
    todo = [e for e in entries if e["id"] not in results_map]
    print(f"  To process: {len(todo):,}  |  Already done: {len(results_map):,}")

    if not todo:
        print("Nothing to do — all entries already processed.")
        return

    # ── load models ───────────────────────────────────────────
    device    = get_device()
    processor, model = load_seamless(device)
    whisper_model = load_whisper(device) if RUN_WER_EVAL else None

    # ── batch inference ───────────────────────────────────────
    processed = 0
    errors    = 0

    for batch_start in tqdm(range(0, len(todo), BATCH_SIZE),
                             unit="batch", desc="SeamlessM4T S2ST"):
        batch = todo[batch_start : batch_start + BATCH_SIZE]

        # Load audio for batch
        waveforms = []
        valid_batch = []
        for entry in batch:
            try:
                wf = load_audio_16k(entry["eng_audio"])
                waveforms.append(wf)
                valid_batch.append(entry)
            except Exception as e:
                print(f"\n  [load error] {entry['id']}: {e}")
                errors += 1

        if not waveforms:
            continue

        # Run inference
        try:
            audio_arrays, texts, sr = run_batch(
                processor, model, waveforms, device)
        except Exception as e:
            print(f"\n  [inference error] batch {batch_start}: {e}")
            errors += len(valid_batch)
            continue

        # Save outputs + store results
        for entry, audio_np, spa_text in zip(valid_batch, audio_arrays, texts):
            stem     = entry["id"]
            spk_id   = entry["speaker_id"]
            out_wav  = SEAMLESS_DIR / spk_id / f"{stem}.wav"

            try:
                save_wav(audio_np, sr, out_wav)
            except Exception as e:
                print(f"\n  [save error] {stem}: {e}")
                errors += 1
                continue

            rel_path = str(out_wav.relative_to(OUT_DIR))
            spa_text = spa_text.strip()

            # Store result
            result_entry = {
                "id": stem,
                "speaker_id": spk_id,
                "eng_audio": str(entry["eng_audio"].relative_to(OUT_DIR)),
                "eng_text": str(entry["eng_text"].relative_to(OUT_DIR)),
                "seamless_spa_audio": rel_path,
                "seamless_spa_text": spa_text,
                "seamless_wer": None,
                "seamless_cer": None,
            }

            # WER evaluation
            if RUN_WER_EVAL and whisper_model:
                try:
                    # Transcribe seamless output with Whisper
                    result = whisper_model.transcribe(
                        str(out_wav), language="es")
                    whisper_transcript = result["text"].strip()

                    # Reference: our generated Spanish text
                    eng_txt_content = entry["eng_text"].read_text(encoding="utf-8").strip()
                    
                    wer, cer = compute_wer_cer(spa_text, whisper_transcript)
                    result_entry["seamless_wer"] = wer
                    result_entry["seamless_cer"] = cer
                except Exception as ex:
                    print(f"\n  [wer error] {stem}: {ex}")

            results_map[stem] = result_entry
            processed += 1

        # Periodic flush
        if processed % SAVE_INTERVAL == 0:
            _save_results(list(results_map.values()))
            print(f"  Checkpoint saved ({processed:,} processed, {errors} errors)")

    # Final save
    _save_results(list(results_map.values()))

    print(f"\n{'='*50}")
    print(f"Done. Processed: {processed:,} | Errors: {errors}")
    print(f"Output audio → {SEAMLESS_DIR}")
    print(f"Results saved → {INDEX_PATH}")


def _save_results(results: list[dict]):
    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()