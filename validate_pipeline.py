import os
import pandas as pd
import glob
import argparse
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--eng_text_dir", type=str, required=True)
parser.add_argument("--spa_text_dir", type=str, required=True)
parser.add_argument("--spa_audio_dir", type=str, help="Directory containing generated Spanish audio files (organized by speaker subfolders)", required=True)
parser.add_argument("--results_csv", type=str, required=True)
parser.add_argument("--dnsmos_model_path", type=str, help="Path to the DNSMOS ONNX model file (e.g., sig_bak_ovr.onnx)", required=True)
parser.add_argument("--run_standard", action="store_true", help="Run TTT, TTS, and DNSMOS")
parser.add_argument("--run_blaser", action="store_true", help="Run BLASER")
parser.add_argument("--run_s2st", action="store_true", help="Run S2ST evaluation (DNSMOS + BLASER)")
args = parser.parse_args()

# --- DIRECTORY CONFIGURATION ---
ENG_TEXT_DIR = args.eng_text_dir
SPA_TEXT_DIR = args.spa_text_dir
SPA_AUDIO_DIR = args.spa_audio_dir
RESULTS_CSV = args.results_csv
DNSMOS_MODEL_PATH = args.dnsmos_model_path 

# --- PIPELINE TOGGLES ---
EVALUATE_TTT =  None#args.run_standard
EVALUATE_TTS =  args.run_standard
EVALUATE_DNSMOS = None #and args.run_s2st
EVALUATE_BLASER = args.run_blaser #and args.run_s2st

# --- CONDITIONAL IMPORTS ---
if EVALUATE_TTS:
    import whisper
    import jiwer
if EVALUATE_TTT:
    from comet import download_model, load_from_checkpoint
if EVALUATE_DNSMOS:
    import onnxruntime as ort
    import soundfile as sf
    import librosa
    import numpy as np
if EVALUATE_BLASER:
    from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline
    from sonar.inference_pipelines.speech import SpeechToEmbeddingModelPipeline
    from sonar.models.blaser.loader import load_blaser_model

# DNSMOS Constants
DNSMOS_SAMPLING_RATE = 16000
DNSMOS_INPUT_LENGTH_SAMPLES = 144160 

def load_text(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read().strip()
    except FileNotFoundError:
        return None

def evaluate_tts_intelligibility(asr_model, audio_path, reference_text):
    result = asr_model.transcribe(audio_path, language="es")
    transcription = result["text"].strip()
    text_cleaner = jiwer.Compose([jiwer.RemovePunctuation(), jiwer.ToLowerCase()])
    ref_clean = text_cleaner(reference_text)
    hyp_clean = text_cleaner(transcription)
    if not ref_clean:
        return 0.0, 0.0, transcription
    return jiwer.wer(ref_clean, hyp_clean), jiwer.cer(ref_clean, hyp_clean), transcription

def evaluate_dnsmos(model_session, audio_path):
    try:
        audio, sample_rate = sf.read(audio_path)
    except Exception:
        return None
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sample_rate != DNSMOS_SAMPLING_RATE:
        try:
            audio = librosa.resample(y=audio, orig_sr=sample_rate, target_sr=DNSMOS_SAMPLING_RATE)
        except Exception:
            return None
    audio = audio.astype(np.float32)
    ovrl_scores = []
    try:
        input_name = model_session.get_inputs()[0].name
        for i in range(0, len(audio), DNSMOS_INPUT_LENGTH_SAMPLES):
            chunk = audio[i : i + DNSMOS_INPUT_LENGTH_SAMPLES]
            if len(chunk) < DNSMOS_INPUT_LENGTH_SAMPLES:
                padding = np.zeros(DNSMOS_INPUT_LENGTH_SAMPLES - len(chunk), dtype=np.float32)
                chunk = np.concatenate((chunk, padding))
            chunk = np.reshape(chunk, (1, DNSMOS_INPUT_LENGTH_SAMPLES))
            output = model_session.run(None, {input_name: chunk})
            ovrl_scores.append(output[0][0][2]) 
        return float(np.mean(ovrl_scores)) if ovrl_scores else None
    except Exception:
        return None

def main():
    print(f"Initializing Evaluation Pipeline... (Standard: {args.run_standard}, BLASER: {args.run_blaser})")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    asr_model, comet_model, dnsmos_session = None, None, None
    sonar_text_enc, sonar_speech_enc, blaser_model = None, None, None
    
    if EVALUATE_TTS:
        print("Loading Whisper ASR model...")
        asr_model = whisper.load_model("large-v3").to(device)
    if EVALUATE_TTT:
        print("Loading COMETKiwi model...")
        comet_model = load_from_checkpoint(download_model("Unbabel/wmt22-cometkiwi-da"))
    if EVALUATE_DNSMOS:
        print(f"Loading DNSMOS ONNX model...")
        dnsmos_session = ort.InferenceSession(DNSMOS_MODEL_PATH)
    if EVALUATE_BLASER:
        print("Loading SONAR Encoders and BLASER 2.0 QE model...")
        sonar_text_enc = TextToEmbeddingModelPipeline(encoder="text_sonar_basic_encoder", tokenizer="text_sonar_basic_encoder", device=device)
        sonar_speech_enc = SpeechToEmbeddingModelPipeline(encoder="sonar_speech_encoder_spa", device=device)
        blaser_model = load_blaser_model("blaser_2_0_qe").to(device).eval()

    # --- SMART CSV UPDATING LOGIC ---
    existing_data = {}
    if os.path.exists(RESULTS_CSV):
        print(f"Found existing CSV. Updating columns for: {RESULTS_CSV}")
        df_existing = pd.read_csv(RESULTS_CSV)
        existing_data = df_existing.set_index('File').to_dict('index')

    results = []
    
    for spa_text_path in glob.glob(os.path.join(SPA_TEXT_DIR, "**", "*.txt"), recursive=True):
        rel_path = os.path.relpath(spa_text_path, SPA_TEXT_DIR)
        base_name = os.path.splitext(os.path.basename(spa_text_path))[0]
        
        eng_text_path = os.path.join(ENG_TEXT_DIR, rel_path)
        speaker_id = base_name.split('_')[0]
        spa_audio_path = os.path.join(SPA_AUDIO_DIR, speaker_id, f"{base_name}.wav")
        
        spa_text = load_text(spa_text_path)
        eng_text = load_text(eng_text_path)
        
        if not eng_text or not spa_text:
            continue
            
        print(f"\nEvaluating: {base_name}")
        
        metrics = existing_data.get(base_name, {
            "File": base_name,
            "English_Source": eng_text,
            "Spanish_Generated": spa_text,
            "Whisper_Transcription": None,
            "TTT_COMETKiwi_Score": None,
            "TTS_WER": None,
            "TTS_CER": None,
            "DNSMOS_OVRL": None,
            "BLASER_TTT_Score": None,  
            "BLASER_TTS_Score": None   
        })

        if EVALUATE_TTT:
            comet_data = [{"src": eng_text, "mt": spa_text}]
            comet_output = comet_model.predict(comet_data, batch_size=64, gpus=1 if torch.cuda.is_available() else 0, num_workers=2)
            metrics["TTT_COMETKiwi_Score"] = comet_output.scores[0]
            print(f"  - COMETKiwi: {metrics['TTT_COMETKiwi_Score']:.4f}")

        if os.path.exists(spa_audio_path):
            if os.path.getsize(spa_audio_path) < 44:
                print(f"  - Audio Evaluation skipped (Corrupt or empty audio file: {spa_audio_path})")
            else:
                if EVALUATE_TTS:
                    wer, cer, transcription = evaluate_tts_intelligibility(asr_model, spa_audio_path, spa_text)
                    metrics["TTS_WER"] = wer
                    metrics["TTS_CER"] = cer
                    metrics["Whisper_Transcription"] = transcription
                    print(f"  - TTS WER: {wer:.4f}")
                
                if EVALUATE_DNSMOS:
                    metrics["DNSMOS_OVRL"] = evaluate_dnsmos(dnsmos_session, spa_audio_path)
                    if metrics["DNSMOS_OVRL"] is not None:
                        print(f"  - DNSMOS OVRL: {metrics['DNSMOS_OVRL']:.4f}")
                
                if EVALUATE_BLASER:
                    try:
                        eng_text_emb = sonar_text_enc.predict([eng_text], source_lang="eng_Latn").to(device)
                        spa_text_emb = sonar_text_enc.predict([spa_text], source_lang="spa_Latn").to(device)
                        metrics["BLASER_TTT_Score"] = blaser_model(src=eng_text_emb, mt=spa_text_emb).item()
                        print(f"  - BLASER TTT: {metrics['BLASER_TTT_Score']:.4f}")

                        spa_audio_emb = sonar_speech_enc.predict([spa_audio_path]).to(device)
                        metrics["BLASER_TTS_Score"] = blaser_model(src=eng_text_emb, mt=spa_audio_emb).item()
                        print(f"  - BLASER TTS: {metrics['BLASER_TTS_Score']:.4f}")
                    except Exception as e:
                        print(f"  - Error during BLASER inference: {e}")
        else:
            print("  - Audio Evaluation skipped (Missing audio file)")
            
        results.append(metrics)

    df = pd.DataFrame(results)
    df.to_csv(RESULTS_CSV, index=False)
    print(f"\nEvaluation complete! Results saved/updated in '{RESULTS_CSV}'")

if __name__ == "__main__":
    main()


