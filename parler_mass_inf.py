import argparse
import torch
import soundfile as sf
import numpy as np
from pathlib import Path
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--dataset_root", type=str, default="/home/aakashd/exp/Final_eval")
args = parser.parse_args()

# Paths
DATASET_ROOT = Path(args.dataset_root)
TTS_OUTPUT_ROOT = DATASET_ROOT / "Parler_output"
TTS_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

# Device configuration
device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Initialize model and tokenizers once
print("Loading Parler-TTS model and tokenizers...")
model_name = "parler-tts/parler-tts-mini-multilingual-v1.1"
model = ParlerTTSForConditionalGeneration.from_pretrained(model_name).to(device)
tokenizer = AutoTokenizer.from_pretrained(model_name)
description_tokenizer = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)

# Default voice description (you can modify this as needed)
description = "Steven's voice is enthusiastic and perfect in delivery, with a very close recording that almost has no background noise."
description_inputs = description_tokenizer(description, return_tensors="pt").to(device)

txt_dirs = list(DATASET_ROOT.glob("spanish_txt_*"))
priority_order = ["translategemma", "aya-expanse", "towerinstruct", "milmmt"]
txt_dirs = sorted(txt_dirs, key=lambda d: next((i for i, p in enumerate(priority_order) if p in d.name.lower()), len(priority_order)))

if not txt_dirs:
    print(f"No spanish_txt_* folders found in {DATASET_ROOT}")

for txt_dir in txt_dirs:
    dir_name = txt_dir.name
    out_model_dir = TTS_OUTPUT_ROOT / dir_name
    
    txt_files = sorted(txt_dir.glob("**/*.txt"))
    if not txt_files:
        continue
        
    print(f"\nFound {len(txt_files)} files to process in {dir_name}.")

    for txt_path in txt_files:
        rel_path = txt_path.relative_to(txt_dir)
        output_path = out_model_dir / rel_path.with_suffix(".wav")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if output_path.exists():
            print(f"[SKIP] {output_path.name} already exists.")
            continue

        text = txt_path.read_text(encoding="utf-8").strip()
        if not text:
            print(f"[SKIP] {txt_path.name} is empty.")
            continue

        print(f"[TTS] Processing: {txt_path.name} ...")

        # Tokenize the prompt text
        prompt_inputs = tokenizer(text, return_tensors="pt").to(device)

        # Generate audio
        with torch.no_grad():
            generation = model.generate(
                input_ids=description_inputs.input_ids,
                attention_mask=description_inputs.attention_mask,
                prompt_input_ids=prompt_inputs.input_ids,
                prompt_attention_mask=prompt_inputs.attention_mask
            )
        
        audio_arr = generation.cpu().numpy().squeeze()
        sf.write(output_path, audio_arr, model.config.sampling_rate)
        print(f"[DONE] Saved: {output_path.name}")

print("\nAll files processed.")
