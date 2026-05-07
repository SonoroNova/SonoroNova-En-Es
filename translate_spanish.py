#!/usr/bin/env python3
import argparse
import csv
import sys
import os
import urllib.error
import urllib.request
import json
from pathlib import Path

# --- CONFIGURATION ---
DATASET_ROOT     = Path("Final_eval/")
DEFAULT_TXT_DIR  = DATASET_ROOT /"data/eng_txt"
# DEFAULT_METADATA = DATASET_ROOT / "metadata_translaion.csv"
OLLAMA_BASE_URL  = "http://localhost:11434"

# Default list of models to evaluate if the user selects "all"
DEFAULT_MODELS = [
    "translategemma:12b",
    "aya-expanse:8b",
    "Unbabel/TowerInstruct-7B-v0.2",
    "xiaomi-research/MiLMMT-46-12B-v0.1"
]

def load_metadata(csv_path):
    rows = []
    fieldnames = []
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            rows = list(reader)
    return rows, fieldnames

def save_metadata(csv_path, rows, fieldnames):
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

def get_column_name(model_name):
    """Generates a clean CSV column name for the specific model."""
    clean_name = model_name.split("/")[-1].replace("-", "_").replace(":", "_").replace(".", "_").lower()
    return f"spanish_txt_{clean_name}"

def chunk_text(text, max_chars=4000):
    """Chunks text into smaller pieces while trying to respect sentence boundaries."""
    if len(text) <= max_chars:
        return [text]
        
    chunks = []
    current_chunk = ""
    sentences = text.replace("! ", "!|").replace("? ", "?|").replace(". ", ".|").split("|")
    
    for sentence in sentences:
        if len(current_chunk) + len(sentence) <= max_chars:
            current_chunk += sentence + " "
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            
            # If a single sentence is incredibly long (rare), split by words
            if len(sentence) > max_chars:
                words = sentence.split()
                temp_chunk = ""
                for word in words:
                    if len(temp_chunk) + len(word) + 1 <= max_chars:
                        temp_chunk += word + " "
                    else:
                        chunks.append(temp_chunk.strip())
                        temp_chunk = word + " "
                current_chunk = temp_chunk
            else:
                current_chunk = sentence + " "
                
    if current_chunk:
        chunks.append(current_chunk.strip())
        
    return chunks

def call_ollama(model_name, text):
    prompt = f"Translate the following English text to Spanish. Output ONLY the Spanish translation, no explanations or quotes.\n\nEnglish: {text}"
    prompt = (
            "You are a professional Spanish translator working on 19th-century literary text. "
            "Translate ONLY the following English text to Spanish. "
            "Output ONLY the Spanish translation, no explanations, no labels.\n\n"
            f"English: {text}"
        )
    req_body = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1}
    }
    
    req = urllib.request.Request(
        f"{OLLAMA_BASE_URL}/api/generate",
        data=json.dumps(req_body).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    
    with urllib.request.urlopen(req, timeout=120) as response:
        result = json.loads(response.read())
        return result.get("response", "").strip()

def call_ollama_chunked(model_name, text):
    """Handles translating potentially long text by chunking it first."""
    chunks = chunk_text(text)
    translated_chunks = []
    
    for chunk in chunks:
        translated = call_ollama(model_name, chunk)
        translated_chunks.append(translated)
        
    return " ".join(translated_chunks)

def load_hf_model(model_name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    print(f"\nLoading HF Model '{model_name}' into memory... (This may take a while to download weights)")
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
        
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, 
        torch_dtype=torch.bfloat16 if device != "cpu" else torch.float32,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True
    )
    
    if device == "mps":
        model.to("mps")
        
    return model, tokenizer, device

# def call_hf(model_name, text, model, tokenizer, device):
#     import torch
    
#     # TowerInstruct uses a very specific prompt format
#     if "TowerInstruct" in model_name:
#         messages = [{"role": "user", "content": f"Translate the following text from English into Spanish.\nEnglish: {text}\nSpanish:"}]
#     else:
#         messages = [{"role": "user", "content": f"Translate the following text from English to Spanish. Provide ONLY the translation.\n\nEnglish: {text}"}]
        
#     prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
#     inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
#     with torch.no_grad():
#         outputs = model.generate(**inputs, max_new_tokens=512, temperature=0.1)
        
#     generated_ids = outputs[0][inputs.input_ids.shape[-1]:]
#     response = tokenizer.decode(generated_ids, skip_special_tokens=True)
#     return response.strip()

def call_hf(model_name, text, model, tokenizer, device):
    import torch
    
    # 1. Handle TowerInstruct
    if "TowerInstruct" in model_name:
        messages = [{"role": "user", "content": f"Translate the following text from English into Spanish.\nEnglish: {text}\nSpanish:"}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        
    # 2. Handle Xiaomi MiLMMT (No chat template, raw completion)
    elif "MiLMMT" in model_name:
        # prompt = f"Translate this from English to Spanish:\nEnglish: {text}\nSpanish:"
        prompt = (
            "You are a professional Spanish translator working on 19th-century literary text. "
            "Translate ONLY the following English text to Spanish. "
            "Output ONLY the Spanish translation, no explanations, no labels.\n\n"
            f"English: {text}"
        )
        # MiLMMT docs specifically require add_special_tokens=False
        inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(device)
        
    # 3. Generic Fallback
    else:
        messages = [{"role": "user", "content": f"Translate the following text from English to Spanish. Provide ONLY the translation.\n\nEnglish: {text}"}]
        try:
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            # If any other model lacks a chat template, fall back to raw text
            # prompt = f"Translate the following text from English to Spanish.\n\nEnglish: {text}\nSpanish:"
            prompt = (
            "You are a professional Spanish translator working on 19th-century literary text. "
            "Translate ONLY the following English text to Spanish. "
            "Output ONLY the Spanish translation, no explanations, no labels.\n\n"
            f"English: {text}"
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    # Generate the translation
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=512, temperature=0.1)
        
    # Decode only the newly generated tokens (ignoring the prompt)
    generated_ids = outputs[0][inputs.input_ids.shape[-1]:]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True)
    
    return response.strip()

def call_hf_chunked(model_name, text, model, tokenizer, device):
    """Handles translating potentially long text by chunking it first."""
    chunks = chunk_text(text)
    translated_chunks = []
    
    for chunk in chunks:
        translated = call_hf(model_name, chunk, model, tokenizer, device)
        translated_chunks.append(translated)
        
    return " ".join(translated_chunks)

def process_model(model_name, txt_dir, metadata_file):
    print(f"\n{'='*50}\nStarting pipeline for model: {model_name}\n{'='*50}")
    
    backend = "hf" if "/" in model_name else "ollama"
    col_name = get_column_name(model_name)
    
    # Create an isolated output directory for this specific model
    out_dir_name = f"spanish_txt_{model_name.split('/')[-1].replace(':', '_')}"
    out_dir = DATASET_ROOT / out_dir_name
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Pre-load HuggingFace models
    hf_model, hf_tokenizer, hf_device = None, None, None
    if backend == "hf":
        try:
            hf_model, hf_tokenizer, hf_device = load_hf_model(model_name)
        except Exception as e:
            print(f"Failed to load HF model {model_name}: {e}")
            return

    # Metadata setup
    rows, fieldnames = load_metadata(metadata_file)
    if col_name not in fieldnames and fieldnames:
        fieldnames.append(col_name)
        
    id_to_idx = {r["id"]: i for i, r in enumerate(rows) if "id" in r}
    
    txt_files = list(txt_dir.glob("**/*.txt"))
    done, skipped, errors = 0, 0, 0
    
    for txt_file in txt_files:
        stem = txt_file.stem
        # Maintain subdirectories like '2197' in the output directory
        rel_path = txt_file.relative_to(txt_dir)
        out_path = out_dir / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Skip if already translated
        if out_path.exists():
            skipped += 1
            continue
            
        en_text = txt_file.read_text(encoding="utf-8").strip()
        if not en_text:
            continue
            
        print(f"[{model_name}] Translating: {txt_file.name}...")
        
        try:
            if backend == "ollama":
                es_text = call_ollama_chunked(model_name, en_text)
            else:
                es_text = call_hf_chunked(model_name, en_text, hf_model, hf_tokenizer, hf_device)
        except Exception as e:
            print(f"  [Error] {txt_file.name}: {e}")
            errors += 1
            continue
            
        out_path.write_text(es_text, encoding="utf-8")
        done += 1
        
        # Update metadata CSV
        rel_es_path = str(out_path.relative_to(DATASET_ROOT))
        if stem in id_to_idx:
            rows[id_to_idx[stem]][col_name] = rel_es_path
        else:
            new_row = {"id": stem, "txt_path": str(txt_file.relative_to(DATASET_ROOT)), "text": en_text, col_name: rel_es_path}
            rows.append(new_row)
            id_to_idx[stem] = len(rows) - 1
            if "id" not in fieldnames:
                fieldnames = ["id", "txt_path", "text", col_name]

    # Save progress to CSV
    save_metadata(metadata_file, rows, fieldnames)
    print(f"\n[Finished {model_name}] Translated: {done} | Skipped: {skipped} | Errors: {errors}")

def main():
    parser = argparse.ArgumentParser(description="Mass translate English text to Spanish using multiple models.")
    parser.add_argument("--models", type=str, default="translategemma:12b", help="Comma-separated list of models, or 'all'")
    args = parser.parse_args()
    
    if args.models.lower() == "all":
        models_to_run = DEFAULT_MODELS
    else:
        models_to_run = [m.strip() for m in args.models.split(",")]
        
    for model in models_to_run:
        DEFAULT_METADATA_model = DATASET_ROOT / f"metadata_{model.split('/')[-1].replace(':', '_')}.csv"
        process_model(model, DEFAULT_TXT_DIR, DEFAULT_METADATA_model)

if __name__ == "__main__":
    main()