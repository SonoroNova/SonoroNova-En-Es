import argparse
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--dataset_root", type=str, default="/home/aakashd/exp/Final_eval")
args = parser.parse_args()

# Paths
DATASET_ROOT = Path(args.dataset_root)
TTS_OUTPUT_ROOT = DATASET_ROOT / "Piper_output"
TTS_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

# Piper Model path
MODEL_PATH = "/home/aakashd/exp/ondevicetranslation/translation_data/es_ES-sharvard-medium.onnx"

if not Path(MODEL_PATH).exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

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

        cmd = ["piper", "--model", MODEL_PATH, "--output_file", str(output_path)]
        
        try:
            result = subprocess.run(
                cmd,
                input=text,
                text=True,
                capture_output=True,
                check=True
            )
            print(f"[DONE] Saved: {output_path.name}")
        except subprocess.CalledProcessError as e:
            print(f"[ERROR] Failed processing {txt_path.name}: {e}")
            if e.stderr:
                print(e.stderr)

print("\nAll files processed.")
