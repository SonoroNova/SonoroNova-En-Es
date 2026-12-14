"""Paths and fixed speech-unit assets used by the paper workflows."""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
BENCHMARK_IDS = Path(os.environ.get(
    "BENCHMARK_IDS",
    str(HERE.parent / "eval" / "eval_results_Kokoro_output_MiLMMT-46-12B-v0.1.csv"),
)).expanduser()

MODELS_DIR = HERE / "models"
HUBERT_CKPT = MODELS_DIR / "mhubert_base_vp_en_es_fr_it3.pt"
KMEANS_CKPT = MODELS_DIR / "mhubert_base_vp_en_es_fr_it3_L11_km1000.bin"
VOCODER_DIR = MODELS_DIR / "vocoder_es"
HUBERT_LAYER = 11
KMEANS_CLUSTERS = 1000