#!/usr/bin/env python3
"""Figure 1: construction pipeline. Counts are those in Section 3 and Table 1."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from common import FIGURES  # noqa: E402

OUT = FIGURES / "pipeline.pdf"

STAGES = [
    ("Stage 1: Source", "#e3effa", "#4a7fb5", [
        ("HiFiTTS-2", True), ("36.7k h, 22.05 kHz", False),
        ("3–20 s, single speaker", False), ("seed 42", False),
        ("350,596 utt", True), ("1,315 spk · 1,017 h", False)]),
    ("Stage 2: TTT", "#e2f4ec", "#3f8f6b", [
        ("recommended", True), ("translategemma-12B", False), ("MiLMMT-46-12B", False),
        ("ablation", True), ("aya-expanse-8B", False), ("TowerInstruct-7B", False)]),
    ("Stage 3: TTS", "#eeebfa", "#6b5fb0", [
        ("engines", True), ("Kokoro (3 voices)", False), ("MeloTTS (1 voice)", False),
        ("Piper (1 voice)", False), ("Parler-TTS (prompted)", False),
        ("→ 16 cascades", True)]),
    ("Stage 4: Benchmark", "#fbece6", "#b5654a", [
        ("1,327 utt × 16", True), ("COMETKiwi, BLASER", False),
        ("DNSMOS, WER, CER", False), ("3 reference systems", False), ("paired tests", False),
        ("→ 4 recommended", True)]),
    ("Tiering & release", "#edf5e1", "#6f9a3c", [
        ("each utterance via", False), ("1 of 4 cascades", False),
        ("Tier 4: 20,752 out", False), ("unscored: 80", False),
        ("329,764 pairs", True), ("961 h, Tiers 1–3", False)]),
]


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    W, H = 6.3, 1.72
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    n, gap = len(STAGES), 0.15
    bw = (W - 0.04 - gap * (n - 1)) / n
    top, bh = H - 0.04, H - 0.08
    for i, (title, fill, edge, lines) in enumerate(STAGES):
        x = 0.02 + i * (bw + gap)
        ax.add_patch(FancyBboxPatch((x, top - bh), bw, bh, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc=fill, ec=edge, lw=0.9))
        ax.text(x + bw / 2, top - 0.13, title, ha="center", va="center",
                fontsize=7.0, weight="bold", color=edge)
        step = (bh - 0.32) / max(len(lines), 1)
        for j, (txt, bold) in enumerate(lines):
            ax.text(x + bw / 2, top - 0.34 - j * step, txt, ha="center", va="center",
                    fontsize=6.2, weight="bold" if bold else "normal", color="#222222")
        if i < n - 1:
            xa, xb, ym = x + bw + 0.01, x + bw + gap - 0.01, top - bh / 2
            ax.add_patch(FancyArrowPatch((xa, ym), (xb, ym), arrowstyle="-|>",
                                         mutation_scale=7, lw=0.9, color="#555555"))
    fig.savefig(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
