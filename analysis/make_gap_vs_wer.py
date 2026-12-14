#!/usr/bin/env python3
"""Figure 3: compounding gap vs WER, read from table3_canonical.csv (run table3.py first)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from common import FIGURES, HERE  # noqa: E402

t3 = pd.read_csv(HERE / "table3_canonical.csv")
t3["gap"] = t3.Component_COMETKiwi_Score - t3.Compounded_COMETKiwi_Score

r_wer = stats.pearsonr(t3.gap, t3.TTS_WER)
r_cer = stats.pearsonr(t3.gap, t3.TTS_CER)
rho = stats.spearmanr(t3.gap, t3.TTS_WER)

COLORS = {"Kokoro": "#1f77b4", "Melo": "#2ca02c", "Piper": "#ff7f0e", "Parler": "#d62728"}

fig, ax = plt.subplots(figsize=(6.4, 4.8))
m, b = np.polyfit(t3.TTS_WER, t3.gap, 1)
xs = [t3.TTS_WER.min() * 0.95, t3.TTS_WER.max() * 1.03]
ax.plot(xs, [m * x + b for x in xs], "--", color="grey", lw=1.4,
        label=f"OLS fit (r={r_wer.statistic:.2f})", zorder=1)

for engine, g in t3.groupby("tts", sort=False):
    ax.scatter(g.TTS_WER, g.gap, s=70, color=COLORS[engine], label=engine,
               edgecolor="white", linewidth=0.6, zorder=3)

ax.set_xlabel(r"WER  (final Spanish audio) $\rightarrow$ worse")
ax.set_ylabel(r"Compounding gap  $\Delta$ = COMET$_{component}$ - COMET$_{compounded}$")
ax.set_title("Compounded-COMET gap tracks synthesis error across 16 cascades",
             fontsize=11)
ax.grid(alpha=0.3, linewidth=0.6)
ax.text(0.03, 0.97,
        f"Pearson r = {r_wer.statistic:.3f}  (p = {r_wer.pvalue:.1e})\n"
        f"Spearman $\\rho$ = {rho.statistic:.3f}\n"
        f"(vs CER: r = {r_cer.statistic:.3f})",
        transform=ax.transAxes, va="top", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="grey", alpha=0.9))
ax.legend(loc="lower right", fontsize=9, framealpha=0.9)
fig.tight_layout()

fig.savefig(FIGURES / "gap_vs_wer.png", dpi=300)
print("wrote", FIGURES / "gap_vs_wer.png")
