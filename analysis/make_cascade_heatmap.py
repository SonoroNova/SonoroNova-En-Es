#!/usr/bin/env python3
"""Figure 2: benchmark heatmap, read from table3_canonical.csv (run table3.py first)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from common import FIGURES, HERE  # noqa: E402

SRC = HERE / "table3_canonical.csv"
OUT = FIGURES / "cascade_heatmap.pdf"

TTT = ["MiLMMT-46-12B", "translategemma-12B", "aya-expanse-8B", "TowerInstruct-7B"]
TTS = ["Kokoro", "Melo", "Piper", "Parler"]
PANELS = [
    ("COMETKiwi (comp.) ↑", "Component_COMETKiwi_Score", ".4f"),
    ("BLASER-T2T ↑", "BLASER_TTT_Score", ".4f"),
    ("BLASER-T2S ↑", "BLASER_TTS_Score", ".4f"),
    ("DNSMOS ↑", "DNSMOS_OVRL", ".2f"),
    ("WER ↓", "TTS_WER", ".4f"),
    ("CER ↓", "TTS_CER", ".4f"),
]
RECOMMENDED = {(r, c) for r in range(2) for c in range(2)}


def main() -> None:
    d = pd.read_csv(SRC)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 3.3))
    for k, (ax, (title, col, fmt)) in enumerate(zip(axes.flat, PANELS)):
        mat = (d.pivot(index="ttt", columns="tts", values=col)
                .reindex(index=TTT, columns=TTS).to_numpy(dtype=float))
        sns.heatmap(mat, annot=True, fmt=fmt, cmap="viridis_r" if "↓" in title else "viridis",
                    ax=ax, cbar=False, linewidths=0.4, linecolor="white",
                    annot_kws={"fontsize": 6.3},
                    xticklabels=TTS, yticklabels=[t.replace("-46-12B", "")
                                                  .replace("-12B", "")
                                                  .replace("-8B", "")
                                                  .replace("-7B", "") for t in TTT])
        ax.set_title(title, fontsize=8.5, pad=3)
        ax.tick_params(axis="both", labelsize=7, length=0, pad=2)
        ax.set_yticklabels(ax.get_yticklabels() if k % 3 == 0 else [], rotation=0)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
        for txt in ax.texts:
            x, y = txt.get_position()
            if (int(y), int(x)) in RECOMMENDED:
                txt.set_weight("bold")
        for r, c in RECOMMENDED:
            ax.add_patch(patches.Rectangle((c, r), 1, 1, lw=1.4, ec="red", fc="none", zorder=10))
    fig.legend(handles=[Line2D([0], [0], color="red", lw=1.6,
                               label="Recommended production cascade (bold)")],
               loc="lower center", frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=[0, 0.04, 1, 1], h_pad=0.8, w_pad=0.6)
    fig.savefig(OUT, bbox_inches="tight")
    print("wrote", OUT)
    assert np.isfinite(d[[c for _, c, _ in PANELS]].to_numpy(dtype=float)).all()


if __name__ == "__main__":
    main()
