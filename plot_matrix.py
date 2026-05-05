import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle


def create_combined_figure(csv_file="final_matrix.csv", output_file="Combined_Matrix.png"):
    df = pd.read_csv(csv_file)

    # Normalize TTT model display names; unmapped entries (baselines) are dropped
    # towerInstruct-7B (lowercase) is the Piper-only entry for TowerInstruct — map it to the same display name
    ttt_rename = {
        "MiLMMT-46-12B-v0.1":   "MiLMMT-46-12B",
        "translategemma_12b":    "translategemma-12B",
        "aya-expanse_8b":        "aya-expanse-8B",
        "TowerInstruct-7B-v0.2": "TowerInstruct-7B",
        "towerInstruct-7B":      "TowerInstruct-7B",
    }
    df["TTT_Model"] = df["TTT_Model"].map(ttt_rename)
    df = df.dropna(subset=["TTT_Model"])
    df = df[df["TTS_Engine"] != "End-to-End Baseline"]

    # Layout: (column in CSV, display title)
    metrics = [
        ("TTT_COMETKiwi_Score", "COMETKiwi ↑"),
        ("BLASER_TTT_Score",    "BLASER-T2T ↑"),
        ("BLASER_TTS_Score",    "BLASER-S2T ↑"),
        ("DNSMOS_OVRL",        "DNSMOS ↑"),
        ("TTS_WER",            "WER ↓"),
        ("TTS_CER",            "CER ↓"),
    ]

    ttt_order = ["MiLMMT-46-12B", "translategemma-12B", "aya-expanse-8B", "TowerInstruct-7B"]
    tts_order = ["Kokoro", "Melo", "Piper", "Parler"]
    n_rows, n_cols = len(ttt_order), len(tts_order)

    # Cells highlighted as recommended production cascades
    recommended = {
        ("MiLMMT-46-12B",    "Kokoro"), ("MiLMMT-46-12B",    "Melo"),
        ("translategemma-12B", "Kokoro"), ("translategemma-12B", "Melo"),
    }

    sns.set_theme(style="white", font="serif", font_scale=1.05)

    fig, axes = plt.subplots(2, 3, figsize=(20, 11))
    axes_flat = axes.flatten()

    for ax_idx, (col, title) in enumerate(metrics):
        ax = axes_flat[ax_idx]

        pivot = df.pivot(index="TTT_Model", columns="TTS_Engine", values=col)
        pivot = pivot.reindex(index=ttt_order, columns=tts_order)

        # Build string annotation array ('' for NaN cells)
        annot = np.full((n_rows, n_cols), "", dtype=object)
        for i, ttt in enumerate(ttt_order):
            for j, tts in enumerate(tts_order):
                val = pivot.iloc[i, j]
                if pd.notna(val):
                    annot[i, j] = f"{val:.3f}"

        sns.heatmap(
            pivot,
            ax=ax,
            annot=annot,
            fmt="",
            cmap="viridis",
            square=True,
            linewidths=1.0,
            linecolor="white",
            annot_kws={"size": 11},
            cbar_kws={"shrink": 0.75},
        )

        # Bold text for recommended cells
        # seaborn renders texts row-by-row, left-to-right → index = i*n_cols + j
        for i, ttt in enumerate(ttt_order):
            for j, tts in enumerate(tts_order):
                if (ttt, tts) in recommended:
                    idx = i * n_cols + j
                    if idx < len(ax.texts):
                        ax.texts[idx].set_fontweight("bold")

        # Red rectangle enclosing the 2×2 recommended block (rows 0-1, cols 0-1)
        rect = Rectangle((0, 0), 2, 2, fill=False, edgecolor="red", lw=2.5, zorder=5)
        ax.add_patch(rect)

        ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis="x", rotation=0, labelsize=11)
        ax.tick_params(axis="y", rotation=0, labelsize=10)

    # Shared legend for the red rectangle
    red_patch = mpatches.Patch(
        edgecolor="red", facecolor="none", linewidth=2.5,
        label="Recommended production cascade (bold value)"
    )
    fig.legend(
        handles=[red_patch], loc="lower center", fontsize=12,
        frameon=True, bbox_to_anchor=(0.5, 0.01)
    )

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_file}")


if __name__ == "__main__":
    create_combined_figure()