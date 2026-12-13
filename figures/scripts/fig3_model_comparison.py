from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import DATA, OUT, MODEL_LABELS, despine, save, set_style

set_style()

results = pd.read_csv(DATA / "confirmatory_model_results.csv")

models = [
    "M2_static_pls",
    "M3_early_ridge",
    "M3_early_pls",
    "M1_stress_pls",
    "nested_selector",
    "M3_early_gpr",
    "B0_mean",
    "B1_log_extrapolation",
    "B1_persistence",
]

df = results[
    (results["variant"] == "A")
    & (results["target"] == "ECSA_retention_30000")
    & (results["protocol"] == "LOEO")
    & (results["model_block"].isin(models))
].copy()

df["order"] = df["model_block"].map({m: i for i, m in enumerate(models)})
df = df.sort_values("order").reset_index(drop=True)

# Update font size and line/marker dimensions locally for a compact publication style
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "axes.linewidth": 0.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none", # Embed text as editable font elements rather than path outlines
})

fig, ax = plt.subplots(figsize=(4.2, 2.5))

y = np.arange(len(df))
x = df["mae"].to_numpy()
left = x - df["mae_ci_low"].to_numpy()
right = df["mae_ci_high"].to_numpy() - x
right_edge = df["mae_ci_high"].to_numpy()

# Plot model comparisons individually to control styling and emphasis
for i in range(len(df)):
    model_name = df.loc[i, "model_block"]
    is_main = (model_name == "M3_early_ridge")
    
    color = "#0f4c81" if is_main else "#718096"
    linewidth = 1.0 if is_main else 0.6
    capsize = 1.8 if is_main else 1.2
    markersize = 4.5 if is_main else 3.0
    
    ax.errorbar(
        x[i], y[i], xerr=[[left[i]], [right[i]]],
        fmt="o", color=color, markersize=markersize,
        capsize=capsize, elinewidth=linewidth, markeredgewidth=linewidth,
        zorder=4 if is_main else 3
    )

# Place annotations outside of the confidence intervals to prevent overlapping
for yi, xi in zip(y, x):
    re = right_edge[yi]
    is_main = (df.loc[yi, "model_block"] == "M3_early_ridge")
    ax.annotate(
        f"{xi:.4f}",
        xy=(re, yi),
        xytext=(4, 0),
        textcoords="offset points",
        va="center",
        ha="left",
        fontsize=6.5,
        color="#0f4c81" if is_main else "#4a5568",
        fontweight="bold" if is_main else "normal",
    )

ax.set_yticks(y)
ax.set_yticklabels([MODEL_LABELS[m] for m in df["model_block"]])

# Bold and color the target model label on the y-axis
for label in ax.get_yticklabels():
    if label.get_text() == "Early-ECSA Ridge":
        label.set_fontweight("bold")
        label.set_color("#0f4c81")
    else:
        label.set_color("#2d3748")

ax.invert_yaxis()
ax.set_xlabel("Mean Absolute Error (MAE)")

# Configure very light vertical grid lines running in background
ax.grid(axis="x", color="#e2e8f0", linestyle="-", linewidth=0.4, alpha=0.7, zorder=0)
ax.set_axisbelow(True)

despine(ax)

# Style axes spines and tick lines to be clean and thin
ax.spines["left"].set_linewidth(0.5)
ax.spines["bottom"].set_linewidth(0.5)
ax.spines["left"].set_color("#4a5568")
ax.spines["bottom"].set_color("#4a5568")
ax.tick_params(direction="out", length=2.5, width=0.5, color="#4a5568", colors="#4a5568")

# Highlight the prespecified main model with an elegant outer ring
main_idx = df.index[df["model_block"] == "M3_early_ridge"][0]
ax.scatter(
    [df.loc[main_idx, "mae"]],
    [main_idx],
    facecolors="none",
    edgecolors="#0f4c81",
    s=50,
    linewidths=0.7,
    zorder=5,
)

# Set dynamic x-limit to ensure room for the right-aligned annotations
max_ci_high = df["mae_ci_high"].max()
ax.set_xlim(0, max_ci_high * 1.15)

fig.tight_layout(pad=0.2)
fig.savefig(OUT / "Fig3_model_block_comparison_final.pdf", bbox_inches="tight")
fig.savefig(OUT / "Fig3_model_block_comparison_final.svg", bbox_inches="tight")
fig.savefig(OUT / "Fig3_model_block_comparison_final.png", dpi=300, bbox_inches="tight")
plt.close(fig)

