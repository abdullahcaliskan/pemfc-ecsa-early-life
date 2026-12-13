from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from common import DATA, OUT, STRESS_LABELS, STRESS_ORDER, despine, save, set_style, bootstrap_mae_ci

set_style()

pred = pd.read_csv(DATA / "stress_combination_holdout_predictions.csv")

df = pred[
    (pred["variant"] == "A")
    & (pred["target"] == "ECSA_retention_30000")
    & (pred["protocol"] == "stress_combination_holdout")
    & (pred["model_block"] == "M3_early_ridge")
].copy()

# Apply publication-level font and spine configurations locally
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
    "svg.fonttype": "none",
})

# Layout: panel a large on the left, panels b & c stacked on the right
fig = plt.figure(figsize=(7.1, 4.2))
gs = GridSpec(2, 2, width_ratios=[1.25, 1.0], height_ratios=[1.0, 1.0], wspace=0.28, hspace=0.26)

ax1 = fig.add_subplot(gs[:, 0]) # Panel a
ax2 = fig.add_subplot(gs[0, 1]) # Panel b
ax3 = fig.add_subplot(gs[1, 1], sharex=ax2) # Panel c

# Refined colors and markers for cohesive identity
GROUP_COLORS = {
    "0.95V_40RH": "#718096",    # Slate grey
    "0.95V_70RH": "#2b5c8f",    # Muted blue
    "0.95V_100RH": "#2f855a",   # Muted green
    "1.15V_100RH": "#c53030",   # Muted red
}
markers = ["o", "s", "^", "D"]

# Panel a: Observed vs Predicted
for group, marker in zip(STRESS_ORDER, markers):
    temp = df[df["outer_group"] == group]
    ax1.scatter(
        temp["observed"],
        temp["predicted"],
        marker=marker,
        s=14,
        color=GROUP_COLORS[group],
        edgecolor="#1a202c",
        linewidths=0.3,
        alpha=0.8,
        label=STRESS_LABELS[group],
    )

lo = min(df["observed"].min(), df["predicted"].min()) - 0.03
hi = max(df["observed"].max(), df["predicted"].max()) + 0.03
# no clipping: some 1.15 V predictions are below zero when that group is held out

ax1.plot([lo, hi], [lo, hi], linestyle="--", color="#a0aec0", linewidth=0.6, zorder=1)
ax1.set_xlim(lo, hi)
ax1.set_ylim(lo, hi)
ax1.set_xlabel("Observed ECSA retention")
ax1.set_ylabel("Predicted ECSA retention")
ax1.legend(frameon=False, loc="lower right", fontsize=6.8, markerscale=0.85)

# Panels b & c: Absolute and Signed Errors
x_indices = np.arange(len(STRESS_ORDER))

for idx, group in enumerate(STRESS_ORDER):
    temp = df[df["outer_group"] == group]
    
    # Calculate errors
    abs_errors = (temp["predicted"] - temp["observed"]).abs().to_numpy()
    signed_errors = (temp["observed"] - temp["predicted"]).to_numpy()
    
    # -------------------------
    # Panel b (Absolute Error)
    # -------------------------
    # Boxplot
    ax2.boxplot(
        abs_errors,
        positions=[idx],
        widths=0.18,
        showfliers=False,
        patch_artist=True,
        boxprops=dict(facecolor="#f7fafc", edgecolor="#4a5568", linewidth=0.5),
        whiskerprops=dict(color="#4a5568", linewidth=0.5),
        capprops=dict(color="#4a5568", linewidth=0.5),
        medianprops=dict(color=GROUP_COLORS[group], linewidth=1.1),
        zorder=1.5
    )
    
    # Faint, jittered raw points
    rng = np.random.default_rng(20260703 + idx)
    jitter = rng.uniform(-0.05, 0.05, size=len(abs_errors))
    ax2.scatter(
        idx + jitter,
        abs_errors,
        s=10,
        color=GROUP_COLORS[group],
        alpha=0.45,
        edgecolor="none",
        zorder=2
    )
    
    # Overlay primary MAE marker and bootstrap CI
    mae_val = np.mean(abs_errors)
    ci_low, ci_high = bootstrap_mae_ci(temp["observed"], temp["predicted"], seed=20260703)
    ax2.errorbar(
        idx,
        mae_val,
        yerr=[[mae_val - ci_low], [ci_high - mae_val]],
        fmt=markers[idx],
        color=GROUP_COLORS[group],
        linestyle="none",
        markersize=4.4,  # Reduced by ~24%
        capsize=2.0,
        elinewidth=1.0,
        markeredgewidth=0.8,  # Thinner edge
        zorder=4
    )
    
    # -------------------------
    # Panel c (Signed Error / Bias)
    # -------------------------
    # Faint, jittered raw points
    rng = np.random.default_rng(20260703 + idx + 100)
    jitter = rng.uniform(-0.05, 0.05, size=len(signed_errors))
    ax3.scatter(
        idx + jitter,
        signed_errors,
        s=10,
        color=GROUP_COLORS[group],
        alpha=0.45,
        edgecolor="none",
        zorder=2
    )
    
    # Overlay primary Bias marker (reduced in size by ~25% and slightly thinner edges)
    bias_val = np.mean(signed_errors)
    ax3.scatter(
        [idx],
        [bias_val],
        marker=markers[idx],
        s=25,  # Reduced from 34 by ~26%
        color=GROUP_COLORS[group],
        edgecolor="#1a202c",
        linewidths=0.5,  # Thinner edge
        zorder=4
    )

# Format Panel b axes
ax2.set_ylabel("Absolute error")
ax2.set_ylim(bottom=0)
plt.setp(ax2.get_xticklabels(), visible=False)

# Format Panel c axes
ax3.set_ylabel("Signed error\n(observed - predicted)")
ax3.set_xlabel("Held-out stress group")
ax3.axhline(0, linestyle="--", color="#a0aec0", linewidth=0.6, zorder=1)

# Make Panel c y-axis symmetric around zero
max_se = max(np.abs(df["observed"] - df["predicted"]))
ylim_se = max_se * 1.15
ax3.set_ylim(-ylim_se, ylim_se)

# Set x-ticks for the groups
for ax in [ax2, ax3]:
    ax.set_xlim(-0.4, 3.4)
    ax.set_xticks(x_indices)

ax3.set_xticklabels(
    [STRESS_LABELS[g].replace(", ", "\n") for g in STRESS_ORDER],
    fontsize=7.0
)

# Apply axes styling, ticks, and despine to all panels
for ax in [ax1, ax2, ax3]:
    despine(ax)
    ax.spines["left"].set_linewidth(0.5)
    ax.spines["bottom"].set_linewidth(0.5)
    ax.spines["left"].set_color("#4a5568")
    ax.spines["bottom"].set_color("#4a5568")
    ax.tick_params(direction="out", length=2.5, width=0.5, color="#4a5568", colors="#4a5568")

# Light vertical background grid for panel a
ax1.grid(axis="x", color="#e2e8f0", linestyle="-", linewidth=0.4, alpha=0.7, zorder=0)
ax1.set_axisbelow(True)

# Very faint horizontal grids for error panels
ax2.grid(axis="y", color="#e2e8f0", linestyle="-", linewidth=0.4, alpha=0.7, zorder=0)
ax2.set_axisbelow(True)
ax3.grid(axis="y", color="#e2e8f0", linestyle="-", linewidth=0.4, alpha=0.7, zorder=0)
ax3.set_axisbelow(True)

# Panel letters
ax1.text(-0.13, 1.02, "a", transform=ax1.transAxes, fontweight="bold", fontsize=9.0)
ax2.text(-0.16, 1.04, "b", transform=ax2.transAxes, fontweight="bold", fontsize=9.0)
ax3.text(-0.16, 1.04, "c", transform=ax3.transAxes, fontweight="bold", fontsize=9.0)

fig.align_ylabels([ax1, ax2, ax3])

fig.tight_layout(pad=0.2)
fig.savefig(OUT / "Fig6_stress_holdout_final.pdf", bbox_inches="tight")
fig.savefig(OUT / "Fig6_stress_holdout_final.svg", bbox_inches="tight")
fig.savefig(OUT / "Fig6_stress_holdout_final.png", dpi=300, bbox_inches="tight")
plt.close(fig)
