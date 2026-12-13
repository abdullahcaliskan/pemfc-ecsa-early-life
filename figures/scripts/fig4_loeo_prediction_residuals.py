from __future__ import annotations

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from common import DATA, OUT, despine, save, set_style

set_style()

pred = pd.read_csv(DATA / "loeo_predictions.csv")
metrics = pd.read_csv(DATA / "confirmatory_model_results.csv")

df = pred[
    (pred["variant"] == "A")
    & (pred["target"] == "ECSA_retention_30000")
    & (pred["protocol"] == "LOEO")
    & (pred["model_block"] == "M3_early_ridge")
].copy()

m = metrics[
    (metrics["variant"] == "A")
    & (metrics["target"] == "ECSA_retention_30000")
    & (metrics["protocol"] == "LOEO")
    & (metrics["model_block"] == "M3_early_ridge")
].iloc[0]

df["residual"] = df["predicted"] - df["observed"]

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

# Compact single-column vertical layout
fig = plt.figure(figsize=(3.2, 4.3))
gs = GridSpec(2, 1, height_ratios=[2.3, 1.0], hspace=0.15)

# Panel a: Observed vs Predicted
ax1 = fig.add_subplot(gs[0])
ax1.scatter(
    df["observed"], df["predicted"],
    s=14, color="#2b5c8f", edgecolor="#1a304a", linewidths=0.3, alpha=0.75, zorder=3
)

lo = min(df["observed"].min(), df["predicted"].min()) - 0.03
hi = max(df["observed"].max(), df["predicted"].max()) + 0.03
lo = max(0.0, lo)
hi = min(1.0, hi)

# Restrained dashed identity line
ax1.plot([lo, hi], [lo, hi], linestyle="--", color="#a0aec0", linewidth=0.6, zorder=2)
ax1.set_xlim(lo, hi)
ax1.set_ylim(lo, hi)
ax1.set_ylabel("Predicted ECSA retention")
plt.setp(ax1.get_xticklabels(), visible=False)

# Minimal and elegant metrics box
metric_text = (
    f"MAE = {m.mae:.4f}\n"
    f"RMSE = {m.rmse:.4f}\n"
    f"$R^2$ = {m.r2:.4f}"
)
ax1.text(
    0.05, 0.95, metric_text,
    transform=ax1.transAxes,
    va="top",
    fontsize=6.5,
    color="#2d3748",
    bbox=dict(boxstyle="square,pad=0.25", facecolor="white", edgecolor="#e2e8f0", linewidth=0.4),
)

# Panel b: Residuals
ax2 = fig.add_subplot(gs[1], sharex=ax1)
ax2.scatter(
    df["observed"], df["residual"],
    s=12, color="#2b5c8f", edgecolor="#1a304a", linewidths=0.3, alpha=0.75, zorder=3
)
ax2.axhline(0, linestyle="--", color="#a0aec0", linewidth=0.6, zorder=2)
ax2.set_xlabel("Observed ECSA retention")
ax2.set_ylabel("Residual")

# Make residual y-axis symmetric around zero
max_res = df["residual"].abs().max()
ylim_val = max_res * 1.15
ax2.set_ylim(-ylim_val, ylim_val)

# Apply axes styling, ticks, and despine to both panels
for ax in [ax1, ax2]:
    despine(ax)
    ax.spines["left"].set_linewidth(0.5)
    ax.spines["bottom"].set_linewidth(0.5)
    ax.spines["left"].set_color("#4a5568")
    ax.spines["bottom"].set_color("#4a5568")
    ax.tick_params(direction="out", length=2.5, width=0.5, color="#4a5568", colors="#4a5568")

# Small, clean, and left-aligned panel letters
ax1.text(-0.16, 1.02, "a", transform=ax1.transAxes, fontweight="bold", fontsize=9.0)
ax2.text(-0.16, 1.02, "b", transform=ax2.transAxes, fontweight="bold", fontsize=9.0)

fig.savefig(OUT / "Fig4_LOEO_prediction_and_residuals_final.pdf", bbox_inches="tight")
fig.savefig(OUT / "Fig4_LOEO_prediction_and_residuals_final.svg", bbox_inches="tight")
fig.savefig(OUT / "Fig4_LOEO_prediction_and_residuals_final.png", dpi=300, bbox_inches="tight")
plt.close(fig)
