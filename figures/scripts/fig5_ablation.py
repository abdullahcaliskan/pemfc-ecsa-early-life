import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import DATA, OUT, MODEL_LABELS, bootstrap_mae_ci, despine, save, set_style

set_style()

results = pd.read_csv(DATA / "confirmatory_model_results.csv")
pred = pd.read_csv(DATA / "loeo_predictions.csv")

models = [
    "M3a_stress",
    "M3a_stress_ECSA0",
    "M3a_stress_ECSA1000",
    "M3a_stress_ECSA0_ECSA1000",
]

records = []
for variant in ["A", "B"]:
    for model in models:
        metric_row = results[
            (results["variant"] == variant)
            & (results["target"] == "ECSA_retention_30000")
            & (results["protocol"] == "LOEO")
            & (results["model_block"] == model)
        ].iloc[0]

        fold = pred[
            (pred["variant"] == variant)
            & (pred["target"] == "ECSA_retention_30000")
            & (pred["protocol"] == "LOEO")
            & (pred["model_block"] == model)
        ]
        ci_low, ci_high = bootstrap_mae_ci(
            fold["observed"],
            fold["predicted"],
            n_boot=500,
            seed=20260703 + (0 if variant == "A" else 100),
        )
        records.append({
            "variant": variant,
            "model": model,
            "mae": metric_row["mae"],
            "ci_low": ci_low,
            "ci_high": ci_high,
            "abs_errors": (fold["predicted"] - fold["observed"]).abs().to_numpy()
        })

df = pd.DataFrame(records)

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

fig, ax = plt.subplots(figsize=(4.5, 3.2))
x = np.arange(len(models))
offset = 0.18

# Define distinct styling for Variant A and Variant B
variants_style = {
    "A": {"color": "#2b5c8f", "marker": "o", "label": "Variant A"},
    "B": {"color": "#c53030", "marker": "s", "label": "Variant B"},
}

for variant in ["A", "B"]:
    style = variants_style[variant]
    temp = df[df["variant"] == variant].set_index("model").loc[models].reset_index()
    y = temp["mae"].to_numpy()
    
    x_pos = x + (-offset if variant == "A" else offset)
    
    for idx, model_name in enumerate(models):
        row = temp[temp["model"] == model_name].iloc[0]
        abs_errs = row["abs_errors"]
        
        # 1. Boxplot (narrow, clean background and darker slate-grey edges)
        ax.boxplot(
            abs_errs,
            positions=[x_pos[idx]],
            widths=0.13,
            showfliers=False,
            patch_artist=True,
            boxprops=dict(facecolor="#f7fafc", edgecolor="#4a5568", linewidth=0.6),
            whiskerprops=dict(color="#4a5568", linewidth=0.6),
            capprops=dict(color="#4a5568", linewidth=0.6),
            medianprops=dict(color=style["color"], linewidth=1.3),
            zorder=1.5
        )
        
        # 2. Scatter plot (raw errors with moderate-high opacity)
        rng = np.random.default_rng(20260703 + idx + (0 if variant == "A" else 1000))
        jitter = rng.uniform(-0.035, 0.035, size=len(abs_errs))
        ax.scatter(
            x_pos[idx] + jitter,
            abs_errs,
            s=10,
            color=style["color"],
            alpha=0.55,
            edgecolor="none",
            zorder=2
        )
        
        # 3. Mean estimate & 95% bootstrap CI (visually prominent)
        yerr = [[y[idx] - row["ci_low"]], [row["ci_high"] - y[idx]]]
        ax.errorbar(
            x_pos[idx],
            y[idx],
            yerr=yerr,
            fmt=style["marker"],
            color=style["color"],
            linestyle="none",
            markersize=6.2,
            capsize=2.0,
            elinewidth=1.2,
            markeredgewidth=1.2,
            label=style["label"] if idx == 0 else "",
            zorder=4
        )

ax.set_xticks(x)
model_math_labels = {
    "M3a_stress": r"UPL + RH",
    "M3a_stress_ECSA0": r"UPL + RH + ECSA$_0$",
    "M3a_stress_ECSA1000": r"UPL + RH + $r_{1000}$",
    "M3a_stress_ECSA0_ECSA1000": r"UPL + RH + ECSA$_0$ + $r_{1000}$",
}
ax.set_xticklabels([model_math_labels[m] for m in models], rotation=10, ha="right")
ax.set_ylabel("Absolute error")
ax.set_xlim(-0.5, 3.5)
ax.set_ylim(bottom=0)

# Very faint horizontal grid lines
ax.grid(axis="y", color="#e2e8f0", linestyle="-", linewidth=0.4, alpha=0.7, zorder=0)
ax.set_axisbelow(True)

# Small and clean legend
ax.legend(frameon=False, fontsize=6.5, loc="upper right")

despine(ax)

# Style axes spines and tick lines to be clean and thin
ax.spines["left"].set_linewidth(0.5)
ax.spines["bottom"].set_linewidth(0.5)
ax.spines["left"].set_color("#4a5568")
ax.spines["bottom"].set_color("#4a5568")
ax.tick_params(direction="out", length=2.5, width=0.5, color="#4a5568", colors="#4a5568")

fig.tight_layout(pad=0.2)
fig.savefig(OUT / "Fig5_ablation_final.pdf", bbox_inches="tight")
fig.savefig(OUT / "Fig5_ablation_final.svg", bbox_inches="tight")
fig.savefig(OUT / "Fig5_ablation_final.png", dpi=300, bbox_inches="tight")
plt.close(fig)
