from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "modeling_phase_1_1"  # model outputs written by modeling_phase_1_1/scripts
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

MODEL_LABELS = {
    "B0_mean": "Mean predictor",
    "B1_persistence": "Persistence",
    "B1_log_extrapolation": "Logarithmic extrapolation",
    "M1_stress_pls": "Stress-only PLS",
    "M2_static_pls": "Static material + stress PLS",
    "M3_early_ridge": "Early-ECSA Ridge",
    "M3_early_pls": "Early-ECSA PLS",
    "M3_early_gpr": "Early-ECSA GPR",
    "nested_selector": "Nested selector",
    "M3a_stress": "UPL + RH",
    "M3a_stress_ECSA0": r"UPL + RH + ECSA$_0$",
    "M3a_stress_ECSA1000": r"UPL + RH + $r_{1000}$",
    "M3a_stress_ECSA0_ECSA1000": r"UPL + RH + ECSA$_0$ + $r_{1000}$",
}

STRESS_ORDER = ["0.95V_40RH", "0.95V_70RH", "0.95V_100RH", "1.15V_100RH"]
STRESS_LABELS = {
    "0.95V_40RH": "0.95 V, 40% RH",
    "0.95V_70RH": "0.95 V, 70% RH",
    "0.95V_100RH": "0.95 V, 100% RH",
    "1.15V_100RH": "1.15 V, 100% RH",
}

def set_style() -> None:
    """Central place for all visual styling."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.2,
        "lines.markersize": 5.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
    })

def despine(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3, width=0.8)

def save(fig, stem: str) -> None:
    """Write vector PDF + editable SVG + review PNG."""
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.svg")
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    plt.close(fig)

def bootstrap_mae_ci(obs, pred, n_boot: int = 500, seed: int = 20260703):
    """Experiment-level percentile bootstrap CI for MAE."""
    obs = np.asarray(obs, dtype=float)
    pred = np.asarray(pred, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(obs)
    values = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        values[i] = np.mean(np.abs(obs[idx] - pred[idx]))
    return np.percentile(values, [2.5, 97.5])
