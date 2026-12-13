import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches

# Stress group colors & markers
GROUP_COLORS = {
    "0.95V_40RH": "#e69f00",    # Amber/Orange
    "0.95V_70RH": "#2b5c8f",    # Muted Blue
    "0.95V_100RH": "#2f855a",   # Muted Green
    "1.15V_100RH": "#c53030",   # Muted Red
}

GROUP_LABELS = {
    "0.95V_40RH": "0.95 V / 40% RH",
    "0.95V_70RH": "0.95 V / 70% RH",
    "0.95V_100RH": "0.95 V / 100% RH",
    "1.15V_100RH": "1.15 V / 100% RH",
}

GROUP_MARKERS = {
    "0.95V_40RH": "o",
    "0.95V_70RH": "s",
    "0.95V_100RH": "^",
    "1.15V_100RH": "D",
}

def set_scientific_style():
    """Apply Nature-like scientific styling using pure Matplotlib."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

def despine(ax):
    """Remove top and right spines and style tick marks."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3, width=0.6, color="#4a5568", colors="#4a5568")
    ax.spines["left"].set_color("#4a5568")
    ax.spines["bottom"].set_color("#4a5568")

def draw_simple_box(ax, x, y, w, h, text, bg_color='#f8fafc', border_color='#cbd5e0', text_color='#1e293b', font_weight='normal', font_size=8.0):
    """Draw a simple rectangle box with centered text."""
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015",
        facecolor=bg_color,
        edgecolor=border_color,
        linewidth=0.8,
        mutation_scale=0.15,
        zorder=2
    )
    ax.add_patch(rect)
    ax.text(
        x + w/2, y + h/2, text,
        ha='center', va='center',
        fontsize=font_size, fontweight=font_weight,
        color=text_color, zorder=3
    )

def draw_pemfc_motif(ax, x_center, y_center, width, height, text_alpha=0.35, rect_alpha=0.15):
    """Draws a simplified MEA (anode, membrane, cathode) cross-section motif."""
    w_layer = width / 3.0
    
    # Anode (left)
    anode = mpatches.Rectangle(
        (x_center - width/2, y_center - height/2), w_layer, height,
        facecolor='#cbd5e0', edgecolor='#94a3b8', linewidth=0.5, alpha=rect_alpha, zorder=0
    )
    ax.add_patch(anode)
    
    # Membrane / PEM (middle)
    pem = mpatches.Rectangle(
        (x_center - width/2 + w_layer, y_center - height/2), w_layer, height,
        facecolor='#e2e8f0', edgecolor='#cbd5e0', linewidth=0.5, alpha=rect_alpha, zorder=0
    )
    ax.add_patch(pem)
    
    # Cathode (right)
    cathode = mpatches.Rectangle(
        (x_center - width/2 + 2*w_layer, y_center - height/2), w_layer, height,
        facecolor='#cbd5e0', edgecolor='#94a3b8', linewidth=0.5, alpha=rect_alpha, zorder=0
    )
    ax.add_patch(cathode)
    
    # Minimal vertical labels
    ax.text(x_center - w_layer, y_center, "Anode", ha='center', va='center', fontsize=5.0, color='#64748b', alpha=text_alpha, zorder=1, rotation=90)
    ax.text(x_center, y_center, "PEM", ha='center', va='center', fontsize=5.0, color='#475569', alpha=text_alpha, zorder=1, fontweight='bold', rotation=90)
    ax.text(x_center + w_layer, y_center, "Cathode", ha='center', va='center', fontsize=5.0, color='#64748b', alpha=text_alpha, zorder=1, rotation=90)

def main():
    parser = argparse.ArgumentParser(description="Generate the simplified 3-panel dataset overview figure (dataset_overview_simple).")
    parser.add_argument("--audit-dir", type=str, default=str(Path(__file__).resolve().parents[2] / "audit_v2_1"), help="Path to audit_v2_1 dir")
    parser.add_argument("--out-dir", type=str, default=str(Path(__file__).resolve().parents[1] / "outputs"), help="Path to output figures dir")
    
    args = parser.parse_args()
    
    audit_path = Path(args.audit_dir)
    out_path = Path(args.out_dir)
    
    modeling_ready_csv = audit_path / "modeling_ready_variant_A_cell22.csv"
    if not modeling_ready_csv.exists():
        print(f"Error: {modeling_ready_csv} not found.")
        return
        
    df_model = pd.read_csv(modeling_ready_csv)
    
    set_scientific_style()
    
    fig = plt.figure(figsize=(14.0, 8.0), facecolor='white')
    
    # 2 rows, 2 columns GridSpec
    # Row 0: Panel A and Panel B
    # Row 1: Panel C (spans columns)
    gs = gridspec.GridSpec(
        2, 2,
        width_ratios=[1.0, 1.0],
        height_ratios=[1.0, 1.3],
        wspace=0.15,
        hspace=0.32
    )
    
    # -------------------------------------------------------------------------
    # Panel A: Source archive scale
    # -------------------------------------------------------------------------
    ax_A = fig.add_subplot(gs[0, 0])
    ax_A.axis('off')
    ax_A.set_xlim(0, 1)
    ax_A.set_ylim(0, 1)
    
    # Draw left-to-right flowchart
    draw_simple_box(ax_A, 0.05, 0.35, 0.23, 0.30, "42 Cell labels", font_weight='bold')
    
    ax_A.annotate(
        "", xy=(0.37, 0.50), xytext=(0.30, 0.50),
        arrowprops=dict(arrowstyle="->", color='#64748b', lw=1.2)
    )
    
    draw_simple_box(ax_A, 0.39, 0.35, 0.23, 0.30, "8 method classes", font_weight='bold')
    
    ax_A.annotate(
        "", xy=(0.71, 0.50), xytext=(0.64, 0.50),
        arrowprops=dict(arrowstyle="->", color='#64748b', lw=1.2)
    )
    
    draw_simple_box(ax_A, 0.73, 0.35, 0.23, 0.30, "8,117 CSV files", font_weight='bold')
    
    # Subtitle
    ax_A.text(0.5, 0.12, "Cell → method → cycle → CSV", ha='center', va='center', fontsize=8.0, style='italic', color='#475569')
    
    # Panel Label and Title
    ax_A.text(0.0, 1.02, "A", transform=ax_A.transAxes, fontsize=12.0, fontweight='bold', va='bottom', ha='left')
    ax_A.text(0.5, 1.02, "Source Archive Scale", transform=ax_A.transAxes, fontsize=9.0, fontweight='bold', va='bottom', ha='center', color='#1e293b')

    # -------------------------------------------------------------------------
    # Panel B: Duplicate-aware restructuring
    # -------------------------------------------------------------------------
    ax_B = fig.add_subplot(gs[0, 1])
    ax_B.axis('off')
    ax_B.set_xlim(0, 1)
    ax_B.set_ylim(0, 1)
    
    # Draw B1: 42 Cell Labels
    draw_simple_box(ax_B, 0.04, 0.35, 0.22, 0.30, "42 archive\nlabels", font_weight='bold', font_size=7.5)
    
    ax_B.annotate(
        "", xy=(0.32, 0.50), xytext=(0.28, 0.50),
        arrowprops=dict(arrowstyle="->", color='#64748b', lw=1.2)
    )
    
    # Draw B2: Consolidation Box (holds duplicate list and variant case text)
    rect_mid = mpatches.FancyBboxPatch(
        (0.34, 0.25), 0.32, 0.50,
        boxstyle="round,pad=0.015",
        facecolor='#fffaf0',
        edgecolor='#fbd38d',
        linewidth=0.8,
        mutation_scale=0.15,
        zorder=2
    )
    ax_B.add_patch(rect_mid)
    
    # Middle Box text
    ax_B.text(0.5, 0.70, "Duplicate consolidation", ha='center', va='top', fontsize=8.0, fontweight='bold', color='#c05621', zorder=3)
    ax_B.text(
        0.5, 0.58,
        "Duplicate cell pairs:\n2/31, 3/14, 11/33, 12/18, 27/41",
        ha='center', va='top', fontsize=7.0, color='#7b341e', zorder=3
    )
    ax_B.text(
        0.5, 0.33,
        "Variant A/B sensitivity pair:\n22/35",
        ha='center', va='top', fontsize=7.0, fontweight='bold', color='#9c4221', zorder=3
    )
    
    ax_B.annotate(
        "", xy=(0.74, 0.50), xytext=(0.68, 0.50),
        arrowprops=dict(arrowstyle="->", color='#64748b', lw=1.2)
    )
    
    # Draw B3: 36 Durability Experiments
    draw_simple_box(
        ax_B, 0.76, 0.35, 0.20, 0.30,
        "36 physical\ndurability\nexperiments",
        bg_color='#f0fff4', border_color='#c6f6d5', text_color='#276749',
        font_weight='bold', font_size=7.5
    )
    
    # Short sentence
    ax_B.text(0.5, 0.12, "One physical experiment = one statistical sample.", ha='center', va='center', fontsize=8.0, style='italic', color='#475569')
    
    # Faint, symbolic PEMFC reminder motif
    draw_pemfc_motif(ax_B, x_center=0.88, y_center=0.12, width=0.10, height=0.10, text_alpha=0.30, rect_alpha=0.10)
    
    # Panel Label and Title
    ax_B.text(0.0, 1.02, "B", transform=ax_B.transAxes, fontsize=12.0, fontweight='bold', va='bottom', ha='left')
    ax_B.text(0.5, 1.02, "Duplicate-Aware Restructuring", transform=ax_B.transAxes, fontsize=9.0, fontweight='bold', va='bottom', ha='center', color='#1e293b')

    # -------------------------------------------------------------------------
    # Panel C: ECSA degradation target and stress design (Two subplots)
    # -------------------------------------------------------------------------
    # Nested GridSpec for Panel C
    gs_C = gridspec.GridSpecFromSubplotSpec(
        1, 2,
        subplot_spec=gs[1, :],
        width_ratios=[1.0, 0.8],
        wspace=0.18
    )
    
    ax_C1 = fig.add_subplot(gs_C[0, 0])
    ax_C2 = fig.add_subplot(gs_C[0, 1])
    
    # Subplot C1: Trajectories
    cycles = [0, 10, 100, 1000, 30000]
    x_positions = [1, 10, 100, 1000, 30000]
    
    # Individual trajectories
    for idx, row in df_model.iterrows():
        y_vals = np.array([
            100.0,
            row['ECSA_retention_10'] * 100.0,
            row['ECSA_retention_100'] * 100.0,
            row['ECSA_retention_1000'] * 100.0,
            row['ECSA_retention_30000'] * 100.0
        ])
        valid = ~np.isnan(y_vals)
        ax_C1.plot(np.array(x_positions)[valid], y_vals[valid], color='#cbd5e0', alpha=0.3, linewidth=0.5, zorder=1)
        
    # Group trajectories and means
    def get_group_key(r):
        return f"{r['upl_v']:.2f}V_{int(r['ast_rh_percent'])}RH"
    df_model['group_key'] = df_model.apply(get_group_key, axis=1)
    
    group_keys = ["0.95V_40RH", "0.95V_70RH", "0.95V_100RH", "1.15V_100RH"]
    
    for gk in group_keys:
        group_df = df_model[df_model['group_key'] == gk]
        if len(group_df) == 0:
            continue
            
        y_means = [
            100.0,
            group_df['ECSA_retention_10'].mean(skipna=True) * 100.0,
            group_df['ECSA_retention_100'].mean(skipna=True) * 100.0,
            group_df['ECSA_retention_1000'].mean(skipna=True) * 100.0,
            group_df['ECSA_retention_30000'].mean(skipna=True) * 100.0
        ]
        
        ax_C1.plot(
            x_positions, y_means,
            color=GROUP_COLORS[gk],
            marker=GROUP_MARKERS[gk],
            linewidth=1.2,
            markersize=4.5,
            label=GROUP_LABELS[gk],
            zorder=3
        )
        
    # Cutoff line
    ax_C1.axvline(1000, color='#475569', linestyle='--', linewidth=0.8, zorder=2)
    ax_C1.text(1050, 105, "1,000-cycle predictive cutoff", fontsize=7.0, color='#475569', va='top')
    
    ax_C1.set_xscale('log')
    ax_C1.set_xlim(0.8, 45000)
    ax_C1.set_xticks(x_positions)
    ax_C1.set_xticklabels(["0", "10", "100", "1,000", "30,000"])
    ax_C1.set_ylim(-5, 115)
    ax_C1.set_xlabel("Aging Cycle Count", labelpad=4)
    ax_C1.set_ylabel("ECSA Retention (%)")
    ax_C1.legend(frameon=False, loc="lower left", fontsize=7.0, handletextpad=0.3, labelspacing=0.25)
    ax_C1.set_title("ECSA Retention Trajectories by Stress Group", fontsize=8.0, fontweight='bold', color='#1e293b')
    despine(ax_C1)
    
    # Subplot C2: ECSA 30k Retention Box/Scatter
    np.random.seed(20260704)
    
    for i, gk in enumerate(group_keys):
        group_df = df_model[df_model['group_key'] == gk]
        if len(group_df) == 0:
            continue
            
        ret_vals = group_df['ECSA_retention_30000'].values * 100.0
        x_jitter = np.random.uniform(-0.12, 0.12, size=len(ret_vals))
        
        ax_C2.scatter(
            i + x_jitter, ret_vals,
            color=GROUP_COLORS[gk],
            marker=GROUP_MARKERS[gk],
            s=18,
            edgecolors="#1e293b",
            linewidths=0.4,
            alpha=0.65,
            zorder=2
        )
        
        mean_val = np.mean(ret_vals)
        ax_C2.hlines(
            y=mean_val, xmin=i - 0.22, xmax=i + 0.22,
            colors='#1e293b', linewidths=1.2, zorder=3
        )
        
        # Mean value annotation
        ax_C2.text(
            i, mean_val + 2, f"{mean_val:.1f}%",
            ha='center', va='bottom', fontsize=7.0, color='#1e293b', fontweight='bold', zorder=3
        )
        
    ax_C2.set_xlim(-0.5, 3.5)
    ax_C2.set_xticks(np.arange(len(group_keys)))
    ax_C2.set_xticklabels([GROUP_LABELS[gk].replace(" / ", "\n") for gk in group_keys], fontsize=7.5)
    ax_C2.set_ylim(-5, 115)
    ax_C2.set_ylabel("ECSA Retention at 30k (%)")
    ax_C2.set_title("ECSA Retention at 30,000 Cycles", fontsize=8.0, fontweight='bold', color='#1e293b')
    
    # Faint, symbolic PEMFC reminder motif (watermark-like cross-section in empty top-right space)
    draw_pemfc_motif(ax_C2, x_center=2.85, y_center=92, width=0.50, height=22, text_alpha=0.30, rect_alpha=0.10)
    
    despine(ax_C2)
    
    # Panel Label and Title on ax_C1
    ax_C1.text(-0.08, 1.15, "C", transform=ax_C1.transAxes, fontsize=12.0, fontweight='bold', va='bottom', ha='left')
    ax_C1.text(0.9, 1.15, "ECSA Degradation Target and Stress Design", transform=ax_C1.transAxes, fontsize=9.0, fontweight='bold', va='bottom', ha='center', color='#1e293b')
    
    # -------------------------------------------------------------------------
    # Shared Footer Line under the whole figure
    # -------------------------------------------------------------------------
    fig.text(
        0.5, 0.015,
        "Predictors were restricted to ≤1,000 cycles; the target was 30,000-cycle ECSA retention.",
        ha='center', va='bottom', fontsize=8.0, style='italic', color='#1e293b'
    )
    
    # Save the figure with error handling for locked files
    out_path.mkdir(parents=True, exist_ok=True)
    
    # Save PDF
    try:
        fig.savefig(out_path / "Fig2_dataset_overview.pdf", bbox_inches="tight")
    except PermissionError:
        print("Warning: dataset_overview_simple.pdf was locked. Saving to Fig2_dataset_overview_alt.pdf instead.")
        fig.savefig(out_path / "Fig2_dataset_overview_alt.pdf", bbox_inches="tight")
        
    # Save SVG
    try:
        fig.savefig(out_path / "Fig2_dataset_overview.svg", bbox_inches="tight")
    except PermissionError:
        print("Warning: dataset_overview_simple.svg was locked. Saving to Fig2_dataset_overview_alt.svg instead.")
        fig.savefig(out_path / "Fig2_dataset_overview_alt.svg", bbox_inches="tight")
        
    # Save PNG
    try:
        fig.savefig(out_path / "Fig2_dataset_overview.png", dpi=300, bbox_inches="tight")
    except PermissionError:
        print("Warning: dataset_overview_simple.png was locked. Saving to Fig2_dataset_overview_alt.png instead.")
        fig.savefig(out_path / "Fig2_dataset_overview_alt.png", dpi=300, bbox_inches="tight")
        
    plt.close(fig)
    
    print("Simplified main figure (dataset_overview_simple) generated successfully!")

if __name__ == "__main__":
    main()
