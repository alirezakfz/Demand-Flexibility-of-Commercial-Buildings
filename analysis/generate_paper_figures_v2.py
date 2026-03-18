#!/usr/bin/env python3
"""
generate_paper_figures.py

Consolidated figure generation script for the Applied Energy paper:
"Quantifying Committable Demand Flexibility of Commercial Buildings Under Price Uncertainty"

Generates all figures required for the revised paper structure:
  - Section 5.1: fig_aggregate_supply (F1)
  - Section 5.2: fig_decomposition_bars (F2), fig_adf_vs_tau (F3)
  - Section 5.3: fig_frp_vs_theo_kw (F4), fig_cv_mechanism (F5), fig_regime_condition (F6)
  - Section 5.4: fig_use_type_regime_composition (F7)

All figures saved in both PNG (300 dpi) and PDF formats.

Usage:
    python generate_paper_figures.py

Author: Demand Flexibility Research
Date: March 2026
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from scipy import stats

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════

# File paths (relative to project directory)
PROJECT_DIR = Path("data/results/validation_24h_aligned_v4/aggregate")
OUTPUT_DIR = Path("data/analysis/paper_figures")

COMMITTABLE_CSV = PROJECT_DIR / "all_buildings_committable.csv"
DECOMPOSITION_CSV = PROJECT_DIR / "all_buildings_decomposition.csv"

# Style configuration — publication quality
STYLE = {
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10,
    "font.family": "sans-serif",
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.figsize": (8, 5),
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
}

# Color palettes
CLASS_COLORS = {
    "heavy": "#2166AC",
    "medium": "#F4A582",
    "light": "#B2182B",
}

REGIME_COLORS = {
    1: "#D73027",   # Red — uncommittable
    2: "#FEE08B",   # Yellow — transition
    3: "#1A9850",   # Green — committable
}

REGIME_LABELS = {
    1: "Regime 1: Uncommittable",
    2: "Regime 2: Transition",
    3: "Regime 3: Committable",
}

CONDITION_LABELS = {
    "mild_shoulder": "Mild Shoulder",
    "cold_winter": "Cold Winter",
    "hot_summer": "Hot Summer",
}

CONDITION_ORDER = ["cold_winter", "hot_summer", "mild_shoulder"]

# ADF-consistent metric columns
FRP_COL = "frp_revised_p5_pct"          # FRP = (ADF - CDF) / ADF
ADF_COL = "adf_reference_kW"            # Active flexibility (FRP denominator)
TTF_COL = "theo_mean_reduction_kW"      # Total theoretical (for funnel context)
CDF_COL = "committable_p5_kW"           # Committable at P5

# Regime thresholds (kW of ADF)
REGIME_THRESHOLDS = (10.0, 30.0)


def _get_class_color(cls: str) -> str:
    return CLASS_COLORS.get(cls, "#999999")


# ═══════════════════════════════════════════════════════════════════════════
# Helper: Partial Spearman Correlation
# ═══════════════════════════════════════════════════════════════════════════

def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> Tuple[float, float]:
    """Partial Spearman correlation of x and y, controlling for z."""
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    rz = stats.rankdata(z)
    rx_res = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    ry_res = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    return stats.pearsonr(rx_res, ry_res)


# ═══════════════════════════════════════════════════════════════════════════
# Data Loading
# ═══════════════════════════════════════════════════════════════════════════

def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load and prepare the data."""
    logger.info(f"Loading data from {PROJECT_DIR}")
    
    comm = pd.read_csv(COMMITTABLE_CSV)
    decomp = pd.read_csv(DECOMPOSITION_CSV)
    
    # Add derived columns
    comm["hvac_wm2"] = comm["Q_hvac_max"] / comm["square_meters"]
    
    # Assign regimes based on TTF (total theoretical flexibility)
    # TTF is the practical screening variable for DR programme enrolment;
    # FRP (ADF-based) is the reliability metric applied after screening.
    t1, t2 = REGIME_THRESHOLDS
    comm["regime"] = np.where(
        comm[TTF_COL] < t1, 1,
        np.where(comm[TTF_COL] < t2, 2, 3)
    )
    
    logger.info(f"Loaded {comm['building_id'].nunique()} buildings, "
                f"{len(comm)} committable rows, {len(decomp)} decomposition rows")
    
    return comm, decomp


def save_figure(fig: plt.Figure, output_dir: Path, name: str) -> Tuple[Path, Path]:
    """Save figure in both PNG and PDF formats."""
    png_path = output_dir / f"{name}.png"
    pdf_path = output_dir / f"{name}.pdf"
    
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    
    logger.info(f"  ✓ Saved: {name}.png, {name}.pdf")
    return png_path, pdf_path


# ═══════════════════════════════════════════════════════════════════════════
# Figure 1: Aggregate Supply (Section 5.1)
# ═══════════════════════════════════════════════════════════════════════════

def fig_aggregate_supply(comm: pd.DataFrame, decomp: pd.DataFrame, output_dir: Path) -> Tuple[Path, Path]:
    """
    F1: Aggregate supply funnel — TTF → ADF → Expected → Committable.
    Shows the full decomposition from naive theoretical to firm capacity.
    """
    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # Calculate aggregates by condition
    rows = []
    for cond in CONDITION_ORDER:
        d = decomp[decomp["condition"] == cond]
        c = comm[comm["condition"] == cond].dropna(subset=[CDF_COL])
        
        ttf_mw = d["ttf_mean_kW"].sum() / 1000
        adf_mw = d["adf_mean_kW"].sum() / 1000
        exp_mw = c["expected_reduction_kW"].sum() / 1000
        cdf_mw = c[CDF_COL].sum() / 1000
        frp_pct = (1 - cdf_mw / adf_mw) * 100 if adf_mw > 0 else np.nan
        rows.append({
            "condition": cond,
            "TTF_MW": ttf_mw,
            "ADF_MW": adf_mw,
            "expected_MW": exp_mw,
            "committable_MW": cdf_mw,
            "frp_pct": frp_pct,
        })
    
    df = pd.DataFrame(rows)
    
    cond_labels = [CONDITION_LABELS.get(c, c) for c in df["condition"]]
    x = np.arange(len(cond_labels))
    width = 0.18
    
    ax.bar(x - 1.5*width, df["TTF_MW"], width,
           label="TTF (Total)", color="#C6DBEF", edgecolor="white")
    ax.bar(x - 0.5*width, df["ADF_MW"], width,
           label="ADF (Active)", color="#6BAED6", edgecolor="white")
    ax.bar(x + 0.5*width, df["expected_MW"], width,
           label="Expected", color="#2171B5", edgecolor="white")
    ax.bar(x + 1.5*width, df["committable_MW"], width,
           label="Committable (P5)", color="#08306B", edgecolor="white")
    
    # Add FRP annotations
    for i, row in df.iterrows():
        ax.annotate(
            f"FRP {row['frp_pct']:.0f}%",
            xy=(i + 1.5*width, row["committable_MW"]),
            xytext=(0, 5), textcoords="offset points",
            ha="center", fontsize=8, color="#D73027", fontweight="bold",
        )
    
    ax.set_xticks(x)
    ax.set_xticklabels(cond_labels)
    ax.set_ylabel("Aggregate Flexibility (MW)")
    ax.set_title("Flexibility Funnel: Total → Active → Expected → Committable")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    
    return save_figure(fig, output_dir, "fig_aggregate_supply")


# ═══════════════════════════════════════════════════════════════════════════
# Figure 2: Decomposition Bars (Section 5.2)
# ═══════════════════════════════════════════════════════════════════════════

def fig_decomposition_bars(decomp: pd.DataFrame, output_dir: Path) -> Tuple[Path, Path]:
    """
    F2: Stacked bar chart of PPR vs ADF by construction class.
    Shows that light buildings are almost entirely PPR.
    """
    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(figsize=(7, 5))
    
    classes = ["light", "medium", "heavy"]
    classes_with_data = []
    ppr_vals = []
    adf_vals = []
    
    for cc in classes:
        sub = decomp[decomp["construction_class"] == cc].dropna(subset=["ttf_mean_kW"])
        if sub.empty:
            continue
        classes_with_data.append(cc.capitalize())
        ppr_vals.append(sub["ppr_mean_kW"].mean())
        adf_vals.append(sub["adf_mean_kW"].mean())
    
    x = np.arange(len(classes_with_data))
    width = 0.5
    
    ax.bar(x, ppr_vals, width, label="PPR (Passive Price Response)",
           color="#91BFDB", edgecolor="white")
    ax.bar(x, adf_vals, width, bottom=ppr_vals,
           label="ADF (Active DR Flexibility)",
           color="#2166AC", edgecolor="white")
    
    # Annotate PPR fractions
    for i, (ppr, adf) in enumerate(zip(ppr_vals, adf_vals)):
        total = ppr + adf
        if total > 0:
            frac = ppr / total * 100
            ax.text(i, total + 2, f"PPR: {frac:.0f}%",
                    ha="center", va="bottom", fontsize=10, color="#666")
    
    ax.set_xticks(x)
    ax.set_xticklabels(classes_with_data)
    ax.set_ylabel("Mean Flexibility (kW)")
    ax.set_title("Flexibility Decomposition by Construction Class")
    ax.legend(loc="upper left")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    
    return save_figure(fig, output_dir, "fig_decomposition_bars")


# ═══════════════════════════════════════════════════════════════════════════
# Figure 3: ADF vs Tau (Section 5.2)
# ═══════════════════════════════════════════════════════════════════════════

def fig_adf_vs_tau(decomp: pd.DataFrame, output_dir: Path) -> Tuple[Path, Path]:
    """
    F3: Scatter plot of ADF vs thermal time constant.
    Shows the physics: more thermal mass → more active flexibility.
    """
    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(figsize=(8, 5))
    
    classes = ["light", "medium", "heavy"]
    
    for cc in classes:
        sub = decomp[
            (decomp["construction_class"] == cc) &
            (decomp["adf_mean_kW"] > 0.01)
        ]
        if sub.empty:
            continue
        color = _get_class_color(cc)
        ax.scatter(
            sub["tau_mass_hours"], sub["adf_mean_kW"],
            c=color, alpha=0.25, s=12, label=cc.capitalize(),
            edgecolors="none", rasterized=True,
        )
    
    # Add correlation annotation
    valid = decomp[decomp["adf_mean_kW"] > 0.01].dropna(subset=["tau_mass_hours", "adf_mean_kW"])
    if len(valid) > 10:
        r, p = stats.spearmanr(valid["tau_mass_hours"], valid["adf_mean_kW"])
        ax.text(0.95, 0.05, f"ρ = {r:.3f}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    ax.set_xlabel("Thermal Time Constant τ (hours)")
    ax.set_ylabel("Active DR Flexibility — ADF (kW)")
    ax.set_title("Active DR Flexibility Scales with Thermal Mass")
    ax.legend(loc="upper left")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    
    return save_figure(fig, output_dir, "fig_adf_vs_tau")


# ═══════════════════════════════════════════════════════════════════════════
# Figure 4: FRP vs Theoretical kW (Section 5.3)
# ═══════════════════════════════════════════════════════════════════════════

def fig_frp_vs_theo_kw(comm: pd.DataFrame, output_dir: Path) -> Tuple[Path, Path]:
    """
    F4: FRP vs theoretical flexibility with regime boundaries.
    Shows the three-regime structure.
    """
    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    
    frp_col = FRP_COL
    v = comm.dropna(subset=[frp_col, TTF_COL])
    t1, t2 = REGIME_THRESHOLDS
    
    # Shade regime backgrounds
    max_kw = min(200, v[TTF_COL].quantile(0.98))
    ax.axvspan(0, t1, alpha=0.08, color=REGIME_COLORS[1])
    ax.axvspan(t1, t2, alpha=0.08, color=REGIME_COLORS[2])
    ax.axvspan(t2, max_kw * 1.05, alpha=0.08, color=REGIME_COLORS[3])
    
    # Vertical regime lines
    ax.axvline(t1, color=REGIME_COLORS[1], linewidth=1.5, linestyle="--", alpha=0.7)
    ax.axvline(t2, color=REGIME_COLORS[3], linewidth=1.5, linestyle="--", alpha=0.7)
    
    # Scatter by construction class
    classes = ["light", "medium", "heavy"]
    for cc in classes:
        sub = v[v["construction_class"] == cc]
        color = _get_class_color(cc)
        ax.scatter(
            sub[TTF_COL], sub[frp_col],
            c=color, alpha=0.15, s=8, label=cc.capitalize(),
            edgecolors="none", rasterized=True,
        )
    
    # Running median line
    v_sorted = v.sort_values(TTF_COL)
    window = max(50, len(v_sorted) // 40)
    rolling_med = v_sorted[frp_col].rolling(window, center=True, min_periods=20).median()
    ax.plot(
        v_sorted[TTF_COL].values,
        rolling_med.values,
        color="black", linewidth=2, label="Running median", zorder=5,
    )
    
    # Regime labels
    ax.text(t1 / 2, 108, "Regime 1\nUncommittable",
            ha="center", va="bottom", fontsize=8, color=REGIME_COLORS[1], fontweight="bold")
    ax.text((t1 + t2) / 2, 108, "Regime 2\nTransition",
            ha="center", va="bottom", fontsize=8, color="#B8860B", fontweight="bold")
    ax.text(t2 + 30, 108, "Regime 3\nCommittable",
            ha="left", va="bottom", fontsize=8, color=REGIME_COLORS[3], fontweight="bold")
    
    ax.set_xlabel("Theoretical Flexibility — TTF (kW)")
    ax.set_ylabel("Flexibility Risk Premium (%)")
    ax.set_title("FRP vs Theoretical Flexibility Scale — Three-Regime Structure")
    ax.set_xlim(0, max_kw)
    ax.set_ylim(0, 118)
    ax.legend(loc="center right", fontsize=8)
    
    return save_figure(fig, output_dir, "fig_frp_vs_theo_kw")


# ═══════════════════════════════════════════════════════════════════════════
# Figure 5: CV Mechanism (Section 5.3)
# ═══════════════════════════════════════════════════════════════════════════

def fig_cv_mechanism(comm: pd.DataFrame, output_dir: Path) -> Tuple[Path, Path]:
    """
    F5: Two-panel figure showing the CV mechanism.
    (a) CV vs floor area — small buildings have high CV
    (b) CV vs FRP — high CV leads to high FRP
    """
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    
    frp_col = FRP_COL
    
    # Panel A needs all buildings with valid CV (to show small-building high-CV pattern)
    # Panel B needs buildings with valid FRP (frp_revised is NaN when ADF=0, so no extra filter)
    cv_all = comm[
        comm["diag_cv"].notna() &
        (comm["diag_cv"] < np.inf) &
        (comm["diag_cv"] > 0)
    ]
    cv_with_frp = cv_all[cv_all[frp_col].notna()]
    
    classes = ["light", "medium", "heavy"]
    
    # Panel A: CV vs floor area (ALL buildings with valid CV)
    ax = axes[0]
    for cc in classes:
        sub = cv_all[cv_all["construction_class"] == cc]
        ax.scatter(
            sub["square_meters"] / 1000, sub["diag_cv"],
            c=_get_class_color(cc), alpha=0.15, s=8,
            label=cc.capitalize(), edgecolors="none", rasterized=True,
        )
    
    ax.set_xlabel("Floor Area (× 1000 m²)")
    ax.set_ylabel("Coefficient of Variation (CV)")
    ax.set_title("(a) Scenario Variability vs Building Size")
    ax.set_xlim(0, min(50, cv_all["square_meters"].quantile(0.98) / 1000))
    ax.set_ylim(0, 2.5)
    ax.legend(fontsize=8)
    
    r, p = stats.spearmanr(cv_all["square_meters"], cv_all["diag_cv"])
    ax.text(0.95, 0.95, f"ρ = {r:.3f}", transform=ax.transAxes,
            ha="right", va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    # Panel B: CV vs FRP (only buildings with valid FRP)
    ax = axes[1]
    for cc in classes:
        sub = cv_with_frp[cv_with_frp["construction_class"] == cc]
        ax.scatter(
            sub["diag_cv"], sub[frp_col],
            c=_get_class_color(cc), alpha=0.15, s=8,
            label=cc.capitalize(), edgecolors="none", rasterized=True,
        )
    
    ax.set_xlabel("Coefficient of Variation (CV)")
    ax.set_ylabel("Flexibility Risk Premium (%)")
    ax.set_title("(b) High CV → High FRP")
    ax.set_xlim(0, 2.5)
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8)
    
    r2, p2 = stats.spearmanr(cv_with_frp["diag_cv"], cv_with_frp[frp_col])
    ax.text(0.95, 0.05, f"ρ = {r2:.3f}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    fig.suptitle(
        "The Mechanism: Small Buildings Have High Scenario Variability",
        fontsize=11, y=1.02,
    )
    fig.tight_layout()
    
    return save_figure(fig, output_dir, "fig_cv_mechanism")


# ═══════════════════════════════════════════════════════════════════════════
# Figure 6: Regime × Condition Boxplot (Section 5.3)
# ═══════════════════════════════════════════════════════════════════════════

def fig_regime_condition_boxplot(comm: pd.DataFrame, output_dir: Path) -> Tuple[Path, Path]:
    """
    F6: FRP boxplots by regime × weather condition.
    Shows that Regime 3 is weather-invariant (~44% FRP).
    """
    plt.rcParams.update(STYLE)
    
    frp_col = FRP_COL
    v = comm[comm[frp_col].notna() & (comm[ADF_COL] > 0.001)]
    
    n_cond = len(CONDITION_ORDER)
    fig, axes = plt.subplots(1, n_cond, figsize=(4 * n_cond, 5), sharey=True)
    
    for j, cond in enumerate(CONDITION_ORDER):
        ax = axes[j]
        data = []
        labels = []
        colors = []
        
        for regime in [1, 2, 3]:
            sub = v[(v["regime"] == regime) & (v["condition"] == cond)]
            frp = sub[frp_col].dropna()
            if frp.empty:
                continue
            data.append(frp.values)
            labels.append(f"R{regime}\n(N={len(frp)})")
            colors.append(REGIME_COLORS[regime])
        
        if data:
            bp = ax.boxplot(
                data, labels=labels, patch_artist=True,
                widths=0.5, showfliers=True,
                flierprops={"markersize": 2, "alpha": 0.3},
            )
            for patch, color in zip(bp["boxes"], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.6)
        
        ax.set_title(CONDITION_LABELS.get(cond, cond))
        ax.set_ylim(0, 105)
        if j == 0:
            ax.set_ylabel("FRP (%)")
    
    fig.suptitle(
        "FRP by Regime × Weather Condition\n"
        "(Regime 3 converges to ~44% FRP regardless of condition)",
        y=1.04, fontsize=11,
    )
    fig.tight_layout()
    
    return save_figure(fig, output_dir, "fig_regime_condition_boxplot")


# ═══════════════════════════════════════════════════════════════════════════
# Figure 7: Use Type Regime Composition (Section 5.4) — NEW
# ═══════════════════════════════════════════════════════════════════════════

def fig_use_type_regime_composition(comm: pd.DataFrame, output_dir: Path) -> Tuple[Path, Path]:
    """
    F7: Stacked bar chart showing regime composition by primary use type.
    Shows which building types are most likely to be in Regime 3 (committable).
    """
    plt.rcParams.update(STYLE)
    
    frp_col = FRP_COL
    t1, t2 = REGIME_THRESHOLDS
    
    # Aggregate per building (median across conditions)
    bldg = comm.groupby("building_id").agg({
        frp_col: "median",
        "square_meters": "first",
        "tau_mass_hours": "first",
        "primary_use": "first",
        ADF_COL: "median",
        TTF_COL: "median",
    }).dropna()
    
    # Assign regime per building (TTF thresholds)
    bldg["regime"] = np.where(
        bldg[TTF_COL] < t1, 1,
        np.where(bldg[TTF_COL] < t2, 2, 3)
    )
    
    # Filter to use types with N >= 10
    use_counts = bldg["primary_use"].value_counts()
    valid_uses = use_counts[use_counts >= 10].index.tolist()
    bldg_filtered = bldg[bldg["primary_use"].isin(valid_uses)]
    
    # Calculate regime composition
    rows = []
    for use in valid_uses:
        sub = bldg_filtered[bldg_filtered["primary_use"] == use]
        n = len(sub)
        regime_counts = sub["regime"].value_counts()
        rows.append({
            "use": use,
            "N": n,
            "R1_pct": regime_counts.get(1, 0) / n * 100,
            "R2_pct": regime_counts.get(2, 0) / n * 100,
            "R3_pct": regime_counts.get(3, 0) / n * 100,
            "frp_median": sub[frp_col].median(),
        })
    
    df = pd.DataFrame(rows).sort_values("R3_pct", ascending=True)
    
    # Create horizontal stacked bar chart
    fig, ax = plt.subplots(figsize=(10, 7))
    
    y = np.arange(len(df))
    height = 0.7
    
    # Stack the bars
    ax.barh(y, df["R1_pct"], height, label="Regime 1 (Uncommittable)",
            color=REGIME_COLORS[1], edgecolor="white", alpha=0.8)
    ax.barh(y, df["R2_pct"], height, left=df["R1_pct"], label="Regime 2 (Transition)",
            color=REGIME_COLORS[2], edgecolor="white", alpha=0.8)
    ax.barh(y, df["R3_pct"], height, left=df["R1_pct"] + df["R2_pct"],
            label="Regime 3 (Committable)", color=REGIME_COLORS[3], edgecolor="white", alpha=0.8)
    
    # Add N labels on the right
    for i, row in df.iterrows():
        idx = df.index.get_loc(i)
        ax.text(102, idx, f"N={row['N']}", va="center", fontsize=8, color="#666")
    
    # Clean up use type labels
    use_labels = [u.replace("_", " ").title() if isinstance(u, str) else str(u) 
                  for u in df["use"]]
    ax.set_yticks(y)
    ax.set_yticklabels(use_labels)
    ax.set_xlabel("Percentage of Buildings")
    ax.set_xlim(0, 115)
    ax.set_title("Regime Composition by Primary Building Use\n(Sorted by Regime 3 share)")
    ax.legend(loc="lower right", fontsize=9)
    
    # Add vertical line at 50%
    ax.axvline(50, color="black", linestyle=":", alpha=0.3)
    
    fig.tight_layout()
    
    return save_figure(fig, output_dir, "fig_use_type_regime_composition")


# ═══════════════════════════════════════════════════════════════════════════
# Supplementary Figure: 2D Reliability Heatmap
# ═══════════════════════════════════════════════════════════════════════════

def fig_2d_heatmap(comm: pd.DataFrame, output_dir: Path) -> Tuple[Path, Path]:
    """
    Supplementary: 2D heatmap — FRP by τ × area bins.
    Visual evidence that area dominates thermal mass.
    """
    plt.rcParams.update(STYLE)
    
    frp_col = FRP_COL
    v = comm[comm[frp_col].notna()]
    
    # Bin definitions
    TAU_BINS = [0, 10, 20, 30, 50, 100]
    TAU_LABELS = ["< 10", "10–20", "20–30", "30–50", "50+"]
    AREA_BINS = [0, 1000, 3000, 8000, 100_000]
    AREA_LABELS = ["< 1k", "1–3k", "3–8k", "> 8k"]
    
    v = v.copy()
    v["tau_bin"] = pd.cut(v["tau_mass_hours"], bins=TAU_BINS, labels=TAU_LABELS, right=True)
    v["area_bin"] = pd.cut(v["square_meters"], bins=AREA_BINS, labels=AREA_LABELS, right=True)
    
    frp_pivot = v.pivot_table(values=frp_col, index="tau_bin", columns="area_bin", aggfunc="median")
    count_pivot = v.pivot_table(values=frp_col, index="tau_bin", columns="area_bin", aggfunc="count")
    
    matrix = frp_pivot.values
    counts = count_pivot.fillna(0).values
    
    fig, ax = plt.subplots(figsize=(8, 5.5))
    
    cmap = plt.cm.RdYlGn_r
    norm = mcolors.Normalize(vmin=40, vmax=100)
    im = ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto")
    
    ax.set_xticks(range(len(AREA_LABELS)))
    ax.set_xticklabels(AREA_LABELS, fontsize=10)
    ax.set_yticks(range(len(TAU_LABELS)))
    ax.set_yticklabels(TAU_LABELS, fontsize=10)
    ax.set_xlabel("Floor Area (m²)", fontsize=11)
    ax.set_ylabel("Thermal Time Constant τ (hours)", fontsize=11)
    
    # Annotate cells
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            n = counts[i, j]
            if np.isnan(val) or n < 5:
                text = "—"
                color = "gray"
            else:
                text = f"{val:.0f}%\n(n={n:.0f})"
                color = "white" if val > 75 or val < 45 else "black"
            ax.text(j, i, text, ha="center", va="center",
                    fontsize=9, fontweight="bold", color=color)
    
    ax.set_title(
        "Flexibility Risk Premium: Building Size vs Thermal Mass\n"
        "(Read columns for area effect ≈50pp, rows for τ effect ≈3pp)",
        fontsize=11, pad=12,
    )
    
    cbar = fig.colorbar(im, ax=ax, shrink=0.85, label="FRP — Median (%)")
    cbar.ax.invert_yaxis()
    
    fig.tight_layout()
    
    return save_figure(fig, output_dir, "fig_2d_reliability_heatmap")


# ═══════════════════════════════════════════════════════════════════════════
# Supplementary: Partial Correlations Bar Chart
# ═══════════════════════════════════════════════════════════════════════════

def fig_partial_correlations(comm: pd.DataFrame, output_dir: Path) -> Tuple[Path, Path]:
    """
    Supplementary: Partial correlation bar chart.
    Visual proof that area dominates τ as FRP predictor.
    """
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    
    frp_col = FRP_COL
    v = comm[["tau_mass_hours", "square_meters", TTF_COL, frp_col]].dropna()
    
    frp = v[frp_col].values
    tau = v["tau_mass_hours"].values
    area = v["square_meters"].values
    ttf = v[TTF_COL].values
    
    # Panel A: Raw correlations
    ax = axes[0]
    predictors = ["τ_mass", "Floor area", "TTF (kW)"]
    raw_rhos = [
        stats.spearmanr(tau, frp)[0],
        stats.spearmanr(area, frp)[0],
        stats.spearmanr(ttf, frp)[0],
    ]
    colors = ["#4575B4", "#D73027", "#F4A582"]
    bars = ax.barh(predictors, raw_rhos, color=colors, edgecolor="white", height=0.5)
    ax.set_xlabel("Spearman ρ with FRP")
    ax.set_title("(a) Raw Correlations")
    ax.set_xlim(-1, 0.2)
    ax.axvline(0, color="black", linewidth=0.5)
    for bar, val in zip(bars, raw_rhos):
        ax.text(val - 0.03 if val < 0 else val + 0.02, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", ha="right" if val < 0 else "left", va="center", fontsize=9)
    
    # Panel B: Partial correlations
    ax = axes[1]
    r_tau_given_area, _ = partial_spearman(tau, frp, area)
    r_area_given_tau, _ = partial_spearman(area, frp, tau)
    
    labels = ["ρ(τ | area)", "ρ(area | τ)"]
    vals = [r_tau_given_area, r_area_given_tau]
    bar_colors = ["#4575B4", "#D73027"]
    
    bars = ax.barh(labels, vals, color=bar_colors, edgecolor="white", height=0.5)
    ax.set_xlabel("Partial Spearman ρ with FRP")
    ax.set_title("(b) Partial Correlations (Sign Reversal)")
    ax.set_xlim(-1, 0.5)
    ax.axvline(0, color="black", linewidth=0.5)
    for bar, val in zip(bars, vals):
        offset = -0.03 if val < 0 else 0.02
        ha = "right" if val < 0 else "left"
        ax.text(val + offset, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", ha=ha, va="center", fontsize=9)
    
    fig.suptitle(
        "Floor Area Dominates Thermal Mass as Predictor of DR Reliability",
        fontsize=11, y=1.02,
    )
    fig.tight_layout()
    
    return save_figure(fig, output_dir, "fig_partial_correlations")


# ═══════════════════════════════════════════════════════════════════════════
# Main Entry Point
# ═══════════════════════════════════════════════════════════════════════════

def main():
    """Generate all figures for the paper."""
    print("=" * 70)
    print("GENERATING PAPER FIGURES")
    print("=" * 70)
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load data
    comm, decomp = load_data()
    
    # Generate figures
    figures = {}
    
    print("\n── Section 5.1: Aggregate Reliability Gap ──")
    figures["fig_aggregate_supply"] = fig_aggregate_supply(comm, decomp, OUTPUT_DIR)
    
    print("\n── Section 5.2: Flexibility Composition ──")
    figures["fig_decomposition_bars"] = fig_decomposition_bars(decomp, OUTPUT_DIR)
    figures["fig_adf_vs_tau"] = fig_adf_vs_tau(decomp, OUTPUT_DIR)
    
    print("\n── Section 5.3: Three Regimes of Committability ──")
    figures["fig_frp_vs_theo_kw"] = fig_frp_vs_theo_kw(comm, OUTPUT_DIR)
    figures["fig_cv_mechanism"] = fig_cv_mechanism(comm, OUTPUT_DIR)
    figures["fig_regime_condition_boxplot"] = fig_regime_condition_boxplot(comm, OUTPUT_DIR)
    
    print("\n── Section 5.4: Segment Analysis ──")
    figures["fig_use_type_regime_composition"] = fig_use_type_regime_composition(comm, OUTPUT_DIR)
    
    print("\n── Supplementary Figures ──")
    figures["fig_2d_reliability_heatmap"] = fig_2d_heatmap(comm, OUTPUT_DIR)
    figures["fig_partial_correlations"] = fig_partial_correlations(comm, OUTPUT_DIR)
    
    # Summary
    print("\n" + "=" * 70)
    print(f"COMPLETE: Generated {len(figures)} figures")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 70)
    
    print("\nFigures generated:")
    for name, (png_path, pdf_path) in figures.items():
        print(f"  • {name}")
        print(f"      PNG: {png_path.name}")
        print(f"      PDF: {pdf_path.name}")
    
    return figures


if __name__ == "__main__":
    main()
