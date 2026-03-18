#!/usr/bin/env python3
"""
generate_paper_tables.py

Generates all numerical tables for the Applied Energy paper using the
ADF-consistent FRP definition: FRP = (ADF - CDF) / ADF.

Table 5 reports the full decomposition funnel:
    TTF → ADF → Expected → Committable P5
with the FRP computed as (ADF - CDF) / ADF.

This script reads the same CSVs as generate_paper_figures.py and produces:
  - Table 5  (Section 5.1): Aggregate flexibility supply by weather condition
  - Table 6  (Section 5.2): Flexibility decomposition by construction class
  - Table 7  (Section 5.2): Mean PPR fraction by class and condition
  - Table 8  (Section 5.3): Three-regime summary statistics
  - Table 9  (Section 5.3): FRP by regime and weather condition

Each table is saved in LaTeX and CSV formats.

Usage:
    python generate_paper_tables.py

Author: Demand Flexibility Research
Date: March 2026
"""

from __future__ import annotations
import logging
from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════
# Configuration — mirrors generate_paper_figures.py
# ═══════════════════════════════════════════════════════════════════════════
PROJECT_DIR = Path("data/results/validation_24h_aligned_v4/aggregate")
OUTPUT_DIR = Path("data/analysis/paper_tables")

COMMITTABLE_CSV = PROJECT_DIR / "all_buildings_committable.csv"
DECOMPOSITION_CSV = PROJECT_DIR / "all_buildings_decomposition.csv"

TTF_COL = "theo_mean_reduction_kW"
ADF_COL = "adf_reference_kW"
FRP_COL = "frp_revised_p5_pct"
CDF_COL = "committable_p5_kW"

REGIME_THRESHOLDS = (10.0, 30.0)
CONDITION_ORDER = ["cold_winter", "hot_summer", "mild_shoulder"]
CONDITION_LABELS = {"cold_winter": "Cold winter", "hot_summer": "Hot summer", "mild_shoulder": "Mild shoulder"}
CLASS_ORDER = ["light", "medium", "heavy"]

def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    logger.info(f"Loading data from {PROJECT_DIR}")
    comm = pd.read_csv(COMMITTABLE_CSV)
    decomp = pd.read_csv(DECOMPOSITION_CSV)
    comm["hvac_wm2"] = comm["Q_hvac_max"] / comm["square_meters"]
    comm["ppr_kW"] = comm[TTF_COL] - comm[ADF_COL]
    t1, t2 = REGIME_THRESHOLDS
    comm["regime"] = np.where(comm[TTF_COL] < t1, 1, np.where(comm[TTF_COL] < t2, 2, 3))
    logger.info(f"Loaded {comm['building_id'].nunique()} buildings, {len(comm)} committable rows, {len(decomp)} decomposition rows")
    return comm, decomp

# ═══════════════════════════════════════════════════════════════════════════
# Table 5
# ═══════════════════════════════════════════════════════════════════════════
def table_5_aggregate_supply(comm, decomp, output_dir):
    logger.info("Generating Table 5: Aggregate Flexibility Supply (funnel)")
    rows = []
    for cond in CONDITION_ORDER:
        d = decomp[decomp["condition"] == cond]
        c = comm[comm["condition"] == cond]
        n = c.dropna(subset=[CDF_COL])["building_id"].nunique()
        ttf_mw = d["ttf_mean_kW"].sum() / 1000
        ppr_mw = d["ppr_mean_kW"].sum() / 1000
        adf_mw = d["adf_mean_kW"].sum() / 1000
        exp_mw = c["expected_reduction_kW"].sum() / 1000
        cdf_mw = c[CDF_COL].sum() / 1000
        frp = (1 - cdf_mw / adf_mw) * 100 if adf_mw > 0 else np.nan
        rows.append({"Condition": CONDITION_LABELS[cond], "N": n, "TTF_MW": ttf_mw, "PPR_MW": ppr_mw, "ADF_MW": adf_mw, "Expected_MW": exp_mw, "CDF_MW": cdf_mw, "FRP_pct": frp})

    n_all = comm["building_id"].nunique()
    ttf_all = decomp["ttf_mean_kW"].sum() / 1000
    ppr_all = decomp["ppr_mean_kW"].sum() / 1000
    adf_all = decomp["adf_mean_kW"].sum() / 1000
    exp_all = comm["expected_reduction_kW"].sum() / 1000
    cdf_all = comm[CDF_COL].sum() / 1000
    rows.append({"Condition": "All conditions", "N": n_all, "TTF_MW": ttf_all, "PPR_MW": ppr_all, "ADF_MW": adf_all, "Expected_MW": exp_all, "CDF_MW": cdf_all, "FRP_pct": (1 - cdf_all / adf_all) * 100})

    df = pd.DataFrame(rows)
    print("\n" + "=" * 95)
    print("TABLE 5: Aggregate Flexibility Supply — Full Funnel")
    print("=" * 95)
    print(f"{'Condition':<16} {'N':>6}  {'TTF':>7}  {'PPR':>7}  {'ADF':>7}  {'Exp.':>7}  {'CDF_P5':>7}  {'FRP':>6}")
    print(f"{'':16} {'':>6}  {'(MW)':>7}  {'(MW)':>7}  {'(MW)':>7}  {'(MW)':>7}  {'(MW)':>7}  {'(%)':>6}")
    print("-" * 95)
    for _, row in df.iterrows():
        if row["Condition"] == "All conditions": print("-" * 95)
        print(f"{row['Condition']:<16} {int(row['N']):>6,}  {row['TTF_MW']:>7.2f}  {row['PPR_MW']:>7.2f}  {row['ADF_MW']:>7.2f}  {row['Expected_MW']:>7.2f}  {row['CDF_MW']:>7.2f}  {row['FRP_pct']:>5.1f}%")

    latex = _latex_table5(df)
    (output_dir / "table_5_aggregate_supply.tex").write_text(latex)
    df.to_csv(output_dir / "table_5_aggregate_supply.csv", index=False, float_format="%.2f")
    logger.info("  Saved: table_5_aggregate_supply.tex, .csv")
    return df

def _latex_table5(df):
    lines = [
        r"\begin{table}[htbp]", r"\centering",
        r"\caption{Aggregate flexibility supply by weather condition. TTF is the total event-window mean reduction under deterministic optimisation with perfect foresight. PPR is the passive price response component within the strict comfort band. ADF is the active demand-response flexibility from deliberate comfort relaxation. Expected is the scenario mean across 30 stochastic scenarios. Committable P5 is the 5th percentile (95\% confidence). FRP is the aggregate Flexibility Risk Premium, $(\mathrm{ADF} - \mathrm{CDF}_{0.95}) / \mathrm{ADF}$.}",
        r"\label{tab:aggregate_supply}", r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lcccccccc}", r"\toprule",
        r"Condition & $N$ & TTF & PPR & ADF & Expected & Committable P5 & FRP \\",
        r"          &     & (MW) & (MW) & (MW) & (MW) & (MW) & (\%) \\", r"\midrule",
    ]
    for _, row in df.iterrows():
        if row["Condition"] == "All conditions": lines.append(r"\midrule")
        lines.append(f"{row['Condition']} & {int(row['N']):,} & {row['TTF_MW']:.2f} & {row['PPR_MW']:.2f} & {row['ADF_MW']:.2f} & {row['Expected_MW']:.2f} & {row['CDF_MW']:.2f} & {row['FRP_pct']:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"]
    return "\n".join(lines)

# ═══════════════════════════════════════════════════════════════════════════
# Table 6
# ═══════════════════════════════════════════════════════════════════════════
def table_6_decomposition_by_class(decomp, output_dir):
    logger.info("Generating Table 6: Decomposition by Construction Class")
    rows = []
    for cc in CLASS_ORDER:
        sub = decomp[decomp["construction_class"] == cc].dropna(subset=["ttf_mean_kW"])
        n = len(sub)
        rows.append({"Class": cc.capitalize(), "N": n, "PPR_kW": sub["ppr_mean_kW"].mean(), "ADF_kW": sub["adf_mean_kW"].mean(), "TTF_kW": sub["ttf_mean_kW"].mean(), "PPR_frac": sub["ppr_fraction"].dropna().mean(), "Zero_ADF_pct": (sub["adf_mean_kW"].abs() < 0.001).sum() / n * 100 if n > 0 else 0})
    all_sub = decomp.dropna(subset=["ttf_mean_kW"]); n_all = len(all_sub)
    rows.append({"Class": "All", "N": n_all, "PPR_kW": all_sub["ppr_mean_kW"].mean(), "ADF_kW": all_sub["adf_mean_kW"].mean(), "TTF_kW": all_sub["ttf_mean_kW"].mean(), "PPR_frac": all_sub["ppr_fraction"].dropna().mean(), "Zero_ADF_pct": (all_sub["adf_mean_kW"].abs() < 0.001).sum() / n_all * 100})
    df = pd.DataFrame(rows)
    print("\n" + "=" * 85); print("TABLE 6: Decomposition by Construction Class"); print("=" * 85)
    print(df.to_string(index=False, float_format="%.2f"))
    (output_dir / "table_6_decomposition_by_class.tex").write_text(_latex_table6(df))
    df.to_csv(output_dir / "table_6_decomposition_by_class.csv", index=False, float_format="%.2f")
    logger.info("  Saved: table_6_decomposition_by_class.tex, .csv")
    return df

def _latex_table6(df):
    lines = [r"\begin{table}[htbp]", r"\centering", r"\caption{Flexibility decomposition by construction class. PPR, ADF, and TTF are mean event-window thermal flexibility values per building (kW). PPR fraction is the mean of per-building PPR/TTF ratios. Zero-ADF share indicates the percentage of building--condition observations for which comfort relaxation produces effectively no additional event-window mean flexibility ($|\mathrm{ADF}| < 0.001$~kW). $N$ includes all weather conditions.}", r"\label{tab:decomposition_by_class}", r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{lccccccc}", r"\toprule", r"Class & $N$ & PPR & ADF & TTF & PPR frac. & Zero-ADF \\", r"      & (runs) & (kW) & (kW) & (kW) & (mean) & (\%) \\", r"\midrule"]
    for _, row in df.iterrows():
        if row["Class"] == "All": lines.append(r"\midrule")
        lines.append(f"{row['Class']} & {int(row['N']):,} & {row['PPR_kW']:.2f} & {row['ADF_kW']:.2f} & {row['TTF_kW']:.2f} & {row['PPR_frac']:.3f} & {row['Zero_ADF_pct']:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"]
    return "\n".join(lines)

# ═══════════════════════════════════════════════════════════════════════════
# Table 7
# ═══════════════════════════════════════════════════════════════════════════
def table_7_ppr_fraction_by_condition(decomp, output_dir):
    logger.info("Generating Table 7: PPR Fraction by Class and Condition")
    rows = []
    for cc in CLASS_ORDER:
        row = {"Class": cc.capitalize()}
        for cond in CONDITION_ORDER:
            sub = decomp[(decomp["construction_class"] == cc) & (decomp["condition"] == cond)]["ppr_fraction"].dropna()
            row[CONDITION_LABELS[cond]] = sub.mean() if len(sub) > 0 else np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    print("\n" + "=" * 60); print("TABLE 7: PPR Fraction by Class and Condition"); print("=" * 60)
    print(df.to_string(index=False, float_format="%.3f"))
    conds = [CONDITION_LABELS[c] for c in CONDITION_ORDER]
    latex_lines = [r"\begin{table}[htbp]", r"\centering", r"\caption{Mean PPR fraction by construction class and weather condition.}", r"\label{tab:decomposition_by_condition}", r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{lccc}", r"\toprule", f"Class & \\textbf{{{conds[0]}}} & \\textbf{{{conds[1]}}} & \\textbf{{{conds[2]}}} \\\\", r"\midrule"]
    for _, row in df.iterrows():
        vals = " & ".join(f"{row[c]:.3f}" if not pd.isna(row[c]) else "---" for c in conds)
        latex_lines.append(f"{row['Class']} & {vals} \\\\")
    latex_lines += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"]
    (output_dir / "table_7_ppr_fraction.tex").write_text("\n".join(latex_lines))
    df.to_csv(output_dir / "table_7_ppr_fraction.csv", index=False, float_format="%.3f")
    logger.info("  Saved: table_7_ppr_fraction.tex, .csv")
    return df

# ═══════════════════════════════════════════════════════════════════════════
# Table 8
# ═══════════════════════════════════════════════════════════════════════════
def table_8_regime_summary(comm, output_dir):
    logger.info("Generating Table 8: Three-Regime Summary (ADF-consistent)")
    t1, t2 = REGIME_THRESHOLDS
    valid = comm[comm[FRP_COL].notna()].copy()
    regimes = [("1: Effectively uncommittable", f"$<${int(t1)}", 0, t1, "Best-effort only"), ("2: Transition regime", f"{int(t1)}--{int(t2)}", t1, t2, "Case-by-case screening"), ("3: Stable committability", f"$>${int(t2)}", t2, 1e9, "Suitable for firm DR with haircut")]
    rows = []
    for label, kw_str, lo, hi, interp in regimes:
        r = valid[(valid[TTF_COL] >= lo) & (valid[TTF_COL] < hi)]
        frp = r[FRP_COL]; cv = r["diag_cv"].dropna(); area = r["square_meters"]
        rows.append({"Regime": label, "TTF_range": kw_str, "N": len(r), "FRP_median": frp.median() if len(frp) > 0 else np.nan, "FRP_IQR": f"{frp.quantile(0.25):.1f}--{frp.quantile(0.75):.1f}" if len(frp) > 0 else "---", "CV_median": cv.median() if len(cv) > 0 else np.nan, "Area_median": area.median() if len(area) > 0 else np.nan, "Interpretation": interp})
    df = pd.DataFrame(rows)
    print("\n" + "=" * 105); print("TABLE 8: Three-Regime Summary (ADF-consistent)"); print("=" * 105)
    for _, row in df.iterrows():
        print(f"  {row['Regime']:<32} ADF {row['TTF_range']:>7}  N={int(row['N']):>5}  FRP med={row['FRP_median']:>5.1f}%  IQR={row['FRP_IQR']}  CV={row['CV_median']:.2f}  Area={int(row['Area_median']):>6,}m²")
    latex_lines = [r"\begin{table*}", r"\centering", r"\caption{Summary statistics for the three empirical committability regimes. Regimes are defined by TTF (total theoretical flexibility). FRP is the Flexibility Risk Premium, $(\mathrm{ADF} - \mathrm{CDF}_{0.95}) / \mathrm{ADF}$. CV is the median coefficient of variation of scenario-specific demand reductions across the 30 stochastic price scenarios.}", r"\label{tab:three_regime_summary}", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{llcccccl}", r"\toprule", r"Regime & ADF & $N$ & FRP & FRP IQR & CV & Area & Interpretation \\", r"       & range & & med.\ (\%) & (\%) & med. & med.\ (m$^2$) & \\", r"\midrule"]
    for _, row in df.iterrows():
        latex_lines.append(f"{row['Regime']} & {row['TTF_range']} & {int(row['N']):,} & {row['FRP_median']:.1f} & {row['FRP_IQR']} & {row['CV_median']:.2f} & {int(row['Area_median']):,} & {row['Interpretation']} \\\\")
    latex_lines += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table*}"]
    (output_dir / "table_8_regime_summary.tex").write_text("\n".join(latex_lines))
    df.to_csv(output_dir / "table_8_regime_summary.csv", index=False)
    logger.info("  Saved: table_8_regime_summary.tex, .csv")
    return df

# ═══════════════════════════════════════════════════════════════════════════
# Table 9
# ═══════════════════════════════════════════════════════════════════════════
def table_9_frp_by_regime_condition(comm, output_dir):
    logger.info("Generating Table 9: FRP by Regime and Condition (ADF-consistent)")
    t1, t2 = REGIME_THRESHOLDS
    valid = comm[comm[FRP_COL].notna()].copy()
    regimes = [("1: Effectively uncommittable", 0, t1), ("2: Transition regime", t1, t2), ("3: Stable committability", t2, 1e9)]
    rows = []
    for label, lo, hi in regimes:
        for stat in ["Median FRP (%)", "IQR"]:
            row = {"Regime": label if stat == "Median FRP (%)" else "", "Statistic": stat}
            for cond in CONDITION_ORDER:
                r = valid[(valid[TTF_COL] >= lo) & (valid[TTF_COL] < hi) & (valid["condition"] == cond)]
                frp = r[FRP_COL]
                if len(frp) == 0: row[CONDITION_LABELS[cond]] = "---"
                elif stat == "Median FRP (%)": row[CONDITION_LABELS[cond]] = f"{frp.median():.1f}"
                else: row[CONDITION_LABELS[cond]] = f"{frp.quantile(0.25):.1f}--{frp.quantile(0.75):.1f}"
            rows.append(row)
    df = pd.DataFrame(rows)
    print("\n" + "=" * 80); print("TABLE 9: FRP by Regime and Condition (ADF-consistent)"); print("=" * 80)
    print(df.to_string(index=False))
    conds = [CONDITION_LABELS[c] for c in CONDITION_ORDER]
    latex_lines = [r"\begin{table}", r"\centering", r"\caption{FRP median and interquartile range by regime and weather condition. FRP is $(\mathrm{ADF} - \mathrm{CDF}_{0.95}) / \mathrm{ADF}$; regimes are defined by TTF (theoretical flexibility scale).}", r"\label{tab:regime_by_condition}", r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{llccc}", r"\toprule", f"Regime & Statistic & {conds[0]} & {conds[1]} & {conds[2]} \\\\", r"\midrule"]
    prev_regime = ""
    for _, row in df.iterrows():
        regime = row["Regime"]
        if regime and regime != prev_regime and prev_regime: latex_lines.append(r"\midrule")
        prev_regime = regime if regime else prev_regime
        regime_str = f"\\multirow{{2}}{{*}}{{{regime}}}" if regime else ""
        vals = " & ".join(str(row[c]) for c in conds)
        latex_lines.append(f"    {regime_str} & {row['Statistic']} & {vals} \\\\")
    latex_lines += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"]
    (output_dir / "table_9_frp_by_regime_condition.tex").write_text("\n".join(latex_lines))
    df.to_csv(output_dir / "table_9_frp_by_regime_condition.csv", index=False)
    logger.info("  Saved: table_9_frp_by_regime_condition.tex, .csv")
    return df

# ═══════════════════════════════════════════════════════════════════════════
# Diagnostic
# ═══════════════════════════════════════════════════════════════════════════
def diagnostic_comparison(comm, decomp):
    print("\n" + "=" * 80); print("DIAGNOSTIC: Legacy (TTF-based) vs Revised (ADF-based)"); print("=" * 80)
    adf_all = decomp["adf_mean_kW"].sum() / 1000; ttf_all = decomp["ttf_mean_kW"].sum() / 1000; cdf_all = comm[CDF_COL].sum() / 1000
    print(f"\n  Aggregate (all conditions):")
    print(f"    TTF = {ttf_all:.2f} MW   PPR = {ttf_all-adf_all:.2f} MW   ADF = {adf_all:.2f} MW   CDF = {cdf_all:.2f} MW")
    print(f"    FRP (ADF-based) = {(1-cdf_all/adf_all)*100:.1f}%")
    print(f"    Gap (TTF-based) = {(1-cdf_all/ttf_all)*100:.1f}%  [context only]")
    t1, t2 = REGIME_THRESHOLDS
    legacy = comm[comm["frp_p5_pct"].notna() & (comm[TTF_COL] > 0)]
    revised = comm[comm[FRP_COL].notna() & (comm[FRP_COL].notna())]
    print(f"\n  Regime 3 FRP median:")
    print(f"    Legacy  (TTF thresholds): {legacy[legacy[TTF_COL]>=30]['frp_p5_pct'].median():.1f}%  N={len(legacy[legacy[TTF_COL]>=30])}")
    print(f"    Revised (ADF thresholds): {revised[revised[ADF_COL]>=30][FRP_COL].median():.1f}%  N={len(revised[revised[ADF_COL]>=30])}")
    print(f"\n  Valid observations: Legacy={len(legacy)}, Revised={len(revised)}, Diff={len(legacy)-len(revised)}")

# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 80); print("GENERATING PAPER TABLES (ADF-CONSISTENT)"); print("=" * 80)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    comm, decomp = load_data()
    tables = {}
    print("\n── Section 5.1: Aggregate Reliability Gap ──")
    tables["table_5"] = table_5_aggregate_supply(comm, decomp, OUTPUT_DIR)
    print("\n── Section 5.2: Flexibility Composition ──")
    tables["table_6"] = table_6_decomposition_by_class(decomp, OUTPUT_DIR)
    tables["table_7"] = table_7_ppr_fraction_by_condition(decomp, OUTPUT_DIR)
    print("\n── Section 5.3: Three Regimes of Committability ──")
    tables["table_8"] = table_8_regime_summary(comm, OUTPUT_DIR)
    tables["table_9"] = table_9_frp_by_regime_condition(comm, OUTPUT_DIR)
    print("\n── Diagnostics ──")
    diagnostic_comparison(comm, decomp)
    print("\n" + "=" * 80); print(f"COMPLETE: Generated {len(tables)} tables → {OUTPUT_DIR}"); print("=" * 80)
    return tables

if __name__ == "__main__":
    main()
