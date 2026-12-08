#!/usr/bin/env python3
"""Stage 3: Publication-grade statistical tables (CSV) and 300 DPI vector figures (PDF/SVG/PNG).

Generates:
  - Table 1 (`table1_cohort_characteristics.csv`)
  - Table 2 (`table2_simulation_comparison.csv`) with Wilcoxon + Holm-Bonferroni p & ERR (%)
  - Table 3 (`table3_real_cohort_agreement.csv`) with AHI-stratified Wilcoxon, Bland-Altman, ICC(A,1)
  - Fig 3 (`fig3_simulation_error_boxplots.{pdf,svg,png}`)
  - Fig 4 (`fig4_real_cohort_error_mechanisms.{pdf,svg,png}`)
  - Fig 5 (`fig5_bland_altman_agreement.{pdf,svg,png}`)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import ConnectionPatch, Rectangle
from scipy.stats import spearmanr

from osa_hb_attr.config import load_config
from osa_hb_attr.evaluation.metrics import (
    bland_altman_stats,
    error_reduction_rate,
    holm_bonferroni_adjust,
    icc_absolute_agreement,
    paired_wilcoxon_with_effect_size,
)
from osa_hb_attr.plotting_style import PALETTE, apply_journal_style, pretty_dataset_name, style_panel_title


def _ahi_group(ahi: float) -> str:
    if ahi < 5.0:
        return "Normal (<5)"
    if ahi < 15.0:
        return "Mild (5-15)"
    if ahi < 30.0:
        return "Moderate (15-30)"
    return "Severe (>=30)"


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str, formats: list[str], dpi: int = 500) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=dpi if ext == "png" else 300, bbox_inches="tight")
    plt.close(fig)


def _load_demographics(bench_stem: str, raw_root: Path) -> pd.DataFrame | None:
    if bench_stem.startswith("challenge2018"):
        p = raw_root / "challenge2018" / "age-sex.csv"
        if p.exists():
            d = pd.read_csv(p)
            d["subject_id"] = d["Record"].astype(str).str.strip()
            d["age"] = pd.to_numeric(d["Age"], errors="coerce")
            d["is_male"] = d["Sex"].astype(str).str.strip().str.upper() == "M"
            return d[["subject_id", "age", "is_male"]]
    elif bench_stem.startswith("ucddb"):
        p = raw_root / "ucddb" / "SubjectDetails.xls"
        if p.exists():
            d = pd.read_excel(p)
            d["subject_id"] = d["Study Number"].astype(str).str.strip().str.lower()
            d["age"] = pd.to_numeric(d["Age"], errors="coerce")
            d["is_male"] = d["Gender"].astype(str).str.strip().str.upper() == "M"
            return d[["subject_id", "age", "is_male"]]
    return None


def build_table1(
    dataset_specs: list[tuple[str, str]], res_dir: Path, raw_root: Path
) -> pd.DataFrame:
    existing_path = res_dir / "table1_cohort_characteristics.csv"
    prev_demo: dict[tuple[str, str], tuple[float, float, float]] = {}
    if existing_path.exists():
        prev_df = pd.read_csv(existing_path)
        for _, pr in prev_df.iterrows():
            if pd.notna(pr.get("age_median_y")) or pd.notna(pr.get("male_pct")):
                prev_demo[(str(pr["dataset"]), str(pr["ahi_group"]))] = (
                    float(pr["age_median_y"]) if pd.notna(pr.get("age_median_y")) else np.nan,
                    float(pr["age_iqr_y"]) if pd.notna(pr.get("age_iqr_y")) else np.nan,
                    float(pr["male_pct"]) if pd.notna(pr.get("male_pct")) else np.nan,
                )

    rows = []
    for ds_label, bench_stem in dataset_specs:
        bench_path = res_dir / f"cohort_benchmark_{bench_stem}.csv"
        if not bench_path.exists():
            continue
        df = pd.read_csv(bench_path)
        demo = _load_demographics(bench_stem, raw_root)
        if demo is not None:
            df = df.merge(demo, on="subject_id", how="left")
        df["ahi_group"] = df["ahi"].apply(_ahi_group)
        for grp_name, sub in [("All", df)] + [
            (g, df[df["ahi_group"] == g])
            for g in ["Normal (<5)", "Mild (5-15)", "Moderate (15-30)", "Severe (>=30)"]
        ]:
            if len(sub) == 0:
                continue
            age_med = sub["age"].median() if "age" in sub.columns else np.nan
            age_iqr = (sub["age"].quantile(0.75) - sub["age"].quantile(0.25)) if "age" in sub.columns else np.nan
            male_pct = (100.0 * sub["is_male"].mean()) if "is_male" in sub.columns else np.nan
            if pd.isna(age_med) and (ds_label, grp_name) in prev_demo:
                age_med, age_iqr, male_pct = prev_demo[(ds_label, grp_name)]
            rows.append(
                {
                    "dataset": ds_label,
                    "ahi_group": grp_name,
                    "n": len(sub),
                    "age_median_y": age_med,
                    "age_iqr_y": age_iqr,
                    "male_pct": male_pct,
                    "tst_median_h": sub["tst_hours"].median(),
                    "tst_iqr_h": sub["tst_hours"].quantile(0.75) - sub["tst_hours"].quantile(0.25),
                    "ahi_median": sub["ahi"].median(),
                    "ahi_iqr": sub["ahi"].quantile(0.75) - sub["ahi"].quantile(0.25),
                    "win_width_median_s": (sub["w_R"] - sub["w_L"]).median(),
                    "overlap_rate_median_pct": sub["overlap_event_ratio_pct"].median(),
                    "hb_fixed_median": sub["hb_fixed"].median(),
                    "hb_orig_overlap_median": sub["hb_orig_overlap"].median(),
                    "hb_orig_trunc_median": sub["hb_orig_trunc"].median(),
                    "hb_adaptseg_median": sub["hb_adaptseg"].median(),
                    "hb_softattr_median": sub["hb_softattr"].median(),
                }
            )
    t1 = pd.DataFrame(rows)
    t1.to_csv(res_dir / "table1_cohort_characteristics.csv", index=False)
    return t1


def build_table2_and_fig3(sim_csv: Path, res_dir: Path, fig_dir: Path, formats: list[str]) -> pd.DataFrame:
    df = pd.read_csv(sim_csv)
    dense = df[df["iei_sec"] <= 20.0].copy()

    rows = []
    for (mod, scen), grp in dense.groupby(["model", "scenario"]):
        piv_err = grp.pivot(index="case_id", columns="method", values="cluster_abs_rel_err_pct")
        piv_hb = grp.pivot(index="case_id", columns="method", values="hb_abs_err")
        base_ov_mae = float(piv_hb["HB_Orig_Overlap"].mean())
        base_tr_mae = float(piv_hb["HB_Orig_Trunc"].mean())

        pvals = []
        tmp_rows = []
        for method in [
            "HB_Fixed",
            "HB_Orig_Overlap",
            "HB_Orig_Trunc",
            "HB_Orig_Trunc_EnvBase",
            "HB_AdaptSeg_OrigBase",
            "HB_EqualSplit",
            "HB_Deconv_NNLS",
            "HB_HardAssign",
            "HB_AdaptSeg",
            "HB_SoftAttr",
        ]:
            if method not in piv_err.columns:
                continue
            msub = grp[grp["method"] == method]
            w_vs_ov = (
                paired_wilcoxon_with_effect_size(piv_err[method].to_numpy(), piv_err["HB_Orig_Overlap"].to_numpy())
                if method != "HB_Orig_Overlap"
                else {"p_value": np.nan, "rank_biserial_r": np.nan}
            )
            w_vs_tr = (
                paired_wilcoxon_with_effect_size(piv_err[method].to_numpy(), piv_err["HB_Orig_Trunc"].to_numpy())
                if method != "HB_Orig_Trunc"
                else {"p_value": np.nan, "rank_biserial_r": np.nan}
            )
            pvals.append(w_vs_ov["p_value"])
            hb_mae = float(msub["hb_abs_err"].mean())
            tmp_rows.append(
                {
                    "model": mod,
                    "scenario": scen,
                    "method": method,
                    "cl_abs_rel_err_med_pct": float(msub["cluster_abs_rel_err_pct"].median()),
                    "cl_abs_rel_err_iqr_pct": float(
                        msub["cluster_abs_rel_err_pct"].quantile(0.75)
                        - msub["cluster_abs_rel_err_pct"].quantile(0.25)
                    ),
                    "cl_rel_bias_med_pct": float(msub["cluster_rel_err_pct"].median()),
                    "hb_mae": hb_mae,
                    "hb_rmse": float(np.sqrt(np.mean(msub["hb_err"] ** 2))),
                    "ev_mae": float(msub["per_event_mae_pct_sec"].mean()),
                    "ev_nmae_pct": float(msub["per_event_nmae_pct"].mean()) if "per_event_nmae_pct" in msub.columns else np.nan,
                    "share_tv": float(msub["share_tv"].mean()) if "share_tv" in msub.columns else np.nan,
                    "err_vs_orig_overlap_pct": error_reduction_rate(base_ov_mae, hb_mae),
                    "err_vs_orig_trunc_pct": error_reduction_rate(base_tr_mae, hb_mae),
                    "p_vs_orig_overlap": w_vs_ov["p_value"],
                    "r_vs_orig_overlap": w_vs_ov["rank_biserial_r"],
                    "p_vs_orig_trunc": w_vs_tr["p_value"],
                    "r_vs_orig_trunc": w_vs_tr["rank_biserial_r"],
                }
            )
        adj = holm_bonferroni_adjust(pvals)
        for tr, p_adj in zip(tmp_rows, adj):
            tr["p_vs_orig_overlap_holm"] = float(p_adj)
            rows.append(tr)

    t2 = pd.DataFrame(rows)
    t2.to_csv(res_dir / "table2_simulation_comparison.csv", index=False)

    # --- Fig 5 (sim boxplots): Dual-Model IEI Boxplots with Magnified 0-35% Inset Zoom ---
    apply_journal_style(base_font=10.0)
    methods_plot = [
        ("HB_Orig_Overlap", "Conventional (Overlap)", PALETTE["orig_overlap"]),
        ("HB_Orig_Trunc", "Conventional (Truncated)", PALETTE["orig_trunc"]),
        ("HB_AdaptSeg", "Scheme A (HB_AdaptSeg)", PALETTE["scheme_a"]),
        ("HB_SoftAttr", "Scheme B (HB_SoftAttr)", PALETTE["scheme_b"]),
    ]
    inset_methods = methods_plot[1:]
    ieis = sorted(df["iei_sec"].unique())
    inset_ieis = [v for v in ieis if v <= 20.0]

    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.6), dpi=500, sharex=True)
    panels = [
        ("additive", "mixed_night", "A", "Model 1 (Additive) · Mixed Night"),
        ("additive", "severe_periodic", "B", "Model 1 (Additive) · Severe Periodic"),
        ("soft_saturated", "mixed_night", "C", "Model 2 (Soft-Saturated) · Mixed Night"),
        ("soft_saturated", "severe_periodic", "D", "Model 2 (Soft-Saturated) · Severe Periodic"),
    ]
    offsets = np.linspace(-0.27, 0.27, len(methods_plot))
    inset_offsets = np.linspace(-0.24, 0.24, len(inset_methods))
    x_base = np.arange(len(ieis))
    x_inset = np.arange(len(inset_ieis))
    legend_handles = []

    for ax, (mod, scen, letter, title) in zip(axes.flat, panels):
        sub = df[(df["model"] == mod) & (df["scenario"] == scen)]
        panel_max_whishi = 0.0
        for idx_m, (m_key, label, col) in enumerate(methods_plot):
            data_boxes = [
                sub[(sub["method"] == m_key) & (sub["iei_sec"] == iei)]["cluster_abs_rel_err_pct"].to_numpy()
                for iei in ieis
            ]
            bp = ax.boxplot(
                data_boxes,
                positions=x_base + offsets[idx_m],
                widths=0.15,
                patch_artist=True,
                showfliers=False,
                medianprops={"color": PALETTE["ink"], "lw": 1.3},
                whiskerprops={"color": col, "lw": 1.0},
                capprops={"color": col, "lw": 1.0},
                boxprops={"facecolor": col, "edgecolor": col, "alpha": 0.72},
            )
            for w in bp["whiskers"]:
                panel_max_whishi = max(panel_max_whishi, float(np.nanmax(w.get_ydata())))
            if ax is axes[0, 0]:
                legend_handles.append((bp["boxes"][0], label))

        style_panel_title(ax, letter, title, fontsize=9.8)
        ax.set_ylabel("Cluster Area |Rel. Error| (%)")
        ax.set_xticks(x_base)
        ax.set_xticklabels([f"{int(v)}s" for v in ieis])
        ax.set_xlim(-0.55, len(ieis) - 0.45)
        ax.grid(axis="y")

        y_top = float(np.ceil(max(112.0, panel_max_whishi * 1.08) / 5.0) * 5.0)
        ax.set_ylim(0, y_top)

        z_x0, z_x1 = -0.42, len(inset_ieis) - 0.58
        z_y0, z_y1 = 0.0, 35.0
        zoom_rect = Rectangle(
            (z_x0, z_y0), z_x1 - z_x0, z_y1 - z_y0,
            fill=False, edgecolor="#475569", linestyle="--", linewidth=0.95, zorder=5,
        )
        ax.add_patch(zoom_rect)

        axins = ax.inset_axes([0.36, 0.47, 0.61, 0.48])
        axins.set_facecolor("#FAFBFD")
        axins.set_zorder(6)
        for idx_m, (m_key, _label, col) in enumerate(inset_methods):
            data_in = [
                sub[(sub["method"] == m_key) & (sub["iei_sec"] == iei)]["cluster_abs_rel_err_pct"].to_numpy()
                for iei in inset_ieis
            ]
            axins.boxplot(
                data_in,
                positions=x_inset + inset_offsets[idx_m],
                widths=0.19,
                patch_artist=True,
                showfliers=False,
                medianprops={"color": PALETTE["ink"], "lw": 1.15},
                whiskerprops={"color": col, "lw": 0.9},
                capprops={"color": col, "lw": 0.9},
                boxprops={"facecolor": col, "edgecolor": col, "alpha": 0.76},
            )
        axins.set_xlim(-0.5, len(inset_ieis) - 0.5)
        axins.set_ylim(0, 35.0)
        axins.set_xticks(x_inset)
        axins.set_xticklabels([f"{int(v)}s" for v in inset_ieis], fontsize=8.4)
        for lbl in axins.get_xticklabels():
            lbl.set_bbox({"facecolor": "#FFFFFF", "edgecolor": "none", "pad": 0.8, "alpha": 0.92})
        axins.set_yticks([0, 10, 20, 30])
        axins.tick_params(axis="y", labelsize=8.4)
        axins.grid(axis="y")
        axins.set_title("Zoom: 0–35% (Truncated vs Schemes A & B)", fontsize=8.2, fontweight="bold", pad=3, color=PALETTE["ink"])
        for sp in ("top", "right", "bottom", "left"):
            axins.spines[sp].set_visible(True)
            axins.spines[sp].set_color("#64748B")
            axins.spines[sp].set_linewidth(0.85)

        # Clean dashed guide lines connecting zoom box to inset bottom corners
        for (px, py), (ix, iy) in [
            ((z_x0, z_y1), (0.0, 0.0)),
            ((z_x1, z_y1), (1.0, 0.0)),
        ]:
            con = ConnectionPatch(
                xyA=(px, py),
                coordsA=ax.transData,
                xyB=(ix, iy),
                coordsB=axins.transAxes,
                color="#64748B",
                linestyle="--",
                linewidth=0.85,
                alpha=0.72,
                zorder=2,
            )
            ax.add_artist(con)

    for ax in axes[1, :]:
        ax.set_xlabel("Inter-Event Interval, IEI")
    fig.legend(
        [h for h, _ in legend_handles],
        [lbl for _, lbl in legend_handles],
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=9.0,
        bbox_to_anchor=(0.5, 0.995),
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    _save_fig(fig, fig_dir, "fig3_simulation_error_boxplots", formats)
    return t2


def build_table3_and_figs45(
    main_spec: tuple[str, str],
    ext_spec: tuple[str, str] | None,
    res_dir: Path,
    fig_dir: Path,
    formats: list[str],
) -> pd.DataFrame:
    spec_list = [main_spec] + ([ext_spec] if ext_spec and ext_spec[1] != main_spec[1] else [])
    main_ds = main_spec[0]
    ext_ds = ext_spec[0] if ext_spec else None
    pairs = [
        ("hb_adaptseg", "hb_orig_overlap", "Scheme A vs Conventional (Overlap)"),
        ("hb_adaptseg", "hb_orig_trunc", "Scheme A vs Conventional (Truncated)"),
        ("hb_softattr", "hb_orig_overlap", "Scheme B vs Conventional (Overlap)"),
        ("hb_adaptseg", "hb_softattr", "Scheme A vs Scheme B"),
        ("hb_fixed", "hb_adaptseg", "Fixed Window vs Scheme A"),
    ]

    rows = []
    dfs: dict[str, pd.DataFrame] = {}
    for ds_label, bench_stem in spec_list:
        p = res_dir / f"cohort_benchmark_{bench_stem}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        df["ahi_group"] = df["ahi"].apply(_ahi_group)
        dfs[ds_label] = df

        pvals = []
        tmp = []
        for col_x, col_y, label in pairs:
            w = paired_wilcoxon_with_effect_size(df[col_x].to_numpy(), df[col_y].to_numpy())
            ba = bland_altman_stats(df[col_x].to_numpy(), df[col_y].to_numpy())
            icc = icc_absolute_agreement(df[col_x].to_numpy(), df[col_y].to_numpy())
            pvals.append(w["p_value"])
            tmp.append(
                {
                    "dataset": ds_label,
                    "comparison": label,
                    "n": w["n"],
                    "median_diff": w["median_diff"],
                    "ci95_low": w["ci95_low"],
                    "ci95_high": w["ci95_high"],
                    "wilcoxon_p": w["p_value"],
                    "rank_biserial_r": w["rank_biserial_r"],
                    "ba_bias": ba["bias"],
                    "ba_loa_low": ba["loa_low"],
                    "ba_loa_high": ba["loa_high"],
                    "ba_prop_slope": ba["prop_slope"],
                    "ba_prop_p": ba["prop_p_value"],
                    "icc_a1": icc["icc"],
                    "icc_ci_low": icc["ci95_low"],
                    "icc_ci_high": icc["ci95_high"],
                }
            )
        for tr, p_adj in zip(tmp, holm_bonferroni_adjust(pvals)):
            tr["wilcoxon_p_holm"] = float(p_adj)
            rows.append(tr)

    t3 = pd.DataFrame(rows)
    t3.to_csv(res_dir / "table3_real_cohort_agreement.csv", index=False)

    # --- Fig 4: Real-Cohort Window Compression, Overlap Prevalence & Error-Cancellation Paradox ---
    apply_journal_style(base_font=10.2)
    if main_ds in dfs:
        dfm = dfs[main_ds]
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.0, 3.8), dpi=500)
        order = ["Normal (<5)", "Mild (5-15)", "Moderate (15-30)", "Severe (>=30)"]
        short_order = ["Normal\n(<5)", "Mild\n(5–15)", "Moderate\n(15–30)", "Severe\n(≥30)"]
        # Panel A strictly uses subjects with empirically estimated ensemble windows (>=5 events, excluding 60 s fallback)
        sub_ge5 = dfm[dfm["n_events_valid"] >= 5]
        win_data = [(sub_ge5[sub_ge5["ahi_group"] == g]["w_R"] - sub_ge5[sub_ge5["ahi_group"] == g]["w_L"]).to_numpy() for g in order]
        ov_data = [dfm[dfm["ahi_group"] == g]["overlap_event_ratio_pct"].to_numpy() for g in order]

        # Spearman trend stats for clean top-right statistical badges
        rho_w, p_w = spearmanr(sub_ge5["ahi"], sub_ge5["w_R"] - sub_ge5["w_L"])
        rho_o, p_o = spearmanr(dfm["ahi"], dfm["overlap_event_ratio_pct"])

        def _fmt_p(p_val: float) -> str:
            if p_val >= 0.01:
                return f"{p_val:.2f}"
            if p_val >= 0.001:
                return f"{p_val:.3f}"
            mant, exp = f"{p_val:.1e}".split("e")
            return rf"{mant} \times 10^{{{int(exp)}}}"

        ax1.boxplot(
            win_data, widths=0.52, patch_artist=True, showfliers=False,
            boxprops={"facecolor": PALETTE["sky"], "edgecolor": PALETTE["scheme_a"], "alpha": 0.72, "lw": 1.0},
            medianprops={"color": PALETTE["ink"], "lw": 1.6},
            whiskerprops={"color": PALETTE["scheme_a"], "lw": 1.0},
            capprops={"color": PALETTE["scheme_a"], "lw": 1.0},
        )
        ax1.text(
            0.97, 0.96, rf"Spearman $\rho = {rho_w:.3f}$" "\n" rf"$p = {_fmt_p(p_w)}$",
            transform=ax1.transAxes, ha="right", va="top", fontsize=8.4, fontweight="bold", color="#075985",
            bbox={"boxstyle": "round,pad=0.28", "fc": "#F4F9FD", "ec": PALETTE["sky"], "lw": 0.8},
        )
        ax1.set_xticklabels(short_order, fontsize=8.8)
        ax1.set_ylabel("Ensemble Window Width $w_R - w_L$ (s)")
        style_panel_title(ax1, "A", f"Window Compression (n = {len(sub_ge5)})", fontsize=10.0)
        ax1.grid(axis="y")

        ax2.boxplot(
            ov_data, widths=0.52, patch_artist=True, showfliers=False,
            boxprops={"facecolor": PALETTE["orig_trunc"], "edgecolor": "#B45309", "alpha": 0.72, "lw": 1.0},
            medianprops={"color": PALETTE["ink"], "lw": 1.6},
            whiskerprops={"color": "#B45309", "lw": 1.0},
            capprops={"color": "#B45309", "lw": 1.0},
        )
        ax2.text(
            0.04, 0.96, rf"Spearman $\rho = +{rho_o:.3f}$" "\n" rf"$p = {_fmt_p(p_o)}$",
            transform=ax2.transAxes, ha="left", va="top", fontsize=8.4, fontweight="bold", color="#9A3412",
            bbox={"boxstyle": "round,pad=0.28", "fc": "#FFFBF0", "ec": PALETTE["orig_trunc"], "lw": 0.8},
        )
        ax2.set_xticklabels(short_order, fontsize=8.8)
        ax2.set_ylabel("Overlapping Window Events (%)")
        style_panel_title(ax2, "B", f"Search-Window Overlap Rate (n = {len(dfm)})", fontsize=10.0)
        ax2.grid(axis="y")

        # Panel C: Severe OSA Individual Relative HB Deviation vs Scheme A (%) — Error-Cancellation Paradox
        sev = dfm[dfm["ahi"] >= 30.0].copy()
        sev = sev[sev["hb_adaptseg"] > 1e-6]
        rel_methods = [
            ("Fixed\n[−10,+50]s", (sev["hb_fixed"] - sev["hb_adaptseg"]) / sev["hb_adaptseg"] * 100.0, PALETTE["fixed"]),
            ("Conv.\n(Overlap)", (sev["hb_orig_overlap"] - sev["hb_adaptseg"]) / sev["hb_adaptseg"] * 100.0, PALETTE["orig_overlap"]),
            ("Conv.\n(Trunc.)", (sev["hb_orig_trunc"] - sev["hb_adaptseg"]) / sev["hb_adaptseg"] * 100.0, PALETTE["orig_trunc"]),
            ("Scheme B\n(SoftAttr)", (sev["hb_softattr"] - sev["hb_adaptseg"]) / sev["hb_adaptseg"] * 100.0, PALETTE["scheme_b"]),
        ]
        rng_j = np.random.default_rng(42)
        ax3.axhline(0.0, color=PALETTE["ink"], ls="--", lw=1.0, zorder=1)
        ax3.axhspan(-48, 0, color="#FEE2E2", alpha=0.25, zorder=0)
        for pos, (_lbl, vals, col) in enumerate(rel_methods, start=1):
            arr = vals.to_numpy(dtype=float)
            jitter = rng_j.normal(0.0, 0.08, size=len(arr))
            ax3.scatter(pos + jitter, arr, s=12, color=col, alpha=0.35, edgecolors="none", zorder=2)
            ax3.boxplot(
                [arr], positions=[pos], widths=0.44, patch_artist=True, showfliers=False, zorder=3,
                boxprops={"facecolor": col, "alpha": 0.70, "edgecolor": PALETTE["ink"], "lw": 0.9},
                medianprops={"color": PALETTE["ink"], "lw": 1.6},
                whiskerprops={"color": PALETTE["ink"], "lw": 0.9},
                capprops={"color": PALETTE["ink"], "lw": 0.9},
            )
        ov_arr = rel_methods[1][1].to_numpy(dtype=float)
        pct_neg = 100.0 * float(np.mean(ov_arr < 0.0))
        ax3.annotate(
            f"Paradox: +{np.median(ov_arr):.1f}% med\n"
            f"[{np.min(ov_arr):+.1f}%, {np.max(ov_arr):+.1f}%] ({pct_neg:.1f}% < 0)",
            xy=(2.0, float(np.min(ov_arr))),
            xytext=(2.30, -42.0),
            fontsize=7.9,
            color="#9A3412",
            fontweight="bold",
            va="bottom",
            bbox={"boxstyle": "round,pad=0.24", "fc": "#FFF7ED", "ec": PALETTE["orig_overlap"], "lw": 0.85},
            arrowprops={"arrowstyle": "->", "color": PALETTE["orig_overlap"], "lw": 1.0},
        )
        ax3.set_xticks([1, 2, 3, 4])
        ax3.set_xticklabels([m[0] for m in rel_methods], fontsize=8.5)
        ax3.set_ylim(-48, 175)
        fix_arr = rel_methods[0][1].to_numpy(dtype=float)
        clipped = fix_arr[fix_arr > 175.0]
        if len(clipped) > 0:
            ax3.annotate(
                f"↑ {len(clipped)} extreme values >175%\n({clipped.min():.1f}%–{clipped.max():.1f}%)",
                xy=(1.0, 174.0),
                xytext=(1.42, 154.0),
                fontsize=7.6,
                color="#5B21B6",
                fontweight="bold",
                va="center",
                bbox={"boxstyle": "round,pad=0.22", "fc": "#F5F3FF", "ec": PALETTE["fixed"], "lw": 0.8},
                arrowprops={"arrowstyle": "->", "color": PALETTE["fixed"], "lw": 0.95},
                zorder=5,
            )
        ax3.set_ylabel("Relative HB Deviation vs Scheme A (%)")
        style_panel_title(ax3, "C", f"Severe OSA Paradox (n = {len(sev)})", fontsize=10.0)
        ax3.grid(axis="y")

        fig.tight_layout(w_pad=1.5)
        _save_fig(fig, fig_dir, "fig4_real_cohort_error_mechanisms", formats)

    # --- Fig 6 (Bland-Altman): 2x2 Agreement Across Both Clinical Cohorts ---
    apply_journal_style(base_font=10.0)
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.6), dpi=500)
    pretty_main = pretty_dataset_name(main_ds)
    pretty_ext = pretty_dataset_name(ext_ds) if ext_ds else None
    ba_panels = []
    if main_ds in dfs:
        ba_panels.append((dfs[main_ds], "hb_adaptseg", "hb_orig_overlap", "A", f"{pretty_main}: Scheme A vs Conv. (Overlap)"))
        ba_panels.append((dfs[main_ds], "hb_adaptseg", "hb_softattr", "B", f"{pretty_main}: Scheme A vs Scheme B"))
    if ext_ds and ext_ds in dfs:
        ba_panels.append((dfs[ext_ds], "hb_adaptseg", "hb_orig_overlap", "C", f"{pretty_ext} (External): Scheme A vs Conv. (Overlap)"))
        ba_panels.append((dfs[ext_ds], "hb_adaptseg", "hb_softattr", "D", f"{pretty_ext} (External): Scheme A vs Scheme B"))
    elif main_ds in dfs:
        ba_panels.append((dfs[main_ds], "hb_softattr", "hb_orig_overlap", "C", f"{pretty_main}: Scheme B vs Conv. (Overlap)"))
        ba_panels.append((dfs[main_ds], "hb_fixed", "hb_adaptseg", "D", f"{pretty_main}: Fixed Window vs Scheme A"))

    all_ahis = np.concatenate([df_p["ahi"].to_numpy(dtype=np.float64) for df_p, _, _, _, _ in ba_panels])
    ahi_vmax = max(60.0, float(np.nanpercentile(all_ahis, 98)))
    last_sc = None

    for ax, (df_p, cx, cy, letter, title) in zip(axes.flat, ba_panels):
        x = df_p[cx].to_numpy(dtype=np.float64)
        y = df_p[cy].to_numpy(dtype=np.float64)
        mean_xy = 0.5 * (x + y)
        diff_xy = x - y
        ba = bland_altman_stats(x, y)
        icc = icc_absolute_agreement(x, y)

        pt_size = 24 if len(x) > 100 else 44
        last_sc = ax.scatter(
            mean_xy,
            diff_xy,
            c=df_p["ahi"],
            cmap="viridis",
            vmin=0.0,
            vmax=ahi_vmax,
            s=pt_size,
            alpha=0.68 if len(x) > 100 else 0.85,
            edgecolors="#FFFFFF",
            lw=0.35,
            zorder=3,
        )
        ax.axhline(ba["bias"], color=PALETTE["scheme_a"], lw=1.45, label=f"Bias = {ba['bias']:+.2f}", zorder=4)
        ax.axhline(ba["loa_high"], color=PALETTE["orig_overlap"], ls="--", lw=1.15, label=f"+1.96 SD = {ba['loa_high']:+.2f}", zorder=4)
        ax.axhline(ba["loa_low"], color=PALETTE["orig_overlap"], ls="--", lw=1.15, label=f"−1.96 SD = {ba['loa_low']:+.2f}", zorder=4)
        xg = np.linspace(float(np.min(mean_xy)), float(np.max(mean_xy)), 50)
        p_prop = float(ba["prop_p_value"])
        if p_prop >= 0.01:
            p_str = f"p = {p_prop:.2f}"
        elif p_prop >= 0.001:
            p_str = f"p = {p_prop:.3f}"
        else:
            mant, exp = f"{p_prop:.1e}".split("e")
            p_str = rf"$p = {mant} \times 10^{{{int(exp)}}}$"
        ax.plot(xg, ba["prop_intercept"] + ba["prop_slope"] * xg, color=PALETTE["ink"], ls=":", lw=1.3,
                label=f"Slope = {ba['prop_slope']:+.3f} ({p_str})", zorder=4)

        # Ensure clean upper-right headroom above +1.96 SD and any right-side points so legend never covers data or lines
        y_lo_raw = min(float(np.min(diff_xy)), float(ba["loa_low"]))
        y_hi_raw = max(float(np.max(diff_xy)), float(ba["loa_high"]))
        right_mask = mean_xy >= 0.42 * float(np.max(mean_xy))
        y_right_hi = max(
            float(ba["loa_high"]),
            float(np.max(diff_xy[right_mask])) if np.any(right_mask) else float(ba["loa_high"]),
        )
        base_span = max(y_hi_raw - y_lo_raw, 10.0)
        y_bottom = y_lo_raw - 0.08 * base_span
        # Reserve ~34% of total axis height above y_right_hi so the 4-line legend sits completely clear
        y_top = max(y_hi_raw + 0.08 * base_span, y_right_hi + 0.56 * (y_right_hi - y_bottom))
        ax.set_ylim(y_bottom, y_top)

        # Place ICC pill badge strictly in open white space (lower left for A/B, lower right for C/D)
        icc_x = 0.03 if letter in ("A", "B") else 0.97
        icc_ha = "left" if letter in ("A", "B") else "right"
        ax.text(
            icc_x, 0.05, f"ICC(A,1) = {icc['icc']:.3f}",
            transform=ax.transAxes, ha=icc_ha, va="bottom", fontsize=8.8, fontweight="bold",
            color="#075985" if icc["icc"] >= 0.99 else "#334155",
            bbox={"boxstyle": "round,pad=0.28", "fc": "#F4F9FD", "ec": PALETTE["scheme_a"], "lw": 0.9},
            zorder=5,
        )
        style_panel_title(ax, letter, title, fontsize=9.6)
        ax.set_xlabel("Mean HB (%·min/h)")
        ax.set_ylabel("Difference (%·min/h)")
        ax.legend(loc="upper right", fontsize=8.0, handlelength=1.45, frameon=False)
        ax.grid(axis="both")

    fig.tight_layout(rect=[0, 0, 0.925, 1.0], w_pad=1.6, h_pad=1.6)
    if last_sc is not None:
        cax = fig.add_axes([0.942, 0.14, 0.017, 0.72])
        cbar = fig.colorbar(last_sc, cax=cax)
        cbar.set_label("AHI (events/h)", fontsize=9.5, color=PALETTE["ink"])
        ticks = [0, 10, 20, 30, 40, 50, int(round(ahi_vmax))]
        cbar.set_ticks(ticks)
        cbar.set_ticklabels([str(t) for t in ticks[:-1]] + [f"≥{ticks[-1]}"])
        cbar.ax.tick_params(labelsize=8.2)
    _save_fig(fig, fig_dir, "fig5_bland_altman_agreement", formats)
    return t3


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 statistical tables & 300 DPI publication figures.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--main-dataset", default="ucddb")
    parser.add_argument("--main-split", choices=["all", "dev", "test"], default="all")
    parser.add_argument("--ext-dataset", default=None)
    parser.add_argument("--sim-dataset", default=None)
    parser.add_argument("--sim-split", choices=["all", "dev", "test"], default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    res_dir = Path(cfg["paths"]["results"])
    fig_dir = Path(cfg["paths"]["figures"])
    formats = list(cfg["plotting"]["formats"])

    main_stem = args.main_dataset if args.main_split == "all" else f"{args.main_dataset}_{args.main_split}"
    main_label = args.main_dataset if args.main_split == "all" else f"{args.main_dataset} ({args.main_split})"
    main_spec = (main_label, main_stem)
    ext_spec = (args.ext_dataset, args.ext_dataset) if args.ext_dataset else None

    spec_list = [main_spec] + ([ext_spec] if ext_spec else [])
    raw_root = Path(cfg["paths"]["data_raw"])
    t1 = build_table1(spec_list, res_dir, raw_root)
    print("\n=== Table 1: Cohort Characteristics ===")
    print(t1.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    sim_ds = args.sim_dataset or args.main_dataset
    sim_sp = args.sim_split if args.sim_split is not None else args.main_split
    sim_stem = sim_ds if sim_sp == "all" else f"{sim_ds}_{sim_sp}"
    sim_csv = res_dir / f"simulation_results_{sim_stem}.csv"
    if sim_csv.exists():
        t2 = build_table2_and_fig3(sim_csv, res_dir, fig_dir, formats)
        print(f"\n=== Table 2: Simulation Comparison ({sim_stem}, IEI <= 20s) ===")
        cols2 = [
            "model", "scenario", "method", "cl_abs_rel_err_med_pct",
            "hb_mae", "err_vs_orig_overlap_pct", "p_vs_orig_overlap_holm",
        ]
        print(t2[cols2].to_string(index=False, float_format=lambda x: f"{x:.3g}"))

    t3 = build_table3_and_figs45(main_spec, ext_spec, res_dir, fig_dir, formats)
    print("\n=== Table 3: Real-Cohort Agreement (Wilcoxon, Bland-Altman, ICC(A,1)) ===")
    cols3 = [
        "dataset", "comparison", "n", "median_diff", "wilcoxon_p_holm",
        "rank_biserial_r", "ba_bias", "ba_prop_slope", "ba_prop_p", "icc_a1",
    ]
    print(t3[cols3].to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print(f"\nAll 300 DPI vector figures saved to {fig_dir}/")


if __name__ == "__main__":
    main()
