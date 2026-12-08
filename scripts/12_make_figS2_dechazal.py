#!/usr/bin/env python3
"""Generate publication-grade 3-panel Supplementary Figure S2 (English)
comparing the unmodified third-party MATLAB reference implementation (de Chazal et al.,
GitHub v1.1 executed via GNU Octave) against Scheme A (HB_AdaptSeg), Scheme B
(HB_SoftAttr), and internal conventional variants.

Reads saved reproducible CSV outputs configured via configs/default.yaml:
  - <results>/dechazal_reference_real_cohorts.csv
  - <results>/dechazal_reference_disjoint_sim.csv

Outputs:
  - <figures>/figS2_dechazal_reference.{png,pdf,svg}  (500 DPI PNG + 300 DPI vector)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1 import make_axes_locatable

from osa_hb_attr.config import load_config
from osa_hb_attr.evaluation.metrics import bland_altman_stats, icc_absolute_agreement
from osa_hb_attr.plotting_style import PALETTE, apply_journal_style, style_panel_title

PROJ_ROOT = Path(__file__).resolve().parents[1]
DECHAZAL_COLOR = "#B91C1C"


def _fmt_signed(val: float, decimals: int = 2) -> str:
    return f"{val:+.{decimals}f}".replace("-", "−")


def _fmt_p(p_val: float) -> str:
    if p_val >= 0.01:
        return f"p = {p_val:.2f}"
    if p_val >= 0.001:
        return f"p = {p_val:.3f}"
    mant, exp = f"{p_val:.1e}".split("e")
    return rf"$p = {mant} \times 10^{{{int(exp)}}}$"


def build_fig_s2(tables_dir: Path, fig_dir: Path) -> None:
    apply_journal_style(base_font=9.6)

    df_real = pd.read_csv(tables_dir / "dechazal_reference_real_cohorts.csv")
    df_sim = pd.read_csv(tables_dir / "dechazal_reference_disjoint_sim.csv")

    c2018 = df_real[
        (df_real["cohort"] == "challenge2018_test")
        & (~df_real["octave_error"].astype(bool))
        & df_real["hb_dechazal_ref"].notna()
    ].copy()

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.6, 4.15), dpi=500)

    # Panel A: Bland-Altman — de Chazal Reference minus Scheme A (Challenge 2018, n = 784/790)
    x = c2018["hb_dechazal_ref"].to_numpy(dtype=np.float64)
    y = c2018["hb_adaptseg"].to_numpy(dtype=np.float64)
    mean_xy = 0.5 * (x + y)
    diff_xy = x - y
    ba = bland_altman_stats(x, y)
    icc_a_dc = icc_absolute_agreement(x, y)["icc"]
    icc_tr_dc = icc_absolute_agreement(
        c2018["hb_orig_trunc"].to_numpy(dtype=np.float64), x
    )["icc"]

    ahi_vals = c2018["ahi"].to_numpy(dtype=np.float64)
    ahi_vmax = max(60.0, float(np.nanpercentile(ahi_vals, 98)))

    sc = ax1.scatter(
        mean_xy, diff_xy, c=ahi_vals, cmap="viridis", vmin=0.0, vmax=ahi_vmax,
        s=20, alpha=0.66, edgecolors="#FFFFFF", lw=0.30, zorder=3,
    )
    ax1.axhline(ba["bias"], color=PALETTE["scheme_a"], lw=1.45,
                label=f"Bias = {_fmt_signed(ba['bias'], 2)}", zorder=4)
    ax1.axhline(ba["loa_high"], color=DECHAZAL_COLOR, ls="--", lw=1.15,
                label=f"+1.96 SD = {_fmt_signed(ba['loa_high'], 2)}", zorder=4)
    ax1.axhline(ba["loa_low"], color=DECHAZAL_COLOR, ls="--", lw=1.15,
                label=f"−1.96 SD = {_fmt_signed(ba['loa_low'], 2)}", zorder=4)
    xg = np.linspace(float(np.min(mean_xy)), float(np.max(mean_xy)), 60)
    p_str = _fmt_p(float(ba["prop_p_value"]))
    ax1.plot(
        xg, ba["prop_intercept"] + ba["prop_slope"] * xg, color=PALETTE["ink"], ls=":", lw=1.30,
        label=f"Slope = {_fmt_signed(ba['prop_slope'], 3)} ({p_str})", zorder=4,
    )

    # Reserve clean lower-right headroom below -1.96 SD so frameless legend sits completely clear
    y_lo_raw = min(float(np.min(diff_xy)), float(ba["loa_low"]))
    y_hi_raw = max(float(np.max(diff_xy)), float(ba["loa_high"]))
    right_mask = mean_xy >= 0.35 * float(np.max(mean_xy))
    y_right_lo = min(
        float(ba["loa_low"]),
        float(np.min(diff_xy[right_mask])) if np.any(right_mask) else float(ba["loa_low"]),
    )
    base_span = max(y_hi_raw - y_lo_raw, 20.0)
    y_top = y_hi_raw + 0.10 * base_span
    y_bottom = min(y_lo_raw - 0.10 * base_span, y_right_lo - 0.56 * (y_top - y_right_lo))
    ax1.set_ylim(y_bottom, y_top)

    ax1.text(
        0.03, 0.96, f"ICC(A,1) = {icc_a_dc:.3f}", transform=ax1.transAxes,
        ha="left", va="top", fontsize=8.2, fontweight="bold", color="#334155",
        bbox={"boxstyle": "round,pad=0.26", "fc": "#F4F9FD", "ec": PALETTE["scheme_a"], "lw": 0.85},
        zorder=5,
    )
    ax1.set_xlabel("Mean HB (%·min/h)")
    ax1.set_ylabel("Diff.: de Chazal − Scheme A (%·min/h)")
    style_panel_title(ax1, "A", f"Bland–Altman Agreement (n = {len(c2018)}/790)", fontsize=9.5)
    ax1.legend(loc="lower right", fontsize=7.5, handlelength=1.4, frameon=False)
    ax1.grid(axis="both")

    divider = make_axes_locatable(ax1)
    cax = divider.append_axes("right", size="4.5%", pad=0.07)
    cbar = fig.colorbar(sc, cax=cax)
    cbar.set_label("AHI (events/h)", fontsize=8.4, color=PALETTE["ink"])
    cbar.ax.tick_params(labelsize=7.6)

    # Panel B: Severe OSA (n = 111) Individual Relative Deviation vs Scheme A
    sev = c2018[(c2018["ahi"] >= 30.0) & (c2018["hb_adaptseg"] > 1e-6)].copy()
    rel_methods = [
        ("Conv.\n(Overlap)", (sev["hb_orig_overlap"] - sev["hb_adaptseg"]) / sev["hb_adaptseg"] * 100.0, PALETTE["orig_overlap"]),
        ("Conv.\n(Trunc.)", (sev["hb_orig_trunc"] - sev["hb_adaptseg"]) / sev["hb_adaptseg"] * 100.0, PALETTE["orig_trunc"]),
        ("de Chazal\nRef.", (sev["hb_dechazal_ref"] - sev["hb_adaptseg"]) / sev["hb_adaptseg"] * 100.0, DECHAZAL_COLOR),
        ("Scheme B\n(SoftAttr)", (sev["hb_softattr"] - sev["hb_adaptseg"]) / sev["hb_adaptseg"] * 100.0, PALETTE["scheme_b"]),
    ]

    all_vals = np.concatenate([m[1].to_numpy(dtype=float) for m in rel_methods])
    y2_min = min(-40.0, float(np.floor(np.min(all_vals) / 5.0) * 5.0 - 6.0))
    y2_max = float(np.ceil(np.max(all_vals) / 5.0) * 5.0 + 26.0)

    rng = np.random.default_rng(42)
    ax2.axhline(0.0, color=PALETTE["ink"], ls="--", lw=1.0, zorder=1)
    ax2.axhspan(y2_min, 0.0, color="#FEE2E2", alpha=0.28, zorder=0)

    for pos, (_lbl, vals, col) in enumerate(rel_methods, start=1):
        arr = vals.to_numpy(dtype=float)
        jitter = rng.normal(0.0, 0.08, size=len(arr))
        ax2.scatter(pos + jitter, arr, s=11, color=col, alpha=0.34, edgecolors="none", zorder=2)
        ax2.boxplot(
            [arr], positions=[pos], widths=0.44, patch_artist=True, showfliers=False, zorder=3,
            boxprops={"facecolor": col, "alpha": 0.72, "edgecolor": PALETTE["ink"], "lw": 0.9},
            medianprops={"color": PALETTE["ink"], "lw": 1.6},
            whiskerprops={"color": PALETTE["ink"], "lw": 0.9},
            capprops={"color": PALETTE["ink"], "lw": 0.9},
        )

    dc_arr = rel_methods[2][1].to_numpy(dtype=float)
    badge_txt = (
        f"de Chazal: {_fmt_signed(float(np.median(dc_arr)), 1)}% med "
        f"[{_fmt_signed(float(np.min(dc_arr)), 1)}%, {_fmt_signed(float(np.max(dc_arr)), 1)}%] "
        f"({100.0 * float(np.mean(dc_arr < 0.0)):.1f}% < 0)\n"
        f"de Chazal vs Conv. (Trunc.): ICC(A,1) = {icc_tr_dc:.3f}"
    )
    ax2.text(
        0.50, 0.96, badge_txt, transform=ax2.transAxes, ha="center", va="top",
        fontsize=7.5, fontweight="bold", color="#7F1D1D",
        bbox={"boxstyle": "round,pad=0.28", "fc": "#FEF2F2", "ec": DECHAZAL_COLOR, "lw": 0.85},
        zorder=5,
    )
    ax2.set_xticks([1, 2, 3, 4])
    ax2.set_xticklabels([m[0] for m in rel_methods], fontsize=8.3)
    ax2.set_ylim(y2_min, y2_max)
    ax2.set_ylabel("Relative HB Deviation vs Scheme A (%)")
    style_panel_title(ax2, "B", f"Severe OSA Deviation (n = {len(sev)})", fontsize=9.6)
    ax2.grid(axis="y")

    # Panel C: Subject-Disjoint Ground-Truth Error (K = 8, n = 66)
    ieis = [5, 10, 15, 20, 30, 60]
    x_idx = np.arange(len(ieis))
    scopes = [f"IEI={v}s" for v in ieis]

    ax3.axvspan(-0.35, 3.35, color="#EFF6FF", alpha=0.75, zorder=0)
    ax3.text(
        1.5, 0.965, "Dense Clusters (IEI ≤ 20 s)\nMAE reduced 57.4%–59.3% vs de Chazal",
        transform=ax3.get_xaxis_transform(), ha="center", va="top",
        fontsize=7.1, fontweight="bold", color="#1E3A8A", zorder=2,
    )

    method_specs = [
        ("HB_DeChazal_Ref", DECHAZAL_COLOR, "o"),
        ("HB_AdaptSeg", PALETTE["scheme_a"], "^"),
        ("HB_SoftAttr", PALETTE["scheme_b"], "D"),
    ]
    for method_key, col, marker in method_specs:
        for model_key, ls, mfc, lw in [("additive", "-", col, 1.8), ("soft_saturated", "--", "#FFFFFF", 1.5)]:
            sub = df_sim[(df_sim["model"] == model_key) & (df_sim["method"] == method_key)].set_index("scope")
            ys = [float(sub.loc[s, "rel_abs_med_pct"]) for s in scopes]
            ax3.plot(
                x_idx, ys, color=col, ls=ls, lw=lw, marker=marker, markersize=5.4,
                markerfacecolor=mfc, markeredgecolor=col, markeredgewidth=1.2,
                zorder=4 if model_key == "additive" else 3,
            )

    dc_m2_60 = float(
        df_sim[(df_sim["model"] == "soft_saturated") & (df_sim["method"] == "HB_DeChazal_Ref") & (df_sim["scope"] == "IEI=60s")]["rel_abs_med_pct"].iloc[0]
    )
    ax3.annotate(
        "100 s-max\novershoot", xy=(5.0, dc_m2_60), xytext=(4.22, 25.5),
        fontsize=7.5, fontweight="bold", color="#7F1D1D", ha="center", va="bottom",
        arrowprops={"arrowstyle": "->", "color": DECHAZAL_COLOR, "lw": 0.95}, zorder=5,
    )

    legend_handles = [
        Line2D([0], [0], color=DECHAZAL_COLOR, lw=1.8, marker="o", ms=5.0, label="de Chazal Ref."),
        Line2D([0], [0], color=PALETTE["scheme_a"], lw=1.8, marker="^", ms=5.0, label="Scheme A (AdaptSeg)"),
        Line2D([0], [0], color=PALETTE["scheme_b"], lw=1.8, marker="D", ms=4.8, label="Scheme B (SoftAttr)"),
        Line2D([0], [0], color=PALETTE["ink"], lw=1.6, ls="-", label="Solid: Model 1 (Additive)"),
        Line2D([0], [0], color=PALETTE["ink"], lw=1.5, ls="--", label="Dashed: Model 2 (Soft-Sat.)"),
    ]
    ax3.legend(
        handles=legend_handles, loc="upper left", bbox_to_anchor=(0.01, 0.84),
        fontsize=7.2, handlelength=1.6, frameon=True, facecolor="#FFFFFF",
        framealpha=0.88, edgecolor="none", labelspacing=0.28,
    )
    ax3.set_xticks(x_idx)
    ax3.set_xticklabels([str(v) for v in ieis], fontsize=8.6)
    ax3.set_xlim(-0.35, 5.35)
    ax3.set_ylim(0.0, 34.0)
    ax3.set_xlabel("Inter-Event Interval, IEI (s)")
    ax3.set_ylabel("Median |Relative Error| (%)")
    style_panel_title(ax3, "C", "Disjoint Ground-Truth Error (K = 8, n = 66)", fontsize=9.6)
    ax3.grid(axis="y")

    fig.tight_layout(w_pad=2.1)
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(fig_dir / f"figS2_dechazal_reference.{ext}", dpi=500 if ext == "png" else 300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Supplementary Figure S2 -> {fig_dir / 'figS2_dechazal_reference.png'} (+ PDF/SVG)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Supplementary Figure S2 (de Chazal reference comparison).")
    parser.add_argument("--config", default=str(PROJ_ROOT / "configs/default.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    tables_dir = (PROJ_ROOT / cfg["paths"]["results"]).resolve()
    fig_dir = (PROJ_ROOT / cfg["paths"]["figures"]).resolve()
    build_fig_s2(tables_dir, fig_dir)


if __name__ == "__main__":
    main()
