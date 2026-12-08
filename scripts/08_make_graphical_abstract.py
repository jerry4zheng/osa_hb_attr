#!/usr/bin/env python3
"""Generate publication-grade Graphical Abstract (English).

Specifications:
  - 2.5:1 widescreen aspect ratio (10.0 x 4.0 in @ 300 DPI = 3000 x 1200 px)
  - Panel 1: Real severe OSA segment (tr04-0227) showing 1x vs 2x overlap + scored apnea bars
  - Panel 2: Parallel architecture from shared B_env(t) into Scheme A and Scheme B
  - Panel 3: Mixed-Night ground-truth error comparison (Model 1 vs Model 2, IEI <= 20 s) + clinical ICC
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

from osa_hb_attr.algorithms.azarbarzin import compute_azarbarzin_suite
from osa_hb_attr.config import load_config
from osa_hb_attr.io.ucddb import load_record_parquet
from osa_hb_attr.plotting_style import PALETTE, apply_journal_style

PROJ_ROOT = Path(__file__).resolve().parents[1]


def _panel_bg(ax: plt.Axes, x: float, y: float, w: float, h: float, fc: str, top_bar: str) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.004,rounding_size=0.018",
            facecolor=fc, edgecolor="#CBD5E1", linewidth=1.0,
            transform=ax.transAxes, zorder=1,
        )
    )
    ax.add_patch(
        Rectangle(
            (x + 0.005, y + h - 0.012), w - 0.010, 0.012,
            facecolor=top_bar, edgecolor="none",
            transform=ax.transAxes, zorder=2,
        )
    )


def render_ga_en(rec, suite: dict, m1_mix: pd.DataFrame, m2_mix: pd.DataFrame, fig_dir: Path) -> Path:
    t0 = 4260
    t1 = min(len(rec.spo2_clean), t0 + 150)
    t_rel = np.arange(t1 - t0, dtype=float)
    spo2 = rec.spo2_clean[t0:t1].astype(float)
    b_env = suite["b_env"][t0:t1].astype(float)

    cov = np.zeros(t1 - t0, dtype=int)
    for lo, hi in suite["HB_Orig_Overlap"].event_windows:
        a, b = max(t0, lo), min(t1, hi)
        if b > a:
            cov[a - t0 : b - t0] += 1

    apply_journal_style(base_font=9.2)
    fig = plt.figure(figsize=(10.0, 4.0), dpi=300, facecolor="#FFFFFF")
    bg = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    bg.set_xlim(0, 1)
    bg.set_ylim(0, 1)
    bg.axis("off")

    _panel_bg(bg, 0.012, 0.03, 0.308, 0.94, fc="#FFFBF8", top_bar=PALETTE["orig_overlap"])
    _panel_bg(bg, 0.346, 0.03, 0.308, 0.94, fc="#F8FBFE", top_bar=PALETTE["scheme_a"])
    _panel_bg(bg, 0.680, 0.03, 0.308, 0.94, fc="#F7FCF9", top_bar=PALETTE["scheme_b"])

    for x0, x1 in [(0.323, 0.343), (0.657, 0.677)]:
        bg.annotate("", xy=(x1, 0.50), xytext=(x0, 0.50),
                    arrowprops={"arrowstyle": "-|>", "color": "#334155", "lw": 2.2, "mutation_scale": 16}, zorder=5)

    bg.text(0.166, 0.915, "1. Coupled HB Distortions", ha="center", va="center", fontsize=11.0, fontweight="bold", color="#9A3412", zorder=4)
    bg.text(0.500, 0.915, "2. Event-Level Attribution", ha="center", va="center", fontsize=11.0, fontweight="bold", color="#075985", zorder=4)
    bg.text(0.834, 0.915, "3. Benchmark & Clinical Results", ha="center", va="center", fontsize=11.0, fontweight="bold", color="#065F46", zorder=4)

    # Column 1: Real Severe OSA Cluster
    ax_w = fig.add_axes([0.062, 0.42, 0.242, 0.37])
    ax_w.set_facecolor("#FFFFFF")
    y_lo = float(np.nanmin(spo2)) - 1.2
    y_hi = float(np.nanmax(b_env)) + 2.6

    lbl_ev = False
    for ev in rec.valid_events:
        if ev.end_sec <= t0 or ev.start_sec >= t1:
            continue
        el, eh = max(0.0, ev.start_sec - t0), min(float(t1 - t0), ev.end_sec - t0)
        if eh > el:
            ax_w.add_patch(Rectangle((el, y_hi - 1.25), eh - el, 0.9, facecolor="#475569", alpha=0.85,
                                     label="Apnea" if not lbl_ev else None))
            lbl_ev = True

    ax_w.fill_between(t_rel, spo2, b_env, where=(cov == 1) & np.isfinite(spo2) & (b_env > spo2),
                      color=PALETTE["sky"], alpha=0.28, label="1× Area")
    ax_w.fill_between(t_rel, spo2, b_env, where=(cov >= 2) & np.isfinite(spo2) & (b_env > spo2),
                      color=PALETTE["orig_overlap"], alpha=0.52, label="2× Overlap")
    ax_w.plot(t_rel, spo2, color=PALETTE["scheme_a"], lw=1.55)
    ax_w.plot(t_rel, b_env, color=PALETTE["scheme_b"], lw=1.15, ls="--")

    ax_w.set_xlim(0, t1 - t0 - 1)
    ax_w.set_ylim(y_lo, y_hi)
    ax_w.set_xlabel("Severe OSA Cluster (s)", fontsize=8.0)
    ax_w.set_ylabel(r"$\mathrm{SpO}_2$ (%)", fontsize=8.0)
    ax_w.tick_params(labelsize=7.5)
    ax_w.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=7.3,
                frameon=False, ncol=3, handlelength=1.05, columnspacing=0.65)

    bg.text(0.166, 0.248, "Opposing Error Cancellation", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#9A3412", zorder=4)
    bg.text(
        0.166, 0.128,
        "Fixed-window vs Scheme A: +76.6% median\nEnsemble window: 38 s (Mild) → 32 s (Severe)\nIndividual deviation: −35.6% to +46.3%",
        ha="center", va="center", fontsize=7.85, linespacing=1.42, color=PALETTE["ink"], zorder=4,
    )

    # Column 2: Parallel Architecture
    bg.add_patch(FancyBboxPatch((0.364, 0.725), 0.272, 0.125, boxstyle="round,pad=0.004,rounding_size=0.015",
                                facecolor="#FFFFFF", edgecolor=PALETTE["scheme_a"], lw=1.15, transform=bg.transAxes, zorder=3))
    bg.text(0.500, 0.812, r"Shared Upper-Envelope $B_{\mathrm{env}}(t)$", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#075985", zorder=4)
    bg.text(0.500, 0.758, "1 Hz median · 240 s 90th-pct · 61 s SG", ha="center", va="center", fontsize=7.8, color="#334155", zorder=4)

    rail_x = 0.366
    bg.plot([rail_x, rail_x], [0.721, 0.210], color="#475569", lw=1.45, transform=bg.transAxes, zorder=4)
    bg.annotate("", xy=(0.391, 0.528), xytext=(rail_x, 0.528),
                arrowprops={"arrowstyle": "-|>", "color": PALETTE["scheme_a"], "lw": 1.45, "mutation_scale": 11}, zorder=5)
    bg.annotate("", xy=(0.391, 0.210), xytext=(rail_x, 0.210),
                arrowprops={"arrowstyle": "-|>", "color": PALETTE["scheme_b"], "lw": 1.45, "mutation_scale": 11}, zorder=5)

    bg.add_patch(FancyBboxPatch((0.392, 0.390), 0.244, 0.275, boxstyle="round,pad=0.004,rounding_size=0.015",
                                facecolor="#EAF4FB", edgecolor=PALETTE["scheme_a"], lw=1.3, transform=bg.transAxes, zorder=3))
    bg.text(0.514, 0.625, r"Scheme A ($\mathrm{HB}_{\mathrm{AdaptSeg}}$)", ha="center", va="center", fontsize=9.3, fontweight="bold", color="#075985", zorder=4)
    bg.text(
        0.514, 0.505,
        "Primary Offline Estimator\nVoronoi + Disjoint Valley-Peak\nZero-Overlap Partition · 2.7 ms/night",
        ha="center", va="center", fontsize=7.8, linespacing=1.44, color=PALETTE["ink"], zorder=4,
    )

    bg.add_patch(FancyBboxPatch((0.392, 0.072), 0.244, 0.275, boxstyle="round,pad=0.004,rounding_size=0.015",
                                facecolor="#E8F8F2", edgecolor=PALETTE["scheme_b"], lw=1.3, transform=bg.transAxes, zorder=3))
    bg.text(0.514, 0.307, r"Scheme B ($\mathrm{HB}_{\mathrm{SoftAttr}}$)", ha="center", va="center", fontsize=9.3, fontweight="bold", color="#065F46", zorder=4)
    bg.text(
        0.514, 0.187,
        "Dense-Cluster Extension\nPhysiology-Informed Soft PoU\n" + r"Exact Cluster Sum · Yields $\hat{\tau}_{\mathrm{circ}}$",
        ha="center", va="center", fontsize=7.8, linespacing=1.44, color=PALETTE["ink"], zorder=4,
    )

    # Column 3: Benchmark Error & Clinical Consistency
    ax_b = fig.add_axes([0.752, 0.43, 0.218, 0.39])
    ax_b.set_facecolor("#FFFFFF")
    labels = ["Conv.\nOverlap", "Conv.\nTrunc.", "Scheme A", "Scheme B"]
    m1_vals = [float(m1_mix.loc[m, "cl_abs_rel_err_med_pct"]) for m in ["HB_Orig_Overlap", "HB_Orig_Trunc", "HB_AdaptSeg", "HB_SoftAttr"]]
    m2_vals = [float(m2_mix.loc[m, "cl_abs_rel_err_med_pct"]) for m in ["HB_Orig_Overlap", "HB_Orig_Trunc", "HB_AdaptSeg", "HB_SoftAttr"]]
    y = np.arange(len(labels))
    h = 0.35
    cols = [PALETTE["orig_overlap"], PALETTE["orig_trunc"], PALETTE["scheme_a"], PALETTE["scheme_b"]]
    tints = ["#FDE8D8", "#FDF1D6", "#DCECF6", "#D9F2E8"]
    b1 = ax_b.barh(y - h / 2, m1_vals, height=h, color=cols, edgecolor="none", alpha=0.94)
    b2 = ax_b.barh(y + h / 2, m2_vals, height=h, color=tints, edgecolor=cols, linewidth=1.25)
    for b in b1:
        w = b.get_width()
        ax_b.text(w + 0.5, b.get_y() + b.get_height() / 2, f"{w:.1f}%", va="center", fontsize=7.9, fontweight="bold", color=PALETTE["ink"])
    for b in b2:
        w = b.get_width()
        ax_b.text(w + 0.5, b.get_y() + b.get_height() / 2, f"{w:.1f}%", va="center", fontsize=7.5, color="#475569")
    ax_b.set_yticks(y)
    ax_b.set_yticklabels(labels, fontsize=8.0, fontweight="bold")
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 27.5)
    ax_b.set_xlabel("Mixed-Night GT Error (IEI ≤ 20 s)", fontsize=7.8)
    ax_b.tick_params(axis="x", labelsize=7.5)
    ax_b.grid(axis="x")
    leg_handles = [
        Patch(facecolor="#475569", edgecolor="none", label="Model 1 (Add.)"),
        Patch(facecolor="#E2E8F0", edgecolor="#475569", linewidth=1.25, label="Model 2 (Sat.)"),
    ]
    ax_b.legend(handles=leg_handles, loc="lower right", fontsize=7.1, handlelength=1.15)

    bg.add_patch(FancyBboxPatch((0.698, 0.072), 0.272, 0.245, boxstyle="round,pad=0.004,rounding_size=0.015",
                                facecolor="#FFFFFF", edgecolor=PALETTE["scheme_b"], lw=1.2, transform=bg.transAxes, zorder=3))
    bg.text(0.834, 0.266, "−78.6% to −92.5% HB MAE", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#065F46", zorder=4)
    bg.text(0.834, 0.190, "−57.4% to −59.3% vs MATLAB Ref.", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#075985", zorder=4)
    bg.text(0.834, 0.116, "1,209 Clinical Kernels · 790 Test + 25 Ext. PSGs", ha="center", va="center", fontsize=7.2, color="#334155", zorder=4)

    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"figGA_graphical_abstract.{ext}", dpi=300)
    plt.close(fig)
    return fig_dir / "figGA_graphical_abstract.png"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate English Graphical Abstract.")
    parser.add_argument("--config", default=str(PROJ_ROOT / "configs/default.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    proc_root = (PROJ_ROOT / cfg["paths"]["data_processed"]).resolve()
    res_dir = (PROJ_ROOT / cfg["paths"]["results"]).resolve()
    fig_dir = (PROJ_ROOT / cfg["paths"]["figures"]).resolve()

    rec = load_record_parquet("tr04-0227", "challenge2018", proc_root)
    suite = compute_azarbarzin_suite(rec, cfg)
    t2 = pd.read_csv(res_dir / "table2_simulation_comparison.csv")
    m1_mix = t2[(t2["model"] == "additive") & (t2["scenario"] == "mixed_night")].set_index("method")
    m2_mix = t2[(t2["model"] == "soft_saturated") & (t2["scenario"] == "mixed_night")].set_index("method")

    en_out = render_ga_en(rec, suite, m1_mix, m2_mix, fig_dir)
    print(f"Saved EN GA -> {en_out} (3000 x 1200 px)")


if __name__ == "__main__":
    main()
