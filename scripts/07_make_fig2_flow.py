#!/usr/bin/env python3
"""Generate publication-grade Fig 1: STROBE Data Screening & Dual-Track Verification Flow.

Styled to publication-grade visual standards:
  - Liberation Sans (Arial-metric) with TrueType PDF embedding
  - Modern flat cards with colored left accent stripes (no heavy dark borders)
  - Dynamically reads exact counts from data_processed/<dataset>/manifest.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

from osa_hb_attr.config import load_config
from osa_hb_attr.plotting_style import PALETTE, apply_journal_style


def _modern_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    accent: str,
    fc: str = "#FFFFFF",
    title_fs: float = 9.6,
    body_fs: float = 8.6,
) -> None:
    """Draw a clean flat card with a colored left accent bar."""
    # Main card
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor=fc,
            edgecolor="#CBD5E1",
            linewidth=0.95,
            zorder=2,
        )
    )
    # Left accent stripe
    ax.add_patch(
        Rectangle(
            (x - 0.002, y + 0.004),
            0.007,
            h - 0.008,
            facecolor=accent,
            edgecolor="none",
            zorder=3,
        )
    )
    cx = x + w / 2 + 0.003
    if body:
        n_lines = body.count("\n") + 1
        if n_lines >= 5:
            title_y = y + h * 0.855
            body_y = y + h * 0.415
        elif n_lines == 4:
            title_y = y + h * 0.815
            body_y = y + h * 0.390
        elif n_lines == 3:
            title_y = y + h * 0.770
            body_y = y + h * 0.365
        else:
            title_y = y + h * 0.710
            body_y = y + h * 0.340
        ax.text(cx, title_y, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=PALETTE["ink"], zorder=4)
        ax.text(cx, body_y, body, ha="center", va="center", fontsize=body_fs, color="#334155", linespacing=1.36, zorder=4)
    else:
        ax.text(cx, y + h / 2, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=PALETTE["ink"], zorder=4)


def _arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float) -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops={"arrowstyle": "-|>", "color": "#475569", "lw": 1.35, "mutation_scale": 12},
        zorder=5,
    )


def _cohort_counts(proc_root: Path, dataset: str, dev_ratio: float = 0.2, seed: int = 42) -> dict[str, int]:
    p = proc_root / dataset / "manifest.csv"
    if not p.exists():
        return {
            "total": 0, "included": 0, "excl_tst": 0, "excl_art": 0,
            "severe": 0, "n_dev": 0, "n_test": 0, "events_all": 0, "events_test": 0,
        }
    df = pd.read_csv(p)
    inc = df[df["included"] == True].sort_values("subject_id")  # noqa: E712
    excl = df[df["included"] != True]  # noqa: E712
    reasons = excl["exclusion_reason"].fillna("").astype(str)
    rng = np.random.default_rng(seed)
    dev_ids: set[str] = set()
    for _grp, gsub in inc.groupby("ahi_group"):
        g_sids = sorted(gsub["subject_id"].tolist())
        k = max(1, int(round(len(g_sids) * dev_ratio))) if len(g_sids) > 1 else 0
        if k > 0:
            dev_ids.update(rng.choice(g_sids, size=k, replace=False).tolist())
    return {
        "total": len(df),
        "included": len(inc),
        "excl_tst": int(reasons.str.contains("TST").sum()),
        "excl_art": int(reasons.str.contains("artifact").sum()),
        "severe": int((inc["ahi"] >= 30.0).sum()),
        "n_dev": len(dev_ids),
        "n_test": len(inc) - len(dev_ids),
        "events_all": int(inc["n_events_valid"].sum()),
        "events_test": int(inc[~inc["subject_id"].isin(dev_ids)]["n_events_valid"].sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Fig 1 STROBE & Methodology Flowchart.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    proc_root = Path(cfg["paths"]["data_processed"])
    fig_dir = Path(cfg["paths"]["figures"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    c_main = _cohort_counts(
        proc_root, "challenge2018", float(cfg["project"]["dev_split_ratio"]), int(cfg["project"]["random_seed"])
    )
    c_ext = _cohort_counts(proc_root, "ucddb")

    apply_journal_style(base_font=10.0)
    fig, ax = plt.subplots(figsize=(9.6, 5.2), dpi=500)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Clean section titles with bold panel letters
    ax.text(0.02, 0.96, "A", ha="left", va="center", fontweight="bold", fontsize=13.0, color=PALETTE["ink"])
    ax.text(0.052, 0.96, "Clinical Cohort Screening (STROBE)", ha="left", va="center", fontweight="bold", fontsize=10.6, color=PALETTE["ink"])
    ax.text(0.515, 0.96, "B", ha="left", va="center", fontweight="bold", fontsize=13.0, color=PALETTE["ink"])
    ax.text(0.547, 0.96, "Validation Pipeline", ha="left", va="center", fontweight="bold", fontsize=10.6, color=PALETTE["ink"])
    ax.plot([0.492, 0.492], [0.03, 0.93], color="#CBD5E1", ls="--", lw=1.0)

    # --- Left Panel: STROBE Screening ---
    _modern_card(
        ax, 0.022, 0.80, 0.440, 0.11,
        "Main Cohort: PhysioNet Challenge 2018",
        f"Screened N = {c_main['total']} MGH diagnostic PSGs (200 Hz " + r"$\mathrm{SaO}_2$)",
        accent=PALETTE["scheme_a"], fc="#F4F9FD",
    )
    _arrow(ax, 0.242, 0.796, 0.242, 0.728)

    _modern_card(
        ax, 0.022, 0.59, 0.440, 0.13,
        "Standardized Hardware-Agnostic 1 Hz Preprocessing",
        "Per-second median alignment · Hardware-aware staircase filter\nBounds [50, 100]%, sustained >4%/s · AASM sleep-span validity",
        accent="#475569", fc="#F8FAFC",
    )
    _arrow(ax, 0.242, 0.586, 0.242, 0.514)

    _modern_card(
        ax, 0.022, 0.365, 0.440, 0.14,
        f"Included Main Cohort (n = {c_main['included']}; Severe OSA n = {c_main['severe']})",
        f"Excluded (n = {c_main['excl_tst'] + c_main['excl_art']}): TST < 2.0 h ({c_main['excl_tst']}), sleep artifact > 15% ({c_main['excl_art']})\n"
        "AHI-stratified subject-wise 20% / 80% split",
        accent=PALETTE["scheme_b"], fc="#F2FBF7",
    )

    _arrow(ax, 0.130, 0.361, 0.130, 0.285)
    _arrow(ax, 0.354, 0.361, 0.354, 0.285)
    _modern_card(
        ax, 0.022, 0.175, 0.208, 0.102,
        f"20% Dev (n = {c_main['n_dev']})",
        "Hyperparameter & subgroup\nchecks only (isolated)",
        accent=PALETTE["orig_trunc"], fc="#FFFBF0", title_fs=9.0, body_fs=8.1,
    )
    _modern_card(
        ax, 0.254, 0.175, 0.208, 0.102,
        f"80% Held-Out Test (n = {c_main['n_test']})",
        f"Frozen-parameter eval\n({c_main['events_test']:,} valid events)",
        accent=PALETTE["scheme_b"], fc="#F2FBF7", title_fs=8.8, body_fs=8.1,
    )

    _modern_card(
        ax, 0.022, 0.03, 0.440, 0.11,
        "Preliminary External Validation: PhysioNet UCDDB",
        f"Included n = {c_ext['included']} / {c_ext['total']} (8 Hz sample-and-hold " + r"$\mathrm{SpO}_2$" + f", Severe OSA n = {c_ext['severe']})\nFrozen parameters · {c_ext['events_all']:,} valid respiratory events",
        accent=PALETTE["fixed"], fc="#F9F5FC", title_fs=9.2, body_fs=8.2,
    )

    # --- Right Panel: Parallel Dual-Track Validation ---
    _modern_card(
        ax, 0.518, 0.610, 0.230, 0.300,
        "Track 1: Semi-Synthetic GT",
        "Empirical Real-Kernel Synthesis\n"
        "1,209 held-out isolated kernels\n"
        "1,440 nights (IEI 5–60 s, K = 4, 8)\n"
        r"Model 1: Additive ($\gamma$ scaling)" + "\n"
        "Model 2: Soft-Sat tanh (60–70%)\n"
        "528-subject disjoint & stress audit",
        accent=PALETTE["orig_overlap"], fc="#FFF7F2", title_fs=8.9, body_fs=7.55,
    )
    _modern_card(
        ax, 0.766, 0.610, 0.216, 0.300,
        "Track 2: Real Clinical PSGs",
        "Frozen-Parameter Evaluation\n"
        f"Challenge 2018 Test (n = {c_main['n_test']})\n"
        f"External UCDDB (n = {c_ext['included']})\n"
        f"Total: {c_main['n_test'] + c_ext['included']} evaluation PSGs\n"
        f"({c_main['events_test'] + c_ext['events_all']:,} valid scored events)\n"
        "200 Hz & 8 Hz oximetry platforms",
        accent=PALETTE["scheme_b"], fc="#F2FBF7", title_fs=8.9, body_fs=7.55,
    )

    # Parallel arrows from Track 1 & Track 2 converging into Head-to-Head Evaluation
    _arrow(ax, 0.633, 0.606, 0.695, 0.528)
    _arrow(ax, 0.874, 0.606, 0.805, 0.528)

    _modern_card(
        ax, 0.518, 0.350, 0.464, 0.172,
        "Head-to-Head Algorithm Evaluation",
        "Baselines: Fixed [−10, +50] s · Conv. (Overlap & Trunc.) · de Chazal Ref.\n"
        r"Proposed: Scheme A ($\mathrm{HB}_{\mathrm{AdaptSeg}}$) · Scheme B ($\mathrm{HB}_{\mathrm{SoftAttr}}$)" + "\n"
        "Ablations: Static P99 · 100 s-Max Base · Kernel NNLS / Equal-Split",
        accent=PALETTE["scheme_a"], fc="#F4F9FD", title_fs=9.4, body_fs=8.0,
    )
    _arrow(ax, 0.750, 0.346, 0.750, 0.275)

    _modern_card(
        ax, 0.518, 0.030, 0.464, 0.238,
        "Quantitative Accuracy, Agreement & Sensitivity Audit",
        "• Track 1 GT: Cluster |Err|, HB & Event MAE, ERR (%), 10k cluster bootstrap\n"
        "• Track 2 Real: CR ≡ 1.000 & independent Coverage, Bland-Altman, ICC(A,1)\n"
        r"• Baseline Ablation: Rolling $B_{\mathrm{env}}(t)$ vs Static P99 & 100 s-max under drift" + "\n"
        f"• Dev Split (n = {c_main['n_dev']}): " + r"$W_B$, $q$" + " sensitivity + subtype & NREM/REM checks",
        accent="#475569", fc="#F8FAFC", title_fs=9.1, body_fs=7.65,
    )

    fig.tight_layout(pad=0.3)
    for ext in cfg["plotting"]["formats"]:
        dpi = 500 if ext == "png" else 300
        fig.savefig(fig_dir / f"fig2_strobe_and_methodology.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved upgraded Fig 1 STROBE -> {fig_dir / 'fig2_strobe_and_methodology.png'}")


if __name__ == "__main__":
    main()
