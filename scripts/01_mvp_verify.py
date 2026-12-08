#!/usr/bin/env python3
"""Stage 0 Step 2: 1-day Go/No-Go verification on PhysioNet UCDDB.

1. Extracts standardized 1 Hz Parquet signals + events to local SSD (`data_processed/ucddb/`).
2. Runs Azarbarzin (2019) Overlap vs Truncated vs Fixed + Baseline Depression & Conservation Audit.
3. Evaluates the Stage 0 Go/No-Go decision gate and prints AHI-stratified summary statistics.
4. Generates a publication-grade 300 DPI diagnostic figure of a 5-minute dense event cluster.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from scipy.stats import spearmanr

from osa_hb_attr.algorithms.azarbarzin import compute_azarbarzin_suite
from osa_hb_attr.config import SpO2Record, load_config
from osa_hb_attr.io.ucddb import UCDDB_SUBJECTS, load_ucddb_record, save_record_parquet


def _ahi_group(ahi: float) -> str:
    if not np.isfinite(ahi):
        return "Unknown"
    if ahi < 5.0:
        return "Normal (<5)"
    if ahi < 15.0:
        return "Mild (5-15)"
    if ahi < 30.0:
        return "Moderate (15-30)"
    return "Severe (>=30)"


def _find_densest_5min_segment(record: SpO2Record, span_sec: int = 300) -> tuple[int, int]:
    """Locate a 5-minute sleep segment with maximal clustered valid respiratory events."""
    events = record.valid_events
    if not events:
        return 0, min(span_sec, len(record.spo2_clean))

    ends = np.array([e.end_sec for e in events], dtype=np.float64)
    best_count = -1
    best_start = int(max(0, ends[0] - 30))

    for i, t0 in enumerate(ends):
        win_lo = max(0.0, t0 - 25.0)
        win_hi = win_lo + span_sec
        if win_hi >= len(record.spo2_clean):
            continue
        cnt = int(np.sum((ends >= win_lo + 15) & (ends <= win_hi - 35)))
        # Prefer segments with clean SpO2 and clear desaturation swing
        seg = record.spo2_clean[int(win_lo) : int(win_hi)]
        if np.mean(~np.isfinite(seg)) > 0.02:
            continue
        swing = float(np.nanpercentile(seg, 95) - np.nanpercentile(seg, 5))
        score = cnt * 10.0 + swing
        if score > best_count:
            best_count = score
            best_start = int(win_lo)

    return best_start, min(len(record.spo2_clean), best_start + span_sec)


def _plot_stage0_diagnostic(
    record: SpO2Record,
    suite: dict,
    df_all: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Create 3-panel Stage 0 diagnostic figure:
    (A) 5-min dense cluster showing overlapping search windows & baseline depression
    (B) Subject ensemble-averaged SpO2 aligned to t_end (confirming positive lag)
    (C) Cohort AHI vs Overlap Rate & Overlap-vs-Truncated Relative Diff (%)
    """
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig = plt.figure(figsize=(11.5, 7.6), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0], hspace=0.34, wspace=0.28)
    ax_wave = fig.add_subplot(gs[0, :])
    ax_ens = fig.add_subplot(gs[1, 0])
    ax_scat = fig.add_subplot(gs[1, 1])

    # --- Panel A: 5-minute dense cluster ---
    t_lo, t_hi = _find_densest_5min_segment(record, span_sec=300)
    t_rel = np.arange(t_hi - t_lo)
    spo2_seg = record.spo2_clean[t_lo:t_hi]
    b_env_seg = suite["b_env"][t_lo:t_hi]

    ax_wave.plot(t_rel, spo2_seg, color="#0072B2", lw=1.6, label=r"Cleaned $\mathrm{SpO}_2$ (1 Hz)")
    ax_wave.plot(
        t_rel,
        b_env_seg,
        color="#009E73",
        lw=1.4,
        ls="--",
        label=r"Upper-Envelope Baseline $B_{\mathrm{env}}(t)$",
    )

    w_l = suite["diagnostics"]["w_L"]
    w_r = suite["diagnostics"]["w_R"]
    orig_bases = suite["orig_baselines"]
    res_ov = suite["HB_Orig_Overlap"]

    # Highlight overlapping search windows and double-counted coverage count
    cov = np.zeros(t_hi - t_lo, dtype=int)
    y_min = max(65.0, float(np.nanmin(spo2_seg)) - 3.5)
    y_max = min(102.0, float(np.nanmax(b_env_seg)) + 3.2)

    ev_colors = ["#E69F00", "#CC79A7"]
    labeled_evt = False
    labeled_orig_base = False
    labeled_ov_box = False

    for idx, ev in enumerate(record.valid_events):
        w_lo_abs, w_hi_abs = res_ov.event_windows[idx]
        if w_hi_abs <= t_lo or w_lo_abs >= t_hi:
            continue

        # Respiratory event bar along top
        e_lo = max(0.0, ev.start_sec - t_lo)
        e_hi = min(float(t_hi - t_lo), ev.end_sec - t_lo)
        if e_hi > e_lo:
            ax_wave.add_patch(
                Rectangle(
                    (e_lo, y_max - 1.4),
                    e_hi - e_lo,
                    1.1,
                    facecolor="#333333",
                    alpha=0.75,
                    label="Scored Apnea/Hypopnea" if not labeled_evt else None,
                )
            )
            labeled_evt = True

        # Azarbarzin search window box
        s_lo = max(0, w_lo_abs - t_lo)
        s_hi = min(t_hi - t_lo, w_hi_abs - t_lo)
        cov[s_lo:s_hi] += 1
        col = ev_colors[idx % 2]
        ax_wave.axvspan(
            s_lo,
            s_hi,
            color=col,
            alpha=0.14,
            label="Azarbarzin Search Windows" if not labeled_ov_box else None,
        )
        labeled_ov_box = True

        # Local 100s-max baseline bar
        b_i = orig_bases[idx]
        if np.isfinite(b_i):
            ax_wave.hlines(
                b_i,
                s_lo,
                s_hi,
                colors="#D55E00",
                linestyles=":",
                lw=1.4,
                label=r"Orig 100 s-Max Baseline $B_i^{\mathrm{orig}}$"
                if not labeled_orig_base
                else None,
            )
            labeled_orig_base = True

    # Shade double-counted overlap zones (coverage >= 2)
    double_mask = cov >= 2
    if np.any(double_mask):
        ax_wave.fill_between(
            t_rel,
            spo2_seg,
            b_env_seg,
            where=double_mask & np.isfinite(spo2_seg),
            color="#D55E00",
            alpha=0.28,
            label="Double-Counted Overlap Zone (Window Coverage ≥ 2)",
        )

    d = suite["diagnostics"]
    ax_wave.set_xlim(0, t_hi - t_lo)
    ax_wave.set_ylim(y_min, y_max)
    ax_wave.set_xlabel("Relative Time in 5-Minute Cluster (s)")
    ax_wave.set_ylabel(r"$\mathrm{SpO}_2$ (%)")
    ax_wave.set_title(
        f"(A) Severe OSA Cluster Example ({record.subject_id}, AHI={record.ahi:.1f}/h, "
        f"Window=[{w_l:+d}, {w_r:+d}]s): Overlap Rate={d['overlap_event_ratio_pct']:.1f}%, "
        f"Overlap vs Trunc Diff=+{d['rel_diff_overlap_vs_trunc_pct']:.1f}%",
        fontweight="bold",
        loc="left",
    )
    ax_wave.legend(loc="lower left", ncol=3, frameon=True, fontsize=7.8)

    # --- Panel B: Subject-specific ensemble curve ---
    u_grid = suite["u_grid"]
    ens = suite["ensemble_curve"]
    ax_ens.plot(u_grid, ens, color="#0072B2", lw=1.8, label=r"Ensemble $\bar{S}(u)$")
    ax_ens.axvline(0, color="#333333", ls="--", lw=1.1, label="Event End ($u=0$)")
    ax_ens.axvline(d["u_min_sec"], color="#D55E00", ls="-.", lw=1.2, label=f"Nadir ($u={d['u_min_sec']:+d}$s)")
    ax_ens.axvspan(w_l, w_r, color="#E69F00", alpha=0.18, label=f"Search Window [{w_l:+d}, {w_r:+d}]s")
    ax_ens.set_xlabel("Time Relative to Respiratory Event End (s)")
    ax_ens.set_ylabel(r"Mean $\mathrm{SpO}_2$ (%)")
    ax_ens.set_title("(B) Event-End Ensemble Profile (Positive Lag Check)", fontweight="bold", loc="left")
    ax_ens.legend(loc="lower right", fontsize=7.8, frameon=True)

    # --- Panel C: Cohort AHI vs Overlap Error ---
    valid_df = df_all[df_all["included"]].copy()
    sc = ax_scat.scatter(
        valid_df["ahi"],
        valid_df["rel_diff_overlap_vs_trunc_pct"],
        c=valid_df["overlap_event_ratio_pct"],
        cmap="viridis",
        s=55,
        edgecolors="#222222",
        linewidths=0.6,
        zorder=3,
    )
    cbar = fig.colorbar(sc, ax=ax_scat, pad=0.02)
    cbar.set_label("Overlapping Events (%)", fontsize=8)
    ax_scat.axhline(15.0, color="#D55E00", ls="--", lw=1.1, label="Stage 0 Go Threshold (15%)")
    ax_scat.axvline(30.0, color="#666666", ls=":", lw=1.1, label="Severe OSA (AHI = 30)")
    rho, pval = spearmanr(valid_df["ahi"], valid_df["rel_diff_overlap_vs_trunc_pct"])
    ax_scat.set_xlabel("AHI (events/h)")
    ax_scat.set_ylabel("Overlap vs Truncated Rel. Diff (%)")
    y_top = max(20.0, float(valid_df["rel_diff_overlap_vs_trunc_pct"].max()) * 1.12)
    ax_scat.set_ylim(-1.5, y_top)
    ax_scat.set_title(
        f"(C) UCDDB Cohort (n={len(valid_df)}): Spearman $\\rho$={rho:.2f} (p={pval:.1e})",
        fontweight="bold",
        loc="left",
    )
    ax_scat.legend(loc="upper right", fontsize=7.8, frameon=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"stage0_mvp_overlap_diagnostic.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0 UCDDB Go/No-Go verification.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--subjects", nargs="*", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_root = Path(cfg["paths"]["data_raw"])
    ucddb_raw = raw_root / "ucddb"
    proc_root = Path(cfg["paths"]["data_processed"])
    res_dir = Path(cfg["paths"]["results"])
    fig_dir = Path(cfg["paths"]["figures"])
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    subjects = args.subjects if args.subjects else UCDDB_SUBJECTS
    min_tst = float(cfg["preprocessing"]["min_tst_hours"])
    max_art = float(cfg["preprocessing"]["max_sleep_artifact_ratio"])

    rows: list[dict] = []
    all_raw_tokens: Counter[str] = Counter()
    cached_for_plot: dict[str, tuple[SpO2Record, dict]] = {}

    for sid in subjects:
        rec_file = ucddb_raw / f"{sid}.rec"
        if not rec_file.exists():
            print(f"[SKIP] Missing {rec_file}")
            continue

        record, meta = load_ucddb_record(sid, ucddb_raw, cfg)
        save_record_parquet(record, proc_root)
        all_raw_tokens.update(meta["raw_event_type_counts"])

        sleep_mask = record.is_sleep
        sleep_art_ratio = (
            float(np.mean(record.is_artifact[sleep_mask])) if np.any(sleep_mask) else 1.0
        )

        excl_reasons = []
        if record.tst_hours < min_tst:
            excl_reasons.append(f"TST<{min_tst}h")
        if sleep_art_ratio > max_art:
            excl_reasons.append(f"artifact>{max_art*100:.0f}%")
        included = len(excl_reasons) == 0

        suite = compute_azarbarzin_suite(record, cfg)
        d = suite["diagnostics"]
        row = {
            "subject_id": sid,
            "dataset": "ucddb",
            "recording_hours": round(record.duration_hours, 2),
            "tst_hours": round(record.tst_hours, 2),
            "n_events_total": len(record.events),
            "n_events_valid": len(record.valid_events),
            "ahi": round(record.ahi, 2),
            "ahi_group": _ahi_group(record.ahi),
            "sleep_artifact_ratio_pct": round(sleep_art_ratio * 100.0, 2),
            "included": included,
            "exclusion_reason": ";".join(excl_reasons),
            **d,
        }
        rows.append(row)
        if included and record.ahi >= 30.0:
            cached_for_plot[sid] = (record, suite)

    df = pd.DataFrame(rows)
    df.to_csv(res_dir / "stage0_ucddb_diagnostics.csv", index=False)
    df[
        [
            "subject_id",
            "dataset",
            "recording_hours",
            "tst_hours",
            "n_events_total",
            "n_events_valid",
            "ahi",
            "ahi_group",
            "sleep_artifact_ratio_pct",
            "included",
            "exclusion_reason",
        ]
    ].to_csv(proc_root / "ucddb" / "manifest.csv", index=False)

    print("\n=== Raw Respiratory Event Tokens Observed Across UCDDB ===")
    for tok, cnt in all_raw_tokens.most_common():
        print(f"  {tok:12s}: {cnt}")

    inc = df[df["included"]].copy()
    print(f"\n=== UCDDB Stage 0 Summary (Included: {len(inc)} / {len(df)}) ===")
    cols_show = [
        "subject_id",
        "tst_hours",
        "ahi",
        "w_L",
        "w_R",
        "u_min_sec",
        "overlap_event_ratio_pct",
        "hb_orig_overlap",
        "hb_orig_trunc",
        "rel_diff_overlap_vs_trunc_pct",
        "baseline_depression_mean_pct",
        "conservation_ratio_overlap",
        "conservation_ratio_trunc",
    ]
    print(inc.sort_values("ahi", ascending=False)[cols_show].to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print("\n=== Stratified Medians by AHI Group ===")
    grp = inc.groupby("ahi_group", observed=False)[
        [
            "ahi",
            "overlap_event_ratio_pct",
            "rel_diff_overlap_vs_trunc_pct",
            "baseline_depression_mean_pct",
            "conservation_ratio_overlap",
            "conservation_ratio_trunc",
        ]
    ].agg(["count", "median"])
    print(grp.to_string(float_format=lambda x: f"{x:.2f}"))

    rho_diff, p_diff = spearmanr(inc["ahi"], inc["rel_diff_overlap_vs_trunc_pct"])
    rho_ov, p_ov = spearmanr(inc["ahi"], inc["overlap_event_ratio_pct"])
    severe = inc[inc["ahi"] >= 30.0]

    print("\n=== Stage 0 Quantitative Go / No-Go Decision Gate ===")
    print(f"  Spearman(AHI, Overlap Event Ratio)          : rho = {rho_ov:.3f}, p = {p_ov:.2e}")
    print(f"  Spearman(AHI, Overlap-vs-Trunc Rel Diff %)  : rho = {rho_diff:.3f}, p = {p_diff:.2e}")
    if len(severe) > 0:
        med_ov = float(severe["overlap_event_ratio_pct"].median())
        med_diff = float(severe["rel_diff_overlap_vs_trunc_pct"].median())
        med_cr_ov = float(severe["conservation_ratio_overlap"].median())
        med_bdep = float(severe["baseline_depression_mean_pct"].median())
        print(f"  Severe OSA (n={len(severe)}, AHI>=30):")
        print(f"    Median Overlap Event Ratio                : {med_ov:.1f}%  (Gate > 30%)")
        print(f"    Median Overlap-vs-Trunc Rel Diff          : {med_diff:.1f}%  (Gate > 15%)")
        print(f"    Median Conservation Ratio (Orig Overlap)  : {med_cr_ov:.2f}  (Ideal = 1.00)")
        print(f"    Median Baseline Depression (B_env-B_orig) : {med_bdep:+.2f}%")
        if med_ov > 30.0 and (med_diff > 15.0 or abs(med_cr_ov - 1.0) > 0.15) and rho_diff > 0.5:
            verdict = "GREEN GO -> Immediately proceed to Stage 1!"
        elif med_diff >= 8.0 or abs(med_cr_ov - 1.0) >= 0.10:
            verdict = "YELLOW PIVOT -> Significant bias confirmed; review joint framing."
        else:
            verdict = "RED STOP -> Effect too small (<5%); reconsider topic."
        print(f"  VERDICT: {verdict}")

    # Plot representative severe OSA subject (highest overlap-vs-trunc diff among AHI>=30)
    if cached_for_plot:
        best_sid = max(
            cached_for_plot.keys(),
            key=lambda s: cached_for_plot[s][1]["diagnostics"]["rel_diff_overlap_vs_trunc_pct"],
        )
        rec_best, suite_best = cached_for_plot[best_sid]
        _plot_stage0_diagnostic(rec_best, suite_best, df, fig_dir)
        print(f"\nSaved diagnostic figure for {best_sid} -> {fig_dir / 'stage0_mvp_overlap_diagnostic.png'}")


if __name__ == "__main__":
    main()
