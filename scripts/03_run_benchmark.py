#!/usr/bin/env python3
"""Stage 2/3: Dataset-agnostic cohort benchmark across Azarbarzin baselines, Scheme A, and Scheme B.

Outputs:
  - `results/cohort_benchmark_<dataset>.csv`: per-subject HB estimates, conservation ratios,
    kernel parameters, and execution latency (ms/recording).
  - `figures/fig1_method_comparison_<dataset>.png/.pdf`: 3-panel side-by-side comparison of
    (A) Azarbarzin Overlap/Trunc + 100s-max overshoot, (B) Scheme A (`HB_AdaptSeg`), and
    (C) Scheme B (`HB_SoftAttr` physiological soft attribution) on the densest severe OSA 5-min cluster.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from tqdm import tqdm

from osa_hb_attr.algorithms.adaptive_seg import compute_adaptive_seg_hb
from osa_hb_attr.algorithms.azarbarzin import compute_azarbarzin_suite
from osa_hb_attr.algorithms.soft_attribution import (
    asymmetric_apnea_basis,
    compute_soft_attribution_hb,
)
from osa_hb_attr.config import SpO2Record, load_config
from osa_hb_attr.io.ucddb import load_record_parquet
from osa_hb_attr.plotting_style import PALETTE, apply_journal_style, style_panel_title


def _find_best_cluster_segment(record: SpO2Record, span_sec: int = 300) -> tuple[int, int]:
    events = record.valid_events
    if not events:
        return 0, min(span_sec, len(record.spo2_clean))
    ends = np.array([e.end_sec for e in events], dtype=np.float64)
    best_score = -1.0
    best_start = int(max(0, ends[0] - 25))
    for t0 in ends:
        lo = max(0.0, t0 - 25.0)
        hi = lo + span_sec
        if hi >= len(record.spo2_clean):
            continue
        seg = record.spo2_clean[int(lo) : int(hi)]
        if np.mean(~np.isfinite(seg)) > 0.01:
            continue
        cnt = int(np.sum((ends >= lo + 15) & (ends <= hi - 35)))
        swing = float(np.nanpercentile(seg, 95) - np.nanpercentile(seg, 5))
        score = cnt * 10.0 + swing
        if score > best_score:
            best_score = score
            best_start = int(lo)
    return best_start, min(len(record.spo2_clean), best_start + span_sec)


def _plot_fig1_comparison(
    record: SpO2Record,
    suite: dict,
    res_a,
    res_b,
    cfg: dict,
    out_dir: Path,
) -> None:
    apply_journal_style(base_font=9.5)
    t_lo, t_hi = _find_best_cluster_segment(record, span_sec=300)
    span = t_hi - t_lo
    t_rel = np.arange(span)
    spo2 = record.spo2_clean[t_lo:t_hi].astype(np.float64)
    b_env = suite["b_env"][t_lo:t_hi].astype(np.float64)
    deficit = np.maximum(0.0, b_env - spo2)

    y_min = max(65.0, float(np.nanmin(spo2)) - 2.5)
    y_max = min(102.0, float(np.nanmax(b_env)) + 3.0)

    fig, axes = plt.subplots(3, 1, figsize=(9.0, 7.5), dpi=500, sharex=True)
    ax1, ax2, ax3 = axes

    # --- Panel A: Conventional Ensemble-Window HB ---
    ax1.plot(t_rel, spo2, color=PALETTE["scheme_a"], lw=1.65, label=r"Cleaned $\mathrm{SpO}_2$")
    ax1.plot(t_rel, b_env, color=PALETTE["scheme_b"], lw=1.25, ls="--", label=r"Upper-Envelope $B_{\mathrm{env}}(t)$")
    cov = np.zeros(span, dtype=int)
    orig_bases = suite["orig_baselines"]
    res_ov = suite["HB_Orig_Overlap"]
    lbl_ev = lbl_b = False
    for idx, ev in enumerate(record.valid_events):
        w_lo, w_hi = res_ov.event_windows[idx]
        if w_hi <= t_lo or w_lo >= t_hi:
            continue
        e_lo, e_hi = max(0.0, ev.start_sec - t_lo), min(float(span), ev.end_sec - t_lo)
        if e_hi > e_lo:
            ax1.add_patch(
                Rectangle(
                    (e_lo, y_max - 1.3),
                    e_hi - e_lo,
                    0.95,
                    facecolor="#334155",
                    alpha=0.80,
                    label="Apnea/Hypopnea" if not lbl_ev else None,
                )
            )
            lbl_ev = True
        s_lo, s_hi = max(0, w_lo - t_lo), min(span, w_hi - t_lo)
        cov[s_lo:s_hi] += 1
        ax1.axvspan(s_lo, s_hi, color=[PALETTE["orig_trunc"], PALETTE["fixed"]][idx % 2], alpha=0.11)
        b_i = orig_bases[idx]
        if np.isfinite(b_i) and s_hi > s_lo:
            ax1.plot(
                [s_lo, s_hi], [b_i, b_i],
                color="#B91C1C", ls=(0, (3.2, 1.6)), lw=1.6,
                marker="|", markersize=6.0, markeredgewidth=1.25,
                zorder=6,
                label=r"100 s-Max $B_i^{\mathrm{orig}}$" if not lbl_b else None,
            )
            lbl_b = True
    ax1.fill_between(
        t_rel, spo2, b_env, where=(cov >= 2) & np.isfinite(spo2),
        color=PALETTE["orig_overlap"], alpha=0.30, label="Double-Counted Overlap",
    )
    d = suite["diagnostics"]
    ax1.set_ylim(y_min, y_max)
    ax1.set_ylabel(r"$\mathrm{SpO}_2$ (%)")
    style_panel_title(
        ax1,
        "A",
        f"Conventional Ensemble-Window HB ({record.subject_id}, AHI = {record.ahi:.1f}/h, Window = [{d['w_L']:+d}, {d['w_R']:+d}] s): "
        f"Overlap = {d['hb_orig_overlap']:.1f}, Trunc = {d['hb_orig_trunc']:.1f} %·min/h",
        fontsize=9.6,
    )
    ax1.legend(loc="lower left", ncol=5, fontsize=8.1, handlelength=1.35, columnspacing=0.9)
    ax1.grid(axis="y")

    # --- Panel B: Scheme A (Adaptive Non-Overlapping Valley-Peak Segmentation) ---
    ax2.plot(t_rel, spo2, color=PALETTE["scheme_a"], lw=1.65, label=r"Cleaned $\mathrm{SpO}_2$")
    ax2.plot(t_rel, b_env, color=PALETTE["scheme_b"], lw=1.3, ls="--", label=r"Upper-Envelope $B_{\mathrm{env}}(t)$")
    pal = [PALETTE["sky"], PALETTE["scheme_b"], PALETTE["orig_trunc"], PALETTE["fixed"]]
    lbl_split = False
    for idx, (w_lo, w_hi) in enumerate(res_a.event_windows):
        if w_hi <= t_lo or w_lo >= t_hi:
            continue
        s_lo, s_hi = max(0, w_lo - t_lo), min(span, w_hi - t_lo)
        seg_t = t_rel[s_lo:s_hi]
        ax2.fill_between(
            seg_t, spo2[s_lo:s_hi], b_env[s_lo:s_hi],
            where=np.isfinite(spo2[s_lo:s_hi]) & (b_env[s_lo:s_hi] > spo2[s_lo:s_hi]),
            color=pal[idx % len(pal)], alpha=0.30,
        )
        if 0 < s_hi < span:
            ax2.axvline(
                s_hi, color="#334155", ls="--", lw=0.95, alpha=0.65,
                label="Adaptive Non-Overlapping Split" if not lbl_split else None,
            )
            lbl_split = True
    ax2.set_ylim(y_min, y_max)
    ax2.set_ylabel(r"$\mathrm{SpO}_2$ (%)")
    style_panel_title(
        ax2,
        "B",
        f"Scheme A (HB_AdaptSeg): Disjoint Valley-Peak Partition, "
        f"CR = {res_a.diagnostics['conservation_ratio']:.3f}, "
        f"HB = {res_a.hb_pct_min_per_h:.1f} %·min/h",
        fontsize=9.6,
    )
    ax2.legend(loc="lower left", ncol=3, fontsize=8.1, handlelength=1.4)
    ax2.grid(axis="y")

    # --- Panel C: Scheme B (Physiology-Informed Soft Attribution) ---
    ax3.plot(t_rel, deficit, color=PALETTE["ink"], lw=1.7, label=r"Observed Deficit $D(t)=B_{\mathrm{env}}-\mathrm{SpO}_2$")
    bd = res_b.diagnostics
    loc_ev_indices = [
        idx for idx, ev in enumerate(record.valid_events)
        if not (ev.end_sec < t_lo - 60 or ev.start_sec > t_hi + 20)
    ]
    phi_mat = np.zeros((span, len(loc_ev_indices)), dtype=np.float64)
    for col, idx in enumerate(loc_ev_indices):
        ev = record.valid_events[idx]
        phi_mat[:, col] = asymmetric_apnea_basis(
            span + 120,
            ev.start_sec - (t_lo - 60),
            ev.end_sec - (t_lo - 60),
            bd["tau_circ_sec"],
            bd["p_ramp"],
            bd["tau_rec_sec"],
        )[60 : 60 + span]
    phi_sum = np.sum(phi_mat, axis=1)
    phi_pk = float(np.max(phi_sum)) if phi_sum.size > 0 else 0.0
    act = (phi_sum > 0.01 * phi_pk) if phi_pk > 1e-12 else np.zeros(span, dtype=bool)
    recon = np.where(act, deficit, 0.0)
    lbl_comp = False
    for col, idx in enumerate(loc_ev_indices):
        w_col = np.zeros(span, dtype=np.float64)
        w_col[act] = phi_mat[act, col] / phi_sum[act]
        comp = w_col * deficit
        if np.max(comp) > 0.2:
            ax3.fill_between(
                t_rel, 0.0, comp, color=pal[idx % len(pal)], alpha=0.28,
                label=r"Attributed $w_i(t)D(t)$" if not lbl_comp else None,
            )
            lbl_comp = True
    ax3.plot(t_rel, recon, color=PALETTE["orig_overlap"], lw=1.6, ls="--", label=r"Active Sum $\sum w_i(t)D(t)$")
    ymax_c = max(float(np.max(deficit)), float(np.max(recon)), 6.0)
    ax3.set_xlim(0, span)
    ax3.set_ylim(-0.35, ymax_c * 1.24)
    ax3.set_xlabel("Relative Time in 5-Minute Severe OSA Cluster (s)")
    ax3.set_ylabel("Oxygen Deficit (%)")
    style_panel_title(
        ax3,
        "C",
        rf"Scheme B (HB_SoftAttr, $\hat{{\tau}}_{{\mathrm{{circ}}}}$ = {bd['tau_circ_sec']:.1f} s, "
        rf"$p$ = {bd['p_ramp']:.2f}, $\tau_{{\mathrm{{rec}}}}$ = {bd['tau_rec_sec']:.1f} s): "
        rf"HB = {res_b.hb_pct_min_per_h:.1f} %·min/h",
        fontsize=9.6,
    )
    ax3.legend(loc="upper right", ncol=3, fontsize=8.1, handlelength=1.4)
    ax3.grid(axis="y")

    fig.tight_layout(h_pad=1.2)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        dpi = 500 if ext == "png" else 300
        fig.savefig(out_dir / f"fig1_method_comparison_{record.dataset}.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cohort benchmark for all HB algorithms.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--dataset", default="ucddb")
    parser.add_argument("--split", choices=["all", "dev", "test"], default="all")
    args = parser.parse_args()

    cfg = load_config(args.config)
    proc_root = Path(cfg["paths"]["data_processed"])
    res_dir = Path(cfg["paths"]["results"])
    fig_dir = Path(cfg["paths"]["figures"])
    res_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(proc_root / args.dataset / "manifest.csv")
    inc = manifest[manifest["included"] == True].sort_values("subject_id")
    if args.split != "all":
        rng = np.random.default_rng(int(cfg["project"]["random_seed"]))
        dev_ratio = float(cfg["project"]["dev_split_ratio"])
        dev_ids: set[str] = set()
        for _grp, gsub in inc.groupby("ahi_group"):
            sids = sorted(gsub["subject_id"].tolist())
            k = max(1, int(round(len(sids) * dev_ratio))) if len(sids) > 1 else 0
            if k > 0:
                dev_ids.update(rng.choice(sids, size=k, replace=False).tolist())
        if args.split == "dev":
            inc = inc[inc["subject_id"].isin(dev_ids)]
        else:
            inc = inc[~inc["subject_id"].isin(dev_ids)]
        print(f"Subject-wise stratified split='{args.split}': {len(inc)} subjects selected.")

    rows: list[dict] = []
    best_severe = None

    for sid in tqdm(inc["subject_id"], desc=f"Benchmark ({args.dataset})"):
        rec = load_record_parquet(sid, args.dataset, proc_root)

        t0 = time.perf_counter()
        suite = compute_azarbarzin_suite(rec, cfg)
        t_azar_ms = (time.perf_counter() - t0) * 1000.0
        b_env = suite["b_env"]

        t0 = time.perf_counter()
        res_a = compute_adaptive_seg_hb(rec, cfg, b_env=b_env, use_orig_baseline=False)
        t_a_ms = (time.perf_counter() - t0) * 1000.0

        res_a_orig = compute_adaptive_seg_hb(rec, cfg, b_env=b_env, use_orig_baseline=True)

        t0 = time.perf_counter()
        res_b = compute_soft_attribution_hb(rec, cfg, b_env=b_env, rule="soft")
        t_b_ms = (time.perf_counter() - t0) * 1000.0
        d = suite["diagnostics"]

        rows.append(
            {
                "subject_id": sid,
                "dataset": args.dataset,
                "tst_hours": round(rec.tst_hours, 2),
                "ahi": round(rec.ahi, 2),
                "n_events_valid": len(rec.valid_events),
                "hb_fixed": d["hb_fixed"],
                "hb_orig_overlap": d["hb_orig_overlap"],
                "hb_orig_trunc": d["hb_orig_trunc"],
                "hb_adaptseg_origbase": res_a_orig.hb_pct_min_per_h,
                "hb_adaptseg": res_a.hb_pct_min_per_h,
                "hb_softattr": res_b.hb_pct_min_per_h,
                "w_L": d["w_L"],
                "w_R": d["w_R"],
                "overlap_event_ratio_pct": d["overlap_event_ratio_pct"],
                "cr_orig_overlap": d["conservation_ratio_overlap"],
                "cr_adaptseg": res_a.diagnostics.get("conservation_ratio", np.nan),
                "cr_softattr": res_b.diagnostics.get("conservation_ratio", np.nan),
                "adaptseg_med_win_sec": res_a.diagnostics.get("median_window_width_sec", np.nan),
                "softattr_tau_circ": res_b.diagnostics.get("tau_circ_sec", np.nan),
                "softattr_p_ramp": res_b.diagnostics.get("p_ramp", np.nan),
                "softattr_tau_rec": res_b.diagnostics.get("tau_rec_sec", np.nan),
                "time_azar_ms": t_azar_ms,
                "time_adaptseg_ms": t_a_ms,
                "time_softattr_ms": t_b_ms,
            }
        )

        if rec.ahi >= 30.0:
            if best_severe is None or rec.ahi > best_severe[0].ahi:
                best_severe = (rec, suite, res_a, res_b)

    df = pd.DataFrame(rows).sort_values("ahi", ascending=False)
    suffix = "" if args.split == "all" else f"_{args.split}"
    out_csv = res_dir / f"cohort_benchmark_{args.dataset}{suffix}.csv"
    df.to_csv(out_csv, index=False)

    print(f"\n=== Cohort Benchmark Summary ({args.dataset}, n={len(df)}) ===")
    cols = [
        "subject_id", "ahi", "hb_fixed", "hb_orig_overlap", "hb_orig_trunc",
        "hb_adaptseg", "hb_softattr", "cr_adaptseg", "cr_softattr",
    ]
    print(df[cols].head(12).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(
        f"\nMedian runtime per night: Azarbarzin={df['time_azar_ms'].median():.1f} ms | "
        f"Scheme A={df['time_adaptseg_ms'].median():.1f} ms | Scheme B (SoftAttr)={df['time_softattr_ms'].median():.1f} ms"
    )
    print(
        f"Scheme A vs Scheme B correlation (Pearson): "
        f"r={df['hb_adaptseg'].corr(df['hb_softattr']):.4f}"
    )

    if best_severe is not None:
        _plot_fig1_comparison(best_severe[0], best_severe[1], best_severe[2], best_severe[3], cfg, fig_dir)
        print(f"Saved Fig 1 comparison -> {fig_dir / f'fig1_method_comparison_{args.dataset}.png'}")


if __name__ == "__main__":
    main()
