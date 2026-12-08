#!/usr/bin/env python3
"""Stage 3 Supplement: Sensitivity & Subgroup Analysis (Event Subtype, Sleep Stage, Hyperparameters).

Evaluates:
  1. Event Subtype Stratification: OA vs CA vs HYP per-event attribution stability;
  2. Sleep Stage Stratification: NREM (N1/N2/N3) vs REM (R) hypoxic burden & truncation loss;
  3. Hyperparameter Sensitivity (calibrated strictly on dev split for Challenge 2018):
     - Baseline rolling window W_B in {120, 180, 240, 300}s
     - Baseline rolling percentile q in {85%, 90%, 95%}
Outputs CSV tables + 300 DPI Supplement Figure `figS1_sensitivity_analysis.{pdf,svg,png}`.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from osa_hb_attr.algorithms.adaptive_seg import compute_adaptive_seg_hb
from osa_hb_attr.algorithms.azarbarzin import compute_azarbarzin_suite
from osa_hb_attr.algorithms.soft_attribution import compute_soft_attribution_hb
from osa_hb_attr.config import load_config
from osa_hb_attr.io.ucddb import load_record_parquet
from osa_hb_attr.plotting_style import PALETTE, apply_journal_style, pretty_dataset_name, style_panel_title
from osa_hb_attr.preprocessing.spo2_clean import compute_upper_envelope_baseline


def _load_records(
    dataset: str, proc_root: Path, res_dir: Path, dev_only: bool, dev_ratio: float, seed: int
) -> list:
    mf = pd.read_csv(proc_root / dataset / "manifest.csv")
    inc = mf[mf["included"] == True].sort_values("subject_id")  # noqa: E712
    if dev_only and len(inc) >= 20:
        # Exact same AHI-stratified subject-wise split as 03_run_benchmark.py & 04_run_simulation.py
        rng = np.random.default_rng(seed)
        dev_ids: set[str] = set()
        for _grp, gsub in inc.groupby("ahi_group"):
            g_sids = sorted(gsub["subject_id"].tolist())
            k = max(1, int(round(len(g_sids) * dev_ratio))) if len(g_sids) > 1 else 0
            if k > 0:
                dev_ids.update(rng.choice(g_sids, size=k, replace=False).tolist())
        sids = sorted(dev_ids)
        test_csv = res_dir / f"cohort_benchmark_{dataset}_test.csv"
        if test_csv.exists():
            test_ids = set(pd.read_csv(test_csv)["subject_id"].tolist())
            overlap = dev_ids & test_ids
            assert len(overlap) == 0, f"DATA LEAKAGE: {len(overlap)} dev IDs overlap test split!"
    else:
        sids = inc["subject_id"].tolist()
    return [load_record_parquet(sid, dataset, proc_root) for sid in sids]


def main() -> None:
    parser = argparse.ArgumentParser(description="Sensitivity and subgroup analysis (Fig S1).")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--dataset", default="ucddb")
    parser.add_argument("--dev-only", action="store_true", help="Restrict hyperparameter sweep to 20% dev split.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    proc_root = Path(cfg["paths"]["data_processed"])
    res_dir = Path(cfg["paths"]["results"])
    fig_dir = Path(cfg["paths"]["figures"])
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    records = _load_records(
        args.dataset, proc_root, res_dir, args.dev_only, float(cfg["project"]["dev_split_ratio"]), int(cfg["project"]["random_seed"])
    )
    print(f"Running sensitivity analysis on {len(records)} records from '{args.dataset}' (dev_only={args.dev_only})...")

    # --- 1. Event Subtype & Sleep Stage Stratification ---
    sub_rows = []
    for rec in records:
        suite = compute_azarbarzin_suite(rec, cfg)
        res_a = compute_adaptive_seg_hb(rec, cfg, b_env=suite["b_env"])
        res_b = compute_soft_attribution_hb(rec, cfg, b_env=suite["b_env"])
        ov_areas = suite["HB_Orig_Overlap"].event_areas_pct_sec
        tr_areas = suite["HB_Orig_Trunc"].event_areas_pct_sec
        a_areas = res_a.event_areas_pct_sec
        b_areas = res_b.event_areas_pct_sec

        for idx, ev in enumerate(rec.valid_events):
            sub_rows.append(
                {
                    "subject_id": rec.subject_id,
                    "event_type": ev.event_type,
                    "stage_grp": "REM" if ev.sleep_stage_at_end == 4 else "NREM",
                    "area_orig_ov": ov_areas[idx],
                    "area_orig_tr": tr_areas[idx],
                    "area_adaptseg": a_areas[idx],
                    "area_softattr": b_areas[idx],
                }
            )

    df_ev = pd.DataFrame(sub_rows)
    subtype_summary = (
        df_ev.groupby("event_type")[["area_orig_ov", "area_orig_tr", "area_adaptseg", "area_softattr"]]
        .agg(["count", "median"])
    )
    stage_summary = (
        df_ev.groupby("stage_grp")[["area_orig_ov", "area_orig_tr", "area_adaptseg", "area_softattr"]]
        .agg(["count", "median"])
    )
    df_ev.groupby("event_type")[["area_orig_ov", "area_orig_tr", "area_adaptseg", "area_softattr"]].median().to_csv(
        res_dir / f"sensitivity_subtype_{args.dataset}.csv"
    )
    df_ev.groupby("stage_grp")[["area_orig_ov", "area_orig_tr", "area_adaptseg", "area_softattr"]].median().to_csv(
        res_dir / f"sensitivity_stage_{args.dataset}.csv"
    )

    print("\n=== Event Subtype Median Per-Event Area (%*s) ===")
    print(subtype_summary.to_string(float_format=lambda x: f"{x:.1f}"))
    print("\n=== Sleep Stage (NREM vs REM) Median Per-Event Area (%*s) ===")
    print(stage_summary.to_string(float_format=lambda x: f"{x:.1f}"))

    # --- 2. Hyperparameter Sensitivity Sweep (W_B and percentile q; HB_SoftAttr has no ridge_lambda) ---
    wb_grid = [120, 180, 240, 300]
    q_grid = [85.0, 90.0, 95.0]

    ref_a = np.array([compute_adaptive_seg_hb(r, cfg).hb_pct_min_per_h for r in records])
    ref_b = np.array([compute_soft_attribution_hb(r, cfg).hb_pct_min_per_h for r in records])

    wb_rows = []
    for wb in wb_grid:
        c2 = copy.deepcopy(cfg)
        c2["baseline_envelope"]["rolling_window_sec"] = wb
        vals_a = []
        vals_b = []
        for r in records:
            b_env = compute_upper_envelope_baseline(r.spo2_clean, r.is_sleep, r.valid_events, c2)
            vals_a.append(compute_adaptive_seg_hb(r, c2, b_env=b_env).hb_pct_min_per_h)
            vals_b.append(compute_soft_attribution_hb(r, c2, b_env=b_env).hb_pct_min_per_h)
        va, vb = np.array(vals_a), np.array(vals_b)
        mask = ref_a > 1.0
        wb_rows.append(
            {
                "W_B_sec": wb,
                "adaptseg_med_pct_change_vs_ref": float(np.median((va[mask] - ref_a[mask]) / ref_a[mask] * 100.0)),
                "adaptseg_pearson_r": float(np.corrcoef(va, ref_a)[0, 1]),
                "softattr_med_pct_change_vs_ref": float(np.median((vb[mask] - ref_b[mask]) / ref_b[mask] * 100.0)),
                "softattr_pearson_r": float(np.corrcoef(vb, ref_b)[0, 1]),
            }
        )
    df_wb = pd.DataFrame(wb_rows)
    df_wb.to_csv(res_dir / f"sensitivity_wb_{args.dataset}.csv", index=False)

    q_rows = []
    for q_val in q_grid:
        c2 = copy.deepcopy(cfg)
        c2["baseline_envelope"]["percentile"] = q_val
        vals_a = []
        vals_b = []
        for r in records:
            b_env = compute_upper_envelope_baseline(r.spo2_clean, r.is_sleep, r.valid_events, c2)
            vals_a.append(compute_adaptive_seg_hb(r, c2, b_env=b_env).hb_pct_min_per_h)
            vals_b.append(compute_soft_attribution_hb(r, c2, b_env=b_env).hb_pct_min_per_h)
        va, vb = np.array(vals_a), np.array(vals_b)
        mask_a = ref_a > 1.0
        mask_b = ref_b > 1.0
        pct_a = (va[mask_a] - ref_a[mask_a]) / ref_a[mask_a] * 100.0
        pct_b = (vb[mask_b] - ref_b[mask_b]) / ref_b[mask_b] * 100.0
        q_rows.append(
            {
                "percentile_q": q_val,
                "n": len(records),
                "adaptseg_med_pct_change_vs_90": float(np.median(pct_a)),
                "adaptseg_iqr_pct_change": float(np.percentile(pct_a, 75) - np.percentile(pct_a, 25)),
                "adaptseg_pearson_r": float(np.corrcoef(va, ref_a)[0, 1]),
                "softattr_med_pct_change_vs_90": float(np.median(pct_b)),
                "softattr_iqr_pct_change": float(np.percentile(pct_b, 75) - np.percentile(pct_b, 25)),
                "softattr_pearson_r": float(np.corrcoef(vb, ref_b)[0, 1]),
            }
        )
    df_q = pd.DataFrame(q_rows)
    df_q.to_csv(res_dir / f"sensitivity_percentile_{args.dataset}.csv", index=False)

    print("\n=== Baseline Window W_B Sensitivity ===")
    print(df_wb.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n=== Baseline Percentile q Sensitivity ===")
    print(df_q.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # --- Plot Fig S1 (publication style) ---
    apply_journal_style(base_font=10.0)
    ds_pretty = pretty_dataset_name(args.dataset)
    split_note = f"Dev, n = {len(records)}" if args.dev_only else f"n = {len(records)}"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.7), dpi=500)
    sub_med = df_ev.groupby("event_type")[["area_orig_ov", "area_adaptseg", "area_softattr"]].median()
    x = np.arange(len(sub_med))
    w = 0.25
    ax1.bar(x - w, sub_med["area_orig_ov"], width=w, color=PALETTE["orig_overlap"], alpha=0.85, label="Conventional (Overlap)")
    ax1.bar(x, sub_med["area_adaptseg"], width=w, color=PALETTE["scheme_a"], alpha=0.90, label="Scheme A (HB_AdaptSeg)")
    ax1.bar(x + w, sub_med["area_softattr"], width=w, color=PALETTE["scheme_b"], alpha=0.90, label="Scheme B (HB_SoftAttr)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(sub_med.index.tolist(), fontweight="bold")
    ax1.set_ylabel("Median Per-Event Area (%·s)")
    style_panel_title(ax1, "A", f"Event Subtype Attribution ({ds_pretty}, {split_note})", fontsize=9.8)
    ax1.legend(fontsize=8.4)
    ax1.grid(axis="y")

    ax2.plot(df_wb["W_B_sec"], df_wb["adaptseg_med_pct_change_vs_ref"], "o-", color=PALETTE["scheme_a"], lw=2.0, ms=6.0, label="Scheme A (% shift vs 240 s)")
    ax2.plot(df_wb["W_B_sec"], df_wb["softattr_med_pct_change_vs_ref"], "s--", color=PALETTE["scheme_b"], lw=2.0, ms=6.0, label="Scheme B (% shift vs 240 s)")
    ax2.axhline(0.0, color="#64748B", ls=":", lw=1.1)
    ax2.set_xlabel("Upper-Envelope Window $W_B$ (s)")
    ax2.set_ylabel(f"Median HB Shift vs Default {int(cfg['baseline_envelope']['rolling_window_sec'])} s (%)")
    style_panel_title(ax2, "B", f"Baseline Window Sensitivity ({ds_pretty})", fontsize=9.8)
    ax2.legend(fontsize=8.4)
    ax2.grid(axis="both")

    fig.tight_layout(w_pad=1.6)
    for ext in cfg["plotting"]["formats"]:
        dpi = 500 if ext == "png" else 300
        fig.savefig(fig_dir / f"figS1_sensitivity_{args.dataset}.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved upgraded Fig S1 -> {fig_dir / f'figS1_sensitivity_{args.dataset}.png'}")


if __name__ == "__main__":
    main()
