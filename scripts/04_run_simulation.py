#!/usr/bin/env python3
"""Stage 2: Dual-model anti-inverse-crime semi-synthetic overlap benchmark.

Dataset-agnostic: works identically on `ucddb`, `challenge2018`, or cross-dataset kernel transfer.
Evaluates all baselines, ablation variants, Scheme A (`HB_AdaptSeg`), and Scheme B (`HB_SoftAttr`)
against exact Ground Truth (both whole-record HB and per-event attribution MAE/RMSE/ERR).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from osa_hb_attr.algorithms.adaptive_seg import compute_adaptive_seg_hb
from osa_hb_attr.algorithms.azarbarzin import compute_azarbarzin_suite
from osa_hb_attr.algorithms.deconvolution import compute_deconvolution_hb
from osa_hb_attr.algorithms.soft_attribution import compute_soft_attribution_hb
from osa_hb_attr.config import load_config
from osa_hb_attr.io.ucddb import load_record_parquet
from osa_hb_attr.simulation.semi_synthetic import extract_isolated_kernels, generate_synthetic_case

METHODS = [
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
]


def _load_included_records(
    dataset: str, processed_root: Path, split: str, dev_ratio: float, seed: int
) -> list:
    manifest_path = processed_root / dataset / "manifest.csv"
    manifest = pd.read_csv(manifest_path)
    inc = manifest[manifest["included"] == True].sort_values("subject_id")
    if split != "all":
        rng = np.random.default_rng(seed)
        dev_ids: set[str] = set()
        for _grp, gsub in inc.groupby("ahi_group"):
            sids = sorted(gsub["subject_id"].tolist())
            k = max(1, int(round(len(sids) * dev_ratio))) if len(sids) > 1 else 0
            if k > 0:
                dev_ids.update(rng.choice(sids, size=k, replace=False).tolist())
        inc = inc[inc["subject_id"].isin(dev_ids)] if split == "dev" else inc[~inc["subject_id"].isin(dev_ids)]
    return [load_record_parquet(sid, dataset, processed_root) for sid in inc["subject_id"]]


def _evaluate_case(case, cfg: dict) -> list[dict]:
    rec = case.record
    suite = compute_azarbarzin_suite(rec, cfg)
    b_env = suite["b_env"]
    res_a = compute_adaptive_seg_hb(rec, cfg, b_env=b_env, use_orig_baseline=False)
    res_a_orig = compute_adaptive_seg_hb(rec, cfg, b_env=b_env, use_orig_baseline=True)
    res_b_soft = compute_soft_attribution_hb(rec, cfg, b_env=b_env, rule="soft")
    res_b_hard = compute_soft_attribution_hb(rec, cfg, b_env=b_env, rule="hard")
    res_b_eq = compute_soft_attribution_hb(rec, cfg, b_env=b_env, rule="equal")
    res_b_nnls = compute_deconvolution_hb(rec, cfg, b_env=b_env, ridge_lambda_override=0.0)["HB_Deconv_NNLS"]

    method_results = {
        "HB_Fixed": suite["HB_Fixed"],
        "HB_Orig_Overlap": suite["HB_Orig_Overlap"],
        "HB_Orig_Trunc": suite["HB_Orig_Trunc"],
        "HB_Orig_Trunc_EnvBase": suite["HB_Orig_Trunc_EnvBase"],
        "HB_AdaptSeg_OrigBase": res_a_orig,
        "HB_EqualSplit": res_b_eq,
        "HB_Deconv_NNLS": res_b_nnls,
        "HB_HardAssign": res_b_hard,
        "HB_AdaptSeg": res_a,
        "HB_SoftAttr": res_b_soft,
    }

    gt_hb = case.gt_total_hb
    gt_areas = case.gt_event_areas
    tgt_idx = case.gt_cluster_indices
    gt_cl_area = case.gt_cluster_area

    rows = []
    for m_name in METHODS:
        res = method_results[m_name]
        pred_hb = res.hb_pct_min_per_h
        pred_areas = res.event_areas_pct_sec
        pred_cl_area = float(np.sum(pred_areas[tgt_idx])) if len(pred_areas) == len(gt_areas) else np.nan

        hb_err = pred_hb - gt_hb
        hb_abs_err = abs(hb_err)
        hb_rel_err_pct = (hb_err / gt_hb * 100.0) if gt_hb > 1e-9 else np.nan
        cl_rel_err_pct = (
            (pred_cl_area - gt_cl_area) / gt_cl_area * 100.0 if gt_cl_area > 1e-9 else np.nan
        )
        per_ev_mae = (
            float(np.mean(np.abs(pred_areas[tgt_idx] - gt_areas[tgt_idx])))
            if len(pred_areas) == len(gt_areas)
            else np.nan
        )
        per_ev_nmae_pct = (
            float(np.sum(np.abs(pred_areas[tgt_idx] - gt_areas[tgt_idx])) / gt_cl_area * 100.0)
            if len(pred_areas) == len(gt_areas) and gt_cl_area > 1e-9
            else np.nan
        )
        if len(pred_areas) == len(gt_areas) and gt_cl_area > 1e-9:
            p_gt = gt_areas[tgt_idx] / gt_cl_area
            p_pred = (
                pred_areas[tgt_idx] / pred_cl_area
                if np.isfinite(pred_cl_area) and pred_cl_area > 1e-9
                else np.zeros_like(p_gt)
            )
            share_tv = 0.5 * float(np.sum(np.abs(p_pred - p_gt)))
        else:
            share_tv = np.nan
        per_ev_rmse = (
            float(np.sqrt(np.mean((pred_areas[tgt_idx] - gt_areas[tgt_idx]) ** 2)))
            if len(pred_areas) == len(gt_areas)
            else np.nan
        )
        rows.append(
            {
                "case_id": case.case_id,
                "model": case.model,
                "scenario": case.scenario,
                "iei_sec": case.iei_sec,
                "cluster_size": case.cluster_size,
                "scale_gamma": case.scale_gamma,
                "method": m_name,
                "gt_hb": gt_hb,
                "pred_hb": pred_hb,
                "hb_err": hb_err,
                "hb_abs_err": hb_abs_err,
                "hb_rel_err_pct": hb_rel_err_pct,
                "gt_cluster_area": gt_cl_area,
                "pred_cluster_area": pred_cl_area,
                "cluster_abs_rel_err_pct": abs(cl_rel_err_pct),
                "cluster_rel_err_pct": cl_rel_err_pct,
                "per_event_mae_pct_sec": per_ev_mae,
                "per_event_nmae_pct": per_ev_nmae_pct,
                "share_tv": share_tv,
                "per_event_rmse_pct_sec": per_ev_rmse,
            }
        )
    return rows


def _plot_simulation_summary(df: pd.DataFrame, dataset: str, out_dir: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    plot_methods = [
        ("HB_Fixed", "Fixed Window [-10,+50]s", "#999999", ":"),
        ("HB_Orig_Overlap", "Conventional (Overlap)", "#D55E00", "--"),
        ("HB_Orig_Trunc", "Conventional (Truncated)", "#E69F00", "-."),
        ("HB_AdaptSeg", "Scheme A: HB_AdaptSeg", "#0072B2", "-"),
        ("HB_SoftAttr", "Scheme B: HB_SoftAttr", "#009E73", "-"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), dpi=300, sharex=True)
    panels = [
        ("additive", "mixed_night", "Model 1 (Additive) | Mixed Night"),
        ("additive", "severe_periodic", "Model 1 (Additive) | Severe Periodic"),
        ("soft_saturated", "mixed_night", "Model 2 (Soft-Sat) | Mixed Night"),
        ("soft_saturated", "severe_periodic", "Model 2 (Soft-Sat) | Severe Periodic"),
    ]

    for ax, (mod, scen, title) in zip(axes.flat, panels):
        sub = df[(df["model"] == mod) & (df["scenario"] == scen)]
        for m_key, label, col, ls in plot_methods:
            msub = sub[sub["method"] == m_key]
            grp = msub.groupby("iei_sec")["cluster_abs_rel_err_pct"]
            ieis = grp.median().index.to_numpy()
            med = grp.median().to_numpy()
            q25 = grp.quantile(0.25).to_numpy()
            q75 = grp.quantile(0.75).to_numpy()
            ax.plot(ieis, med, marker="o", ms=4.5, lw=1.8, ls=ls, color=col, label=label)
            ax.fill_between(ieis, q25, q75, color=col, alpha=0.12)
        ax.set_title(title, fontweight="bold", loc="left", fontsize=9.5)
        ax.set_ylabel("Cluster Area |Rel. Error| (%)")
        ax.grid(axis="y", ls=":", alpha=0.4)

    for ax in axes[1, :]:
        ax.set_xlabel("Inter-Event Interval, IEI (s)")
    axes[0, 0].legend(loc="upper right", fontsize=7.8, frameon=True)
    fig.suptitle(
        f"Dual-Model Semi-Synthetic Benchmark ({dataset} Real Isolated Kernels): Median [IQR]",
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"sim_benchmark_{dataset}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run dual-model semi-synthetic overlap benchmark.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--dataset", default="ucddb", help="Source dataset for isolated kernels.")
    parser.add_argument("--split", choices=["all", "dev", "test"], default="all")
    parser.add_argument("--replicates", type=int, default=20, help="Replicates per (model, scenario, IEI, K).")
    parser.add_argument("--cluster-sizes", type=int, nargs="*", default=[4, 8])
    args = parser.parse_args()

    cfg = load_config(args.config)
    proc_root = Path(cfg["paths"]["data_processed"])
    res_dir = Path(cfg["paths"]["results"])
    fig_dir = Path(cfg["paths"]["figures"])
    res_dir.mkdir(parents=True, exist_ok=True)

    records = _load_included_records(
        args.dataset,
        proc_root,
        args.split,
        float(cfg["project"]["dev_split_ratio"]),
        int(cfg["project"]["random_seed"]),
    )
    kernels = extract_isolated_kernels(records, cfg)
    print(f"Loaded {len(records)} included records from '{args.dataset}'.")
    print(f"Extracted {len(kernels)} high-purity real isolated kernels (guard >= {cfg['simulation']['isolated_guard_sec']}s).")
    if len(kernels) < 10:
        # Relax guard slightly only if explicitly needed for small cohort pilot; report transparently!
        kernels = extract_isolated_kernels(records, cfg, guard_sec=120)
        print(f"  [Info] Relaxed guard to 120s for small-cohort pilot -> {len(kernels)} kernels.")

    k_drops = [k.peak_drop_pct for k in kernels]
    k_areas = [k.area_pct_sec for k in kernels]
    k_durs = [k.duration_sec for k in kernels]
    print(
        f"Kernel stats: n={len(kernels)}, subjects={len({k.source_subject_id for k in kernels})}, "
        f"median drop={np.median(k_drops):.1f}%, median dur={np.median(k_durs):.1f}s, "
        f"median area={np.median(k_areas):.1f} %*s"
    )

    ieis = [float(x) for x in cfg["simulation"]["iei_grid_sec"]]
    models = ["additive", "soft_saturated"]
    scenarios = ["mixed_night", "severe_periodic"]
    base_seed = int(cfg["project"]["random_seed"])

    all_rows: list[dict] = []
    tasks = [
        (mod, scen, iei, ksz, rep)
        for mod in models
        for scen in scenarios
        for iei in ieis
        for ksz in args.cluster_sizes
        for rep in range(args.replicates)
    ]

    for idx, (mod, scen, iei, ksz, rep) in enumerate(tqdm(tasks, desc="Semi-synthetic benchmark")):
        case = generate_synthetic_case(
            kernels=kernels,
            iei_sec=iei,
            cluster_size=ksz,
            model=mod,
            scenario=scen,
            seed=base_seed * 10000 + idx,
            cfg=cfg,
        )
        all_rows.extend(_evaluate_case(case, cfg))

    df = pd.DataFrame(all_rows)
    suffix = "" if args.split == "all" else f"_{args.split}"
    out_csv = res_dir / f"simulation_results_{args.dataset}{suffix}.csv"
    df.to_csv(out_csv, index=False)

    print(f"\nSaved {len(df)} evaluation rows -> {out_csv}")
    print("\n=== Dense Overlap Summary (IEI <= 20s): Cluster |Rel. Err| (%) & Per-Event MAE (%*s) ===")
    dense = df[df["iei_sec"] <= 20.0]
    summary = (
        dense.groupby(["model", "scenario", "method"])
        .agg(
            cl_abs_rel_err_med=("cluster_abs_rel_err_pct", "median"),
            cl_rel_bias_med=("cluster_rel_err_pct", "median"),
            hb_mae=("hb_abs_err", "mean"),
            ev_mae=("per_event_mae_pct_sec", "mean"),
            ev_rmse=("per_event_rmse_pct_sec", "mean"),
        )
        .reset_index()
    )
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    _plot_simulation_summary(df, args.dataset, fig_dir)
    print(f"Saved summary plot -> {fig_dir / f'sim_benchmark_{args.dataset}.png'}")


if __name__ == "__main__":
    main()
