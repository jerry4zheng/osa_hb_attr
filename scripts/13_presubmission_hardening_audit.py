#!/usr/bin/env python3
"""Pre-submission methodological hardening audits (zero test-set tuning leakage).

Generates three reproducible CSV tables in `paper/tables/`:
  1. `sensitivity_percentile_dev_gt.csv`:
     Evaluates upper-envelope quantile q in {85%, 90%, 95%} on strictly subject-disjoint
     semi-synthetic ground-truth clusters built EXCLUSIVELY from isolated kernels of the
     20% Challenge 2018 development split (n = 198; asserts 0 overlap with held-out test).
  2. `sensitivity_model2_saturation_floor.csv`:
     Evaluates Model 2 phenomenological soft-saturation sensitivity across floor values
     S_floor in {60%, 65%, 70%} on strictly subject-disjoint K = 8 clusters (n = 66, IEI = 10 s).
  3. `sensitivity_static_p99_baseline.csv`:
     Benchmarks a record-specific static 99th-percentile baseline (cf. He et al., 2026)
     against the proposed local rolling upper-envelope baseline B_env(t) across:
       (a) synthetic nocturnal drift & noise stress arms (K = 8, n = 66 disjoint nights), and
       (b) real clinical cohorts (Challenge 2018 held-out test n = 790 and UCDDB n = 25).
"""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT / "src"))

from osa_hb_attr.algorithms.adaptive_seg import compute_adaptive_seg_hb
from osa_hb_attr.algorithms.azarbarzin import compute_azarbarzin_suite
from osa_hb_attr.algorithms.soft_attribution import compute_soft_attribution_hb
from osa_hb_attr.config import SpO2Record, load_config
from osa_hb_attr.evaluation.metrics import error_reduction_rate, paired_wilcoxon_with_effect_size
from osa_hb_attr.preprocessing.spo2_clean import compute_upper_envelope_baseline
from osa_hb_attr.simulation.semi_synthetic import extract_isolated_kernels


def _load_audit_module():
    spec = importlib.util.spec_from_file_location("s10", PROJ_ROOT / "scripts/10_supplementary_rigor_audit.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _make_disjoint_groups(kerns: list, cluster_size: int, seed: int = 42) -> list[list]:
    """One randomly selected kernel per unique subject, partitioned into disjoint K-event groups."""
    rng = np.random.default_rng(seed)
    by_subj: dict[str, list] = {}
    for k in kerns:
        by_subj.setdefault(k.source_subject_id, []).append(k)
    unique_kerns = [by_subj[s][int(rng.integers(0, len(by_subj[s])))] for s in sorted(by_subj)]
    rng2 = np.random.default_rng(seed)
    shuffled = [unique_kerns[int(i)] for i in rng2.permutation(len(unique_kerns))]
    n_groups = len(shuffled) // cluster_size
    return [shuffled[g * cluster_size : (g + 1) * cluster_size] for g in range(n_groups)]


def _compute_static_p99_baseline(record: SpO2Record) -> np.ndarray:
    """Record-specific static 99th-percentile baseline across valid sleep SpO2 (cf. He et al., 2026)."""
    spo2 = np.asarray(record.spo2_clean, dtype=np.float64)
    sleep_valid = spo2[record.is_sleep & np.isfinite(spo2)]
    if sleep_valid.size < 60:
        sleep_valid = spo2[np.isfinite(spo2)]
    b_val = float(np.percentile(sleep_valid, 99.0)) if sleep_valid.size > 0 else 96.0
    return np.full(len(spo2), b_val, dtype=np.float32)


def run_exp_a_dev_only_q_gt(s10, dev_recs: list[SpO2Record], cfg: dict[str, Any]) -> pd.DataFrame:
    """Exp A: Strictly dev-split-only ground-truth sensitivity for q in {85%, 90%, 95%}."""
    dev_kerns = extract_isolated_kernels(dev_recs, cfg)
    groups = _make_disjoint_groups(dev_kerns, cluster_size=8, seed=42)
    print(f"[Exp A] Dev split isolated kernels: {len(dev_kerns)} from {len({k.source_subject_id for k in dev_kerns})} unique dev subjects -> {len(groups)} disjoint K=8 nights")

    rows: list[dict[str, Any]] = []
    for model in ("additive", "soft_saturated"):
        nights = []
        for g_idx, g_kerns in enumerate(groups):
            rec, _b, _d, gt_areas = s10._build_disjoint_night(
                g_kerns, iei_sec=10.0, model=model, seed=1000 + g_idx, cfg=cfg
            )
            nights.append((rec, float(np.sum(gt_areas))))

        for q in (85.0, 90.0, 95.0):
            c2 = copy.deepcopy(cfg)
            c2["baseline_envelope"]["percentile"] = q
            errs_a, sgn_a, abs_a = [], [], []
            errs_b, sgn_b, abs_b = [], [], []
            for rec, gt_area in nights:
                b_env = compute_upper_envelope_baseline(rec.spo2_clean, rec.is_sleep, rec.valid_events, c2)
                res_a = compute_adaptive_seg_hb(rec, c2, b_env=b_env)
                res_b = compute_soft_attribution_hb(rec, c2, b_env=b_env)
                est_a = float(np.sum(res_a.event_areas_pct_sec))
                est_b = float(np.sum(res_b.event_areas_pct_sec))
                gt_hb = gt_area / (60.0 * rec.tst_hours)
                errs_a.append(abs(est_a - gt_area) / gt_area * 100.0)
                sgn_a.append((est_a - gt_area) / gt_area * 100.0)
                abs_a.append(abs(res_a.hb_pct_min_per_h - gt_hb))
                errs_b.append(abs(est_b - gt_area) / gt_area * 100.0)
                sgn_b.append((est_b - gt_area) / gt_area * 100.0)
                abs_b.append(abs(res_b.hb_pct_min_per_h - gt_hb))

            for m_name, er, sg, ab in (
                ("HB_AdaptSeg", errs_a, sgn_a, abs_a),
                ("HB_SoftAttr", errs_b, sgn_b, abs_b),
            ):
                rows.append(
                    {
                        "split": "challenge2018_dev_only",
                        "model": model,
                        "n_disjoint_nights": len(nights),
                        "percentile_q": q,
                        "method": m_name,
                        "cl_abs_rel_err_med_pct": float(np.median(er)),
                        "cl_abs_rel_err_iqr_pct": float(np.percentile(er, 75) - np.percentile(er, 25)),
                        "cl_signed_rel_err_med_pct": float(np.median(sg)),
                        "hb_mae": float(np.mean(ab)),
                    }
                )
    return pd.DataFrame(rows)


def run_exp_b_model2_floor(s10, test_groups: list[list], cfg: dict[str, Any]) -> pd.DataFrame:
    """Exp B: Model 2 soft-saturation floor sensitivity S_floor in {60%, 65%, 70%}."""
    print(f"[Exp B] Model 2 saturation-floor sensitivity on {len(test_groups)} disjoint test nights (K=8, IEI=10 s)")
    rows: list[dict[str, Any]] = []
    for floor_val in (60.0, 65.0, 70.0):
        c_sim = copy.deepcopy(cfg)
        c_sim["simulation"]["soft_sat_floor_spo2"] = floor_val

        rel_map: dict[str, list[float]] = {m: [] for m in ("HB_Orig_Overlap", "HB_Orig_Trunc", "HB_AdaptSeg", "HB_SoftAttr")}
        abs_map: dict[str, list[float]] = {m: [] for m in ("HB_Orig_Overlap", "HB_Orig_Trunc", "HB_AdaptSeg", "HB_SoftAttr")}
        min_spo2_list: list[float] = []

        for g_idx, g_kerns in enumerate(test_groups):
            rec, _b, _d, gt_areas = s10._build_disjoint_night(
                g_kerns, iei_sec=10.0, model="soft_saturated", seed=2000 + g_idx, cfg=c_sim
            )
            min_spo2_list.append(float(np.min(rec.spo2_clean)))
            gt_area = float(np.sum(gt_areas))
            gt_hb = gt_area / (60.0 * rec.tst_hours)

            suite = compute_azarbarzin_suite(rec, cfg)
            res_a = compute_adaptive_seg_hb(rec, cfg, b_env=suite["b_env"])
            res_b = compute_soft_attribution_hb(rec, cfg, b_env=suite["b_env"])
            outputs = {
                "HB_Orig_Overlap": suite["HB_Orig_Overlap"],
                "HB_Orig_Trunc": suite["HB_Orig_Trunc"],
                "HB_AdaptSeg": res_a,
                "HB_SoftAttr": res_b,
            }
            for m_name, out in outputs.items():
                est_area = float(np.sum(out.event_areas_pct_sec))
                rel_map[m_name].append(abs(est_area - gt_area) / gt_area * 100.0)
                abs_map[m_name].append(abs(out.hb_pct_min_per_h - gt_hb))

        ov_abs = np.array(abs_map["HB_Orig_Overlap"])
        tr_abs = np.array(abs_map["HB_Orig_Trunc"])
        for m_name in ("HB_Orig_Overlap", "HB_Orig_Trunc", "HB_AdaptSeg", "HB_SoftAttr"):
            arr_rel = np.array(rel_map[m_name])
            arr_abs = np.array(abs_map[m_name])
            err_ov, lo_ov, hi_ov = s10._paired_boot_err_ci(ov_abs, arr_abs, n_boot=10000, seed=42)
            err_tr, lo_tr, hi_tr = s10._paired_boot_err_ci(tr_abs, arr_abs, n_boot=10000, seed=43)
            rows.append(
                {
                    "soft_sat_floor_spo2": floor_val,
                    "median_min_spo2_pct": float(np.median(min_spo2_list)),
                    "n_disjoint_nights": len(test_groups),
                    "method": m_name,
                    "cl_abs_rel_err_med_pct": float(np.median(arr_rel)),
                    "cl_abs_rel_err_iqr_pct": float(np.percentile(arr_rel, 75) - np.percentile(arr_rel, 25)),
                    "hb_mae": float(np.mean(arr_abs)),
                    "err_vs_ov_pct": err_ov,
                    "err_vs_ov_ci_lo": lo_ov,
                    "err_vs_ov_ci_hi": hi_ov,
                    "err_vs_tr_pct": err_tr,
                    "err_vs_tr_ci_lo": lo_tr,
                    "err_vs_tr_ci_hi": hi_tr,
                }
            )
    return pd.DataFrame(rows)


def _integrate_fixed_windows_with_baseline(
    record: SpO2Record,
    windows: list[tuple[int, int]],
    baseline: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Integrate oxygen deficit over pre-computed fixed disjoint windows [l_i, r_i).

    Strictly isolates baseline choice from segmentation geometry so both baselines
    share identical Scheme A boundaries [l_i, r_i).
    """
    spo2_f = np.asarray(record.spo2_clean, dtype=np.float64)
    base_f = np.asarray(baseline, dtype=np.float64)
    areas = np.zeros(len(windows), dtype=np.float64)
    for i, (lo, hi) in enumerate(windows):
        if hi <= lo:
            continue
        seg_s = spo2_f[lo:hi]
        seg_b = base_f[lo:hi]
        valid = np.isfinite(seg_s) & np.isfinite(seg_b)
        if np.any(valid):
            areas[i] = float(np.sum(np.maximum(0.0, seg_b[valid] - seg_s[valid])))
    hb = float(np.sum(areas) / (60.0 * record.tst_hours)) if record.tst_hours > 0 else 0.0
    return hb, areas


def run_exp_c_static_p99_vs_rolling(
    s10,
    test_groups: list[list],
    test_recs: list[SpO2Record],
    ucddb_recs: list[SpO2Record],
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Exp C: Controlled ablation of static 99th-percentile baseline (He et al. 2026) vs rolling B_env(t)
    holding Scheme A disjoint boundaries [l_i, r_i) strictly identical."""
    print("[Exp C] Comparing record-specific static 99th-percentile baseline vs rolling B_env(t) (fixed Scheme A bounds)...")
    rows: list[dict[str, Any]] = []

    # Part 1: Synthetic drift & noise stress arms on 66 disjoint nights (K=8, IEI=10 s)
    arms = [
        ("No_Drift_Clean", 0.0, 0.0),
        ("Default_Drift_0.35_Noise_0.25", 0.35, 0.25),
        ("Strong_Drift_0.70_Noise_0.25", 0.70, 0.25),
        ("Strong_Drift_0.70_Noise_0.50", 0.70, 0.50),
    ]
    for arm_name, drift_amp, noise_sd in arms:
        for model in ("additive", "soft_saturated"):
            rel_roll, sgn_roll, mae_roll = [], [], []
            rel_stat, sgn_stat, mae_stat = [], [], []
            for g_idx, g_kerns in enumerate(test_groups):
                rec, _b, _d, gt_areas = s10._build_disjoint_night(
                    g_kerns,
                    iei_sec=10.0,
                    model=model,
                    seed=3000 + g_idx,
                    cfg=cfg,
                    drift_amp_pct=drift_amp,
                    noise_sd=noise_sd,
                )
                gt_area = float(np.sum(gt_areas))
                gt_hb = gt_area / (60.0 * rec.tst_hours)

                b_roll = compute_upper_envelope_baseline(rec.spo2_clean, rec.is_sleep, rec.valid_events, cfg)
                b_stat = _compute_static_p99_baseline(rec)

                out_roll = compute_adaptive_seg_hb(rec, cfg, b_env=b_roll)
                hb_stat_val, areas_stat = _integrate_fixed_windows_with_baseline(
                    rec, out_roll.event_windows, b_stat
                )

                a_roll = float(np.sum(out_roll.event_areas_pct_sec))
                a_stat = float(np.sum(areas_stat))

                rel_roll.append(abs(a_roll - gt_area) / gt_area * 100.0)
                sgn_roll.append((a_roll - gt_area) / gt_area * 100.0)
                mae_roll.append(abs(out_roll.hb_pct_min_per_h - gt_hb))

                rel_stat.append(abs(a_stat - gt_area) / gt_area * 100.0)
                sgn_stat.append((a_stat - gt_area) / gt_area * 100.0)
                mae_stat.append(abs(hb_stat_val - gt_hb))

            w = paired_wilcoxon_with_effect_size(np.array(mae_roll), np.array(mae_stat))
            rows.append(
                {
                    "domain": "synthetic_stress",
                    "arm_or_cohort": f"{arm_name}__{model}",
                    "n": len(test_groups),
                    "rolling_b_env_med_abs_err_pct": float(np.median(rel_roll)),
                    "rolling_b_env_med_signed_pct": float(np.median(sgn_roll)),
                    "rolling_b_env_hb_mae": float(np.mean(mae_roll)),
                    "static_p99_med_abs_err_pct": float(np.median(rel_stat)),
                    "static_p99_med_signed_pct": float(np.median(sgn_stat)),
                    "static_p99_hb_mae": float(np.mean(mae_stat)),
                    "err_rolling_vs_static_pct": error_reduction_rate(float(np.mean(mae_stat)), float(np.mean(mae_roll))),
                    "wilcoxon_p": w["p_value"],
                    "pearson_r": np.nan,
                    "spearman_rho": np.nan,
                    "real_static_vs_rolling_med_pct_shift": np.nan,
                    "real_rolling_med_hb": np.nan,
                    "real_static_med_hb": np.nan,
                }
            )

    # Part 2: Real clinical cohorts (Challenge 2018 test n=790 and UCDDB n=25)
    for cohort_name, recs in (("Challenge2018_Test", test_recs), ("UCDDB", ucddb_recs)):
        hb_roll, hb_stat = [], []
        for rec in recs:
            b_roll = compute_upper_envelope_baseline(rec.spo2_clean, rec.is_sleep, rec.valid_events, cfg)
            b_stat = _compute_static_p99_baseline(rec)
            out_roll = compute_adaptive_seg_hb(rec, cfg, b_env=b_roll)
            hb_stat_val, _ = _integrate_fixed_windows_with_baseline(rec, out_roll.event_windows, b_stat)
            hb_roll.append(out_roll.hb_pct_min_per_h)
            hb_stat.append(hb_stat_val)
        ar, ast = np.array(hb_roll), np.array(hb_stat)
        mask = ar > 1.0
        pct_shift = (ast[mask] - ar[mask]) / ar[mask] * 100.0
        rho, _ = spearmanr(ar, ast)
        w = paired_wilcoxon_with_effect_size(ast, ar)
        rows.append(
            {
                "domain": "real_cohort",
                "arm_or_cohort": cohort_name,
                "n": len(recs),
                "rolling_b_env_med_abs_err_pct": np.nan,
                "rolling_b_env_med_signed_pct": np.nan,
                "rolling_b_env_hb_mae": np.nan,
                "static_p99_med_abs_err_pct": np.nan,
                "static_p99_med_signed_pct": np.nan,
                "static_p99_hb_mae": np.nan,
                "err_rolling_vs_static_pct": np.nan,
                "wilcoxon_p": w["p_value"],
                "pearson_r": float(np.corrcoef(ar, ast)[0, 1]),
                "spearman_rho": float(rho),
                "real_static_vs_rolling_med_pct_shift": float(np.median(pct_shift)),
                "real_rolling_med_hb": float(np.median(ar)),
                "real_static_med_hb": float(np.median(ast)),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    s10 = _load_audit_module()
    cfg = load_config(PROJ_ROOT / "configs/default.yaml")
    proc_root = (PROJ_ROOT / cfg["paths"]["data_processed"]).resolve()
    out_dir = (PROJ_ROOT / cfg["paths"]["results"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    dev_ids, test_ids = s10._subject_split_ids(
        proc_root, "challenge2018", float(cfg["project"]["dev_split_ratio"]), int(cfg["project"]["random_seed"])
    )
    assert len(dev_ids & test_ids) == 0, "DATA LEAKAGE: dev_ids and test_ids overlap!"
    dev_recs = s10._load_records(proc_root, "challenge2018", dev_ids)
    test_recs = s10._load_records(proc_root, "challenge2018", test_ids)
    ucddb_recs = s10._load_records(proc_root, "ucddb")

    # Exp A: strictly dev-only q sensitivity on ground truth
    df_a = run_exp_a_dev_only_q_gt(s10, dev_recs, cfg)
    df_a.to_csv(out_dir / "sensitivity_percentile_dev_gt.csv", index=False)
    print("\n=== Exp A: Strictly Dev-Split-Only q Sensitivity on Ground Truth ===")
    print(df_a.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    # Exp B & C test disjoint groups (K=8, n=66)
    test_kerns = extract_isolated_kernels(test_recs, cfg)
    test_groups = _make_disjoint_groups(test_kerns, cluster_size=8, seed=42)

    df_b = run_exp_b_model2_floor(s10, test_groups, cfg)
    df_b.to_csv(out_dir / "sensitivity_model2_saturation_floor.csv", index=False)
    print("\n=== Exp B: Model 2 Soft-Saturation Floor Sensitivity (S_floor in {60, 65, 70}%) ===")
    print(df_b.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    df_c = run_exp_c_static_p99_vs_rolling(s10, test_groups, test_recs, ucddb_recs, cfg)
    df_c.to_csv(out_dir / "sensitivity_static_p99_baseline.csv", index=False)
    print("\n=== Exp C: Record-Specific Static P99 Baseline (He et al. 2026) vs Rolling B_env(t) ===")
    print(df_c.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
