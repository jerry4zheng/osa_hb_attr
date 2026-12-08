#!/usr/bin/env python3
"""Official Scheme B Attribution Rule Ablation & Real-Cohort Conservation Parity Audit.

Evaluates Scheme B (`HB_SoftAttr`, 1-step physiological kernel Partition of Unity) against
same-kernel ablation comparators on strictly subject-disjoint held-out clusters (530 unique
Challenge 2018 test subjects, K in {4, 8}, IEI in {5, 10, 15, 20, 30, 60} s, Models 1 & 2)
and real clinical cohorts (Challenge 2018 test n=790 and UCDDB n=25):
  - `HB_SoftAttr`:    w_i(t) = phi_i(t) / sum_k phi_k(t)
  - `HB_Deconv_NNLS`: Unregularized NNLS (lambda=0) + cluster calibration
  - `HB_EqualSplit`:  Uniform equal split among active kernels phi_k(t) > 0
  - `HB_HardAssign`:  Hard argmax assignment w_i(t) = 1{i == argmax_k phi_k(t)}
  - `HB_AdaptSeg`:    Scheme A geometric valley-peak segmentation

Outputs to `paper/tables/`:
  - `sensitivity_schemeB_attribution_ablation.csv`
  - `sensitivity_schemeB_lag_perturbation.csv`
  - `sensitivity_schemeB_real_parity.csv`
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT / "src"))

from osa_hb_attr.algorithms.adaptive_seg import compute_adaptive_seg_hb
from osa_hb_attr.algorithms.deconvolution import compute_deconvolution_hb
from osa_hb_attr.algorithms.soft_attribution import compute_soft_attribution_hb
from osa_hb_attr.config import SpO2Record, load_config
from osa_hb_attr.evaluation.metrics import icc_absolute_agreement
from osa_hb_attr.preprocessing.spo2_clean import compute_upper_envelope_baseline
from osa_hb_attr.simulation.semi_synthetic import IsolatedKernel, extract_isolated_kernels


def _load_s10():
    spec = importlib.util.spec_from_file_location("s10", PROJ_ROOT / "scripts/10_supplementary_rigor_audit.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _share_tv(est: np.ndarray, ref: np.ndarray) -> float:
    s_ref = float(np.sum(ref))
    if s_ref <= 1e-12:
        return 0.0
    p_ref = ref / s_ref
    s_est = float(np.sum(est))
    if s_est <= 1e-12:
        return 0.5 * float(np.sum(p_ref))
    return 0.5 * float(np.sum(np.abs(est / s_est - p_ref)))


def main() -> None:
    s10 = _load_s10()
    cfg = load_config(PROJ_ROOT / "configs/default.yaml")
    proc_root = (PROJ_ROOT / cfg["paths"]["data_processed"]).resolve()
    out_dir = (PROJ_ROOT / cfg["paths"]["results"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    _, test_ids = s10._subject_split_ids(
        proc_root, "challenge2018", float(cfg["project"]["dev_split_ratio"]), int(cfg["project"]["random_seed"])
    )
    c_test = s10._load_records(proc_root, "challenge2018", test_ids)
    u_recs = s10._load_records(proc_root, "ucddb")

    all_kerns = extract_isolated_kernels(c_test, cfg)
    rng = np.random.default_rng(42)
    by_subj: dict[str, list[IsolatedKernel]] = {}
    for k in all_kerns:
        by_subj.setdefault(k.source_subject_id, []).append(k)
    unique_kerns = [by_subj[s][int(rng.integers(0, len(by_subj[s])))] for s in sorted(by_subj)]

    ieis = [5.0, 10.0, 15.0, 20.0, 30.0, 60.0]
    dense_ieis = [5.0, 10.0, 15.0, 20.0]
    models = ["additive", "soft_saturated"]
    k_sizes = [4, 8]
    methods = ["HB_SoftAttr", "HB_Deconv_NNLS", "HB_EqualSplit", "HB_HardAssign", "HB_AdaptSeg"]

    # 1. Strictly Subject-Disjoint Attribution Rule Ablation
    per_night_rows: list[dict[str, Any]] = []
    cond_map: dict[tuple[str, int], list[float]] = {}

    for k_sz in k_sizes:
        perm = np.random.default_rng(42).permutation(len(unique_kerns))
        shuffled = [unique_kerns[int(i)] for i in perm]
        n_groups = len(shuffled) // k_sz
        groups = [shuffled[g * k_sz : (g + 1) * k_sz] for g in range(n_groups)]

        for mod in models:
            cond_map[(mod, k_sz)] = []
            for iei in ieis:
                for g_idx, grp in enumerate(groups):
                    seed_g = 100000 + k_sz * 10000 + (0 if mod == "additive" else 5000) + int(iei) * 100 + g_idx
                    rec, _b0, d_true, gt = s10._build_disjoint_night(grp, iei, mod, seed_g, cfg)
                    b_env = compute_upper_envelope_baseline(rec.spo2_clean, rec.is_sleep, rec.valid_events, cfg)

                    rs = compute_soft_attribution_hb(rec, cfg, b_env=b_env, rule="soft")
                    rh = compute_soft_attribution_hb(rec, cfg, b_env=b_env, rule="hard")
                    re_ = compute_soft_attribution_hb(rec, cfg, b_env=b_env, rule="equal")
                    rn = compute_deconvolution_hb(rec, cfg, b_env=b_env, ridge_lambda_override=0.0)["HB_Deconv_NNLS"]
                    ra = compute_adaptive_seg_hb(rec, cfg, b_env=b_env, use_orig_baseline=False)

                    if iei <= 20.0:
                        cond_map[(mod, k_sz)].extend(rs.diagnostics["cond_numbers"])

                    mask_a = np.zeros(len(d_true), dtype=bool)
                    for l_i, r_i in ra.event_windows:
                        mask_a[max(0, l_i) : min(len(d_true), r_i)] = True
                    mask_b = rs.diagnostics["support_mask"]

                    gt_tot = float(np.sum(gt))
                    dt_tot = float(np.sum(d_true))
                    for m_name, res_m, m_mask in [
                        ("HB_SoftAttr", rs, mask_b),
                        ("HB_Deconv_NNLS", rn, mask_b),
                        ("HB_EqualSplit", re_, mask_b),
                        ("HB_HardAssign", rh, mask_b),
                        ("HB_AdaptSeg", ra, mask_a),
                    ]:
                        ar = res_m.event_areas_pct_sec
                        per_night_rows.append(
                            {
                                "night_idx": g_idx,
                                "model": mod,
                                "K": k_sz,
                                "IEI": iei,
                                "method": m_name,
                                "cl_rel_err": abs(float(np.sum(ar)) - gt_tot) / gt_tot * 100.0,
                                "nmae": float(np.sum(np.abs(ar - gt))) / gt_tot * 100.0,
                                "ev_mae": float(np.mean(np.abs(ar - gt))),
                                "share_tv": _share_tv(ar, gt),
                                "cov_true_pct": float(np.sum(d_true[m_mask]) / dt_tot * 100.0),
                            }
                        )

    df_pn = pd.DataFrame(per_night_rows)
    rng_b = np.random.default_rng(42)
    scopes = [(f"IEI={int(x)}s", [x]) for x in ieis] + [
        ("Dense_IEI<=20s", dense_ieis),
        ("UltraDense_IEI<=10s", [5.0, 10.0]),
    ]
    boot_rows = []
    for mod in models:
        for k_sz in k_sizes:
            sub_mk = df_pn[(df_pn["model"] == mod) & (df_pn["K"] == k_sz)]
            n_g = int(sub_mk["night_idx"].nunique())
            idx = rng_b.integers(0, n_g, size=(10000, n_g))
            c_arr = np.asarray(cond_map[(mod, k_sz)], dtype=np.float64)
            cond95 = float(np.percentile(c_arr, 95)) if c_arr.size else np.nan

            for sc_name, iei_list in scopes:
                grp = (
                    sub_mk[sub_mk["IEI"].isin(iei_list)]
                    .groupby(["method", "night_idx"], as_index=False)[["cl_rel_err", "nmae", "ev_mae", "share_tv", "cov_true_pct"]]
                    .mean()
                )
                soft_v = grp[grp["method"] == "HB_SoftAttr"].sort_values("night_idx")["nmae"].to_numpy()
                for m_name in methods:
                    mdf = grp[grp["method"] == m_name].sort_values("night_idx")
                    nm = mdf["nmae"].to_numpy()
                    diff = nm - soft_v
                    nm_b = np.mean(nm[idx], axis=1)
                    df_b = np.mean(diff[idx], axis=1)
                    boot_rows.append(
                        {
                            "scope": sc_name,
                            "model": mod,
                            "K": k_sz,
                            "n_groups": n_g,
                            "method": m_name,
                            "cl_rel_err_med_pct": float(np.median(mdf["cl_rel_err"])),
                            "nmae_mean_pct": float(np.mean(nm)),
                            "nmae_ci_lo": float(np.percentile(nm_b, 2.5)),
                            "nmae_ci_hi": float(np.percentile(nm_b, 97.5)),
                            "ev_mae_mean": float(np.mean(mdf["ev_mae"])),
                            "share_tv_mean": float(np.mean(mdf["share_tv"])),
                            "cov_true_med_pct": float(np.median(mdf["cov_true_pct"])),
                            "delta_vs_soft_pp": float(np.mean(diff)),
                            "delta_ci_lo": float(np.percentile(df_b, 2.5)),
                            "delta_ci_hi": float(np.percentile(df_b, 97.5)),
                            "cond95_dense": cond95 if m_name == "HB_SoftAttr" else np.nan,
                        }
                    )
    df_ab = pd.DataFrame(boot_rows)
    df_ab.to_csv(out_dir / "sensitivity_schemeB_attribution_ablation.csv", index=False)

    # 2. Lag Perturbation Audit (delta in [-9, +9]s, Dense IEI<=20s, additive K=4 & K=8)
    lag_rows = []
    for k_sz in k_sizes:
        perm = np.random.default_rng(42).permutation(len(unique_kerns))
        shuffled = [unique_kerns[int(i)] for i in perm]
        n_groups = len(shuffled) // k_sz
        groups = [shuffled[g * k_sz : (g + 1) * k_sz] for g in range(n_groups)]
        nights = []
        for iei in dense_ieis:
            for g_idx, grp in enumerate(groups):
                seed_g = 100000 + k_sz * 10000 + int(iei) * 100 + g_idx
                rec, _b0, _dt, gt = s10._build_disjoint_night(grp, iei, "additive", seed_g, cfg)
                b_env = compute_upper_envelope_baseline(rec.spo2_clean, rec.is_sleep, rec.valid_events, cfg)
                nights.append((rec, b_env, gt, float(np.sum(gt))))
        for delta in (-9.0, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0):
            s_v, n_v = [], []
            for rec, b_env, gt, gt_tot in nights:
                rs = compute_soft_attribution_hb(rec, cfg, b_env=b_env, tau_shift_sec=delta, rule="soft")
                rn = compute_deconvolution_hb(rec, cfg, b_env=b_env, ridge_lambda_override=0.0, tau_shift_sec=delta)["HB_Deconv_NNLS"]
                s_v.append(float(np.sum(np.abs(rs.event_areas_pct_sec - gt))) / gt_tot * 100.0)
                n_v.append(float(np.sum(np.abs(rn.event_areas_pct_sec - gt))) / gt_tot * 100.0)
            lag_rows.append({"model": "additive", "K": k_sz, "delta_sec": delta, "soft_nmae_pct": float(np.mean(s_v)), "nnls_nmae_pct": float(np.mean(n_v))})
    pd.DataFrame(lag_rows).to_csv(out_dir / "sensitivity_schemeB_lag_perturbation.csv", index=False)

    # 3. Real-Cohort Cluster Conservation Parity & Event Share Shift
    parity_rows = []
    for label, recs in [("Challenge2018_Test", c_test), ("UCDDB", u_recs)]:
        hb_s, hb_n, hb_a, stv_sn, stv_sa, cov_b_l, cov_a_l = [], [], [], [], [], [], []
        tot_cl = 0
        max_hb_diff = 0.0
        for rec in recs:
            if not rec.valid_events or rec.tst_hours <= 0:
                continue
            b_env = compute_upper_envelope_baseline(rec.spo2_clean, rec.is_sleep, rec.valid_events, cfg)
            rs = compute_soft_attribution_hb(rec, cfg, b_env=b_env, rule="soft")
            rn = compute_deconvolution_hb(rec, cfg, b_env=b_env, ridge_lambda_override=0.0)["HB_Deconv_NNLS"]
            ra = compute_adaptive_seg_hb(rec, cfg, b_env=b_env, use_orig_baseline=False)
            hb_s.append(rs.hb_pct_min_per_h)
            hb_n.append(rn.hb_pct_min_per_h)
            hb_a.append(ra.hb_pct_min_per_h)
            max_hb_diff = max(max_hb_diff, abs(rs.hb_pct_min_per_h - rn.hb_pct_min_per_h))
            tot_cl += int(rs.diagnostics["n_clusters"])
            stv_sn.append(_share_tv(rs.event_areas_pct_sec, rn.event_areas_pct_sec))
            stv_sa.append(_share_tv(rs.event_areas_pct_sec, ra.event_areas_pct_sec))

            spo2_f = np.asarray(rec.spo2_clean, dtype=np.float64)
            b_f = np.asarray(b_env, dtype=np.float64)
            fin = np.isfinite(spo2_f) & np.isfinite(b_f)
            d_raw = np.where(fin, np.maximum(0.0, b_f - spo2_f), 0.0)
            mask_a = np.zeros(len(d_raw), dtype=bool)
            for l_i, r_i in ra.event_windows:
                mask_a[max(0, l_i) : min(len(d_raw), r_i)] = True
            u_all = (rs.diagnostics["cluster_union_mask"] | mask_a) & fin
            denom = float(np.sum(d_raw[u_all]))
            if denom > 1e-9:
                cov_b_l.append(float(np.sum(d_raw[rs.diagnostics["support_mask"] & u_all]) / denom * 100.0))
                cov_a_l.append(float(np.sum(d_raw[mask_a & u_all]) / denom * 100.0))

        parity_rows.append(
            {
                "cohort": label,
                "n_active_subjects": len(hb_s),
                "total_clusters": tot_cl,
                "max_abs_hb_diff_soft_vs_nnls": max_hb_diff,
                "icc_soft_vs_a": icc_absolute_agreement(np.array(hb_s), np.array(hb_a))["icc"],
                "icc_nnls_vs_a": icc_absolute_agreement(np.array(hb_n), np.array(hb_a))["icc"],
                "icc_soft_vs_nnls": icc_absolute_agreement(np.array(hb_s), np.array(hb_n))["icc"],
                "share_tv_soft_vs_nnls_med": float(np.median(stv_sn)),
                "share_tv_soft_vs_a_med": float(np.median(stv_sa)),
                "cov_B_union_med_pct": float(np.median(cov_b_l)),
                "cov_A_union_med_pct": float(np.median(cov_a_l)),
            }
        )
    df_p = pd.DataFrame(parity_rows)
    df_p.to_csv(out_dir / "sensitivity_schemeB_real_parity.csv", index=False)
    print("Saved Scheme B attribution ablation, lag perturbation, and real parity CSVs.")
    print(df_p.to_string(index=False))


if __name__ == "__main__":
    main()
