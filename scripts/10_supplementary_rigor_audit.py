#!/usr/bin/env python3
"""Supplementary Methodological Rigor Audits (Zero New Data Required).

Generates five reproducible CSV tables in `paper/tables/`:
  1. `sensitivity_full_grid_subject_disjoint.csv`:
     Full-grid strictly subject-disjoint (zero kernel reuse, zero source-subject
     overlap across nights) benchmark across ALL IEIs {5,10,15,20,30,60}s,
     K in {4 (n=132 independent nights), 8 (n=66 independent nights)}, and
     Model 1 (Additive) vs Model 2 (Phenomenological Soft-Saturated), with
     10,000-replicate paired bootstrap 95% CIs across independent patient groups.
  2. `sensitivity_coverage_audit.csv`:
     Decouples Scheme A zero double-counting (CR === 1.000) from strictly
     non-circular independent Coverage completeness and unassigned shallow-tail
     fraction on both subject-disjoint synthetic ground truth and real clinical PSGs.
  3. `sensitivity_nan_and_indep_coverage.csv`:
     Preserved >5 s NaN gap impact audit and independent union-deficit Coverage
     on Challenge 2018 held-out test (n=790) and UCDDB (n=25).
  4. `sensitivity_lag_jitter.csv`:
     Within-subject event-to-event circulation-lag jitter SD (t_nadir,i - t_end,i).
  5. `sensitivity_acquisition_stress.csv`:
     Five-arm acquisition stress test on the 66 strictly subject-disjoint nights
     (K=8, IEI=10s, Models 1 & 2): Baseline, Elevated Noise (sigma=0.50%),
     Doubled Drift (+/-0.70%), 3 s Sample-and-Hold + 1% Quantization, and Combined.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT / "src"))

from osa_hb_attr.algorithms.adaptive_seg import compute_adaptive_seg_hb
from osa_hb_attr.algorithms.azarbarzin import compute_azarbarzin_suite
from osa_hb_attr.algorithms.deconvolution import asymmetric_apnea_basis, compute_deconvolution_hb
from osa_hb_attr.algorithms.soft_attribution import compute_soft_attribution_hb
from osa_hb_attr.config import RespiratoryEvent, SpO2Record, load_config
from osa_hb_attr.evaluation.metrics import (
    error_reduction_rate,
    paired_wilcoxon_with_effect_size,
)
from osa_hb_attr.io.ucddb import load_record_parquet
from osa_hb_attr.preprocessing.spo2_clean import compute_upper_envelope_baseline
from osa_hb_attr.simulation.semi_synthetic import IsolatedKernel, extract_isolated_kernels


def _load_records(proc_root: Path, dataset: str, keep_ids: set[str] | None = None) -> list[SpO2Record]:
    ds_dir = proc_root / dataset
    df = pd.read_csv(ds_dir / "manifest.csv")
    inc = df[df["included"] == True].sort_values("subject_id")  # noqa: E712
    recs = []
    for sid in inc["subject_id"].tolist():
        if keep_ids is not None and sid not in keep_ids:
            continue
        recs.append(load_record_parquet(sid, dataset, proc_root))
    return recs


def _subject_split_ids(proc_root: Path, dataset: str, dev_ratio: float, seed: int) -> tuple[set[str], set[str]]:
    df = pd.read_csv(proc_root / dataset / "manifest.csv")
    inc = df[df["included"] == True].sort_values("subject_id")  # noqa: E712
    rng = np.random.default_rng(seed)
    dev_ids: set[str] = set()
    for _, gsub in inc.groupby("ahi_group"):
        sids = sorted(gsub["subject_id"].tolist())
        k = max(1, int(round(len(sids) * dev_ratio))) if len(sids) > 1 else 0
        if k > 0:
            dev_ids.update(rng.choice(sids, size=k, replace=False).tolist())
    all_ids = set(inc["subject_id"].tolist())
    return dev_ids, all_ids - dev_ids


def _build_disjoint_night(
    kerns: list[IsolatedKernel],
    iei_sec: float,
    model: str,
    seed: int,
    cfg: dict[str, Any],
    base_spo2: float = 96.0,
    drift_amp_pct: float = 0.35,
    noise_sd: float = 0.25,
    hold_sec: int = 1,
    quant_step: float = 0.0,
) -> tuple[SpO2Record, np.ndarray, np.ndarray, np.ndarray]:
    """Construct a single-cluster night strictly from distinct-subject kernels (zero reuse)."""
    rng = np.random.default_rng(seed)
    floor_spo2 = float(cfg["simulation"]["soft_sat_floor_spo2"])

    cursor = 360.0
    schedule: list[tuple[IsolatedKernel, float]] = []
    for j, k in enumerate(kerns):
        schedule.append((k, cursor))
        cursor += k.duration_sec + (iei_sec if j < len(kerns) - 1 else 0.0)
    total_sec = int(np.ceil(cursor + 360.0))
    t = np.arange(total_sec, dtype=np.float64)

    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    b_true = base_spo2 + (drift_amp_pct * np.sin(2.0 * np.pi * t / 1800.0 + phase) if drift_amp_pct > 0 else 0.0)

    n_ev = len(schedule)
    comp = np.zeros((n_ev, total_sec), dtype=np.float64)
    events: list[RespiratoryEvent] = []
    for idx, (kern, start_s) in enumerate(schedule):
        s_idx = int(round(start_s))
        prof = kern.deficit_profile
        e_idx = min(total_sec, s_idx + len(prof))
        comp[idx, s_idx:e_idx] = prof[: e_idx - s_idx]
        events.append(
            RespiratoryEvent(
                event_id=idx,
                start_sec=start_s,
                end_sec=start_s + kern.duration_sec,
                event_type=kern.event_type,
                sleep_stage_at_end=2,
                valid_for_hb=True,
            )
        )

    raw_sum = np.sum(comp, axis=0)
    if model == "additive":
        max_allow = float(np.min(b_true) - 58.0)
        peak_def = float(np.max(raw_sum))
        if peak_def > max_allow > 0:
            gamma = max_allow / peak_def
            comp *= gamma
            raw_sum *= gamma
        d_true = raw_sum
        gt_areas = np.sum(comp, axis=1)
    else:
        d_max = np.maximum(10.0, b_true - floor_spo2)
        d_true = d_max * np.tanh(raw_sum / d_max)
        ratio = np.divide(d_true, raw_sum, out=np.zeros_like(d_true), where=raw_sum > 1e-12)
        gt_areas = np.sum(comp * ratio[None, :], axis=1)

    noise = rng.normal(0.0, noise_sd, size=total_sec) if noise_sd > 0 else np.zeros(total_sec)
    spo2_obs = np.clip(b_true - d_true + noise, 55.0, 100.0)

    if hold_sec > 1:
        # Hardware sample-and-hold staircasing (e.g., 3 s hold)
        idx_hold = (np.arange(total_sec) // hold_sec) * hold_sec
        spo2_obs = spo2_obs[idx_hold]
    if quant_step > 0:
        spo2_obs = np.clip(np.round(spo2_obs / quant_step) * quant_step, 55.0, 100.0)

    rec = SpO2Record(
        subject_id=f"disjoint_{model}_k{n_ev}_iei{int(iei_sec)}_s{seed}",
        dataset="disjoint_syn",
        spo2_raw=spo2_obs.astype(np.float32),
        spo2_clean=spo2_obs.astype(np.float32),
        is_artifact=np.zeros(total_sec, dtype=bool),
        sleep_stage=np.full(total_sec, 2, dtype=np.int8),
        is_sleep=np.ones(total_sec, dtype=bool),
        events=events,
        fs_hz=1.0,
    )
    return rec, b_true, d_true, gt_areas


def _paired_boot_err_ci(
    base_abs_err: np.ndarray,
    prop_abs_err: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """10,000-rep paired bootstrap CI for Error Reduction Rate (%) across independent units."""
    rng = np.random.default_rng(seed)
    n = len(base_abs_err)
    idx = rng.integers(0, n, size=(n_boot, n))
    b_m = np.mean(base_abs_err[idx], axis=1)
    p_m = np.mean(prop_abs_err[idx], axis=1)
    errs = np.where(b_m > 1e-12, (b_m - p_m) / b_m * 100.0, 0.0)
    pt = error_reduction_rate(float(np.mean(base_abs_err)), float(np.mean(prop_abs_err)))
    lo, hi = np.percentile(errs, [2.5, 97.5])
    return float(pt), float(lo), float(hi)


def _eval_one_night(rec: SpO2Record, d_true: np.ndarray, gt_areas: np.ndarray, cfg: dict[str, Any]) -> dict[str, Any]:
    conv = compute_azarbarzin_suite(rec, cfg)
    b_env = conv["b_env"]
    aseg = compute_adaptive_seg_hb(rec, cfg, b_env=b_env, use_orig_baseline=False)
    soft = compute_soft_attribution_hb(rec, cfg, b_env=b_env, rule="soft")
    dec = compute_deconvolution_hb(rec, cfg, b_env=b_env, ridge_lambda_override=0.0)

    gt_tot = float(np.sum(gt_areas))
    gt_hb = gt_tot / (60.0 * rec.tst_hours)

    out: dict[str, Any] = {"gt_hb": gt_hb, "gt_tot": gt_tot}
    for m_key, res in [
        ("HB_Orig_Overlap", conv["HB_Orig_Overlap"]),
        ("HB_Orig_Trunc", conv["HB_Orig_Trunc"]),
        ("HB_AdaptSeg", aseg),
        ("HB_Deconv_NNLS", dec["HB_Deconv_NNLS"]),
        ("HB_SoftAttr", soft),
    ]:
        cl_tot = float(np.sum(res.event_areas_pct_sec))
        out[f"{m_key}_cl_abs_rel"] = abs(cl_tot - gt_tot) / gt_tot * 100.0 if gt_tot > 0 else 0.0
        out[f"{m_key}_cl_rel_bias"] = (cl_tot - gt_tot) / gt_tot * 100.0 if gt_tot > 0 else 0.0
        out[f"{m_key}_hb_abs_err"] = abs(res.hb_pct_min_per_h - gt_hb)
        out[f"{m_key}_ev_mae"] = float(np.mean(np.abs(res.event_areas_pct_sec - gt_areas)))
        out[f"{m_key}_ev_nmae"] = float(np.sum(np.abs(res.event_areas_pct_sec - gt_areas)) / gt_tot * 100.0) if gt_tot > 0 else 0.0

    # Exact Scheme A true-deficit physical coverage (ZERO baseline circularity!)
    mask_a = np.zeros(len(d_true), dtype=bool)
    for l_i, r_i in aseg.event_windows:
        mask_a[max(0, l_i) : min(len(d_true), r_i)] = True
    true_cov_pct = float(np.sum(d_true[mask_a]) / np.sum(d_true) * 100.0) if float(np.sum(d_true)) > 0 else 100.0

    # Scheme A coverage of observed D_env within the true active support (d_true > 0)
    d_env = np.maximum(0.0, b_env - rec.spo2_clean)
    act_true = d_true > 0.0
    env_tot_act = float(np.sum(d_env[act_true]))
    env_cov_pct = float(np.sum(d_env[mask_a & act_true]) / env_tot_act * 100.0) if env_tot_act > 0 else 100.0

    out["aseg_true_coverage_pct"] = true_cov_pct
    out["aseg_env_coverage_pct"] = env_cov_pct
    return out


def run_exp1_and_exp2_syn(
    unique_kerns: list[IsolatedKernel],
    cfg: dict[str, Any],
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Experiment 1 (Full-Grid Strictly Subject-Disjoint) + Experiment 2a (Synthetic Coverage)."""
    ieis = [5.0, 10.0, 15.0, 20.0, 30.0, 60.0]
    models = ["additive", "soft_saturated"]
    k_sizes = [4, 8]

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(unique_kerns))
    shuffled = [unique_kerns[int(i)] for i in perm]

    cell_rows = []
    cov_syn_rows = []

    for k_sz in k_sizes:
        n_nights = len(shuffled) // k_sz
        groups = [shuffled[g * k_sz : (g + 1) * k_sz] for g in range(n_nights)]
        # Verify strict zero subject reuse across all groups
        used_subjs = [k.source_subject_id for grp in groups for k in grp]
        assert len(used_subjs) == len(set(used_subjs)), "Subject reuse detected!"

        for mod in models:
            # Store per-night dense-cluster (IEI <= 20s) averaged metrics for subject-level summary
            dense_store: dict[str, list[np.ndarray]] = {
                m: [] for m in ["HB_Orig_Overlap", "HB_Orig_Trunc", "HB_AdaptSeg", "HB_Deconv_NNLS", "HB_SoftAttr"]
            }
            dense_cl_store: dict[str, list[np.ndarray]] = {
                m: [] for m in ["HB_Orig_Overlap", "HB_Orig_Trunc", "HB_AdaptSeg", "HB_Deconv_NNLS", "HB_SoftAttr"]
            }
            dense_ev_store: dict[str, list[np.ndarray]] = {
                m: [] for m in ["HB_Orig_Overlap", "HB_Orig_Trunc", "HB_AdaptSeg", "HB_Deconv_NNLS", "HB_SoftAttr"]
            }

            for iei in ieis:
                res_list = []
                for g_idx, grp in enumerate(groups):
                    seed_g = 100000 + k_sz * 10000 + (0 if mod == "additive" else 5000) + int(iei) * 100 + g_idx
                    rec, _b0, d_true, gt_areas = _build_disjoint_night(grp, iei, mod, seed_g, cfg)
                    res_list.append(_eval_one_night(rec, d_true, gt_areas, cfg))
                df_cell = pd.DataFrame(res_list)

                if iei <= 20.0:
                    for m in dense_store:
                        dense_store[m].append(df_cell[f"{m}_hb_abs_err"].to_numpy())
                        dense_cl_store[m].append(df_cell[f"{m}_cl_abs_rel"].to_numpy())
                        dense_ev_store[m].append(df_cell[f"{m}_ev_mae"].to_numpy())

                # Coverage audit row (for K=8 across all IEIs)
                if k_sz == 8:
                    cov_t = df_cell["aseg_true_coverage_pct"].to_numpy()
                    cov_e = df_cell["aseg_env_coverage_pct"].to_numpy()
                    cov_syn_rows.append(
                        {
                            "cohort_or_regime": f"Disjoint_{mod}_K8_IEI{int(iei)}s",
                            "n_units": n_nights,
                            "coverage_med_pct": float(np.median(cov_t)),
                            "coverage_iqr_pct": float(np.percentile(cov_t, 75) - np.percentile(cov_t, 25)),
                            "unassigned_tail_med_pct": float(100.0 - np.median(cov_t)),
                            "env_coverage_med_pct": float(np.median(cov_e)),
                        }
                    )

                for m in ["HB_AdaptSeg", "HB_SoftAttr", "HB_Deconv_NNLS"]:
                    err_ov, ov_lo, ov_hi = _paired_boot_err_ci(
                        df_cell["HB_Orig_Overlap_hb_abs_err"].to_numpy(),
                        df_cell[f"{m}_hb_abs_err"].to_numpy(),
                    )
                    err_tr, tr_lo, tr_hi = _paired_boot_err_ci(
                        df_cell["HB_Orig_Trunc_hb_abs_err"].to_numpy(),
                        df_cell[f"{m}_hb_abs_err"].to_numpy(),
                    )
                    w_ov = paired_wilcoxon_with_effect_size(
                        df_cell[f"{m}_cl_abs_rel"].to_numpy(),
                        df_cell["HB_Orig_Overlap_cl_abs_rel"].to_numpy(),
                    )
                    w_tr = paired_wilcoxon_with_effect_size(
                        df_cell[f"{m}_cl_abs_rel"].to_numpy(),
                        df_cell["HB_Orig_Trunc_cl_abs_rel"].to_numpy(),
                    )
                    cell_rows.append(
                        {
                            "scope": f"IEI={int(iei)}s",
                            "model": mod,
                            "cluster_size_K": k_sz,
                            "n_independent_nights": n_nights,
                            "n_unique_subjects": n_nights * k_sz,
                            "method": m,
                            "cl_abs_rel_med_pct": float(df_cell[f"{m}_cl_abs_rel"].median()),
                            "hb_mae": float(df_cell[f"{m}_hb_abs_err"].mean()),
                            "ev_mae": float(df_cell[f"{m}_ev_mae"].mean()),
                            "err_vs_ov_pct": err_ov,
                            "err_vs_ov_ci_lo": ov_lo,
                            "err_vs_ov_ci_hi": ov_hi,
                            "p_vs_ov": w_ov["p_value"],
                            "r_vs_ov": w_ov["rank_biserial_r"],
                            "err_vs_tr_pct": err_tr,
                            "err_vs_tr_ci_lo": tr_lo,
                            "err_vs_tr_ci_hi": tr_hi,
                            "p_vs_tr": w_tr["p_value"],
                            "r_vs_tr": w_tr["rank_biserial_r"],
                        }
                    )

            # Night-level strictly independent dense summary (IEI <= 20s averaged within each independent subject group)
            ov_dense_unit = np.mean(np.vstack(dense_store["HB_Orig_Overlap"]), axis=0)
            tr_dense_unit = np.mean(np.vstack(dense_store["HB_Orig_Trunc"]), axis=0)
            ov_cl_unit = np.mean(np.vstack(dense_cl_store["HB_Orig_Overlap"]), axis=0)
            tr_cl_unit = np.mean(np.vstack(dense_cl_store["HB_Orig_Trunc"]), axis=0)

            for m in ["HB_AdaptSeg", "HB_SoftAttr", "HB_Deconv_NNLS"]:
                m_hb_unit = np.mean(np.vstack(dense_store[m]), axis=0)
                m_cl_unit = np.mean(np.vstack(dense_cl_store[m]), axis=0)
                m_ev_unit = np.mean(np.vstack(dense_ev_store[m]), axis=0)
                err_ov, ov_lo, ov_hi = _paired_boot_err_ci(ov_dense_unit, m_hb_unit)
                err_tr, tr_lo, tr_hi = _paired_boot_err_ci(tr_dense_unit, m_hb_unit)
                w_ov = paired_wilcoxon_with_effect_size(m_cl_unit, ov_cl_unit)
                w_tr = paired_wilcoxon_with_effect_size(m_cl_unit, tr_cl_unit)
                cell_rows.append(
                    {
                        "scope": "Dense_IEI<=20s_SubjectUnit",
                        "model": mod,
                        "cluster_size_K": k_sz,
                        "n_independent_nights": n_nights,
                        "n_unique_subjects": n_nights * k_sz,
                        "method": m,
                        "cl_abs_rel_med_pct": float(np.median(m_cl_unit)),
                        "hb_mae": float(np.mean(m_hb_unit)),
                        "ev_mae": float(np.mean(m_ev_unit)),
                        "err_vs_ov_pct": err_ov,
                        "err_vs_ov_ci_lo": ov_lo,
                        "err_vs_ov_ci_hi": ov_hi,
                        "p_vs_ov": w_ov["p_value"],
                        "r_vs_ov": w_ov["rank_biserial_r"],
                        "err_vs_tr_pct": err_tr,
                        "err_vs_tr_ci_lo": tr_lo,
                        "err_vs_tr_ci_hi": tr_hi,
                        "p_vs_tr": w_tr["p_value"],
                        "r_vs_tr": w_tr["rank_biserial_r"],
                    }
                )

    df_exp1 = pd.DataFrame(cell_rows)
    df_exp1.to_csv(out_dir / "sensitivity_full_grid_subject_disjoint.csv", index=False)
    return df_exp1, pd.DataFrame(cov_syn_rows)


def run_exp2_real_coverage_nan_and_jitter(
    records: list[SpO2Record],
    label: str,
    cohort_key: str,
    cfg: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Audit Scheme A strictly non-circular independent coverage, >5 s NaN gap impact,
    and within-subject event-to-event circulation-lag jitter SD on real PSGs.

    Independent Coverage follows Section 2.5 exactly:
        Coverage = sum_{t in U cap C} D(t) / sum_{t in C} D(t),
    where U = union_i [l_i, r_i) is Scheme A's assigned support and C is Scheme B's
    independent active physiological kernel support.
    """
    dcfg = cfg["deconvolution"]
    cluster_gap = float(dcfg["cluster_gap_sec"])
    k_len = int(dcfg["kernel_duration_sec"])

    indep_cov_vals: list[float] = []
    nan_subjects = 0
    total_events = 0
    nan_events = 0
    total_integ_sec = 0
    nan_integ_sec = 0
    hb_shifts_all: list[float] = []
    hb_shifts_affected: list[float] = []
    lag_jitter_sds: list[float] = []

    for rec in records:
        events = rec.valid_events
        if not events:
            hb_shifts_all.append(0.0)
            continue
        b_env = compute_upper_envelope_baseline(rec.spo2_clean, rec.is_sleep, events, cfg)
        aseg = compute_adaptive_seg_hb(rec, cfg, b_env=b_env, use_orig_baseline=False)
        dec = compute_soft_attribution_hb(rec, cfg, b_env=b_env, rule="soft")
        tau_c = float(dec.diagnostics.get("tau_circ_sec", 16.0))
        p_r = float(dec.diagnostics.get("p_ramp", 1.2))
        tau_rc = float(dec.diagnostics.get("tau_rec_sec", 6.0))
        if not np.isfinite(tau_c):
            tau_c, p_r, tau_rc = 16.0, 1.2, 6.0

        spo2_f = np.asarray(rec.spo2_clean, dtype=np.float64)
        b_env_f = np.asarray(b_env, dtype=np.float64)
        d_raw = np.where(np.isfinite(spo2_f) & np.isfinite(b_env_f), np.maximum(0.0, b_env_f - spo2_f), 0.0)
        n_len = len(d_raw)

        # Within-subject event-to-event circulation-lag jitter SD (for subjects with >= 5 valid events)
        if len(events) >= 5 and "nadirs_sec" in aseg.diagnostics:
            nadirs = np.asarray(aseg.diagnostics["nadirs_sec"], dtype=np.float64)
            ends = np.array([e.end_sec for e in events], dtype=np.float64)
            lag_jitter_sds.append(float(np.std(nadirs - ends, ddof=1)))

        # Scheme A union mask & >5 s preserved NaN gap audit
        mask_a = np.zeros(n_len, dtype=bool)
        subj_has_nan = False
        affected_area = 0.0
        for idx, (l_i, r_i) in enumerate(aseg.event_windows):
            lo, hi = max(0, l_i), min(n_len, r_i)
            mask_a[lo:hi] = True
            total_events += 1
            if hi > lo:
                seg_nan = ~np.isfinite(spo2_f[lo:hi])
                total_integ_sec += hi - lo
                n_nan_s = int(np.sum(seg_nan))
                if n_nan_s > 0:
                    nan_events += 1
                    nan_integ_sec += n_nan_s
                    subj_has_nan = True
                    affected_area += float(aseg.event_areas_pct_sec[idx])

        tot_area = float(np.sum(aseg.event_areas_pct_sec))
        if subj_has_nan:
            nan_subjects += 1
            shift_pct = (affected_area / tot_area * 100.0) if tot_area > 1e-9 else 0.0
            hb_shifts_all.append(shift_pct)
            hb_shifts_affected.append(shift_pct)
        else:
            hb_shifts_all.append(0.0)

        # Independent active physiological response support C (Scheme B kernel support)
        clusters: list[list[int]] = [[0]]
        for idx in range(1, len(events)):
            if (events[idx].start_sec - events[idx - 1].end_sec) > cluster_gap:
                clusters.append([idx])
            else:
                clusters[-1].append(idx)

        mask_ref = np.zeros(n_len, dtype=bool)
        for cl in clusters:
            c_lo = max(0, int(np.floor(events[cl[0]].start_sec)) - 5)
            c_hi = min(n_len, int(np.ceil(events[cl[-1]].end_sec)) + k_len)
            m_len = c_hi - c_lo
            if m_len <= 0:
                continue
            phi_sum = np.zeros(m_len, dtype=np.float64)
            for ev_idx in cl:
                ev = events[ev_idx]
                phi_sum += asymmetric_apnea_basis(m_len, ev.start_sec - c_lo, ev.end_sec - c_lo, tau_c, p_r, tau_rc)
            pk = float(np.max(phi_sum))
            if pk > 1e-12:
                mask_ref[c_lo:c_hi] |= phi_sum > 0.01 * pk

        # Strictly non-circular independent coverage: sum_{U cap C} D(t) / sum_{C} D(t)
        ref_area = float(np.sum(d_raw[mask_ref]))
        if ref_area > 1e-6:
            indep_cov_vals.append(float(np.sum(d_raw[mask_a & mask_ref]) / ref_area * 100.0))

    arr_cov = np.asarray(indep_cov_vals, dtype=np.float64)
    cov_row = {
        "cohort_or_regime": label,
        "n_units": int(len(arr_cov)),
        "coverage_med_pct": float(np.median(arr_cov)),
        "coverage_iqr_pct": float(np.percentile(arr_cov, 75) - np.percentile(arr_cov, 25)),
        "unassigned_tail_med_pct": float(100.0 - np.median(arr_cov)),
        "env_coverage_med_pct": float(np.median(arr_cov)),
    }
    nan_row = {
        "cohort": cohort_key,
        "n_subjects": len(records),
        "nan_subjects": nan_subjects,
        "total_events": total_events,
        "nan_events": nan_events,
        "nan_event_pct": (nan_events / total_events * 100.0) if total_events > 0 else 0.0,
        "nan_time_pct": (nan_integ_sec / total_integ_sec * 100.0) if total_integ_sec > 0 else 0.0,
        "hb_shift_overall_med_pct": float(np.median(hb_shifts_all)) if hb_shifts_all else 0.0,
        "hb_shift_affected_med_pct": float(np.median(hb_shifts_affected)) if hb_shifts_affected else 0.0,
        "indep_cov_med_pct": float(np.median(arr_cov)),
        "indep_cov_iqr_pct": float(np.percentile(arr_cov, 75) - np.percentile(arr_cov, 25)),
        "indep_unassigned_med_pct": float(100.0 - np.median(arr_cov)),
    }
    arr_jit = np.asarray(lag_jitter_sds, dtype=np.float64)
    jitter_row = {
        "cohort": cohort_key,
        "n_subjects_ge5_events": int(len(arr_jit)),
        "lag_jitter_sd_med_sec": float(np.median(arr_jit)) if len(arr_jit) > 0 else np.nan,
        "lag_jitter_sd_iqr_sec": float(np.percentile(arr_jit, 75) - np.percentile(arr_jit, 25)) if len(arr_jit) > 0 else np.nan,
    }
    return cov_row, nan_row, jitter_row


def run_exp3_acquisition_stress(
    unique_kerns: list[IsolatedKernel],
    cfg: dict[str, Any],
    out_dir: Path,
) -> pd.DataFrame:
    """Experiment 3: Five-arm acquisition stress test (noise, drift, 3 s hold + 1% quantization, combined)."""
    rng = np.random.default_rng(42)
    shuffled = [unique_kerns[int(i)] for i in rng.permutation(len(unique_kerns))]
    k_sz = 8
    n_nights = len(shuffled) // k_sz
    groups = [shuffled[g * k_sz : (g + 1) * k_sz] for g in range(n_nights)]

    arms = [
        ("1_Baseline (0.25% noise, ±0.35% drift)", 0.25, 0.35, 1, 0.0),
        ("2_Noise (0.50% noise, ±0.35% drift)", 0.50, 0.35, 1, 0.0),
        ("3_Drift (0.25% noise, ±0.70% drift)", 0.25, 0.70, 1, 0.0),
        ("4_Quantization (3s hold, 1% quant)", 0.25, 0.35, 3, 1.0),
        ("5_Combined (0.50% noise, ±0.70% drift, 3s+1%)", 0.50, 0.70, 3, 1.0),
    ]

    rows = []
    for mod in ["additive", "soft_saturated"]:
        for arm_idx, (arm_name, n_sd, d_amp, h_sec, q_step) in enumerate(arms):
            res_list = []
            failures = 0
            for g_idx, grp in enumerate(groups):
                seed_g = 900000 + (0 if mod == "additive" else 50000) + arm_idx * 1000 + g_idx
                rec, _b0, d_true, gt_areas = _build_disjoint_night(
                    grp, 10.0, mod, seed_g, cfg,
                    drift_amp_pct=d_amp, noise_sd=n_sd, hold_sec=h_sec, quant_step=q_step,
                )
                try:
                    r_eval = _eval_one_night(rec, d_true, gt_areas, cfg)
                    res_list.append(r_eval)
                except Exception:
                    failures += 1
            df_c = pd.DataFrame(res_list)
            fail_rate = failures / n_nights * 100.0
            aseg_cov_med = float(df_c["aseg_true_coverage_pct"].median())

            for m in ["HB_Orig_Overlap", "HB_Orig_Trunc", "HB_AdaptSeg", "HB_SoftAttr"]:
                err_ov = error_reduction_rate(
                    float(df_c["HB_Orig_Overlap_hb_abs_err"].mean()),
                    float(df_c[f"{m}_hb_abs_err"].mean()),
                )
                err_tr = error_reduction_rate(
                    float(df_c["HB_Orig_Trunc_hb_abs_err"].mean()),
                    float(df_c[f"{m}_hb_abs_err"].mean()),
                )
                rows.append(
                    {
                        "model": mod,
                        "arm": arm_name,
                        "n_disjoint_clusters": n_nights,
                        "method": m,
                        "cl_abs_rel_med_pct": float(df_c[f"{m}_cl_abs_rel"].median()),
                        "cl_rel_bias_med_pct": float(df_c[f"{m}_cl_rel_bias"].median()),
                        "hb_mae": float(df_c[f"{m}_hb_abs_err"].mean()),
                        "ev_mae": float(df_c[f"{m}_ev_mae"].mean()),
                        "err_vs_ov_pct": err_ov,
                        "err_vs_tr_pct": err_tr,
                        "scheme_a_cov_med_pct": aseg_cov_med if m == "HB_AdaptSeg" else np.nan,
                        "failure_rate_pct": fail_rate,
                    }
                )

    df_exp3 = pd.DataFrame(rows)
    df_exp3.to_csv(out_dir / "sensitivity_acquisition_stress.csv", index=False)
    return df_exp3


def main() -> None:
    cfg = load_config(PROJ_ROOT / "configs/default.yaml")
    proc_root = (PROJ_ROOT / cfg["paths"]["data_processed"]).resolve()
    out_dir = (PROJ_ROOT / cfg["paths"]["results"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    _, test_ids = _subject_split_ids(
        proc_root, "challenge2018", float(cfg["project"]["dev_split_ratio"]), int(cfg["project"]["random_seed"])
    )
    print(f"Loading Challenge 2018 held-out test ({len(test_ids)} subjects) and UCDDB...")
    c_test_recs = _load_records(proc_root, "challenge2018", test_ids)
    u_recs = _load_records(proc_root, "ucddb")

    all_kerns = extract_isolated_kernels(c_test_recs, cfg)
    # Deterministically select exactly 1 kernel per unique source subject
    rng = np.random.default_rng(42)
    by_subj: dict[str, list[IsolatedKernel]] = {}
    for k in all_kerns:
        by_subj.setdefault(k.source_subject_id, []).append(k)
    unique_kerns = [by_subj[s][int(rng.integers(0, len(by_subj[s])))] for s in sorted(by_subj)]
    print(f"Extracted {len(all_kerns)} kernels across {len(unique_kerns)} unique subjects.")

    print("\n--- Running Exp 1 (Full-Grid Strictly Subject-Disjoint) & Exp 2a (Syn Coverage) ---")
    df1, df2_syn = run_exp1_and_exp2_syn(unique_kerns, cfg, out_dir)
    summ1 = df1[df1["scope"] == "Dense_IEI<=20s_SubjectUnit"]
    print(summ1[["model", "cluster_size_K", "n_independent_nights", "method", "cl_abs_rel_med_pct", "err_vs_ov_pct", "err_vs_ov_ci_lo", "err_vs_ov_ci_hi", "p_vs_ov"]].to_string(index=False))

    print("\n--- Running Exp 2b (Real-Cohort Independent Coverage, NaN Audit & Lag Jitter) ---")
    cov_c, nan_c, jit_c = run_exp2_real_coverage_nan_and_jitter(c_test_recs, "Real_Challenge2018_Test", "Challenge2018_Test", cfg)
    cov_u, nan_u, jit_u = run_exp2_real_coverage_nan_and_jitter(u_recs, "Real_UCDDB", "UCDDB", cfg)
    df2 = pd.concat([df2_syn, pd.DataFrame([cov_c, cov_u])], ignore_index=True)
    df2.to_csv(out_dir / "sensitivity_coverage_audit.csv", index=False)
    df_nan = pd.DataFrame([nan_c, nan_u])
    df_nan.to_csv(out_dir / "sensitivity_nan_and_indep_coverage.csv", index=False)
    df_jit = pd.DataFrame([jit_c, jit_u])
    df_jit.to_csv(out_dir / "sensitivity_lag_jitter.csv", index=False)
    print(df2.to_string(index=False))
    print("\n--- NaN Gap & Independent Coverage Audit ---")
    print(df_nan.to_string(index=False))
    print("\n--- Within-Subject Circulation-Lag Jitter SD ---")
    print(df_jit.to_string(index=False))

    print("\n--- Running Exp 3 (Five-Arm Acquisition Stress Test) ---")
    df3 = run_exp3_acquisition_stress(unique_kerns, cfg, out_dir)
    print(df3.to_string(index=False))
    print("\nALL SUPPLEMENTARY RIGOR AUDITS COMPLETE!")


if __name__ == "__main__":
    main()
