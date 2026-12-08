"""Shared 3-parameter physiological apnea-oximetry kernel and NNLS ablation (`HB_Deconv_NNLS`).

Provides:
  - `asymmetric_apnea_basis`: Unit-area 3-parameter asymmetric physiological response kernel
    (apparent delay `tau_circ`, ramp exponent `p_ramp`, exponential recovery `tau_rec`),
    shared by Scheme B (`HB_SoftAttr` in `soft_attribution.py`) and same-kernel ablations.
  - `fit_subject_apnea_kernel`: Unsupervised per-subject nonlinear least-squares kernel fit
    from the central lobe of the full-night ensemble deficit profile.
  - `compute_deconvolution_hb`: Same-kernel non-negative least-squares (NNLS) ablation
    comparator (`HB_Deconv_NNLS`, default unregularized `ridge_lambda = 0.0`) with cluster-sum
    calibration over the identical active support `T_m`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares, nnls

from osa_hb_attr.algorithms.azarbarzin import compute_subject_search_window
from osa_hb_attr.config import HBResult, RespiratoryEvent, SpO2Record
from osa_hb_attr.preprocessing.spo2_clean import compute_upper_envelope_baseline


def asymmetric_apnea_basis(
    n_grid: int,
    start_rel: float,
    end_rel: float,
    tau_circ: float,
    p_ramp: float,
    tau_rec: float,
    disp_sigma: float = 2.0,
) -> np.ndarray:
    """Unit-area physiological asymmetric oxygen-deficit basis phi_i(t) for one respiratory event."""
    t = np.arange(n_grid, dtype=np.float64)
    t_peak = end_rel + tau_circ
    t_on = min(start_rel + tau_circ, t_peak - 6.0)
    ramp_len = max(6.0, t_peak - t_on)

    raw = np.zeros(n_grid, dtype=np.float64)
    ramp_mask = (t >= t_on) & (t <= t_peak)
    if np.any(ramp_mask):
        frac = (t[ramp_mask] - t_on) / ramp_len
        raw[ramp_mask] = np.power(np.clip(frac, 0.0, 1.0), p_ramp)

    rec_mask = t > t_peak
    if np.any(rec_mask):
        raw[rec_mask] = np.exp(-(t[rec_mask] - t_peak) / max(1.5, tau_rec))

    if disp_sigma > 0.2 and n_grid >= 5:
        raw = gaussian_filter1d(raw, sigma=disp_sigma, mode="nearest")

    mx = float(np.max(raw))
    if mx > 1e-12:
        raw[raw < 0.005 * mx] = 0.0

    total = float(np.sum(raw))
    if total > 1e-12:
        raw /= total
    return raw


def fit_subject_apnea_kernel(
    spo2_clean: np.ndarray,
    deficit: np.ndarray,
    events: list[RespiratoryEvent],
    cfg: dict[str, Any],
) -> tuple[tuple[float, float, float], bool]:
    """Unsupervised per-subject identification of (tau_circ, p_ramp, tau_rec) from full-night ensemble."""
    default_params = (16.0, 1.2, 6.0)
    n_ev = len(events)
    if n_ev < 5:
        return default_params, True

    # Anchor primary lag from full-night ensemble nadir (highest SNR, immune to outlier subsets)
    _, _, _, _, u_min_ens, ens_fb = compute_subject_search_window(spo2_clean, events, cfg)
    u_lag_anchor = float(np.clip(16.0 if ens_fb else u_min_ens, 5.0, 40.0))

    med_dur = float(np.clip(np.median([e.duration_sec for e in events]), 10.0, 40.0))
    pre = int(round(med_dur)) + 15
    post = int(min(55, round(u_lag_anchor) + 28))
    u_grid = np.arange(-pre, post + 1, dtype=int)
    n_len = len(deficit)
    segs = np.full((n_ev, len(u_grid)), np.nan, dtype=np.float64)

    for r, ev in enumerate(events):
        t0 = int(round(ev.end_sec))
        src_lo = max(0, t0 - pre)
        src_hi = min(n_len, t0 + post + 1)
        dst_lo = src_lo - (t0 - pre)
        dst_hi = dst_lo + (src_hi - src_lo)
        if dst_hi > dst_lo:
            segs[r, dst_lo:dst_hi] = deficit[src_lo:src_hi]

    with np.errstate(all="ignore"):
        ens_d = np.nanmean(segs, axis=0)

    valid = np.isfinite(ens_d)
    if np.sum(valid) < 20 or float(np.nanmax(ens_d)) < 0.5:
        return default_params, True

    dcfg = cfg["deconvolution"]
    tau_min, tau_max = float(dcfg["tau_circ_bounds_sec"][0]), float(dcfg["tau_circ_bounds_sec"][1])
    p_min, p_max = float(dcfg["p_ramp_bounds"][0]), float(dcfg["p_ramp_bounds"][1])
    rec_min, rec_max = float(dcfg["tau_rec_bounds_sec"][0]), float(dcfg["tau_rec_bounds_sec"][1])

    # Primary peak tightly anchored around full-night u_lag_anchor (+/- 6s)
    lag_lo = max(tau_min, u_lag_anchor - 6.0)
    lag_hi = min(tau_max, u_lag_anchor + 6.0)
    lag_mask = valid & (u_grid >= lag_lo) & (u_grid <= lag_hi)
    if not np.any(lag_mask):
        return default_params, True
    lag_idx = np.where(lag_mask)[0]
    peak_pos = lag_idx[int(np.argmax(ens_d[lag_idx]))]
    u_peak_init = float(np.clip(u_grid[peak_pos], lag_lo, lag_hi))

    # Central lobe between nearest surrounding local minima (isolates single cycle from periodic neighbors)
    left_min_pos = int(np.argmin(ens_d[: peak_pos + 1]))
    right_min_pos = peak_pos + int(np.argmin(ens_d[peak_pos:]))
    for j in range(peak_pos - 1, 1, -1):
        if ens_d[j] <= ens_d[j - 1] and ens_d[j] <= ens_d[j + 1] and ens_d[j] < 0.70 * ens_d[peak_pos]:
            left_min_pos = j
            break
    for j in range(peak_pos + 1, len(ens_d) - 2):
        if ens_d[j] <= ens_d[j - 1] and ens_d[j] <= ens_d[j + 1] and ens_d[j] < 0.70 * ens_d[peak_pos]:
            right_min_pos = j
            break

    fit_mask = valid & (np.arange(len(u_grid)) >= left_min_pos) & (np.arange(len(u_grid)) <= right_min_pos)
    if int(np.sum(fit_mask)) < 12:
        fit_mask = valid & (u_grid >= -int(round(med_dur))) & (u_grid <= post)

    y_obs = ens_d[fit_mask]
    floor_val = float(np.min(y_obs))
    y_fit = np.maximum(0.0, y_obs - floor_val)
    if float(np.max(y_fit)) < 0.5:
        return default_params, True

    grid_len = len(u_grid)
    ev_start_idx = float(pre - med_dur)
    ev_end_idx = float(pre)

    def _residuals(params: np.ndarray) -> np.ndarray:
        tau_c, p_rmp, tau_rc = float(params[0]), float(params[1]), float(params[2])
        phi = asymmetric_apnea_basis(
            grid_len, ev_start_idx, ev_end_idx, tau_c, p_rmp, tau_rc
        )[fit_mask]
        denom = float(np.dot(phi, phi))
        if denom < 1e-12:
            return y_fit
        amp = max(0.0, float(np.dot(phi, y_fit)) / denom)
        return amp * phi - y_fit

    try:
        res = least_squares(
            _residuals,
            x0=np.array([u_peak_init, 1.2, 5.5], dtype=np.float64),
            bounds=([lag_lo, p_min, rec_min], [lag_hi, p_max, rec_max]),
            max_nfev=150,
        )
        return (float(res.x[0]), float(res.x[1]), float(res.x[2])), False
    except Exception:
        return default_params, True


def compute_deconvolution_hb(
    record: SpO2Record,
    cfg: dict[str, Any],
    b_env: np.ndarray | None = None,
    ridge_lambda_override: float | None = None,
    tau_shift_sec: float = 0.0,
) -> dict[str, HBResult]:
    """Run same-kernel NNLS deconvolution ablation (`HB_Deconv_NNLS`) over active support T_m."""
    dcfg = cfg["deconvolution"]
    cluster_gap = float(dcfg["cluster_gap_sec"])
    k_len = int(dcfg["kernel_duration_sec"])
    ridge_lam = float(dcfg.get("ridge_lambda", 0.0) if ridge_lambda_override is None else ridge_lambda_override)
    tau_lo = float(dcfg["tau_circ_bounds_sec"][0])
    tau_hi = float(dcfg["tau_circ_bounds_sec"][1])

    events = record.valid_events
    n_ev = len(events)
    n_len = len(record.spo2_clean)

    if n_ev == 0 or record.tst_hours <= 0 or n_len == 0:
        empty_diag = {
            "tau_circ_sec": np.nan,
            "p_ramp": np.nan,
            "tau_rec_sec": np.nan,
            "kernel_fallback": True,
            "n_clusters": 0,
            "median_cluster_r2": np.nan,
        }
        empty = HBResult(
            method="HB_Deconv_NNLS",
            hb_pct_min_per_h=0.0,
            event_areas_pct_sec=np.array([], dtype=np.float64),
            event_windows=[],
            overlap_event_ratio=0.0,
            diagnostics=empty_diag,
        )
        return {"HB_Deconv_NNLS": empty}

    if b_env is None:
        b_env = compute_upper_envelope_baseline(
            record.spo2_clean, record.is_sleep, events, cfg
        )

    spo2_f = np.asarray(record.spo2_clean, dtype=np.float64)
    b_env_f = np.asarray(b_env, dtype=np.float64)
    deficit = np.where(
        np.isfinite(spo2_f) & np.isfinite(b_env_f),
        np.maximum(0.0, b_env_f - spo2_f),
        np.nan,
    )

    # 1. Subject-specific unsupervised 3-parameter physiological kernel identification
    (tau_circ, p_ramp, tau_rec), used_fb = fit_subject_apnea_kernel(
        record.spo2_clean, deficit, events, cfg
    )
    tau_circ_used = float(np.clip(tau_circ + tau_shift_sec, tau_lo, tau_hi))

    # 2. Partition valid events into independent clusters separated by > cluster_gap
    clusters: list[list[int]] = [[0]]
    for i in range(1, n_ev):
        if (events[i].start_sec - events[i - 1].end_sec) > cluster_gap:
            clusters.append([i])
        else:
            clusters[-1].append(i)

    areas_cal = np.zeros(n_ev, dtype=np.float64)
    windows: list[tuple[int, int]] = [(0, 0)] * n_ev
    cluster_r2s: list[float] = []

    for cl in clusters:
        c_lo = max(0, int(np.floor(events[cl[0]].start_sec)) - 5)
        c_hi = min(n_len, int(np.ceil(events[cl[-1]].end_sec)) + k_len)
        m_len = c_hi - c_lo
        if m_len <= 0:
            continue

        d_seg = deficit[c_lo:c_hi]
        valid = np.isfinite(d_seg)
        if np.sum(valid) < 5:
            continue

        k_ev = len(cl)
        phi_full = np.zeros((m_len, k_ev), dtype=np.float64)
        for col, ev_idx in enumerate(cl):
            ev = events[ev_idx]
            phi_col = asymmetric_apnea_basis(
                m_len,
                ev.start_sec - c_lo,
                ev.end_sec - c_lo,
                tau_circ_used,
                p_ramp,
                tau_rec,
            )
            phi_full[:, col] = phi_col
            nz = np.where(phi_col > 1e-4 * max(1e-12, float(np.max(phi_col))))[0]
            if nz.size > 0:
                windows[ev_idx] = (c_lo + int(nz[0]), c_lo + int(nz[-1]) + 1)
            else:
                windows[ev_idx] = (int(ev.start_sec), int(ev.end_sec) + 1)

        # Restrict regression & calibration strictly to genuine active response support (>= 1% of peak)
        phi_sum = np.sum(phi_full, axis=1)
        phi_peak = float(np.max(phi_sum)) if phi_sum.size > 0 else 0.0
        active = valid & (phi_sum > 0.01 * phi_peak) if phi_peak > 1e-12 else np.zeros(m_len, dtype=bool)
        if np.sum(active) < 5:
            continue

        phi_v = phi_full[active]
        y_v = d_seg[active]

        diag_scale = float(np.mean(np.sum(phi_v * phi_v, axis=0)))
        if diag_scale <= 1e-12:
            continue
        if ridge_lam > 0.0:
            reg = np.sqrt(ridge_lam * diag_scale)
            phi_aug = np.vstack([phi_v, reg * np.eye(k_ev, dtype=np.float64)])
            y_aug = np.concatenate([y_v, np.zeros(k_ev, dtype=np.float64)])
            a_hat, _ = nnls(phi_aug, y_aug)
        else:
            a_hat, _ = nnls(phi_v, y_v)

        y_pred = np.einsum("ij,j->i", phi_v, a_hat)
        ss_res = float(np.sum((y_v - y_pred) ** 2))
        ss_tot = float(np.sum((y_v - float(np.mean(y_v))) ** 2))
        if ss_tot > 1e-9:
            cluster_r2s.append(1.0 - ss_res / ss_tot)

        obs_cluster_area = float(np.sum(y_v))
        sum_a = float(np.sum(a_hat))
        if sum_a > 1e-9:
            areas_cal[cl] = a_hat * (obs_cluster_area / sum_a)
        else:
            areas_cal[cl] = 0.0

    hb_cal = float(np.sum(areas_cal) / (60.0 * record.tst_hours))
    med_r2 = float(np.median(cluster_r2s)) if cluster_r2s else np.nan

    diag = {
        "tau_circ_sec": tau_circ,
        "p_ramp": p_ramp,
        "tau_rec_sec": tau_rec,
        "kernel_fallback": used_fb,
        "n_clusters": len(clusters),
        "median_cluster_r2": med_r2,
    }
    res_cal = HBResult(
        method="HB_Deconv_NNLS",
        hb_pct_min_per_h=hb_cal,
        event_areas_pct_sec=areas_cal,
        event_windows=windows,
        overlap_event_ratio=0.0,
        diagnostics=diag,
    )
    return {"HB_Deconv_NNLS": res_cal}
