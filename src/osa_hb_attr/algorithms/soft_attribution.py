"""Scheme B: Physiology-Informed Soft Event Attribution (`HB_SoftAttr`).

Shares the 3-parameter unsupervised asymmetric apnea-oximetry response kernel
(tau_circ, p_ramp, tau_rec) with `deconvolution.py`, but replaces event-amplitude
NNLS inversion and post-hoc cluster rescaling with a single-step temporal
Partition of Unity over each cluster's active physiological response support:

    w_i(t) = phi_i(t) / sum_{k in c} phi_k(t),   t in T_c
    A_i    = sum_{t in T_c} w_i(t) * D(t)

where T_c = {t : D(t) finite and sum_k phi_k(t) > 0.01 * max_t sum_k phi_k(t)}.

This formulation:
  1. Requires no event-amplitude optimization or regularization parameter;
  2. Guarantees exact cluster-level conservation sum_{i in c} A_i == sum_{t in T_c} D(t)
     by algebraic identity (sum_i w_i(t) == 1 on T_c) without post-hoc rescaling;
  3. Preserves full observed deficit amplitude outside overlap regions and avoids
     least-squares projection leakage under within-subject circulation-lag jitter.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from osa_hb_attr.algorithms.deconvolution import (
    asymmetric_apnea_basis,
    fit_subject_apnea_kernel,
)
from osa_hb_attr.config import HBResult, SpO2Record
from osa_hb_attr.preprocessing.spo2_clean import compute_upper_envelope_baseline

__all__ = [
    "asymmetric_apnea_basis",
    "fit_subject_apnea_kernel",
    "compute_soft_attribution_hb",
]


def _partition_clusters(events: list[Any], cluster_gap: float) -> list[list[int]]:
    clusters: list[list[int]] = [[0]]
    for i in range(1, len(events)):
        if (events[i].start_sec - events[i - 1].end_sec) > cluster_gap:
            clusters.append([i])
        else:
            clusters[-1].append(i)
    return clusters


def compute_soft_attribution_hb(
    record: SpO2Record,
    cfg: dict[str, Any],
    b_env: np.ndarray | None = None,
    tau_shift_sec: float = 0.0,
    rule: str = "soft",
) -> HBResult:
    """Compute Scheme B (`HB_SoftAttr`) via 1-step physiological kernel Partition of Unity.

    Parameters
    ----------
    record : SpO2Record
        Standardized 1 Hz cleaned SpO2 record with scored respiratory events.
    cfg : dict
        Unified pipeline configuration loaded from YAML.
    b_env : np.ndarray, optional
        Precomputed rolling upper-envelope baseline; computed if omitted.
    tau_shift_sec : float, default 0.0
        Optional circulation-lag perturbation for sensitivity audits.
    rule : {"soft", "hard", "equal"}, default "soft"
        Attribution rule on active support T_c:
          - "soft":  w_i(t) = phi_i(t) / sum_k phi_k(t)  (`HB_SoftAttr`, primary Scheme B)
          - "hard":  w_i(t) = 1{i == argmax_k phi_k(t)} (`HB_HardAssign`, ablation)
          - "equal": w_i(t) = 1 / |{k : phi_k(t) > 0}|  (`HB_EqualSplit`, ablation)
    """
    if rule not in {"soft", "hard", "equal"}:
        raise ValueError(f"Unsupported attribution rule: {rule}")

    method_map = {
        "soft": "HB_SoftAttr",
        "hard": "HB_HardAssign",
        "equal": "HB_EqualSplit",
    }
    method_name = method_map[rule]

    dcfg = cfg["deconvolution"]
    cluster_gap = float(dcfg["cluster_gap_sec"])
    k_len = int(dcfg["kernel_duration_sec"])
    tau_lo = float(dcfg["tau_circ_bounds_sec"][0])
    tau_hi = float(dcfg["tau_circ_bounds_sec"][1])

    events = record.valid_events
    n_ev = len(events)
    n_len = len(record.spo2_clean)

    if n_ev == 0 or record.tst_hours <= 0 or n_len == 0:
        return HBResult(
            method=method_name,
            hb_pct_min_per_h=0.0,
            event_areas_pct_sec=np.array([], dtype=np.float64),
            event_windows=[],
            overlap_event_ratio=0.0,
            diagnostics={
                "tau_circ_sec": np.nan,
                "tau_circ_used_sec": np.nan,
                "p_ramp": np.nan,
                "tau_rec_sec": np.nan,
                "kernel_fallback": True,
                "n_clusters": 0,
                "conservation_ratio": 1.0,
                "cluster_support_area": [],
                "cluster_bounds": [],
                "cond_numbers": [],
                "support_mask": np.zeros(n_len, dtype=bool),
                "cluster_union_mask": np.zeros(n_len, dtype=bool),
                "max_weight_sum_err": 0.0,
                "min_weight": 0.0,
            },
        )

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
    clusters = _partition_clusters(events, cluster_gap)
    areas = np.zeros(n_ev, dtype=np.float64)
    windows: list[tuple[int, int]] = [(0, 0)] * n_ev

    cluster_support_area: list[float] = []
    cluster_bounds: list[tuple[int, int, int]] = []
    cond_numbers: list[float] = []
    support_mask = np.zeros(n_len, dtype=bool)
    cluster_union_mask = np.zeros(n_len, dtype=bool)
    max_w_err = 0.0
    min_w = 0.0

    for cl in clusters:
        c_lo = max(0, int(np.floor(events[cl[0]].start_sec)) - 5)
        c_hi = min(n_len, int(np.ceil(events[cl[-1]].end_sec)) + k_len)
        m_len = c_hi - c_lo
        if m_len <= 0:
            cluster_support_area.append(0.0)
            cluster_bounds.append((c_lo, c_hi, 0))
            continue

        cluster_union_mask[c_lo:c_hi] = True
        d_seg = deficit[c_lo:c_hi]
        valid = np.isfinite(d_seg)
        if np.sum(valid) < 5:
            cluster_support_area.append(0.0)
            cluster_bounds.append((c_lo, c_hi, 0))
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

        phi_sum = np.sum(phi_full, axis=1)
        phi_peak = float(np.max(phi_sum)) if phi_sum.size > 0 else 0.0
        active = (
            valid & (phi_sum > 0.01 * phi_peak)
            if phi_peak > 1e-12
            else np.zeros(m_len, dtype=bool)
        )
        n_act = int(np.sum(active))
        if n_act < 5:
            cluster_support_area.append(0.0)
            cluster_bounds.append((c_lo, c_hi, n_act))
            continue

        support_mask[c_lo:c_hi] |= active
        phi_v = phi_full[active]
        y_v = d_seg[active]

        if rule == "soft":
            w = phi_v / phi_sum[active][:, None]
        elif rule == "hard":
            idx_max = np.argmax(phi_v, axis=1)
            w = np.zeros_like(phi_v)
            w[np.arange(n_act), idx_max] = 1.0
        else:  # equal
            pos = phi_v > 0.0
            cnt = np.sum(pos, axis=1, keepdims=True)
            w = np.where(pos, 1.0 / np.maximum(cnt, 1), 0.0)

        w_sum_err = float(np.max(np.abs(np.sum(w, axis=1) - 1.0)))
        max_w_err = max(max_w_err, w_sum_err)
        min_w = min(min_w, float(np.min(w)))

        areas[cl] = np.einsum("ij,i->j", w, y_v)
        cluster_support_area.append(float(np.sum(y_v)))
        cluster_bounds.append((c_lo, c_hi, n_act))

        if k_ev >= 2:
            col_norms = np.linalg.norm(phi_v, axis=0)
            if np.all(col_norms > 1e-12):
                phi_norm = phi_v / col_norms[None, :]
                cond_numbers.append(float(np.linalg.cond(phi_norm)))
            else:
                cond_numbers.append(float("inf"))

    tot_support_area = float(sum(cluster_support_area))
    cr = float(np.sum(areas) / tot_support_area) if tot_support_area > 1e-9 else 1.0
    hb = float(np.sum(areas) / (60.0 * record.tst_hours))

    return HBResult(
        method=method_name,
        hb_pct_min_per_h=hb,
        event_areas_pct_sec=areas,
        event_windows=windows,
        overlap_event_ratio=0.0,
        diagnostics={
            "tau_circ_sec": tau_circ,
            "tau_circ_used_sec": tau_circ_used,
            "p_ramp": p_ramp,
            "tau_rec_sec": tau_rec,
            "kernel_fallback": used_fb,
            "n_clusters": len(clusters),
            "conservation_ratio": cr,
            "cluster_support_area": cluster_support_area,
            "cluster_bounds": cluster_bounds,
            "cond_numbers": cond_numbers,
            "support_mask": support_mask,
            "cluster_union_mask": cluster_union_mask,
            "max_weight_sum_err": max_w_err,
            "min_weight": min_w,
        },
    )
