"""Exact reproduction of Azarbarzin et al. (2019, Eur Heart J) Hypoxic Burden
plus overlap/truncation/baseline-depression diagnostics for Stage 0 and benchmarking.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import savgol_filter

from osa_hb_attr.config import HBResult, RespiratoryEvent, SpO2Record
from osa_hb_attr.preprocessing.spo2_clean import compute_upper_envelope_baseline


def compute_subject_search_window(
    spo2_clean: np.ndarray,
    events: list[RespiratoryEvent],
    cfg: dict[str, Any],
) -> tuple[int, int, np.ndarray, np.ndarray, int, bool]:
    """Derive subject-specific search window [w_L, w_R] from event-end aligned ensemble SpO2.

    Returns:
        w_L: Left window offset relative to event end (seconds, typically <= 0)
        w_R: Right window offset relative to event end (seconds, strictly > 0)
        u_grid: Relative time axis [-pre, +post] (seconds)
        ensemble_curve: Ensemble-averaged SpO2(u)
        u_min: Relative time of ensemble nadir (seconds)
        used_fallback: True if too few valid events or invalid ensemble shape
    """
    acfg = cfg["azarbarzin"]
    pre = int(acfg["ensemble_pre_sec"])
    post = int(acfg["ensemble_post_sec"])
    nadir_lo = int(acfg["nadir_search_min_sec"])
    nadir_hi = int(acfg["nadir_search_max_sec"])
    min_ev = int(acfg["min_events_for_ensemble"])
    fb_l, fb_r = int(acfg["fallback_window_sec"][0]), int(acfg["fallback_window_sec"][1])

    u_grid = np.arange(-pre, post + 1, dtype=int)
    n_len = len(spo2_clean)
    n_u = len(u_grid)

    if len(events) < min_ev:
        return fb_l, fb_r, u_grid, np.full(n_u, np.nan), 20, True

    segments = np.full((len(events), n_u), np.nan, dtype=np.float64)
    for row_idx, ev in enumerate(events):
        t0 = int(round(ev.end_sec))
        src_lo = max(0, t0 - pre)
        src_hi = min(n_len, t0 + post + 1)
        dst_lo = src_lo - (t0 - pre)
        dst_hi = dst_lo + (src_hi - src_lo)
        if dst_hi > dst_lo:
            segments[row_idx, dst_lo:dst_hi] = spo2_clean[src_lo:src_hi]

    with np.errstate(all="ignore"):
        ensemble = np.nanmean(segments, axis=0)

    if np.sum(np.isfinite(ensemble)) < n_u * 0.5:
        return fb_l, fb_r, u_grid, ensemble, 20, True

    # Light zero-phase smoothing to avoid discrete 1% oximeter quantization plateaus
    valid_mask = np.isfinite(ensemble)
    ens_filled = np.interp(u_grid, u_grid[valid_mask], ensemble[valid_mask])
    ens_smooth = savgol_filter(ens_filled, window_length=7, polyorder=2)

    # Locate nadir inside physiological circulation-delay search range
    nadir_mask = (u_grid >= nadir_lo) & (u_grid <= nadir_hi)
    nadir_candidates = np.where(nadir_mask)[0]
    min_pos = nadir_candidates[int(np.argmin(ens_smooth[nadir_candidates]))]
    u_min = int(u_grid[min_pos])

    # Locate nearest surrounding pre-event peak (left of nadir) and recovery peak (right of nadir)
    # Using nearest local peak (or 95% recovery crossing) prevents artificial drift to +/-120s on flat baselines
    left_slice = ens_smooth[: min_pos + 1]
    right_slice = ens_smooth[min_pos:]
    if left_slice.size < 3 or right_slice.size < 3:
        return fb_l, fb_r, u_grid, ensemble, u_min, True

    min_val = float(ens_smooth[min_pos])
    left_max = float(np.max(left_slice))
    right_max = float(np.max(right_slice))
    left_amp = max(0.1, left_max - min_val)
    right_amp = max(0.1, right_max - min_val)

    # Walk left from nadir until first local peak after rising >= 50% of amplitude, or reaching 95% recovery
    l_pos = min_pos
    for j in range(min_pos - 1, 0, -1):
        risen = ens_smooth[j] - min_val
        if risen >= 0.95 * left_amp:
            l_pos = j
            break
        if risen >= 0.50 * left_amp and ens_smooth[j] >= ens_smooth[j - 1] and ens_smooth[j] >= ens_smooth[j + 1]:
            l_pos = j
            break
    else:
        l_pos = int(np.argmax(left_slice))

    # Walk right from nadir until first local peak after rising >= 50% of amplitude, or reaching 95% recovery
    r_pos = min_pos
    for j in range(min_pos + 1, len(ens_smooth) - 1):
        risen = ens_smooth[j] - min_val
        if risen >= 0.95 * right_amp:
            r_pos = j
            break
        if risen >= 0.50 * right_amp and ens_smooth[j] >= ens_smooth[j - 1] and ens_smooth[j] >= ens_smooth[j + 1]:
            r_pos = j
            break
    else:
        r_pos = min_pos + int(np.argmax(right_slice))

    w_l = int(u_grid[l_pos])
    w_r = int(u_grid[r_pos])

    # Sanity check: ensure non-degenerate window with right side > 0
    if w_r <= w_l + 5 or w_r <= 0:
        return fb_l, fb_r, u_grid, ensemble, u_min, True

    return w_l, w_r, u_grid, ensemble, u_min, False


def _integrate_events_windowed(
    spo2_clean: np.ndarray,
    events: list[RespiratoryEvent],
    w_l: int,
    w_r: int,
    lookback_sec: int,
    truncate_overlap: bool,
    tst_hours: float,
    method_name: str,
    custom_baseline: np.ndarray | None = None,
) -> tuple[HBResult, np.ndarray]:
    """Integrate per-event desaturation areas over [t_end + w_L, t_end + w_R]."""
    n_len = len(spo2_clean)
    n_ev = len(events)
    if n_ev == 0 or tst_hours <= 0:
        return (
            HBResult(
                method=method_name,
                hb_pct_min_per_h=0.0,
                event_areas_pct_sec=np.array([], dtype=np.float64),
                event_windows=[],
                search_window_sec=(w_l, w_r),
                overlap_event_ratio=0.0,
            ),
            np.array([], dtype=np.float64),
        )

    raw_windows: list[tuple[int, int]] = []
    for ev in events:
        t_end = int(round(ev.end_sec))
        lo = max(0, t_end + w_l)
        hi = min(n_len, t_end + w_r + 1)  # half-open [lo, hi)
        raw_windows.append((lo, hi))

    # Measure overlap prevalence strictly on original un-truncated windows
    overlapped = np.zeros(n_ev, dtype=bool)
    for i in range(n_ev - 1):
        if raw_windows[i][1] > raw_windows[i + 1][0]:
            overlapped[i] = True
            overlapped[i + 1] = True
    overlap_ratio = float(np.mean(overlapped))

    eff_windows: list[tuple[int, int]] = []
    for i, (lo, hi) in enumerate(raw_windows):
        if truncate_overlap and i < n_ev - 1:
            next_lo = raw_windows[i + 1][0]
            hi = min(hi, next_lo)
        eff_windows.append((lo, max(lo, hi)))

    areas = np.zeros(n_ev, dtype=np.float64)
    baselines = np.full(n_ev, np.nan, dtype=np.float64)

    for i, ev in enumerate(events):
        lo, hi = eff_windows[i]
        if hi <= lo:
            continue

        if custom_baseline is not None:
            seg_base = custom_baseline[lo:hi]
            baselines[i] = float(np.nanmean(seg_base))
            seg_spo2 = spo2_clean[lo:hi]
            valid = np.isfinite(seg_spo2) & np.isfinite(seg_base)
            if np.any(valid):
                deficit = np.maximum(0.0, seg_base[valid] - seg_spo2[valid])
                areas[i] = float(np.sum(deficit))
        else:
            t_end = int(round(ev.end_sec))
            b_lo = max(0, t_end - lookback_sec)
            b_hi = min(n_len, t_end + 1)
            b_slice = spo2_clean[b_lo:b_hi]
            finite_b = b_slice[np.isfinite(b_slice)]
            if finite_b.size == 0:
                continue
            b_val = float(np.max(finite_b))
            baselines[i] = b_val
            seg_spo2 = spo2_clean[lo:hi]
            finite_s = seg_spo2[np.isfinite(seg_spo2)]
            if finite_s.size > 0:
                areas[i] = float(np.sum(np.maximum(0.0, b_val - finite_s)))

    hb = float(np.sum(areas) / (60.0 * tst_hours))
    res = HBResult(
        method=method_name,
        hb_pct_min_per_h=hb,
        event_areas_pct_sec=areas,
        event_windows=eff_windows,
        search_window_sec=(w_l, w_r),
        overlap_event_ratio=overlap_ratio,
    )
    return res, baselines


def compute_azarbarzin_suite(
    record: SpO2Record,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Run Azarbarzin (2019) Overlap/Truncated + Fixed comparators and Stage 0 diagnostics."""
    acfg = cfg["azarbarzin"]
    lookback = int(acfg["baseline_lookback_sec"])
    fix_l, fix_r = int(acfg["fixed_window_sec"][0]), int(acfg["fixed_window_sec"][1])

    valid_events = record.valid_events
    w_l, w_r, u_grid, ens_curve, u_min, used_fb = compute_subject_search_window(
        record.spo2_clean, valid_events, cfg
    )

    res_overlap, orig_baselines = _integrate_events_windowed(
        record.spo2_clean,
        valid_events,
        w_l,
        w_r,
        lookback,
        truncate_overlap=False,
        tst_hours=record.tst_hours,
        method_name="HB_Orig_Overlap",
    )
    res_trunc, _ = _integrate_events_windowed(
        record.spo2_clean,
        valid_events,
        w_l,
        w_r,
        lookback,
        truncate_overlap=True,
        tst_hours=record.tst_hours,
        method_name="HB_Orig_Trunc",
    )
    res_fixed, _ = _integrate_events_windowed(
        record.spo2_clean,
        valid_events,
        fix_l,
        fix_r,
        lookback,
        truncate_overlap=False,
        tst_hours=record.tst_hours,
        method_name="HB_Fixed",
    )

    # Compute robust upper-envelope baseline for Stage 0 baseline-depression & conservation audit
    b_env = compute_upper_envelope_baseline(
        record.spo2_clean, record.is_sleep, valid_events, cfg
    )

    # 2x2 factorial ablation: conventional truncated search windows paired with rolling B_env(t)
    res_trunc_env, _ = _integrate_events_windowed(
        record.spo2_clean,
        valid_events,
        w_l,
        w_r,
        lookback,
        truncate_overlap=True,
        tst_hours=record.tst_hours,
        method_name="HB_Orig_Trunc_EnvBase",
        custom_baseline=b_env,
    )

    # Diagnostic 1: Double-counting vs Truncation relative difference (%)
    if res_trunc.hb_pct_min_per_h > 1e-9:
        rel_diff_ov_tr = (
            (res_overlap.hb_pct_min_per_h - res_trunc.hb_pct_min_per_h)
            / res_trunc.hb_pct_min_per_h
            * 100.0
        )
    else:
        rel_diff_ov_tr = 0.0

    # Diagnostic 2: Baseline Depression (B_env - B_orig) at event ends
    if len(valid_events) > 0:
        end_indices = np.clip(
            [int(round(e.end_sec)) for e in valid_events], 0, len(b_env) - 1
        )
        env_at_events = b_env[end_indices].astype(np.float64)
        dep = env_at_events - orig_baselines
        finite_dep = dep[np.isfinite(dep)]
        baseline_dep_mean = float(np.mean(finite_dep)) if finite_dep.size > 0 else 0.0
        baseline_dep_p90 = float(np.percentile(finite_dep, 90)) if finite_dep.size > 0 else 0.0
    else:
        baseline_dep_mean = 0.0
        baseline_dep_p90 = 0.0

    # Diagnostic 3: Event-union Area Conservation Audit against continuous deficit D(t)
    # Continuous true deficit inside the union of all event search windows
    union_mask = np.zeros(len(record.spo2_clean), dtype=bool)
    for lo, hi in res_overlap.event_windows:
        union_mask[lo:hi] = True
    valid_u = union_mask & np.isfinite(record.spo2_clean) & np.isfinite(b_env)
    union_true_area = float(
        np.sum(np.maximum(0.0, b_env[valid_u] - record.spo2_clean[valid_u]))
    )
    union_true_hb = (
        union_true_area / (60.0 * record.tst_hours) if record.tst_hours > 0 else 0.0
    )

    cr_overlap = (
        res_overlap.hb_pct_min_per_h / union_true_hb if union_true_hb > 1e-9 else np.nan
    )
    cr_trunc = (
        res_trunc.hb_pct_min_per_h / union_true_hb if union_true_hb > 1e-9 else np.nan
    )

    # Inter-event interval (IEI) summary
    if len(valid_events) >= 2:
        ieis = np.array(
            [
                valid_events[i + 1].start_sec - valid_events[i].end_sec
                for i in range(len(valid_events) - 1)
            ],
            dtype=np.float64,
        )
        median_iei = float(np.median(ieis))
        pct_iei_lt_20s = float(np.mean(ieis < 20.0) * 100.0)
    else:
        median_iei = np.nan
        pct_iei_lt_20s = 0.0

    return {
        "HB_Orig_Overlap": res_overlap,
        "HB_Orig_Trunc": res_trunc,
        "HB_Orig_Trunc_EnvBase": res_trunc_env,
        "HB_Fixed": res_fixed,
        "b_env": b_env,
        "orig_baselines": orig_baselines,
        "u_grid": u_grid,
        "ensemble_curve": ens_curve,
        "u_min_sec": u_min,
        "used_fallback": used_fb,
        "union_true_hb": union_true_hb,
        "diagnostics": {
            "w_L": w_l,
            "w_R": w_r,
            "window_width_sec": w_r - w_l,
            "u_min_sec": u_min,
            "used_fallback": used_fb,
            "overlap_event_ratio_pct": (res_overlap.overlap_event_ratio or 0.0) * 100.0,
            "hb_orig_overlap": res_overlap.hb_pct_min_per_h,
            "hb_orig_trunc": res_trunc.hb_pct_min_per_h,
            "hb_fixed": res_fixed.hb_pct_min_per_h,
            "hb_union_env_ref": union_true_hb,
            "rel_diff_overlap_vs_trunc_pct": rel_diff_ov_tr,
            "baseline_depression_mean_pct": baseline_dep_mean,
            "baseline_depression_p90_pct": baseline_dep_p90,
            "conservation_ratio_overlap": cr_overlap,
            "conservation_ratio_trunc": cr_trunc,
            "median_iei_sec": median_iei,
            "pct_iei_lt_20s": pct_iei_lt_20s,
        },
    }
