"""Scheme A: Per-Event Adaptive Non-Overlapping Valley-Peak Segmentation (`HB_AdaptSeg`).

Eliminates all three classical HB distortions simultaneously:
  1. Fixed-window double-counting -> strictly disjoint half-open intervals [l_i, r_i).
  2. Ensemble-compression truncation on long/REM events & low-AHI window blow-up ->
     full continuous excursion boundary tracking from each event's nadir out to baseline return
     (immune to 3-second oximeter staircase plateaus), splitting strictly at prominent recovery
     peaks between adjacent nadirs.
  3. 100s-max extreme-value baseline overshoot -> robust slow-varying upper-envelope baseline.

Guarantees exact area conservation (Partition of Unity) across any continuous cluster:
  sum_{i in cluster} A_i == sum_{t in union([l_i, r_i))} max(0, B_env(t) - SpO2(t)).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from osa_hb_attr.algorithms.azarbarzin import compute_subject_search_window
from osa_hb_attr.config import HBResult, SpO2Record
from osa_hb_attr.preprocessing.spo2_clean import compute_upper_envelope_baseline


def _smooth_spo2(spo2_clean: np.ndarray, window_sec: int, polyorder: int) -> np.ndarray:
    """NaN-safe zero-phase Savitzky-Golay smoothing."""
    arr = np.asarray(spo2_clean, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return arr.copy()
    if window_sec % 2 == 0:
        window_sec += 1
    if n < window_sec or window_sec <= polyorder:
        return arr.copy()
    filled = pd.Series(arr).interpolate(method="linear").bfill().ffill().to_numpy(dtype=np.float64)
    return savgol_filter(filled, window_length=window_sec, polyorder=polyorder, deriv=0)


def compute_adaptive_seg_hb(
    record: SpO2Record,
    cfg: dict[str, Any],
    b_env: np.ndarray | None = None,
    use_orig_baseline: bool = False,
) -> HBResult:
    """Run Scheme A (`HB_AdaptSeg`) on any dataset-agnostic 1 Hz SpO2Record."""
    scfg = cfg["adaptive_seg"]
    sg_win = int(scfg["savgol_window_sec"])
    sg_poly = int(scfg["savgol_polyorder"])
    tau_lo, tau_hi = int(scfg["tau_bounds_sec"][0]), int(scfg["tau_bounds_sec"][1])
    nadir_pre = int(scfg["nadir_local_pre_sec"])
    nadir_post = int(scfg["nadir_local_post_sec"])
    eps_b = float(scfg["baseline_return_eps"])
    max_right = int(scfg["max_right_bound_sec"])
    max_left = int(scfg["max_left_bound_sec"])
    lookback = int(cfg["azarbarzin"]["baseline_lookback_sec"])

    method_name = "HB_AdaptSeg_OrigBase" if use_orig_baseline else "HB_AdaptSeg"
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
                "tau_hat_sec": np.nan,
                "n_splits": 0,
                "median_window_width_sec": np.nan,
                "iqr_window_width_sec": np.nan,
                "conservation_ratio": 1.0,
            },
        )

    if b_env is None:
        b_env = compute_upper_envelope_baseline(
            record.spo2_clean, record.is_sleep, events, cfg
        )
    b_env_f = np.asarray(b_env, dtype=np.float64)
    spo2_f = np.asarray(record.spo2_clean, dtype=np.float64)

    # 1. Estimate physiological circulation lag tau_hat (clamped strictly to [5, 55]s)
    _, _, _, _, u_min_raw, used_fb = compute_subject_search_window(
        record.spo2_clean, events, cfg
    )
    tau_hat = int(np.clip(20 if used_fb else u_min_raw, tau_lo, tau_hi))

    # 2. Smooth curve for nadir & recovery-peak localization (immune to staircase quantization)
    s_smooth = _smooth_spo2(spo2_f, max(sg_win, 7), sg_poly)
    # Raw deficit for exact excursion boundary detection (no ripple truncation on flat steps)
    raw_deficit = np.where(np.isfinite(spo2_f), np.maximum(0.0, b_env_f - spo2_f), 0.0)
    def_smooth = np.maximum(0.0, b_env_f - s_smooth)

    # 3. Locate per-event nadir inside strictly disjoint Voronoi cells around t_end + tau_hat
    #    (Prevents a deeper neighboring desaturation from stealing an adjacent event's nadir!)
    preds = np.array([int(round(ev.end_sec)) + tau_hat for ev in events], dtype=int)
    nadirs = np.zeros(n_ev, dtype=int)
    for i, ev in enumerate(events):
        t_end = int(round(ev.end_sec))
        t_start = int(round(ev.start_sec))
        pred = int(preds[i])
        search_lo = max(t_start, t_end + max(0, tau_hat - nadir_pre))
        search_hi = min(n_len - 1, pred + nadir_post)
        if i > 0:
            v_lo = (int(preds[i - 1]) + pred) // 2
            search_lo = max(search_lo, v_lo)
        if i < n_ev - 1:
            v_hi = (pred + int(preds[i + 1])) // 2
            search_hi = min(search_hi, v_hi)

        if search_hi <= search_lo:
            nadirs[i] = int(np.clip(pred, 0, n_len - 1))
        else:
            seg = s_smooth[search_lo : search_hi + 1]
            nadirs[i] = search_lo + int(np.argmin(seg))

    # Enforce non-decreasing nadir order
    for i in range(1, n_ev):
        nadirs[i] = max(nadirs[i], nadirs[i - 1])

    # 4. Trace full continuous excursion bounds from each nadir out to baseline return
    #    (Does NOT stop on small staircase wiggles; adjacent overlap is resolved cleanly in Step 5)
    lefts = np.zeros(n_ev, dtype=int)
    rights = np.zeros(n_ev, dtype=int)
    prom_tol = 1.0  # Require >= 1.0% prominence drop to stop at a genuine pre/post recovery peak

    for i, ev in enumerate(events):
        t_start = int(round(ev.start_sec))
        t_end = int(round(ev.end_sec))
        tn = int(nadirs[i])

        # Left & right safety caps (respecting event start for long events!)
        min_l = max(0, min(t_start - 10, t_end - max_left))
        max_r = min(n_len, t_end + max_right + 1)

        # Trace left until returning to baseline (<= eps_b) OR passing a prominent recovery peak
        l_idx = tn
        best_s = s_smooth[tn]
        best_pos = tn
        while l_idx > min_l:
            if def_smooth[l_idx] <= eps_b and raw_deficit[l_idx] <= eps_b:
                best_pos = l_idx
                break
            if s_smooth[l_idx] > best_s:
                best_s = s_smooth[l_idx]
                best_pos = l_idx
            elif (best_s - s_smooth[l_idx]) >= prom_tol and (best_s - s_smooth[tn]) >= prom_tol:
                # We climbed past a prominent pre-event peak and started descending into previous drop
                break
            l_idx -= 1
        else:
            best_pos = l_idx
        lefts[i] = best_pos

        # Trace right until returning to baseline (<= eps_b) OR passing a prominent recovery peak
        r_idx = tn
        best_s = s_smooth[tn]
        best_pos = tn
        while r_idx < max_r - 1:
            if def_smooth[r_idx] <= eps_b and raw_deficit[r_idx] <= eps_b:
                best_pos = r_idx
                break
            if s_smooth[r_idx] > best_s:
                best_s = s_smooth[r_idx]
                best_pos = r_idx
            elif (best_s - s_smooth[r_idx]) >= prom_tol and (best_s - s_smooth[tn]) >= prom_tol:
                # We climbed past a prominent post-event peak and started descending into next drop
                break
            r_idx += 1
        else:
            best_pos = r_idx
        rights[i] = min(n_len, best_pos + 1)  # half-open [l_i, r_i)

    # 5. Strictly non-overlapping valley-peak partition across adjacent events
    n_splits = 0
    for i in range(n_ev - 1):
        gap = lefts[i + 1] - rights[i]
        # Stitch any unrecovered bridge between consecutive events inside the same deficit excursion
        unrecovered_bridge = False
        if 0 < gap <= 30:
            bridge_def = def_smooth[rights[i] : lefts[i + 1]]
            if bridge_def.size > 0 and float(np.min(bridge_def)) > eps_b:
                unrecovered_bridge = True

        if rights[i] > lefts[i + 1] or unrecovered_bridge:
            n_splits += 1
            tn1, tn2 = int(nadirs[i]), int(nadirs[i + 1])
            if tn2 <= tn1:
                t_split = tn1
            else:
                between = s_smooth[tn1 : tn2 + 1]
                max_val = float(np.max(between))
                rel_peaks = np.where(np.isclose(between, max_val, atol=1e-2))[0]
                t_split = tn1 + int(rel_peaks[len(rel_peaks) // 2])
                # If monotonically falling/rising with no interior peak, split cleanly at midpoint
                if t_split == tn1 or t_split == tn2:
                    t_split = (tn1 + tn2) // 2
            rights[i] = max(lefts[i], t_split)
            lefts[i + 1] = min(rights[i + 1], t_split)

    # Enforce strict disjointness invariant
    windows: list[tuple[int, int]] = []
    for i in range(n_ev):
        lo = int(lefts[i])
        hi = int(max(lo, rights[i]))
        if i > 0:
            lo = max(lo, windows[i - 1][1])
            hi = max(lo, hi)
        windows.append((lo, hi))

    # 6. Integrate per-event areas (exact Partition of Unity under B_env)
    areas = np.zeros(n_ev, dtype=np.float64)
    for i, ev in enumerate(events):
        lo, hi = windows[i]
        if hi <= lo:
            continue
        seg_s = spo2_f[lo:hi]
        if use_orig_baseline:
            t_end = int(round(ev.end_sec))
            b_slice = spo2_f[max(0, t_end - lookback) : min(n_len, t_end + 1)]
            fin_b = b_slice[np.isfinite(b_slice)]
            if fin_b.size == 0:
                continue
            b_val = float(np.max(fin_b))
            fin_s = seg_s[np.isfinite(seg_s)]
            if fin_s.size > 0:
                areas[i] = float(np.sum(np.maximum(0.0, b_val - fin_s)))
        else:
            seg_b = b_env_f[lo:hi]
            valid = np.isfinite(seg_s) & np.isfinite(seg_b)
            if np.any(valid):
                areas[i] = float(np.sum(np.maximum(0.0, seg_b[valid] - seg_s[valid])))

    hb = float(np.sum(areas) / (60.0 * record.tst_hours))

    # Self-audit: verify exact area conservation over union of adaptive windows
    union_mask = np.zeros(n_len, dtype=bool)
    for lo, hi in windows:
        union_mask[lo:hi] = True
    valid_u = union_mask & np.isfinite(spo2_f) & np.isfinite(b_env_f)
    union_area = float(np.sum(np.maximum(0.0, b_env_f[valid_u] - spo2_f[valid_u])))
    cr = float(np.sum(areas) / union_area) if union_area > 1e-9 else 1.0

    widths = [hi - lo for lo, hi in windows]
    return HBResult(
        method=method_name,
        hb_pct_min_per_h=hb,
        event_areas_pct_sec=areas,
        event_windows=windows,
        overlap_event_ratio=0.0,
        diagnostics={
            "tau_hat_sec": tau_hat,
            "n_splits": n_splits,
            "median_window_width_sec": float(np.median(widths)) if widths else 0.0,
            "iqr_window_width_sec": float(np.percentile(widths, 75) - np.percentile(widths, 25))
            if widths
            else 0.0,
            "conservation_ratio": cr,
            "nadirs_sec": nadirs,
        },
    )
