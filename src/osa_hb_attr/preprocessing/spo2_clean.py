"""SpO2 1 Hz alignment, red-line artifact filtering, and upper-envelope baseline tracking."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from osa_hb_attr.config import RespiratoryEvent


def normalize_spo2_units(signal: np.ndarray) -> tuple[np.ndarray, bool]:
    """Ensure SpO2 values are in percentage [0, 100] rather than fraction [0, 1]."""
    arr = np.asarray(signal, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return arr, False
    p99 = float(np.percentile(finite, 99))
    if 0.0 < p99 <= 1.5:
        return arr * 100.0, True
    return arr, False


def downsample_to_1hz_median(signal: np.ndarray, fs_hz: float) -> np.ndarray:
    """Resample an SpO2 trace to exact 1 Hz via per-second median aggregation.

    Per-second median naturally rejects isolated single-sample spikes and avoids
    step-response ringing introduced by IIR/FIR anti-aliasing filters at probe-off edges.
    """
    arr, _ = normalize_spo2_units(signal)
    if np.isclose(fs_hz, 1.0, atol=1e-3):
        return arr.astype(np.float32)

    if fs_hz < 1.0:
        n_sec = int(np.floor(len(arr) / fs_hz))
        t_orig = np.arange(len(arr), dtype=np.float64) / fs_hz
        t_new = np.arange(n_sec, dtype=np.float64)
        return np.interp(t_new, t_orig, arr).astype(np.float32)

    step = int(round(fs_hz))
    if np.isclose(fs_hz, step, atol=1e-3):
        n_sec = len(arr) // step
        blocks = arr[: n_sec * step].reshape(n_sec, step)
        with np.errstate(all="ignore"):
            out = np.nanmedian(blocks, axis=1)
        return out.astype(np.float32)

    # Non-integer sampling rate fallback
    n_sec = int(np.floor(len(arr) / fs_hz))
    idx = np.floor(np.arange(len(arr), dtype=np.float64) / fs_hz).astype(np.int64)
    out = np.full(n_sec, np.nan, dtype=np.float64)
    for sec in range(n_sec):
        vals = arr[idx == sec]
        if vals.size > 0:
            out[sec] = np.nanmedian(vals)
    return out.astype(np.float32)


def clean_spo2(
    spo2_1hz: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Apply red-line SpO2 artifact filtering and short-gap linear interpolation.

    Rules (from configs/default.yaml -> preprocessing):
      1. Out-of-range: SpO2 < 50% (including zero probe-off flatlines) or SpO2 > 100% -> artifact
      2. Non-physiological jump: |dSpO2/dt| > 4%/s (sustained 3 s slope or reversal spike, padded +/- artifact_pad_sec) -> artifact
      3. Gaps <= max_interp_gap_sec (5 s): linear interpolation
      4. Gaps > max_interp_gap_sec: strictly kept as NaN (never fabricated)
    """
    p = cfg["preprocessing"]
    min_valid = float(p["spo2_min_valid"])
    max_valid = float(p["spo2_max_valid"])
    max_delta = float(p["max_abs_delta_per_sec"])
    pad_sec = int(p["artifact_pad_sec"])
    max_interp_gap = int(p["max_interp_gap_sec"])

    raw = np.asarray(spo2_1hz, dtype=np.float64)
    n = len(raw)

    artifact = ~np.isfinite(raw) | (raw < min_valid) | (raw > max_valid)

    # Pad out-of-range (probe-off) boundaries by +/- 2s to catch transition edges (e.g., 92 -> 80 -> 0)
    if np.any(artifact):
        oob_idx = np.where(artifact)[0]
        oob_pad = np.zeros(n, dtype=bool)
        for idx in oob_idx:
            oob_pad[max(0, idx - 2) : min(n, idx + 3)] = True
        # Only mark padded neighbors as artifact if they show an abrupt step > max_delta
        working_pre = np.where(artifact, np.nan, raw)
        d1_pre = np.abs(np.diff(working_pre))
        edge_jumps = np.where(np.isfinite(d1_pre) & (d1_pre > max_delta))[0]
        for idx in edge_jumps:
            if oob_pad[idx] or oob_pad[idx + 1]:
                artifact[max(0, idx - pad_sec) : min(n, idx + 2 + pad_sec)] = True

    # Hardware-aware jump detection:
    # Real pulse oximeters (e.g., Jaeger-Toennies in UCDDB) update in 2-3s sample-and-hold
    # staircases during rapid physiological resaturation (e.g., 85.9,85.9,85.9 -> 91.8,91.8,91.8).
    # Flag |dSpO2/dt| > max_delta ONLY when:
    #   (a) sustained 3-second average slope exceeds max_delta (i.e., > 12% in 3s), OR
    #   (b) non-monotonic transient spike (jumps > max_delta and reverses > max_delta within 3s).
    working = raw.copy()
    working[artifact] = np.nan
    diff1 = np.diff(working)
    cand_idx = np.where(np.isfinite(diff1) & (np.abs(diff1) > max_delta))[0]

    jump_mask = np.zeros(n, dtype=bool)
    for idx in cand_idx:
        step = diff1[idx]
        # (a) Sustained 3-second slope check
        lo3 = max(0, idx - 1)
        hi3 = min(n - 1, idx + 2)
        dt3 = max(1, hi3 - lo3)
        sustained_rate = (
            abs(working[hi3] - working[lo3]) / dt3
            if np.isfinite(working[hi3]) and np.isfinite(working[lo3])
            else np.inf
        )
        # (b) Transient reversal spike check within next 3 seconds
        rev_hi = min(n - 1, idx + 3)
        future_diffs = diff1[idx + 1 : rev_hi + 1]
        is_reversal = bool(
            np.any(np.isfinite(future_diffs) & (np.sign(future_diffs) == -np.sign(step)) & (np.abs(future_diffs) > max_delta))
        )

        if sustained_rate > max_delta or is_reversal:
            lo = max(0, idx - pad_sec)
            hi = min(n, idx + 2 + pad_sec)
            jump_mask[lo:hi] = True

    artifact |= jump_mask

    cleaned = raw.copy()
    cleaned[artifact] = np.nan

    # Interpolate ONLY short gaps (<= max_interp_gap seconds)
    if max_interp_gap > 0 and n > 0:
        s = pd.Series(cleaned)
        # Identify contiguous NaN run lengths
        is_na = s.isna().to_numpy()
        if np.any(is_na) and not np.all(is_na):
            interpolated = s.interpolate(method="linear", limit_area="inside").to_numpy(copy=True)
            # Restore NaN for runs strictly longer than max_interp_gap
            run_id = np.cumsum(np.concatenate(([True], is_na[1:] != is_na[:-1])))
            for rid in np.unique(run_id[is_na]):
                mask = run_id == rid
                if int(np.sum(mask)) > max_interp_gap:
                    interpolated[mask] = np.nan
            cleaned = interpolated

    return cleaned.astype(np.float32), artifact


def compute_upper_envelope_baseline(
    spo2_clean: np.ndarray,
    is_sleep: np.ndarray,
    events: list[RespiratoryEvent],
    cfg: dict[str, Any],
) -> np.ndarray:
    """Compute robust slow-varying upper-envelope baseline B_env(t).

    Designed to resist both 100s-maximum overshoot and cluster baseline depression:
      1. Applies a 5 s centered rolling median pre-filter to suppress zero-mean sensor noise
         and single-second quantization spikes without distorting 15–90 s desaturations.
      2. Computes a centered rolling upper-quantile envelope (default W_B = 240 s, q = 90%)
         wide enough to span multi-event clusters yet compact enough to track slow nocturnal drift.
      3. Caps the baseline at the subject's resting sleep 98th percentile and applies zero-phase
         Savitzky-Golay smoothing (61 s, order 2).
    """
    bcfg = cfg["baseline_envelope"]
    win_sec = int(bcfg["rolling_window_sec"])
    pct = float(bcfg["percentile"]) / 100.0
    smooth_win = int(bcfg["smooth_window_sec"])
    smooth_poly = int(bcfg["smooth_polyorder"])
    max_rest_pct = float(bcfg["max_rest_percentile"])

    spo2 = np.asarray(spo2_clean, dtype=np.float64)
    n = len(spo2)
    if n == 0:
        return np.array([], dtype=np.float32)

    # Light 5-second rolling median pre-filter suppresses Gaussian sensor noise & 1s quantization
    # spikes without distorting 20-90s physiological desaturations (dataset/hardware agnostic).
    s_med5 = pd.Series(spo2).rolling(window=5, min_periods=1, center=True).median()

    # Centered rolling upper quantile (default W_B = 240 s, q = 0.90):
    #  - Wide enough (+/-120 s) to span dense multi-event clusters without dipping;
    #  - Compact enough to track genuine slow sleep-stage/posture shifts without leaking
    #    10-minute-old arousal spikes as a DC floor across quiet sleep.
    env = s_med5.rolling(
        window=win_sec, min_periods=max(15, win_sec // 8), center=True
    ).quantile(pct)
    env = env.interpolate(method="linear").bfill().ffill()
    env_arr = env.to_numpy(dtype=np.float64, copy=True)

    # Cap by resting/sleep 98th percentile of 5s-median trace
    med5_arr = s_med5.to_numpy(dtype=np.float64)
    sleep_valid = med5_arr[is_sleep & np.isfinite(med5_arr)]
    if sleep_valid.size < 60:
        sleep_valid = med5_arr[np.isfinite(med5_arr)]
    if sleep_valid.size > 0:
        cap = float(np.percentile(sleep_valid, max_rest_pct))
        env_arr = np.minimum(env_arr, cap)

    # Ensure odd smoothing window <= n
    if smooth_win % 2 == 0:
        smooth_win += 1
    if n >= smooth_win > smooth_poly:
        env_arr = savgol_filter(env_arr, window_length=smooth_win, polyorder=smooth_poly)
        if sleep_valid.size > 0:
            env_arr = np.clip(env_arr, 50.0, cap)

    return env_arr.astype(np.float32)
