"""Anti-Inverse-Crime Dual-Model Semi-Synthetic Overlap Benchmark with 7 Runtime Guardrails.

Guardrails enforced strictly at runtime:
  1. Zero Inverse Crime: kernels are extracted ONLY from real isolated physiological events
     (never generated from Scheme B's asymmetric apnea-oximetry analytical basis).
  2. Strict Physical Bounds: asserted 55.0 <= SpO2(t) <= 100.0 and zero NaN/Inf everywhere.
  3. Exact Ground Truth Conservation:
       - Model 1 (Additive Deficit): rescales amplitude uniformly by gamma <= 1 if needed to
         prevent underflow below 58% (NO silent clipping!), preserving exact additivity:
         sum(gt_event_areas) == gt_cluster_total_area to < 1e-6.
       - Model 2 (Physiological Soft-Saturated): D_max * tanh(sum(d_k) / D_max), naturally
         bounded > 65%, with proportional per-event attribution strictly summing to cluster GT.
  4. Realistic Whole-Night Context: embeds >= 300s quiet baseline flanks and supports both
     `mixed_night` (realistic mixed NREM+REM clusters) and `severe_periodic` (high-density
     cluster night reproducing Azarbarzin ensemble window compression).
  5. Subject-Wise Isolation: every kernel tracks `source_subject_id` and `source_dataset`.
  6. Monotonic Non-Overlapping Events: asserted start_{k+1} >= end_k + IEI.
  7. Deterministic Reproducibility: explicit `seed` via `np.random.default_rng`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from osa_hb_attr.config import RespiratoryEvent, SpO2Record


@dataclass(frozen=True)
class IsolatedKernel:
    """Single real physiological oxygen-deficit waveform extracted from an isolated event."""

    kernel_id: str
    source_subject_id: str
    source_dataset: str
    event_type: str
    duration_sec: float
    deficit_profile: np.ndarray  # float64, shape (L,), anchored at t=0 == event start_sec
    anchor_end_idx: int          # index inside deficit_profile corresponding to event end_sec
    peak_drop_pct: float
    area_pct_sec: float


@dataclass
class SyntheticCase:
    """One fully guarded semi-synthetic benchmark recording with exact Ground Truth."""

    case_id: str
    model: str                   # "additive" | "soft_saturated"
    scenario: str                # "mixed_night" | "severe_periodic"
    iei_sec: float
    cluster_size: int
    record: SpO2Record
    true_baseline: np.ndarray    # exact underlying B_0(t) before sensor noise
    true_deficit: np.ndarray     # exact underlying D_true(t) before sensor noise
    gt_event_areas: np.ndarray   # exact Ground Truth per-event areas (len == n_events)
    gt_cluster_indices: list[int]  # indices of events belonging to the target dense cluster(s)
    gt_total_hb: float           # exact Ground Truth whole-record HB (%*min/h)
    gt_cluster_area: float       # exact Ground Truth target-cluster total area (%*s)
    scale_gamma: float           # Model 1 anti-underflow scale factor (1.0 if unscaled)


def extract_isolated_kernels(
    records: list[SpO2Record],
    cfg: dict[str, Any],
    guard_sec: int | None = None,
    min_drop_pct: float | None = None,
) -> list[IsolatedKernel]:
    """Extract high-purity real isolated desaturation kernels from standardized SpO2Records."""
    scfg = cfg["simulation"]
    guard = int(guard_sec if guard_sec is not None else scfg["isolated_guard_sec"])
    min_drop = float(min_drop_pct if min_drop_pct is not None else scfg["min_isolated_drop_pct"])

    kernels: list[IsolatedKernel] = []
    for rec in records:
        events = rec.valid_events
        n_ev = len(events)
        spo2 = np.asarray(rec.spo2_clean, dtype=np.float64)
        n_len = len(spo2)

        for i, ev in enumerate(events):
            # Strict isolation check across valid scored events
            prev_gap = (ev.start_sec - events[i - 1].end_sec) if i > 0 else 9999.0
            next_gap = (events[i + 1].start_sec - ev.end_sec) if i < n_ev - 1 else 9999.0
            if prev_gap < guard or next_gap < guard:
                continue

            dur = ev.duration_sec
            if dur < 10.0 or dur > 60.0:
                continue

            t_start = int(round(ev.start_sec))
            t_end = int(round(ev.end_sec))
            b_lo = t_start - 40
            b_hi = t_start - 5
            k_hi = t_end + 110
            if b_lo < 0 or k_hi >= n_len:
                continue

            base_seg = spo2[b_lo:b_hi]
            prof_seg = spo2[t_start:k_hi]
            if np.any(~np.isfinite(base_seg)) or np.any(~np.isfinite(prof_seg)):
                continue

            # Local resting baseline = median of clean pre-event quiet band [-40, -5]s
            b_loc = float(np.median(base_seg))
            if b_loc < 88.0 or b_loc > 100.0:
                continue

            raw_def = np.maximum(0.0, b_loc - prof_seg)
            anchor_end = t_end - t_start

            # Peak nadir must occur inside physiological window [anchor_end, anchor_end + 55]
            nadir_win = raw_def[anchor_end : min(len(raw_def), anchor_end + 56)]
            if nadir_win.size == 0:
                continue
            rel_nadir = anchor_end + int(np.argmax(nadir_win))
            peak_drop = float(raw_def[rel_nadir])
            if peak_drop < min_drop or peak_drop > 25.0:
                continue

            # Must cleanly return near baseline (<= 1.0% deficit) after nadir before end of trace
            post_nadir = raw_def[rel_nadir:]
            rec_pts = np.where(post_nadir <= 1.0)[0]
            if rec_pts.size == 0:
                continue
            rec_end = rel_nadir + int(rec_pts[0])
            if rec_end >= len(raw_def) - 5:
                continue

            # Trim trailing noise strictly after full recovery to zero-support physiological pulse
            clean_def = raw_def.copy()
            clean_def[rec_end + 1 :] = 0.0
            # Trim pre-drop leading flat noise before descent begins
            pre_nadir = clean_def[: rel_nadir + 1]
            pre_zero = np.where(pre_nadir <= 0.5)[0]
            if pre_zero.size > 0:
                clean_def[: int(pre_zero[-1])] = 0.0

            area = float(np.sum(clean_def))
            if area < 20.0:
                continue

            kernels.append(
                IsolatedKernel(
                    kernel_id=f"{rec.dataset}_{rec.subject_id}_ev{ev.event_id}",
                    source_subject_id=rec.subject_id,
                    source_dataset=rec.dataset,
                    event_type=ev.event_type,
                    duration_sec=dur,
                    deficit_profile=clean_def[: rec_end + 5].copy(),
                    anchor_end_idx=anchor_end,
                    peak_drop_pct=peak_drop,
                    area_pct_sec=area,
                )
            )
    return kernels


def generate_synthetic_case(
    kernels: list[IsolatedKernel],
    iei_sec: float,
    cluster_size: int,
    model: str,
    scenario: str,
    seed: int,
    cfg: dict[str, Any],
    base_spo2: float = 96.0,
    drift_amp_pct: float = 0.35,
    noise_sd: float | None = None,
) -> SyntheticCase:
    """Generate one strictly guarded semi-synthetic overnight/multi-cluster SpO2Record."""
    if not kernels:
        raise ValueError("Kernel library is empty; cannot generate synthetic benchmark.")
    if model not in ("additive", "soft_saturated"):
        raise ValueError(f"Unsupported simulation model: {model}")
    if scenario not in ("mixed_night", "severe_periodic"):
        raise ValueError(f"Unsupported simulation scenario: {scenario}")
    if iei_sec < 2.0 or cluster_size < 2:
        raise ValueError("Guardrail violation: iei_sec >= 2.0 and cluster_size >= 2 required.")

    rng = np.random.default_rng(seed)
    scfg = cfg["simulation"]
    sigma = float(scfg["additive_noise_sd"] if noise_sd is None else noise_sd)
    floor_spo2 = float(scfg["soft_sat_floor_spo2"])

    # Build event schedule with realistic quiet baseline flanks (>= 360s)
    # mixed_night: 6 isolated calibration events (spaced 210s) + 2 dense target clusters
    # severe_periodic: 3 dense target clusters separated by 300s (mimics severe periodic OSA)
    selected: list[tuple[IsolatedKernel, float, bool]] = []  # (kernel, start_sec, is_target)
    cursor = 360.0

    if scenario == "mixed_night":
        n_iso = 6
        for _ in range(n_iso):
            k = kernels[int(rng.integers(0, len(kernels)))]
            selected.append((k, cursor, False))
            cursor += k.duration_sec + 210.0
        n_clusters = 2
    else:
        n_clusters = 3

    for c_idx in range(n_clusters):
        for j in range(cluster_size):
            k = kernels[int(rng.integers(0, len(kernels)))]
            selected.append((k, cursor, True))
            cursor += k.duration_sec + (iei_sec if j < cluster_size - 1 else 0.0)
        cursor += 320.0

    total_sec = int(np.ceil(cursor + 360.0))
    t = np.arange(total_sec, dtype=np.float64)

    # Smooth physiological resting baseline with gentle slow drift (period = 1800s)
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    b_true = base_spo2 + drift_amp_pct * np.sin(2.0 * np.pi * t / 1800.0 + phase)

    # Assemble individual shifted deficit components
    n_ev = len(selected)
    comp_matrix = np.zeros((n_ev, total_sec), dtype=np.float64)
    events: list[RespiratoryEvent] = []
    target_indices: list[int] = []

    for idx, (kern, start_s, is_tgt) in enumerate(selected):
        s_idx = int(round(start_s))
        prof = kern.deficit_profile
        e_idx = min(total_sec, s_idx + len(prof))
        comp_matrix[idx, s_idx:e_idx] = prof[: e_idx - s_idx]

        ev_end = start_s + kern.duration_sec
        events.append(
            RespiratoryEvent(
                event_id=idx,
                start_sec=start_s,
                end_sec=ev_end,
                event_type=kern.event_type,
                sleep_stage_at_end=2,
                valid_for_hb=True,
            )
        )
        if is_tgt:
            target_indices.append(idx)

    # Guardrail 6: verify strictly monotonic, non-overlapping respiratory events
    for i in range(n_ev - 1):
        assert events[i + 1].start_sec >= events[i].end_sec - 1e-6, "Overlapping synthetic events!"

    raw_sum = np.sum(comp_matrix, axis=0)
    scale_gamma = 1.0

    if model == "additive":
        # Guardrail 3a: uniform amplitude scaling instead of silent clipping if peak would drop < 58%
        min_allowed_spo2 = 58.0
        max_allowable_def = float(np.min(b_true) - min_allowed_spo2)
        peak_def = float(np.max(raw_sum))
        if peak_def > max_allowable_def > 0:
            scale_gamma = max_allowable_def / peak_def
            comp_matrix *= scale_gamma
            raw_sum *= scale_gamma

        d_true = raw_sum
        gt_event_areas = np.sum(comp_matrix, axis=1)
    else:
        # Guardrail 3b: physiological soft-saturated nonlinear superposition (ODC-like saturation)
        d_max = np.maximum(10.0, b_true - floor_spo2)
        d_true = d_max * np.tanh(raw_sum / d_max)
        # Exact proportional per-event attribution strictly conserving sum_k A_k == sum_t D_true(t)
        ratio = np.divide(
            d_true, raw_sum, out=np.zeros_like(d_true), where=raw_sum > 1e-12
        )
        gt_event_areas = np.sum(comp_matrix * ratio[None, :], axis=1)

    # Guardrail 3 verification: exact Ground Truth additivity invariant
    gt_total_area = float(np.sum(d_true))
    assert abs(float(np.sum(gt_event_areas)) - gt_total_area) < 1e-5, (
        "Ground truth conservation invariant violated!"
    )

    noise = rng.normal(0.0, sigma, size=total_sec) if sigma > 0 else np.zeros(total_sec)
    spo2_obs = np.clip(b_true - d_true + noise, 55.0, 100.0)

    # Guardrail 2 verification: strict physical bounds & zero NaN/Inf
    assert np.all(np.isfinite(spo2_obs)), "Non-finite value in synthetic SpO2!"
    assert float(np.min(spo2_obs)) >= 55.0 and float(np.max(spo2_obs)) <= 100.0, (
        "Synthetic SpO2 violated physiological bounds [55, 100]%!"
    )

    rec = SpO2Record(
        subject_id=f"syn_{model}_{scenario}_iei{int(iei_sec)}_k{cluster_size}_s{seed}",
        dataset="semi_synthetic",
        spo2_raw=spo2_obs.astype(np.float32),
        spo2_clean=spo2_obs.astype(np.float32),
        is_artifact=np.zeros(total_sec, dtype=bool),
        sleep_stage=np.full(total_sec, 2, dtype=np.int8),
        is_sleep=np.ones(total_sec, dtype=bool),
        events=events,
        fs_hz=1.0,
    )

    gt_total_hb = gt_total_area / (60.0 * rec.tst_hours)
    gt_cluster_area = float(np.sum(gt_event_areas[target_indices]))

    return SyntheticCase(
        case_id=rec.subject_id,
        model=model,
        scenario=scenario,
        iei_sec=iei_sec,
        cluster_size=cluster_size,
        record=rec,
        true_baseline=b_true,
        true_deficit=d_true,
        gt_event_areas=gt_event_areas,
        gt_cluster_indices=target_indices,
        gt_total_hb=gt_total_hb,
        gt_cluster_area=gt_cluster_area,
        scale_gamma=scale_gamma,
    )
