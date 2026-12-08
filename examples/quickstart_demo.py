#!/usr/bin/env python3
"""Zero-download quick-start demonstration of osa_hb_attr (Scheme A & Scheme B).

Runs directly on a self-contained synthetic clustered SpO2 trace (< 0.2 s) without
requiring PhysioNet downloads, printing side-by-side Hypoxic Burden estimates and
exact cluster ground-truth recovery errors.

Usage:
    python examples/quickstart_demo.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from osa_hb_attr.algorithms.adaptive_seg import compute_adaptive_seg_hb
from osa_hb_attr.algorithms.azarbarzin import compute_azarbarzin_suite
from osa_hb_attr.algorithms.soft_attribution import compute_soft_attribution_hb
from osa_hb_attr.config import RespiratoryEvent, SpO2Record, load_config


def _make_demo_record(iei_sec: float = 10.0) -> tuple[SpO2Record, float]:
    """Create a 30-minute synthetic 1 Hz SpO2 recording with a dense 4-event cluster."""
    total_sec = 1800
    t = np.arange(total_sec, dtype=np.float64)
    b_true = 96.5 + 0.30 * np.sin(2.0 * np.pi * t / 1800.0 + 0.5)
    d_true = np.zeros(total_sec, dtype=np.float64)
    events: list[RespiratoryEvent] = []

    def _pulse(dur: float, depth: float) -> np.ndarray:
        L = int(round(dur + 60))
        u = np.arange(L, dtype=np.float64)
        t_on, t_pk = 14.0, dur + 16.0
        raw = np.zeros(L, dtype=np.float64)
        m1 = (u >= t_on) & (u <= t_pk)
        raw[m1] = np.power((u[m1] - t_on) / max(1.0, t_pk - t_on), 1.35)
        m2 = u > t_pk
        raw[m2] = np.exp(-(u[m2] - t_pk) / 7.0)
        raw = gaussian_filter1d(raw, sigma=2.0)
        raw[raw < 0.008 * np.max(raw)] = 0.0
        return raw / np.max(raw) * depth

    # 4 spaced events + 4 densely clustered events (IEI = iei_sec)
    schedule = [(22.0, 6.0, 150.0), (24.0, 7.0, 150.0), (20.0, 5.5, 150.0), (25.0, 6.5, 220.0)]
    schedule += [(22.0, 6.5, iei_sec), (26.0, 8.0, iei_sec), (20.0, 6.0, iei_sec), (25.0, 7.5, 0.0)]

    cursor = 200.0
    for dur, depth, gap in schedule:
        p = _pulse(dur, depth)
        s = int(round(cursor))
        e = min(total_sec, s + len(p))
        d_true[s:e] += p[: e - s]
        events.append(RespiratoryEvent(len(events), cursor, cursor + dur, "OA", 2, True))
        cursor += dur + gap

    rng = np.random.default_rng(42)
    spo2 = np.clip(b_true - d_true + rng.normal(0.0, 0.18, size=total_sec), 60.0, 100.0).astype(np.float32)

    rec = SpO2Record(
        subject_id="quickstart_demo",
        dataset="synthetic_demo",
        spo2_raw=spo2,
        spo2_clean=spo2,
        is_artifact=np.zeros(total_sec, dtype=bool),
        sleep_stage=np.full(total_sec, 2, dtype=np.int8),
        is_sleep=np.ones(total_sec, dtype=bool),
        events=events,
        fs_hz=1.0,
    )
    gt_hb = float(np.sum(d_true)) / (60.0 * rec.tst_hours)
    return rec, gt_hb


def main() -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    cfg = load_config(cfg_path)
    record, gt_hb = _make_demo_record(iei_sec=10.0)

    suite = compute_azarbarzin_suite(record, cfg)
    res_a = compute_adaptive_seg_hb(record, cfg, b_env=suite["b_env"])
    res_b = compute_soft_attribution_hb(record, cfg, b_env=suite["b_env"])

    print("osa_hb_attr Quick-Start Demo (30 min synthetic 1 Hz SpO2, dense cluster IEI = 10 s)")
    print("-" * 74)
    print(f"{'Method':<28s} {'HB (%·min/h)':>14s} {'Error vs GT':>14s} {'Notes':>14s}")
    print("-" * 74)
    print(f"{'Ground Truth (exact)':<28s} {gt_hb:14.2f} {'0.0%':>14s} {'Reference':>14s}")
    for label, val, note in [
        ("Fixed Window [-10,+50] s", suite["HB_Fixed"].hb_pct_min_per_h, "Overlap bias"),
        ("Conventional (Overlap)", suite["HB_Orig_Overlap"].hb_pct_min_per_h, "100 s max"),
        ("Conventional (Truncated)", suite["HB_Orig_Trunc"].hb_pct_min_per_h, "Clipped"),
        ("Scheme A (HB_AdaptSeg)", res_a.hb_pct_min_per_h, f"CR={res_a.diagnostics['conservation_ratio']:.3f}"),
        ("Scheme B (HB_SoftAttr)", res_b.hb_pct_min_per_h, f"tau={res_b.diagnostics['tau_circ_sec']:.1f}s"),
    ]:
        rel = (val - gt_hb) / gt_hb * 100.0
        print(f"{label:<28s} {val:14.2f} {rel:+13.1f}% {note:>14s}")


if __name__ == "__main__":
    main()
