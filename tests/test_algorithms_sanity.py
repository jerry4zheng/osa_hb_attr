"""Comprehensive unit tests for preprocessing, Azarbarzin, Scheme A, Scheme B, and simulation guardrails."""

from __future__ import annotations

import numpy as np

from osa_hb_attr.algorithms.adaptive_seg import compute_adaptive_seg_hb
from osa_hb_attr.algorithms.azarbarzin import compute_azarbarzin_suite
from osa_hb_attr.algorithms.deconvolution import compute_deconvolution_hb
from osa_hb_attr.algorithms.soft_attribution import compute_soft_attribution_hb
from osa_hb_attr.config import RespiratoryEvent, SpO2Record, load_config
from osa_hb_attr.preprocessing.spo2_clean import (
    clean_spo2,
    compute_upper_envelope_baseline,
    normalize_spo2_units,
)
from osa_hb_attr.simulation.semi_synthetic import (
    IsolatedKernel,
    extract_isolated_kernels,
    generate_synthetic_case,
)


def _make_desat_pulse(t: np.ndarray, t_end: float, lag: float = 20.0, depth: float = 8.0) -> np.ndarray:
    """Smooth asymmetric physiological desaturation pulse peaking right of t_end."""
    dt = t - (t_end + lag)
    width = np.where(dt < 0, 10.0, 18.0)
    return depth * np.exp(-0.5 * (dt / width) ** 2)


def test_normalize_spo2_units_fraction_and_percent() -> None:
    frac = np.array([0.96, 0.95, 0.92])
    out, scaled = normalize_spo2_units(frac)
    assert scaled is True
    assert np.allclose(out, [96.0, 95.0, 92.0])

    pct = np.array([96.0, 95.0, 92.0])
    out2, scaled2 = normalize_spo2_units(pct)
    assert scaled2 is False
    assert np.allclose(out2, pct)


def test_clean_spo2_red_line_filters() -> None:
    cfg = load_config("configs/default.yaml")
    sig = np.full(100, 96.0, dtype=np.float32)
    # 1. Short 2-second probe drop (<50%) -> flagged & linearly interpolated
    sig[20:22] = 0.0
    # 2. Long 12-second probe drop (<50%) -> flagged & kept NaN
    sig[50:62] = 0.0
    # 3. Single-second sharp transient spike > 4%/s (96 -> 89 -> 96)
    sig[80] = 89.0
    # 4. Realistic smooth descent + 3-second sample-and-hold physiological resaturation staircase
    sig[84:88] = [93.0, 90.0, 88.0, 86.0]
    sig[88:91] = 85.0
    sig[91:94] = 91.0
    sig[94:97] = 96.0

    cleaned, art = clean_spo2(sig, cfg)
    assert art[20] and art[21]
    assert np.isfinite(cleaned[20]) and np.isfinite(cleaned[21])
    assert np.all(art[50:62])
    assert np.all(np.isnan(cleaned[50:62]))
    assert art[80]
    assert not np.any(art[88:97])


def test_upper_envelope_baseline_noise_stability() -> None:
    cfg = load_config("configs/default.yaml")
    rng = np.random.default_rng(123)
    n = 1800
    spo2 = (96.0 + rng.normal(0.0, 0.25, size=n)).astype(np.float32)
    b_env = compute_upper_envelope_baseline(
        spo2, np.ones(n, dtype=bool), [], cfg
    )
    # Must stay tightly around true 96.0% without extreme-value +0.8% overshoot
    assert abs(float(np.median(b_env)) - 96.0) < 0.25


def test_isolated_events_zero_overlap_and_all_methods_agree() -> None:
    cfg = load_config("configs/default.yaml")
    t = np.arange(3600, dtype=np.float64)
    spo2 = np.full_like(t, 97.0)
    event_ends = [300, 700, 1100, 1500, 1900, 2300]
    events = []
    for i, te in enumerate(event_ends):
        spo2 -= _make_desat_pulse(t, te, lag=20.0, depth=7.0)
        events.append(RespiratoryEvent(i, te - 15.0, float(te), "OA", 2, True))

    true_hb = float(np.sum(np.maximum(0.0, 97.0 - spo2)) / 60.0)
    rec = SpO2Record(
        subject_id="syn_isolated",
        dataset="unit_test",
        spo2_raw=spo2.astype(np.float32),
        spo2_clean=spo2.astype(np.float32),
        is_artifact=np.zeros(len(t), dtype=bool),
        sleep_stage=np.full(len(t), 2, dtype=np.int8),
        is_sleep=np.ones(len(t), dtype=bool),
        events=events,
    )
    suite = compute_azarbarzin_suite(rec, cfg)
    d = suite["diagnostics"]
    res_a = compute_adaptive_seg_hb(rec, cfg, b_env=suite["b_env"])
    res_b = compute_soft_attribution_hb(rec, cfg, b_env=suite["b_env"])
    res_nnls = compute_deconvolution_hb(rec, cfg, b_env=suite["b_env"])["HB_Deconv_NNLS"]

    assert d["u_min_sec"] > 0
    assert d["overlap_event_ratio_pct"] == 0.0
    assert np.isclose(d["hb_orig_overlap"], d["hb_orig_trunc"], rtol=1e-6)
    assert res_a.overlap_event_ratio == 0.0
    assert np.isclose(res_a.diagnostics["conservation_ratio"], 1.0, atol=1e-6)
    # Scheme A, Scheme B (SoftAttr), and NNLS ablation accurately recover ground truth HB on isolated events (<5% error)
    assert abs(res_a.hb_pct_min_per_h - true_hb) / true_hb < 0.05
    assert abs(res_b.hb_pct_min_per_h - true_hb) / true_hb < 0.05
    assert abs(res_nnls.hb_pct_min_per_h - true_hb) / true_hb < 0.05


def test_clustered_events_conservation_and_overlap_elimination() -> None:
    cfg = load_config("configs/default.yaml")
    t = np.arange(3600, dtype=np.float64)
    spo2 = np.full_like(t, 97.0)
    event_ends = [200, 500, 800, 1100, 1400] + [1800 + 25 * k for k in range(10)]
    events = []
    for i, te in enumerate(event_ends):
        spo2 -= _make_desat_pulse(t, te, lag=20.0, depth=6.0)
        events.append(RespiratoryEvent(i, te - 15.0, float(te), "OA", 2, True))
    spo2 = np.clip(spo2, 65.0, 100.0)

    rec = SpO2Record(
        subject_id="syn_clustered",
        dataset="unit_test",
        spo2_raw=spo2.astype(np.float32),
        spo2_clean=spo2.astype(np.float32),
        is_artifact=np.zeros(len(t), dtype=bool),
        sleep_stage=np.full(len(t), 2, dtype=np.int8),
        is_sleep=np.ones(len(t), dtype=bool),
        events=events,
    )
    suite = compute_azarbarzin_suite(rec, cfg)
    d = suite["diagnostics"]
    res_a = compute_adaptive_seg_hb(rec, cfg, b_env=suite["b_env"])
    res_b = compute_soft_attribution_hb(rec, cfg, b_env=suite["b_env"])
    res_nnls = compute_deconvolution_hb(rec, cfg, b_env=suite["b_env"])["HB_Deconv_NNLS"]

    assert d["u_min_sec"] > 0
    assert d["overlap_event_ratio_pct"] > 50.0
    assert d["hb_orig_overlap"] > d["hb_orig_trunc"]

    # Scheme A guarantees strictly disjoint windows & exact conservation ratio == 1.0
    for i in range(len(res_a.event_windows) - 1):
        assert res_a.event_windows[i][1] <= res_a.event_windows[i + 1][0]
    assert np.isclose(res_a.diagnostics["conservation_ratio"], 1.0, atol=1e-6)

    # Scheme B (SoftAttr) and NNLS ablation produce strictly non-negative per-event areas & conservation
    assert np.all(res_b.event_areas_pct_sec >= 0.0)
    assert np.isclose(res_b.diagnostics["conservation_ratio"], 1.0, atol=1e-12)
    assert np.all(res_nnls.event_areas_pct_sec >= 0.0)
    assert res_nnls.diagnostics["median_cluster_r2"] > 0.85


def test_semi_synthetic_guardrails_both_models_and_determinism() -> None:
    cfg = load_config("configs/default.yaml")
    # Build two realistic isolated kernels (not Gamma!) with large depth to trigger Model 1 scaling guardrail
    t_k = np.arange(90, dtype=np.float64)
    prof = _make_desat_pulse(t_k, t_end=15.0, lag=18.0, depth=14.0)
    prof[prof < 0.2] = 0.0
    kern = IsolatedKernel(
        kernel_id="test_k1",
        source_subject_id="subj_a",
        source_dataset="unit_test",
        event_type="OA",
        duration_sec=15.0,
        deficit_profile=prof,
        anchor_end_idx=15,
        peak_drop_pct=float(np.max(prof)),
        area_pct_sec=float(np.sum(prof)),
    )

    # Model 1 (Additive) with extreme density (IEI=5s, K=6) -> triggers anti-underflow scaling gamma < 1
    case1 = generate_synthetic_case(
        [kern], iei_sec=5.0, cluster_size=6, model="additive", scenario="mixed_night", seed=7, cfg=cfg
    )
    assert case1.scale_gamma <= 1.0
    assert float(np.min(case1.record.spo2_clean)) >= 55.0
    assert abs(float(np.sum(case1.gt_event_areas)) - float(np.sum(case1.true_deficit))) < 1e-5

    # Model 2 (Soft-saturated) -> stays strictly > 65% floor before noise, exact proportional GT sum
    case2 = generate_synthetic_case(
        [kern], iei_sec=5.0, cluster_size=6, model="soft_saturated", scenario="severe_periodic", seed=7, cfg=cfg
    )
    assert float(np.min(case2.true_baseline - case2.true_deficit)) >= 65.0
    assert abs(float(np.sum(case2.gt_event_areas)) - float(np.sum(case2.true_deficit))) < 1e-5

    # Determinism check: same seed -> bit-identical synthetic trace
    case2_repeat = generate_synthetic_case(
        [kern], iei_sec=5.0, cluster_size=6, model="soft_saturated", scenario="severe_periodic", seed=7, cfg=cfg
    )
    assert np.array_equal(case2.record.spo2_clean, case2_repeat.record.spo2_clean)
    assert np.array_equal(case2.gt_event_areas, case2_repeat.gt_event_areas)

    # Kernel extractor sanity check on synthetic isolated record
    t = np.arange(1200, dtype=np.float64)
    s = 96.0 - _make_desat_pulse(t, t_end=415.0, lag=18.0, depth=7.0)
    iso_rec = SpO2Record(
        subject_id="iso_src",
        dataset="unit_test",
        spo2_raw=s.astype(np.float32),
        spo2_clean=s.astype(np.float32),
        is_artifact=np.zeros(len(t), dtype=bool),
        sleep_stage=np.full(len(t), 2, dtype=np.int8),
        is_sleep=np.ones(len(t), dtype=bool),
        events=[RespiratoryEvent(0, 400.0, 415.0, "OA", 2, True)],
    )
    extracted = extract_isolated_kernels([iso_rec], cfg, guard_sec=180)
    assert len(extracted) == 1
    assert extracted[0].source_subject_id == "iso_src"
    assert extracted[0].peak_drop_pct >= 6.5


def test_edge_cases_zero_events_single_event_and_nan_cluster() -> None:
    """Ensure all 3 algorithm families handle 0-event, 1-event, and all-NaN recordings gracefully."""
    cfg = load_config("configs/default.yaml")
    n = 1800
    flat = np.full(n, 96.0, dtype=np.float32)

    # Case 1: 0 respiratory events (Normal AHI=0.0 subject)
    rec0 = SpO2Record(
        subject_id="edge_zero",
        dataset="unit_test",
        spo2_raw=flat.copy(),
        spo2_clean=flat.copy(),
        is_artifact=np.zeros(n, dtype=bool),
        sleep_stage=np.full(n, 2, dtype=np.int8),
        is_sleep=np.ones(n, dtype=bool),
        events=[],
    )
    s0 = compute_azarbarzin_suite(rec0, cfg)
    a0 = compute_adaptive_seg_hb(rec0, cfg, b_env=s0["b_env"])
    b0 = compute_soft_attribution_hb(rec0, cfg, b_env=s0["b_env"])
    n0 = compute_deconvolution_hb(rec0, cfg, b_env=s0["b_env"])["HB_Deconv_NNLS"]
    assert s0["HB_Orig_Overlap"].hb_pct_min_per_h == 0.0
    assert a0.hb_pct_min_per_h == 0.0
    assert b0.hb_pct_min_per_h == 0.0
    assert n0.hb_pct_min_per_h == 0.0

    # Case 2: Single event + all-NaN around event
    nan_sig = flat.copy()
    nan_sig[450:700] = np.nan
    rec1 = SpO2Record(
        subject_id="edge_single_nan",
        dataset="unit_test",
        spo2_raw=nan_sig.copy(),
        spo2_clean=nan_sig.copy(),
        is_artifact=np.isnan(nan_sig),
        sleep_stage=np.full(n, 2, dtype=np.int8),
        is_sleep=np.ones(n, dtype=bool),
        events=[RespiratoryEvent(0, 500.0, 520.0, "OA", 2, True)],
    )
    s1 = compute_azarbarzin_suite(rec1, cfg)
    a1 = compute_adaptive_seg_hb(rec1, cfg, b_env=s1["b_env"])
    b1 = compute_soft_attribution_hb(rec1, cfg, b_env=s1["b_env"])
    n1 = compute_deconvolution_hb(rec1, cfg, b_env=s1["b_env"])["HB_Deconv_NNLS"]
    assert np.isfinite(s1["HB_Orig_Overlap"].hb_pct_min_per_h)
    assert np.isfinite(a1.hb_pct_min_per_h)
    assert np.isfinite(b1.hb_pct_min_per_h)
    assert np.isfinite(n1.hb_pct_min_per_h)

