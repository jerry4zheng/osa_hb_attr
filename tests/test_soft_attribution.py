"""Unit tests for Scheme B (`HB_SoftAttr`) physiological kernel soft attribution."""

from __future__ import annotations

import numpy as np

from osa_hb_attr.algorithms.deconvolution import compute_deconvolution_hb
from osa_hb_attr.algorithms.soft_attribution import compute_soft_attribution_hb
from osa_hb_attr.config import RespiratoryEvent, SpO2Record, load_config

CFG = load_config("configs/default.yaml")


def _make_synthetic_night(
    n_sec: int = 1200,
    event_starts: list[float] | None = None,
    event_dur: float = 20.0,
    nan_slices: list[tuple[int, int]] | None = None,
    seed: int = 0,
) -> SpO2Record:
    rng = np.random.default_rng(seed)
    if event_starts is None:
        event_starts = [200.0, 230.0, 260.0, 600.0]
    t = np.arange(n_sec, dtype=np.float64)
    b = 96.0 + 0.2 * np.sin(2.0 * np.pi * t / 600.0)
    d = np.zeros(n_sec, dtype=np.float64)
    events = []
    for idx, st in enumerate(event_starts):
        en = st + event_dur
        nadir_t = en + 15.0
        pulse = 8.0 * np.exp(-0.5 * ((t - nadir_t) / 10.0) ** 2)
        pulse[t < st] = 0.0
        d += pulse
        events.append(
            RespiratoryEvent(
                event_id=idx,
                start_sec=float(st),
                end_sec=float(en),
                event_type="OA",
                sleep_stage_at_end=2,
                valid_for_hb=True,
            )
        )
    spo2 = np.clip(b - d + rng.normal(0.0, 0.1, size=n_sec), 60.0, 100.0).astype(np.float32)
    if nan_slices:
        for lo, hi in nan_slices:
            spo2[lo:hi] = np.nan

    return SpO2Record(
        subject_id="syn_test",
        dataset="syn",
        spo2_raw=spo2.copy(),
        spo2_clean=spo2,
        is_artifact=np.zeros(n_sec, dtype=bool),
        sleep_stage=np.full(n_sec, 2, dtype=np.int8),
        is_sleep=np.ones(n_sec, dtype=bool),
        events=events,
        fs_hz=1.0,
    )


def test_soft_attribution_weights_nonnegative_and_partition_of_unity() -> None:
    rec = _make_synthetic_night(seed=1)
    b_env = np.full(len(rec.spo2_clean), 96.5, dtype=np.float64)
    for rule in ("soft", "hard", "equal"):
        res = compute_soft_attribution_hb(rec, CFG, b_env=b_env, rule=rule)
        assert res.diagnostics["min_weight"] >= -1e-15
        assert res.diagnostics["max_weight_sum_err"] < 1e-12
        assert abs(res.diagnostics["conservation_ratio"] - 1.0) < 1e-12
        assert np.all(np.isfinite(res.event_areas_pct_sec))
        assert np.isfinite(res.hb_pct_min_per_h)


def test_soft_attribution_cluster_conservation_and_nnls_total_parity() -> None:
    for seed in range(5):
        rec = _make_synthetic_night(
            event_starts=[150.0, 180.0, 210.0, 240.0, 650.0, 685.0],
            seed=seed,
        )
        b_env = np.full(len(rec.spo2_clean), 96.5, dtype=np.float64)
        res_soft = compute_soft_attribution_hb(rec, CFG, b_env=b_env, rule="soft")
        res_nnls = compute_deconvolution_hb(rec, CFG, b_env=b_env)["HB_Deconv_NNLS"]

        assert abs(np.sum(res_soft.event_areas_pct_sec) - sum(res_soft.diagnostics["cluster_support_area"])) < 1e-9
        assert abs(np.sum(res_soft.event_areas_pct_sec) - np.sum(res_nnls.event_areas_pct_sec)) < 1e-7
        assert abs(res_soft.hb_pct_min_per_h - res_nnls.hb_pct_min_per_h) < 1e-7


def test_soft_attribution_single_event_nan_and_boundaries() -> None:
    rec1 = _make_synthetic_night(event_starts=[300.0], seed=2)
    b1 = np.full(len(rec1.spo2_clean), 96.5, dtype=np.float64)
    res1 = compute_soft_attribution_hb(rec1, CFG, b_env=b1)
    assert len(res1.event_areas_pct_sec) == 1
    assert abs(res1.event_areas_pct_sec[0] - res1.diagnostics["cluster_support_area"][0]) < 1e-9

    rec_nan = _make_synthetic_night(event_starts=[200.0, 230.0, 260.0], nan_slices=[(225, 245)], seed=3)
    b_nan = np.full(len(rec_nan.spo2_clean), 96.5, dtype=np.float64)
    res_nan = compute_soft_attribution_hb(rec_nan, CFG, b_env=b_nan)
    assert np.isfinite(res_nan.hb_pct_min_per_h)
    assert abs(np.sum(res_nan.event_areas_pct_sec) - sum(res_nan.diagnostics["cluster_support_area"])) < 1e-9

    rec_bnd = _make_synthetic_night(n_sec=500, event_starts=[0.0, 25.0, 470.0], event_dur=20.0, seed=4)
    b_bnd = np.full(len(rec_bnd.spo2_clean), 96.5, dtype=np.float64)
    res_bnd = compute_soft_attribution_hb(rec_bnd, CFG, b_env=b_bnd)
    assert np.isfinite(res_bnd.hb_pct_min_per_h)
    assert len(res_bnd.event_areas_pct_sec) == 3


def test_soft_attribution_zero_events_and_zero_tst() -> None:
    rec0 = _make_synthetic_night(event_starts=[], seed=5)
    res0 = compute_soft_attribution_hb(rec0, CFG)
    assert res0.hb_pct_min_per_h == 0.0
    assert len(res0.event_areas_pct_sec) == 0

    rec_nt = _make_synthetic_night(seed=6)
    rec_nt.is_sleep[:] = False
    res_nt = compute_soft_attribution_hb(rec_nt, CFG)
    assert res_nt.hb_pct_min_per_h == 0.0
    assert len(res_nt.event_areas_pct_sec) == 0


def test_soft_attribution_adjacent_clusters_disjoint_active_support() -> None:
    """Two clusters separated by 121 s (>120 s cluster_gap) must not double-count active support."""
    # Event 0: [200, 220], Event 1: [341, 361] -> gap = 121 s > 120 s (2 distinct clusters)
    rec = _make_synthetic_night(n_sec=800, event_starts=[200.0, 341.0], event_dur=20.0, seed=7)
    b_env = np.full(len(rec.spo2_clean), 96.5, dtype=np.float64)
    res = compute_soft_attribution_hb(rec, CFG, b_env=b_env, rule="soft")
    assert res.diagnostics["n_clusters"] == 2
    deficit = np.maximum(0.0, b_env - rec.spo2_clean.astype(np.float64))
    union_area = float(np.sum(deficit[res.diagnostics["support_mask"]]))
    sum_cluster_areas = float(sum(res.diagnostics["cluster_support_area"]))
    # If any second were counted in both clusters, sum_cluster_areas > union_area
    assert abs(sum_cluster_areas - union_area) < 1e-9
    assert abs(float(np.sum(res.event_areas_pct_sec)) - union_area) < 1e-9


def test_soft_attribution_ablation_rules_conservation() -> None:
    rec = _make_synthetic_night(event_starts=[200.0, 225.0, 250.0, 275.0], seed=7)
    b_env = np.full(len(rec.spo2_clean), 96.5, dtype=np.float64)
    ref = compute_soft_attribution_hb(rec, CFG, b_env=b_env, rule="soft")
    for rule in ("hard", "equal"):
        res = compute_soft_attribution_hb(rec, CFG, b_env=b_env, rule=rule)
        assert abs(np.sum(res.event_areas_pct_sec) - np.sum(ref.event_areas_pct_sec)) < 1e-9
