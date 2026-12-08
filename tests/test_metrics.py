"""Unit tests for Stage 3 statistical evaluation metrics (Wilcoxon, Holm, Bland-Altman, ICC)."""

from __future__ import annotations

import numpy as np

from osa_hb_attr.evaluation.metrics import (
    bland_altman_stats,
    error_reduction_rate,
    holm_bonferroni_adjust,
    icc_absolute_agreement,
    paired_wilcoxon_with_effect_size,
)


def test_paired_wilcoxon_and_holm() -> None:
    x = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0])
    y = x - 5.0
    w = paired_wilcoxon_with_effect_size(x, y)
    assert w["n"] == 8
    assert np.isclose(w["median_diff"], 5.0)
    assert np.isclose(w["rank_biserial_r"], 1.0)
    assert w["p_value"] < 0.01

    adj = holm_bonferroni_adjust([0.001, 0.04, 0.02, np.nan])
    assert np.isclose(adj[0], 0.003)
    assert np.isclose(adj[2], 0.04)
    assert np.isclose(adj[1], 0.04)
    assert np.isnan(adj[3])


def test_bland_altman_and_icc_exact() -> None:
    x = np.linspace(10.0, 100.0, 20)
    # Identical arrays -> bias=0, ICC=1.0
    ba0 = bland_altman_stats(x, x)
    icc0 = icc_absolute_agreement(x, x)
    assert np.isclose(ba0["bias"], 0.0)
    assert np.isclose(icc0["icc"], 1.0)

    # Pure proportional bias: y = 0.8 * x -> diff = +0.2 * x -> positive slope!
    y = 0.8 * x
    ba1 = bland_altman_stats(x, y)
    icc1 = icc_absolute_agreement(x, y)
    assert ba1["prop_slope"] > 0.2
    assert ba1["prop_p_value"] < 1e-10
    assert 0.5 < icc1["icc"] < 0.98
    assert np.isclose(error_reduction_rate(20.0, 5.0), 75.0)
