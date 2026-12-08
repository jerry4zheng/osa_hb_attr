"""Publication-grade statistical evaluation metrics for Hypoxic Burden methodology studies.

Implements:
  - Paired Wilcoxon signed-rank test + Rank-Biserial Correlation effect size + 95% Bootstrap CI
  - Holm-Bonferroni step-down multiple-comparison p-value adjustment
  - Bland-Altman Bias, 95% Limits of Agreement, and Proportional Bias regression test
  - ICC(A,1) (two-way random effects, single measures, absolute agreement) with 95% CI
  - Error Reduction Rate (ERR %)
"""

from __future__ import annotations

import numpy as np
from scipy.stats import f as f_dist
from scipy.stats import linregress, rankdata, spearmanr, wilcoxon


def paired_wilcoxon_with_effect_size(
    x: np.ndarray,
    y: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired Wilcoxon signed-rank test comparing x vs y, with rank-biserial r and 95% CI."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    diff = a[mask] - b[mask]
    n = int(diff.size)
    if n < 3:
        return {
            "n": n,
            "median_diff": float(np.median(diff)) if n > 0 else np.nan,
            "ci95_low": np.nan,
            "ci95_high": np.nan,
            "p_value": np.nan,
            "rank_biserial_r": np.nan,
        }

    med_diff = float(np.median(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_meds = np.median(diff[idx], axis=1)
    ci_lo, ci_hi = float(np.percentile(boot_meds, 2.5)), float(np.percentile(boot_meds, 97.5))

    nz = diff[diff != 0.0]
    if nz.size == 0:
        return {
            "n": n,
            "median_diff": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "p_value": 1.0,
            "rank_biserial_r": 0.0,
        }

    res = wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
    ranks = rankdata(np.abs(nz))
    w_pos = float(np.sum(ranks[nz > 0]))
    w_neg = float(np.sum(ranks[nz < 0]))
    r_rb = (w_pos - w_neg) / (w_pos + w_neg)

    return {
        "n": n,
        "median_diff": med_diff,
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "p_value": float(res.pvalue),
        "rank_biserial_r": float(r_rb),
    }


def holm_bonferroni_adjust(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values preserving original ordering."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    out = np.full(m, np.nan, dtype=np.float64)
    finite_idx = np.where(np.isfinite(p))[0]
    k = len(finite_idx)
    if k == 0:
        return out
    order = finite_idx[np.argsort(p[finite_idx])]
    adj = np.empty(k, dtype=np.float64)
    running_max = 0.0
    for rank_i, orig_i in enumerate(order):
        val = min(1.0, float(p[orig_i]) * (k - rank_i))
        running_max = max(running_max, val)
        adj[rank_i] = running_max
    out[order] = adj
    return out


def bland_altman_stats(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Bland-Altman agreement statistics + linear & Spearman proportional bias tests.

    Computes diff = x - y vs mean = (x + y) / 2.
    """
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    n = int(a.size)
    if n < 3:
        return {
            "n": n,
            "bias": np.nan,
            "sd_diff": np.nan,
            "loa_low": np.nan,
            "loa_high": np.nan,
            "prop_slope": np.nan,
            "prop_intercept": np.nan,
            "prop_p_value": np.nan,
            "prop_spearman_rho": np.nan,
            "prop_spearman_p": np.nan,
        }

    diff = a - b
    mean_xy = 0.5 * (a + b)
    bias = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1))
    loa_lo = bias - 1.96 * sd_diff
    loa_hi = bias + 1.96 * sd_diff

    if sd_diff <= 1e-12 or float(np.std(mean_xy)) <= 1e-12:
        slope, intercept, lr_p, rho, sp_p = 0.0, bias, 1.0, 0.0, 1.0
    else:
        lr = linregress(mean_xy, diff)
        rho, sp_p = spearmanr(mean_xy, diff)
        slope, intercept, lr_p = float(lr.slope), float(lr.intercept), float(lr.pvalue)

    return {
        "n": n,
        "bias": bias,
        "sd_diff": sd_diff,
        "loa_low": float(loa_lo),
        "loa_high": float(loa_hi),
        "prop_slope": slope,
        "prop_intercept": intercept,
        "prop_p_value": lr_p,
        "prop_spearman_rho": float(rho),
        "prop_spearman_p": float(sp_p),
    }


def icc_absolute_agreement(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Two-way random effects, single measures, absolute agreement ICC(A,1) with 95% CI.

    Follows McGraw & Wong (1996), Psychological Methods 1(1):30-46 (Table 4, Case 2A).
    """
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    mat = np.column_stack([a[mask], b[mask]])
    n, k = mat.shape
    if n < 3 or k != 2:
        return {"icc": np.nan, "ci95_low": np.nan, "ci95_high": np.nan}

    grand_mean = float(np.mean(mat))
    row_means = np.mean(mat, axis=1)
    col_means = np.mean(mat, axis=0)

    ss_rows = k * float(np.sum((row_means - grand_mean) ** 2))
    ss_cols = n * float(np.sum((col_means - grand_mean) ** 2))
    ss_total = float(np.sum((mat - grand_mean) ** 2))
    ss_err = max(0.0, ss_total - ss_rows - ss_cols)

    ms_r = ss_rows / (n - 1)
    ms_c = ss_cols / (k - 1)
    ms_e = ss_err / ((n - 1) * (k - 1))

    denom = ms_r + (k - 1) * ms_e + (k / n) * (ms_c - ms_e)
    if denom <= 1e-12:
        return {"icc": 1.0 if ss_err < 1e-12 else np.nan, "ci95_low": np.nan, "ci95_high": np.nan}

    icc = (ms_r - ms_e) / denom

    # Satterthwaite approximation for 95% CI of ICC(A,1)
    if ms_e <= 1e-12:
        return {"icc": float(np.clip(icc, -1.0, 1.0)), "ci95_low": 1.0, "ci95_high": 1.0}

    a_coef = (k * icc) / (n * (1.0 - icc)) if icc < 1.0 - 1e-9 else 1e6
    b_coef = 1.0 + (k * icc * (n - 1)) / (n * (1.0 - icc)) if icc < 1.0 - 1e-9 else 1e6
    v_num = (a_coef * ms_c + b_coef * ms_e) ** 2
    v_den = ((a_coef * ms_c) ** 2) / (k - 1) + ((b_coef * ms_e) ** 2) / ((n - 1) * (k - 1))
    v = max(1.0, v_num / max(v_den, 1e-12))

    f_l = float(f_dist.ppf(0.975, n - 1, v))
    f_u = float(f_dist.ppf(0.975, v, n - 1))

    ci_lo = (n * (ms_r - f_l * ms_e)) / (
        f_l * (k * ms_c + (k * n - k - n) * ms_e) + n * ms_r
    )
    ci_hi = (n * (f_u * ms_r - ms_e)) / (
        k * ms_c + (k * n - k - n) * ms_e + n * f_u * ms_r
    )
    return {
        "icc": float(np.clip(icc, -1.0, 1.0)),
        "ci95_low": float(np.clip(ci_lo, -1.0, 1.0)),
        "ci95_high": float(np.clip(ci_hi, -1.0, 1.0)),
    }


def error_reduction_rate(baseline_err: float, proposed_err: float) -> float:
    """Compute Error Reduction Rate ERR (%) = (base - prop) / base * 100."""
    if not np.isfinite(baseline_err) or baseline_err <= 1e-12:
        return np.nan
    return float((baseline_err - proposed_err) / baseline_err * 100.0)
