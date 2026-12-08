#!/usr/bin/env python3
"""Generate publication-grade Fig 2: Mathematical & Physiological Principles Schematic.

100% programmatically computed from actual `osa_hb_attr` algorithmic functions & a real clinical
isolated kernel, styled to publication typography standards (500 DPI PNG + vector PDF/SVG).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from osa_hb_attr.algorithms.deconvolution import asymmetric_apnea_basis
from osa_hb_attr.config import load_config
from osa_hb_attr.io.ucddb import load_record_parquet
from osa_hb_attr.plotting_style import PALETTE, apply_journal_style, style_panel_title
from osa_hb_attr.simulation.semi_synthetic import extract_isolated_kernels


def main() -> None:
    cfg = load_config("configs/default.yaml")
    proc_root = Path(cfg["paths"]["data_processed"])
    res_dir = Path(cfg["paths"]["results"])
    fig_dir = Path(cfg["paths"]["figures"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    apply_journal_style(base_font=10.2)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.2, 3.85), dpi=500)

    # =========================================================================
    # Panel A: Scheme A (HB_AdaptSeg) — Voronoi Nadir & Disjoint Valley-Peak
    # =========================================================================
    n_t = 120
    t = np.arange(n_t, dtype=float)
    b_env = np.full(n_t, 97.0)
    tau_c, p_r, tau_rec = 18.0, 1.3, 6.0

    e1_s, e1_e = 10.0, 30.0
    e2_s, e2_e = 42.0, 62.0
    phi1 = asymmetric_apnea_basis(n_t, e1_s, e1_e, tau_c, p_r, tau_rec, disp_sigma=2.0)
    phi2 = asymmetric_apnea_basis(n_t, e2_s, e2_e, tau_c, p_r, tau_rec, disp_sigma=2.0)
    d1 = phi1 / np.max(phi1) * 6.5
    d2 = phi2 / np.max(phi2) * 8.2
    spo2_a = b_env - (d1 + d2)

    p1_hat = e1_e + tau_c
    p2_hat = e2_e + tau_c
    v_mid = 0.5 * (p1_hat + p2_hat)

    tn1 = int(np.argmin(spo2_a[: int(v_mid) + 1]))
    tn2 = int(v_mid) + int(np.argmin(spo2_a[int(v_mid) :]))
    t_split = tn1 + int(np.argmax(spo2_a[tn1 : tn2 + 1]))

    def_a = b_env - spo2_a
    l1 = tn1
    while l1 > 0 and def_a[l1] > 0.15:
        l1 -= 1
    r2 = tn2
    while r2 < n_t - 1 and def_a[r2] > 0.15:
        r2 += 1

    ax1.barh(98.55, e1_e - e1_s, left=e1_s, height=0.64, facecolor="#E2E8F0", edgecolor="#475569", linewidth=0.9)
    ax1.barh(98.55, e2_e - e2_s, left=e2_s, height=0.64, facecolor="#E2E8F0", edgecolor="#475569", linewidth=0.9)
    ax1.text(0.5 * (e1_s + e1_e), 98.55, "Event 1", ha="center", va="center", color="#1E293B", fontsize=7.6, fontweight="bold")
    ax1.text(0.5 * (e2_s + e2_e), 98.55, "Event 2", ha="center", va="center", color="#1E293B", fontsize=7.6, fontweight="bold")

    ax1.plot(t, b_env, color=PALETTE["scheme_b"], ls="--", lw=1.35, label=r"$B_{\mathrm{env}}(t)$")
    ax1.plot(t, spo2_a, color=PALETTE["ink"], lw=1.8, label=r"$\mathrm{SpO}_2(t)$")
    ax1.fill_between(t[l1 : t_split + 1], spo2_a[l1 : t_split + 1], b_env[l1 : t_split + 1], color=PALETTE["scheme_a"], alpha=0.28, label=r"$A_1: [l_1, t_{\mathrm{split}})$")
    ax1.fill_between(t[t_split : r2 + 1], spo2_a[t_split : r2 + 1], b_env[t_split : r2 + 1], color=PALETTE["scheme_b"], alpha=0.28, label=r"$A_2: [t_{\mathrm{split}}, r_2)$")

    ax1.axvline(v_mid, color=PALETTE["accent_purple"], ls=":", lw=1.4, label="Voronoi mid")
    ax1.axvline(t_split, color=PALETTE["orig_overlap"], ls="--", lw=1.5, label=r"Split $t_{\mathrm{split}}$")

    ax1.scatter([tn1, tn2], [spo2_a[tn1], spo2_a[tn2]], color=PALETTE["accent_red"], s=36, zorder=6)
    ax1.scatter([t_split], [spo2_a[t_split]], color=PALETTE["orig_overlap"], marker="^", s=50, zorder=6)
    ax1.annotate(r"$t_{\mathrm{nadir},1}$", xy=(tn1, spo2_a[tn1]), xytext=(tn1 + 2, spo2_a[tn1] - 1.55),
                 ha="center", fontsize=8.8, color=PALETTE["accent_red"], arrowprops={"arrowstyle": "->", "color": PALETTE["accent_red"], "lw": 1.0})
    ax1.annotate(r"$t_{\mathrm{nadir},2}$", xy=(tn2, spo2_a[tn2]), xytext=(tn2 + 10, spo2_a[tn2] - 0.15),
                 fontsize=8.8, color=PALETTE["accent_red"], arrowprops={"arrowstyle": "->", "color": PALETTE["accent_red"], "lw": 1.0})
    ax1.annotate("Peak " + r"$\arg\max\tilde{S}$", xy=(t_split, spo2_a[t_split]), xytext=(t_split + 9, 97.95),
                 fontsize=8.5, color="#B45309", fontweight="bold", ha="left", va="center",
                 arrowprops={"arrowstyle": "->", "color": PALETTE["orig_overlap"], "lw": 1.1, "connectionstyle": "arc3,rad=0.12"})

    ax1.text(0.98, 0.04, r"Exact $\mathrm{CR} \equiv 1.000$", transform=ax1.transAxes,
             ha="right", va="bottom", fontsize=8.5, fontweight="bold", color="#075985",
             bbox={"boxstyle": "round,pad=0.25", "fc": "#EFF6FF", "ec": PALETTE["scheme_a"], "lw": 0.9})

    ax1.set_xlim(0, 118)
    ax1.set_ylim(87.0, 99.6)
    ax1.set_xlabel("Relative Time (s)")
    ax1.set_ylabel(r"$\mathrm{SpO}_2$ (%)")
    style_panel_title(ax1, "A", "Scheme A: Voronoi & Valley-Peak", fontsize=10.2)
    ax1.legend(loc="lower left", fontsize=7.8, handlelength=1.25, labelspacing=0.32, frameon=False)
    ax1.grid(axis="y")

    # =========================================================================
    # Panel B: Scheme B (HB_SoftAttr) — 3-Param Kernel & Soft Partition of Unity
    # =========================================================================
    e1b_s, e1b_e = 10.0, 30.0
    e2b_s, e2b_e = 38.0, 56.0
    k1 = asymmetric_apnea_basis(n_t, e1b_s, e1b_e, tau_c, p_r, tau_rec, disp_sigma=2.0)
    k2 = asymmetric_apnea_basis(n_t, e2b_s, e2b_e, tau_c, p_r, tau_rec, disp_sigma=2.0)
    d_obs = k1 * 125.0 + k2 * 138.0
    ksum = k1 + k2
    act_b = ksum > 0.01 * float(np.max(ksum))
    w1 = np.where(act_b, k1 / np.maximum(ksum, 1e-12), 0.0)
    w2 = np.where(act_b, k2 / np.maximum(ksum, 1e-12), 0.0)
    pulse1 = w1 * d_obs
    pulse2 = w2 * d_obs
    recon = pulse1 + pulse2

    ax2.barh(10.85, e1b_e - e1b_s, left=e1b_s, height=0.62, facecolor="#E2E8F0", edgecolor="#475569", linewidth=0.9)
    ax2.barh(10.85, e2b_e - e2b_s, left=e2b_s, height=0.62, facecolor="#F1F5F9", edgecolor="#64748B", linewidth=0.9)
    ax2.text(0.5 * (e1b_s + e1b_e), 10.85, r"$[t_{\mathrm{s},1}, t_{\mathrm{e},1}]$", ha="center", va="center", color="#1E293B", fontsize=7.4, fontweight="bold")
    ax2.text(0.5 * (e2b_s + e2b_e), 10.85, "Event 2", ha="center", va="center", color="#334155", fontsize=7.4, fontweight="bold")

    ax2.fill_between(t, 0, pulse1, color=PALETTE["scheme_a"], alpha=0.28, label=r"$w_1(t)D(t)$")
    ax2.plot(t, pulse1, color=PALETTE["scheme_a"], lw=1.4)
    ax2.fill_between(t, 0, pulse2, color=PALETTE["scheme_b"], alpha=0.26, label=r"$w_2(t)D(t)$")
    ax2.plot(t, pulse2, color=PALETTE["scheme_b"], lw=1.4)
    ax2.plot(t, recon, color=PALETTE["orig_overlap"], ls="--", lw=1.9, label=r"$D(t)=\sum w_i(t)D(t)$")

    t_pk1 = int(np.argmax(pulse1))
    ax2.axvline(e1b_e, color="#64748B", ls=":", lw=1.0)
    ax2.axvline(t_pk1, color=PALETTE["scheme_a"], ls=":", lw=1.0)
    ax2.annotate("", xy=(t_pk1, 8.95), xytext=(e1b_e, 8.95),
                 arrowprops={"arrowstyle": "<->", "color": PALETTE["ink"], "lw": 1.25})
    ax2.text(0.5 * (e1b_e + t_pk1), 9.18, r"$\tau_{\mathrm{circ}}$", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=PALETTE["ink"])

    ax2.annotate("Ramp\n" + r"$\propto (t-t_{\mathrm{on}})^p$", xy=(36, pulse1[36]), xytext=(3, 4.7),
                 fontsize=8.4, color="#075985", arrowprops={"arrowstyle": "->", "color": "#075985", "lw": 1.0})
    ax2.annotate("Wash-out\n" + r"$e^{-\Delta t/\tau_{\mathrm{rec}}}$", xy=(83, pulse2[83]), xytext=(92, 3.8),
                 fontsize=8.4, color="#065F46", arrowprops={"arrowstyle": "->", "color": "#065F46", "lw": 1.0})

    ax2.text(0.98, 0.97, r"$w_i(t)=\phi_i(t)/\sum_k \phi_k(t)$" + "\n" + r"$\sum_i w_i(t) \equiv 1$",
             transform=ax2.transAxes, ha="right", va="top", fontsize=7.5, fontweight="bold", color="#065F46",
             bbox={"boxstyle": "round,pad=0.22", "fc": "#ECFDF5", "ec": PALETTE["scheme_b"], "lw": 0.85})

    ax2.set_xlim(0, 138)
    ax2.set_ylim(0, 11.8)
    ax2.set_xlabel("Relative Time (s)")
    ax2.set_ylabel("Oxygen Deficit $D(t)$ (%)")
    style_panel_title(ax2, "B", "Scheme B: Physiological Soft Attribution", fontsize=10.2)
    ax2.legend(loc="upper right", bbox_to_anchor=(1.01, 0.76), fontsize=7.4, handlelength=1.15, frameon=False)
    ax2.grid(axis="y")

    # =========================================================================
    # Panel C: Dual-Model Anti-Inverse-Crime Superposition (Real Kernel)
    # =========================================================================
    test_ids = pd.read_csv(res_dir / "cohort_benchmark_challenge2018_test.csv")["subject_id"].tolist()[:40]
    recs = [load_record_parquet(sid, "challenge2018", proc_root) for sid in test_ids]
    kernels = extract_isolated_kernels(recs, cfg)
    cands = [k for k in kernels if 5.5 <= k.peak_drop_pct <= 9.0 and 18.0 <= k.duration_sec <= 30.0]
    kern = cands[0] if cands else kernels[0]

    n_c = 165
    tc = np.arange(n_c, dtype=float)
    b0 = 96.0
    d_max = b0 - 65.0
    comp = np.zeros((4, n_c), dtype=float)
    cur = 15
    for j in range(4):
        prof = kern.deficit_profile * 1.45
        e_i = min(n_c, cur + len(prof))
        comp[j, cur:e_i] = prof[: e_i - cur]
        cur += int(round(kern.duration_sec)) + 5

    raw_sum = np.sum(comp, axis=0)
    spo2_m1 = b0 - raw_sum
    spo2_m2 = b0 - d_max * np.tanh(raw_sum / d_max)

    for j in range(4):
        ax3.plot(tc, b0 - comp[j], color="#94A3B8", lw=0.9, ls=":", alpha=0.85,
                 label="Isolated kernels" if j == 0 else None)
    ax3.plot(tc, spo2_m1, color=PALETTE["scheme_a"], lw=1.8, label="Model 1: Additive")
    ax3.plot(tc, spo2_m2, color=PALETTE["orig_overlap"], lw=1.9, ls="--", label=r"Model 2: Soft-sat.")
    ax3.fill_between(tc, spo2_m1, spo2_m2, where=(spo2_m2 > spo2_m1 + 0.15), color=PALETTE["orig_trunc"], alpha=0.25, label="ODC saturation")
    ax3.axhline(65.0, color=PALETTE["accent_red"], ls="-.", lw=1.1, label="65% floor")

    idx_gap = int(np.argmax(spo2_m2 - spo2_m1))
    ax3.annotate("Nonlinear ODC\nsaturation", xy=(tc[idx_gap], 0.5 * (spo2_m1[idx_gap] + spo2_m2[idx_gap])),
                 xytext=(tc[idx_gap] + 35, 69.5),
                 fontsize=8.4, color="#B45309", fontweight="bold",
                 arrowprops={"arrowstyle": "->", "color": "#B45309", "lw": 1.0})

    ax3.set_xlim(0, n_c - 1)
    ax3.set_ylim(62.5, 98.5)
    ax3.set_xlabel("Cluster Time (s, Real Kernels)")
    ax3.set_ylabel(r"Synthetic $\mathrm{SpO}_2$ (%)")
    style_panel_title(ax3, "C", "Dual-Model Ground-Truth Physics", fontsize=10.2)
    ax3.legend(loc="lower left", bbox_to_anchor=(0.0, 0.05), fontsize=7.8, handlelength=1.25, labelspacing=0.30, frameon=False)
    ax3.grid(axis="y")

    fig.tight_layout(w_pad=1.4)
    for ext in cfg["plotting"]["formats"]:
        dpi = 500 if ext == "png" else 300
        fig.savefig(fig_dir / f"fig2_algorithm_schematic.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved upgraded Fig 2 -> {fig_dir / 'fig2_algorithm_schematic.png'}")


if __name__ == "__main__":
    main()
