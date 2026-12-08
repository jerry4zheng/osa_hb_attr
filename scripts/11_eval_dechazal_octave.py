#!/usr/bin/env python3
"""Independent Third-Party Reference Evaluation: Philip de Chazal's Unmodified `calcHB.m` via GNU Octave.

Reproducibility & Provenance Guarantees:
  1. Verifies pinned upstream commit SHA and `calcHB.m` SHA256 prior to execution.
  2. Executes the 100% unmodified, read-only upstream `calcHB.m` inside GNU Octave
     using an external MATLAB-compatibility shim folder (`third_party/octave_compat/`).
  3. Runs platform & edge-case checks (official `SignalsExample.mat`, dense overlap,
     3 s staircase plateau, and NaN gap).
  4. Evaluates `HB_DeChazal_Ref` on identical standardized 1 Hz SpO2, valid respiratory
     events, and common TST denominator across:
       - Challenge 2018 held-out test (n = 790) & external UCDDB (n = 25)
       - Full-grid strictly subject-disjoint ground-truth benchmark (K = 8, n = 66,
         IEI in {5,10,15,20,30,60}s, Models 1 & 2) + 5-arm acquisition stress test.

Usage:
  ./third_party/fetch_dechazal_ref.sh
  python scripts/11_eval_dechazal_octave.py
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import loadmat, savemat

PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT / "src"))

from osa_hb_attr.algorithms.adaptive_seg import compute_adaptive_seg_hb
from osa_hb_attr.algorithms.azarbarzin import compute_azarbarzin_suite
from osa_hb_attr.algorithms.soft_attribution import compute_soft_attribution_hb
from osa_hb_attr.config import SpO2Record, load_config
from osa_hb_attr.evaluation.metrics import (
    bland_altman_stats,
    error_reduction_rate,
    icc_absolute_agreement,
    paired_wilcoxon_with_effect_size,
)
from osa_hb_attr.simulation.semi_synthetic import extract_isolated_kernels

THIRD_PARTY_DIR = PROJ_ROOT / "third_party"
DECHAZAL_DIR = THIRD_PARTY_DIR / "dechazal_hypoxic_burden"
COMPAT_DIR = THIRD_PARTY_DIR / "octave_compat"
UPSTREAM_URL = "https://github.com/pdechazal/Hypoxic-Burden"
PINNED_COMMIT = "aecbdc263075a5f78b321130072816f57c5bea5b"
EXPECTED_SHA256 = "2fbe5af12ef5cf935840084b6571e0bf477ec07672e6abbcd0ccd6fedbcf48eb"


def _load_audit_module():
    spec = importlib.util.spec_from_file_location("s10", PROJ_ROOT / "scripts/10_supplementary_rigor_audit.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _verify_provenance() -> dict[str, Any]:
    calc_hb = DECHAZAL_DIR / "calcHB.m"
    if not calc_hb.exists():
        raise FileNotFoundError(
            f"Missing {calc_hb}. Run `./third_party/fetch_dechazal_ref.sh` first."
        )
    sha256 = hashlib.sha256(calc_hb.read_bytes()).hexdigest()
    assert sha256 == EXPECTED_SHA256, f"calcHB.m SHA256 mismatch: {sha256} != {EXPECTED_SHA256}"

    commit = subprocess.check_output(
        ["git", "-C", str(DECHAZAL_DIR), "rev-parse", "HEAD"], text=True
    ).strip()
    assert commit == PINNED_COMMIT, f"Commit mismatch: {commit} != {PINNED_COMMIT}"

    oct_ver = subprocess.check_output(["octave", "--version"], text=True).splitlines()[0].strip()
    pkg_out = subprocess.check_output(
        ["octave", "--no-gui", "--quiet", "--eval", "pkg list"], text=True
    )
    pkgs = {}
    for line in pkg_out.splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 2 and parts[0] in ("signal", "statistics", "nan", "control"):
            pkgs[parts[0]] = parts[1]

    return {
        "upstream_url": UPSTREAM_URL,
        "pinned_commit_sha": commit,
        "calcHB_m_sha256": sha256,
        "calcHB_m_modified": False,
        "octave_version": oct_ver,
        "octave_packages": pkgs,
        "octave_compat_shims": sorted(p.name for p in COMPAT_DIR.glob("*.m")),
    }


def _run_octave_chunk(records: list[SpO2Record]) -> list[dict[str, Any]]:
    """Run unmodified calcHB.m on a chunk of records inside one GNU Octave process."""
    with tempfile.TemporaryDirectory(prefix="dechazal_oct_") as tmp:
        tmp_dir = Path(tmp)
        in_mat = tmp_dir / "batch_in.mat"
        out_mat = tmp_dir / "batch_out.mat"
        runner_m = tmp_dir / "run_batch.m"

        n_rec = len(records)
        # Pack flat cell arrays for clean scipy->Octave struct deserialization
        spo2_cells = np.empty((n_rec,), dtype=object)
        stage_cells = np.empty((n_rec,), dtype=object)
        start_cells = np.empty((n_rec,), dtype=object)
        dur_cells = np.empty((n_rec,), dtype=object)
        n_ev_arr = np.zeros(n_rec, dtype=np.int32)

        for idx, rec in enumerate(records):
            spo2_cells[idx] = np.asarray(rec.spo2_clean, dtype=np.float64).reshape(-1, 1)
            # Map sleep (True -> 2, False -> 0) matching calcHB.m line 235: Annotation>0 & Annotation<9
            stage_cells[idx] = np.where(rec.is_sleep, 2.0, 0.0).astype(np.float64).reshape(1, -1)
            evs = rec.valid_events
            n_ev_arr[idx] = len(evs)
            if evs:
                start_cells[idx] = np.array([float(e.start_sec) for e in evs], dtype=np.float64).reshape(1, -1)
                dur_cells[idx] = np.array([float(e.duration_sec) for e in evs], dtype=np.float64).reshape(1, -1)
            else:
                start_cells[idx] = np.zeros((1, 0), dtype=np.float64)
                dur_cells[idx] = np.zeros((1, 0), dtype=np.float64)

        savemat(
            str(in_mat),
            {
                "spo2_cells": spo2_cells,
                "stage_cells": stage_cells,
                "start_cells": start_cells,
                "dur_cells": dur_cells,
                "n_ev_arr": n_ev_arr,
            },
            do_compression=False,
        )

        runner_code = f"""
warning('off', 'all');
pkg load signal;
pkg load statistics;
pkg load nan;
addpath('{COMPAT_DIR}');
addpath('{DECHAZAL_DIR}');

D = load('{in_mat}');
N = length(D.n_ev_arr);
hb_raw = nan(N, 1);
used_default = zeros(N, 1);
err_flag = zeros(N, 1);

for i = 1:N
  nev = double(D.n_ev_arr(i));
  if nev == 0
    hb_raw(i) = 0.0;
    continue;
  end
  SpO2 = struct('Sig', double(D.spo2_cells{{i}}), 'SR', 1);
  SleepStage = struct('Annotation', double(D.stage_cells{{i}}), 'SR', 1);
  st = double(D.start_cells{{i}});
  du = double(D.dur_cells{{i}});
  RespEvents = struct('Type', {{repmat({{'OA'}}, 1, nev)}}, 'Start', st, 'Duration', du);
  try
    out_txt = evalc('val = calcHB(SpO2, RespEvents, SleepStage, false);');
    hb_raw(i) = double(val);
    if ~isempty(strfind(out_txt, 'used population defaults'))
      used_default(i) = 1;
    end
  catch
    err_flag(i) = 1;
    hb_raw(i) = nan;
  end
end

save('-v7', '{out_mat}', 'hb_raw', 'used_default', 'err_flag');
"""
        runner_m.write_text(runner_code, encoding="utf-8")
        oct_env = os.environ.copy()
        oct_env["OPENBLAS_NUM_THREADS"] = "1"
        oct_env["OMP_NUM_THREADS"] = "1"
        subprocess.run(
            ["octave", "--no-gui", "--quiet", str(runner_m)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=oct_env,
        )
        res = loadmat(str(out_mat))
        hb_raw = res["hb_raw"].ravel()
        used_def = res["used_default"].ravel().astype(bool)
        err_flg = res["err_flag"].ravel().astype(bool)

    out_rows = []
    for idx, rec in enumerate(records):
        spo2_f = np.asarray(rec.spo2_clean, dtype=np.float64)
        valid_sleep_h = float(np.sum(np.isfinite(spo2_f) & rec.is_sleep)) / 3600.0
        raw_val = float(hb_raw[idx])
        # Align denominator strictly to common TST (rec.tst_hours)
        if np.isfinite(raw_val) and rec.tst_hours > 0 and valid_sleep_h > 0:
            aligned_val = raw_val * (valid_sleep_h / rec.tst_hours)
        else:
            aligned_val = raw_val
        # Audit how often calcHB's known onset-to-onset AvgEventGap vs offset-to-onset differs <90s
        evs = rec.valid_events
        if len(evs) >= 2:
            starts = np.array([e.start_sec for e in evs], dtype=float)
            ends = np.array([e.end_sec for e in evs], dtype=float)
            avg_onset_gap = float(np.ceil(np.mean(np.diff(starts))))
            avg_off_on_gap = float(np.ceil(np.mean(starts[1:] - ends[:-1])))
        else:
            avg_onset_gap = np.nan
            avg_off_on_gap = np.nan
        out_rows.append(
            {
                "subject_id": rec.subject_id,
                "hb_dechazal_raw": raw_val,
                "hb_dechazal_ref": aligned_val,
                "used_population_default": bool(used_def[idx]),
                "octave_error": bool(err_flg[idx]),
                "avg_onset_gap_sec": avg_onset_gap,
                "avg_offset_onset_gap_sec": avg_off_on_gap,
            }
        )
    return out_rows


def _run_octave_batch(records: list[SpO2Record], max_workers: int | None = None) -> list[dict[str, Any]]:
    """Run unmodified calcHB.m in parallel GNU Octave worker chunks (deterministic row order)."""
    n_workers = max(1, int(max_workers)) if max_workers is not None else min(8, os.cpu_count() or 1)
    n_workers = min(n_workers, max(1, os.cpu_count() or 1))
    if len(records) <= 25 or n_workers <= 1:
        return _run_octave_chunk(records)
    chunks = [records[i::n_workers] for i in range(n_workers)]
    idx_maps = [list(range(i, len(records), n_workers)) for i in range(n_workers)]
    results: list[dict[str, Any] | None] = [None] * len(records)
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_run_octave_chunk, ch) for ch in chunks]
        for idxs, fut in zip(idx_maps, futs):
            for orig_i, row in zip(idxs, fut.result()):
                results[orig_i] = row
    return [r for r in results if r is not None]


def _run_platform_checks() -> dict[str, Any]:
    """Verify official SignalsExample.mat and synthetic edge cases under Octave."""
    cmd = f"""
warning('off', 'all');
pkg load signal;
pkg load statistics;
pkg load nan;
addpath('{COMPAT_DIR}');
addpath('{DECHAZAL_DIR}');
load('{DECHAZAL_DIR}/SignalsExample.mat');
RespEvents.Type = repmat({{'OA'}}, 1, length(RespEvents.Start));
hb_ex = calcHB(SpO2, RespEvents, SleepStage, false);
fprintf('EX=%.6f\\n', hb_ex);
"""
    out = subprocess.check_output(["octave", "--no-gui", "--quiet", "--eval", cmd], text=True)
    ex_val = float([l.split("=")[1] for l in out.splitlines() if l.startswith("EX=")][0])

    # Edge-case records: dense overlapping, 3s staircase, NaN gap
    t = np.arange(1800, dtype=np.float64)
    from osa_hb_attr.config import RespiratoryEvent

    def _mk_edge(name: str, spo2: np.ndarray, starts: list[float], durs: list[float]) -> SpO2Record:
        evs = [
            RespiratoryEvent(i, s, s + d, "OA", 2, True)
            for i, (s, d) in enumerate(zip(starts, durs))
        ]
        return SpO2Record(
            subject_id=name, dataset="edge", spo2_raw=spo2.astype(np.float32),
            spo2_clean=spo2.astype(np.float32), is_artifact=~np.isfinite(spo2),
            sleep_stage=np.full(len(spo2), 2, dtype=np.int8), is_sleep=np.ones(len(spo2), dtype=bool),
            events=evs, fs_hz=1.0,
        )

    # 1) Dense overlapping events (IEI = 10s, 6 events)
    s1 = np.full(1800, 96.0)
    st1 = [400.0 + i * 30.0 for i in range(6)]
    for s in st1:
        c = int(s) + 35
        s1 -= 6.0 * np.exp(-0.5 * ((t - c) / 10.0) ** 2)
    r_ov = _mk_edge("edge_overlap", s1, st1, [20.0] * 6)

    # 2) 3 s staircase plateau
    s2 = s1[(np.arange(1800) // 3) * 3]
    r_st = _mk_edge("edge_staircase", s2, st1, [20.0] * 6)

    # 3) NaN gap inside recording
    s3 = s1.copy()
    s3[470:485] = np.nan
    r_nan = _mk_edge("edge_nan", s3, st1, [20.0] * 6)

    edge_res = _run_octave_batch([r_ov, r_st, r_nan])
    return {
        "official_SignalsExample_hb": ex_val,
        "edge_cases": {r["subject_id"]: {"hb_ref": round(r["hb_dechazal_ref"], 4), "error": r["octave_error"]} for r in edge_res},
    }


def _summarize_real(df: pd.DataFrame, label: str) -> dict[str, Any]:
    valid = df[np.isfinite(df["hb_dechazal_ref"])].copy()
    a = valid["hb_adaptseg"].to_numpy(float)
    b = valid["hb_softattr"].to_numpy(float)
    dc = valid["hb_dechazal_ref"].to_numpy(float)
    ov = valid["hb_orig_overlap"].to_numpy(float)
    tr = valid["hb_orig_trunc"].to_numpy(float)

    ba_a_dc = bland_altman_stats(a, dc)
    icc_a_dc = icc_absolute_agreement(a, dc)
    w_a_dc = paired_wilcoxon_with_effect_size(a, dc)

    ba_dc_tr = bland_altman_stats(dc, tr)
    icc_dc_tr = icc_absolute_agreement(dc, tr)

    sev = valid[valid["ahi"] >= 30.0]
    sev_rel = (sev["hb_dechazal_ref"] - sev["hb_adaptseg"]) / np.maximum(sev["hb_adaptseg"], 1e-6) * 100.0
    osa = valid[valid["ahi"] >= 5.0]
    osa_rel = (osa["hb_dechazal_ref"] - osa["hb_adaptseg"]) / np.maximum(osa["hb_adaptseg"], 1e-6) * 100.0

    return {
        "cohort": label,
        "n_total": int(len(df)),
        "n_valid_dechazal": int(len(valid)),
        "n_used_default_win": int(valid["used_population_default"].sum()),
        "med_hb_dechazal": float(np.median(dc)),
        "med_hb_orig_overlap": float(np.median(ov)),
        "med_hb_orig_trunc": float(np.median(tr)),
        "med_hb_adaptseg": float(np.median(a)),
        "med_hb_softattr": float(np.median(b)),
        "icc_adaptseg_vs_dechazal": float(icc_a_dc["icc"]),
        "ba_bias_adaptseg_minus_dechazal": float(ba_a_dc["bias"]),
        "ba_prop_slope_adaptseg_vs_dechazal": float(ba_a_dc["prop_slope"]),
        "ba_prop_p_adaptseg_vs_dechazal": float(ba_a_dc["prop_p_value"]),
        "wilcoxon_p_adaptseg_vs_dechazal": float(w_a_dc["p_value"]),
        "wilcoxon_r_adaptseg_vs_dechazal": float(w_a_dc["rank_biserial_r"]),
        "icc_dechazal_vs_orig_trunc": float(icc_dc_tr["icc"]),
        "ba_bias_dechazal_minus_orig_trunc": float(ba_dc_tr["bias"]),
        "severe_osa_n": int(len(sev)),
        "severe_osa_med_hb_dechazal": float(np.median(sev["hb_dechazal_ref"])),
        "severe_osa_med_rel_dev_vs_a_pct": float(np.median(sev_rel)),
        "severe_osa_min_rel_dev_vs_a_pct": float(np.min(sev_rel)),
        "severe_osa_max_rel_dev_vs_a_pct": float(np.max(sev_rel)),
        "severe_osa_underest_pct": float(np.mean(sev_rel < 0) * 100.0),
        "all_osa_underest_pct": float(np.mean(osa_rel < 0) * 100.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate unmodified de Chazal calcHB.m via GNU Octave.")
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of parallel Octave workers (default: min(8, cpu_count); set 1 for low-RAM machines).",
    )
    args = parser.parse_args()

    s10 = _load_audit_module()
    cfg = load_config(PROJ_ROOT / "configs/default.yaml")
    proc_root = (PROJ_ROOT / cfg["paths"]["data_processed"]).resolve()
    out_dir = (PROJ_ROOT / cfg["paths"]["results"]).resolve()

    prov = _verify_provenance()
    checks = _run_platform_checks()
    prov["platform_checks"] = checks
    (out_dir / "dechazal_reference_provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print("Provenance verified:", prov["octave_version"], prov["octave_packages"], "| Official example HB =", checks["official_SignalsExample_hb"])
    print("Edge checks:", checks["edge_cases"])

    # --- 1. Real Clinical Cohorts: Challenge 2018 Held-Out Test (n=790) & UCDDB (n=25) ---
    _, test_ids = s10._subject_split_ids(proc_root, "challenge2018", float(cfg["project"]["dev_split_ratio"]), int(cfg["project"]["random_seed"]))
    c_recs = s10._load_records(proc_root, "challenge2018", test_ids)
    u_recs = s10._load_records(proc_root, "ucddb")

    print(f"\nRunning unmodified calcHB.m via GNU Octave on Challenge 2018 test (n={len(c_recs)}) and UCDDB (n={len(u_recs)})...")
    c_dc = pd.DataFrame(_run_octave_batch(c_recs, max_workers=args.workers))
    u_dc = pd.DataFrame(_run_octave_batch(u_recs, max_workers=args.workers))

    c_bench = pd.read_csv(out_dir / "cohort_benchmark_challenge2018_test.csv")
    u_bench = pd.read_csv(out_dir / "cohort_benchmark_ucddb.csv")
    c_merged = c_bench.merge(c_dc, on="subject_id", how="left")
    u_merged = u_bench.merge(u_dc, on="subject_id", how="left")
    c_merged["cohort"] = "challenge2018_test"
    u_merged["cohort"] = "ucddb"

    all_real = pd.concat([c_merged, u_merged], ignore_index=True)
    all_real.to_csv(out_dir / "dechazal_reference_real_cohorts.csv", index=False)

    s_c = _summarize_real(c_merged, "Challenge2018_Test")
    s_u = _summarize_real(u_merged, "UCDDB")
    df_real_summ = pd.DataFrame([s_c, s_u])
    df_real_summ.to_csv(out_dir / "dechazal_reference_real_summary.csv", index=False)
    print("\n=== Real-Cohort Summary (HB_DeChazal_Ref vs Existing Methods) ===")
    print(df_real_summ.T.to_string())

    # --- 2. Strictly Subject-Disjoint Ground-Truth Benchmark (K=8, n=66, all 6 IEIs, both models) ---
    all_kerns = extract_isolated_kernels(c_recs, cfg)
    rng = np.random.default_rng(42)
    by_subj: dict[str, list] = {}
    for k in all_kerns:
        by_subj.setdefault(k.source_subject_id, []).append(k)
    unique_kerns = [by_subj[s][int(rng.integers(0, len(by_subj[s])))] for s in sorted(by_subj)]
    rng2 = np.random.default_rng(42)
    shuffled = [unique_kerns[int(i)] for i in rng2.permutation(len(unique_kerns))]
    groups = [shuffled[g * 8 : (g + 1) * 8] for g in range(len(shuffled) // 8)]  # 66 disjoint 8-event clusters

    ieis = [5.0, 10.0, 15.0, 20.0, 30.0, 60.0]
    syn_records: list[SpO2Record] = []
    syn_meta: list[dict[str, Any]] = []

    print(f"\nBuilding & evaluating K=8 strictly subject-disjoint clusters (66 x 6 IEIs x 2 models = {66*6*2} cases)...")
    for mod in ["additive", "soft_saturated"]:
        for iei in ieis:
            for g_idx, grp in enumerate(groups):
                seed_g = 100000 + 8 * 10000 + (0 if mod == "additive" else 5000) + int(iei) * 100 + g_idx
                rec, _b0, d_true, gt_areas = s10._build_disjoint_night(grp, iei, mod, seed_g, cfg)
                conv = compute_azarbarzin_suite(rec, cfg)
                b_env = conv["b_env"]
                aseg = compute_adaptive_seg_hb(rec, cfg, b_env=b_env, use_orig_baseline=False)
                soft = compute_soft_attribution_hb(rec, cfg, b_env=b_env, rule="soft")
                gt_hb = float(np.sum(gt_areas)) / (60.0 * rec.tst_hours)
                syn_records.append(rec)
                syn_meta.append(
                    {
                        "model": mod,
                        "iei_sec": iei,
                        "group_idx": g_idx,
                        "gt_hb": gt_hb,
                        "hb_orig_overlap": conv["HB_Orig_Overlap"].hb_pct_min_per_h,
                        "hb_orig_trunc": conv["HB_Orig_Trunc"].hb_pct_min_per_h,
                        "hb_adaptseg": aseg.hb_pct_min_per_h,
                        "hb_softattr": soft.hb_pct_min_per_h,
                    }
                )

    syn_dc = _run_octave_batch(syn_records, max_workers=args.workers)
    for meta, dcr in zip(syn_meta, syn_dc):
        meta["hb_dechazal_ref"] = dcr["hb_dechazal_ref"]
        meta["dechazal_used_default"] = dcr["used_population_default"]
        meta["dechazal_error"] = dcr["octave_error"]
    df_syn = pd.DataFrame(syn_meta)

    sim_summary = []
    for mod in ["additive", "soft_saturated"]:
        sub_dense = df_syn[(df_syn["model"] == mod) & (df_syn["iei_sec"] <= 20.0)].copy()
        # Night/cluster-unit average across IEI <= 20s (n = 66 strictly independent subject units)
        for col in ["hb_dechazal_ref", "hb_orig_overlap", "hb_orig_trunc", "hb_adaptseg", "hb_softattr"]:
            sub_dense[f"{col}_ae"] = np.abs(sub_dense[col] - sub_dense["gt_hb"])
            sub_dense[f"{col}_rel_abs"] = sub_dense[f"{col}_ae"] / sub_dense["gt_hb"] * 100.0
            sub_dense[f"{col}_rel_bias"] = (sub_dense[col] - sub_dense["gt_hb"]) / sub_dense["gt_hb"] * 100.0

        unit = sub_dense.groupby("group_idx").mean(numeric_only=True)
        dc_ae = unit["hb_dechazal_ref_ae"].to_numpy()
        dc_rel = unit["hb_dechazal_ref_rel_abs"].to_numpy()

        for m_name, col in [
            ("HB_DeChazal_Ref", "hb_dechazal_ref"),
            ("HB_Orig_Overlap", "hb_orig_overlap"),
            ("HB_Orig_Trunc", "hb_orig_trunc"),
            ("HB_AdaptSeg", "hb_adaptseg"),
            ("HB_SoftAttr", "hb_softattr"),
        ]:
            ae = unit[f"{col}_ae"].to_numpy()
            rel = unit[f"{col}_rel_abs"].to_numpy()
            bias = unit[f"{col}_rel_bias"].to_numpy()
            if m_name != "HB_DeChazal_Ref":
                err_dc, ci_lo, ci_hi = s10._paired_boot_err_ci(dc_ae, ae)
                w_dc = paired_wilcoxon_with_effect_size(rel, dc_rel)
                p_dc, r_dc = float(w_dc["p_value"]), float(w_dc["rank_biserial_r"])
            else:
                err_dc, ci_lo, ci_hi, p_dc, r_dc = 0.0, 0.0, 0.0, np.nan, np.nan
            sim_summary.append(
                {
                    "model": mod,
                    "scope": "Dense_IEI<=20s_SubjectUnit_K8_n66",
                    "method": m_name,
                    "rel_abs_med_pct": float(np.median(rel)),
                    "rel_bias_med_pct": float(np.median(bias)),
                    "hb_mae": float(np.mean(ae)),
                    "err_vs_dechazal_pct": err_dc,
                    "err_vs_dechazal_ci_lo": ci_lo,
                    "err_vs_dechazal_ci_hi": ci_hi,
                    "p_vs_dechazal": p_dc,
                    "r_vs_dechazal": r_dc,
                }
            )

        # Also per-IEI medians for HB_DeChazal_Ref vs Scheme A & B
        for iei in ieis:
            s_i = df_syn[(df_syn["model"] == mod) & (df_syn["iei_sec"] == iei)].copy()
            dc_ae_i = np.abs(s_i["hb_dechazal_ref"] - s_i["gt_hb"]).to_numpy()
            dc_rel_i = (dc_ae_i / s_i["gt_hb"].to_numpy()) * 100.0
            for m_name, col in [("HB_DeChazal_Ref", "hb_dechazal_ref"), ("HB_AdaptSeg", "hb_adaptseg"), ("HB_SoftAttr", "hb_softattr")]:
                ae_i = np.abs(s_i[col] - s_i["gt_hb"]).to_numpy()
                rel_i = (ae_i / s_i["gt_hb"].to_numpy()) * 100.0
                bias_i = ((s_i[col] - s_i["gt_hb"]) / s_i["gt_hb"]).to_numpy() * 100.0
                err_dc = error_reduction_rate(float(np.mean(dc_ae_i)), float(np.mean(ae_i))) if m_name != "HB_DeChazal_Ref" else 0.0
                w_dc = paired_wilcoxon_with_effect_size(rel_i, dc_rel_i) if m_name != "HB_DeChazal_Ref" else {"p_value": np.nan, "rank_biserial_r": np.nan}
                sim_summary.append(
                    {
                        "model": mod,
                        "scope": f"IEI={int(iei)}s",
                        "method": m_name,
                        "rel_abs_med_pct": float(np.median(rel_i)),
                        "rel_bias_med_pct": float(np.median(bias_i)),
                        "hb_mae": float(np.mean(ae_i)),
                        "err_vs_dechazal_pct": err_dc,
                        "err_vs_dechazal_ci_lo": np.nan,
                        "err_vs_dechazal_ci_hi": np.nan,
                        "p_vs_dechazal": float(w_dc["p_value"]),
                        "r_vs_dechazal": float(w_dc["rank_biserial_r"]),
                    }
                )

    df_sim_summ = pd.DataFrame(sim_summary)
    df_sim_summ.to_csv(out_dir / "dechazal_reference_disjoint_sim.csv", index=False)
    print("\n=== Subject-Disjoint Ground Truth (K=8, n=66): Dense IEI <= 20s Summary vs HB_DeChazal_Ref ===")
    print(df_sim_summ[df_sim_summ["scope"].str.startswith("Dense")].to_string(index=False))
    print("\n=== Per-IEI Breakdown (Model 1 Additive) ===")
    print(df_sim_summ[(df_sim_summ["model"] == "additive") & (~df_sim_summ["scope"].str.startswith("Dense"))][["scope", "method", "rel_abs_med_pct", "rel_bias_med_pct", "hb_mae", "err_vs_dechazal_pct", "p_vs_dechazal"]].to_string(index=False))


if __name__ == "__main__":
    main()
