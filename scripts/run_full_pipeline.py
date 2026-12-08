#!/usr/bin/env python3
"""One-click end-to-end reproducible pipeline for osa_hb_attr (with pre-flight data verification).

Execution order (strictly subject-wise isolated):
  0. Pre-flight data completeness verification: confirms both Challenge 2018 (994 screened /
     988 included) and UCDDB (25 included) manifests and every per-subject signal/event Parquet
     file exist on disk before running any analysis.
  1. Unit tests (`pytest`) verifying preprocessing red-lines, conservation, and guardrails.
  2. Sensitivity & subgroup audits (`06`): Challenge 2018 20% dev split + UCDDB external.
  3. Blind test cohort benchmarks (`03`): Challenge 2018 80% test split + UCDDB external.
  4. Dual-model semi-synthetic benchmark on held-out Challenge 2018 test kernels (`04`).
  5. Publication statistical tables (Tables 1–3) & vector figures (`05`, `07`, `08`, `09`).
  6. Supplementary rigor & Scheme B attribution ablations (`10`, `13`, `14`).
  7. Optional (`--with-octave`): Unmodified third-party MATLAB reference (`11`, `12`).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

EXPECTED_COHORTS: dict[str, dict[str, int]] = {
    "challenge2018": {"total": 994, "included": 988},
    "ucddb": {"total": 25, "included": 25},
}


def _check_single_dataset(proc_root: Path, dataset: str) -> list[str]:
    """Verify manifest completeness and per-subject signal/event Parquet files."""
    errors: list[str] = []
    base = proc_root / dataset
    manifest_path = base / "manifest.csv"

    if not manifest_path.exists():
        errors.append(f"[{dataset}] Missing manifest: {manifest_path}")
        return errors

    mf = pd.read_csv(manifest_path)
    if "subject_id" not in mf.columns or "included" not in mf.columns:
        errors.append(f"[{dataset}] Malformed manifest (missing 'subject_id' or 'included'): {manifest_path}")
        return errors

    n_total = len(mf)
    inc = mf[mf["included"] == True]  # noqa: E712
    n_inc = len(inc)

    exp = EXPECTED_COHORTS.get(dataset)
    if exp is not None:
        if n_total < exp["total"] or n_inc < exp["included"]:
            errors.append(
                f"[{dataset}] Incomplete cohort in {manifest_path}: found {n_total} screened / "
                f"{n_inc} included (expected {exp['total']} screened / {exp['included']} included). "
                "Did you run pilot mode or an interrupted extraction?"
            )

    missing_sig: list[str] = []
    missing_evt: list[str] = []
    for sid in inc["subject_id"].astype(str):
        sig_p = base / "signals" / f"{sid}.parquet"
        evt_p = base / "events" / f"{sid}.parquet"
        if not sig_p.exists() or sig_p.stat().st_size == 0:
            missing_sig.append(sid)
        if not evt_p.exists() or evt_p.stat().st_size == 0:
            missing_evt.append(sid)

    if missing_sig:
        sample = ", ".join(missing_sig[:5])
        errors.append(f"[{dataset}] Missing/empty signal Parquet files for {len(missing_sig)} included subjects (e.g. {sample}).")
    if missing_evt:
        sample = ", ".join(missing_evt[:5])
        errors.append(f"[{dataset}] Missing/empty event Parquet files for {len(missing_evt)} included subjects (e.g. {sample}).")

    if not errors:
        print(f"  [OK] {dataset:<15s}: {n_total} screened, {n_inc} included, all {n_inc} signal + event Parquet pairs verified.")
    return errors


def verify_prerequisites(config_path: str, main_dataset: str, ext_dataset: str, with_octave: bool) -> None:
    """Abort early with clear instructions if required standardized datasets or Octave files are incomplete."""
    from osa_hb_attr.config import load_config

    cfg = load_config(config_path)
    proc_root = Path(cfg["paths"]["data_processed"]).resolve()
    print(f"\n{'=' * 78}\n[PREFLIGHT] Verifying dataset completeness in {proc_root}\n{'=' * 78}", flush=True)

    errors: list[str] = []
    for ds in (main_dataset, ext_dataset):
        errors.extend(_check_single_dataset(proc_root, ds))

    if with_octave:
        if shutil.which("octave") is None:
            errors.append("[octave] GNU Octave ('octave') not found on PATH (required for --with-octave).")
        calc_hb = Path(__file__).resolve().parents[1] / "third_party" / "dechazal_hypoxic_burden" / "calcHB.m"
        if not calc_hb.exists():
            errors.append(
                f"[octave] Third-party reference missing: {calc_hb}. "
                "Run './third_party/fetch_dechazal_ref.sh' first."
            )
        elif shutil.which("octave") is not None:
            print(f"  [OK] {'octave':<15s}: GNU Octave found and {calc_hb.name} present.")

    if errors:
        print("\n[PREFLIGHT FAILED] Cannot start full reproduction because required data are incomplete:\n", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        print(
            "\nPrepare the standardized datasets first (re-running skips already-extracted subjects):\n"
            "  python scripts/00_download_ucddb.py\n"
            "  python scripts/01_mvp_verify.py\n"
            "  python scripts/02_extract_challenge2018.py --phase metadata\n"
            "  python scripts/02_extract_challenge2018.py --phase extract --mode full --purge-mat",
            file=sys.stderr,
        )
        if with_octave:
            print("  ./third_party/fetch_dechazal_ref.sh", file=sys.stderr)
        sys.exit(1)


def _run(cmd: list[str], step_name: str) -> None:
    print(f"\n{'=' * 78}\n[PIPELINE] {step_name}\n  CMD: {' '.join(cmd)}\n{'=' * 78}", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    dt = time.perf_counter() - t0
    print(f"[DONE] {step_name} ({dt:.1f} s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run complete reproducible osa_hb_attr manuscript pipeline.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--main-dataset", default="challenge2018")
    parser.add_argument("--ext-dataset", default="ucddb")
    parser.add_argument("--sim-replicates", type=int, default=30, help="Replicates per simulation grid cell.")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="Only verify dataset completeness and exit.")
    parser.add_argument("--with-octave", action="store_true", help="Also run third-party de Chazal MATLAB reference via GNU Octave (11 + 12).")
    args = parser.parse_args()

    verify_prerequisites(args.config, args.main_dataset, args.ext_dataset, args.with_octave)
    if args.check_only:
        print("\n[PREFLIGHT PASSED] All required datasets are complete and ready for full reproduction.")
        return

    py = sys.executable
    t_all = time.perf_counter()

    if not args.skip_tests:
        _run([py, "-m", "pytest", "-v"], "Step 1: Automated Unit & Guardrail Tests")

    _run(
        [py, "scripts/06_sensitivity_ablation.py", "--config", args.config, "--dataset", args.main_dataset, "--dev-only"],
        f"Step 2A: Hyperparameter & Subgroup Sensitivity ({args.main_dataset} 20% Dev Split ONLY -> Fig S1)",
    )

    _run(
        [py, "scripts/06_sensitivity_ablation.py", "--config", args.config, "--dataset", args.ext_dataset],
        f"Step 2B: External Cross-Hardware Descriptive Sensitivity ({args.ext_dataset})",
    )

    _run(
        [py, "scripts/03_run_benchmark.py", "--config", args.config, "--dataset", args.main_dataset, "--split", "test"],
        f"Step 3A: Main Blind Test Cohort Benchmark ({args.main_dataset} 80% Test Split -> Fig 3)",
    )

    _run(
        [py, "scripts/03_run_benchmark.py", "--config", args.config, "--dataset", args.ext_dataset, "--split", "all"],
        f"Step 3B: External Independent Blind Validation ({args.ext_dataset} 100%)",
    )

    _run(
        [
            py,
            "scripts/04_run_simulation.py",
            "--config",
            args.config,
            "--dataset",
            args.main_dataset,
            "--split",
            "test",
            "--replicates",
            str(args.sim_replicates),
        ],
        f"Step 4: Dual-Model Semi-Synthetic Ground-Truth Benchmark ({args.main_dataset} Test Kernels)",
    )

    _run(
        [
            py,
            "scripts/05_stats_and_figures.py",
            "--config",
            args.config,
            "--main-dataset",
            args.main_dataset,
            "--main-split",
            "test",
            "--ext-dataset",
            args.ext_dataset,
            "--sim-dataset",
            args.main_dataset,
            "--sim-split",
            "test",
        ],
        "Step 5: Publication Tables (Tables 1–3) & Vector Figures (Figs 4–6)",
    )

    _run(
        [py, "scripts/07_make_fig2_flow.py", "--config", args.config],
        "Step 6A: STROBE Screening & Dual-Track Methodology Flowchart (Fig 1)",
    )

    _run(
        [py, "scripts/09_make_algorithm_schematic.py"],
        "Step 6B: Mathematical & Physiological Principles Schematic (Fig 2)",
    )

    _run(
        [py, "scripts/08_make_graphical_abstract.py", "--config", args.config],
        "Step 6C: 300 DPI Graphical Abstract",
    )

    _run(
        [py, "scripts/10_supplementary_rigor_audit.py"],
        "Step 7A: Supplementary Rigor Audits (528-Subject Disjoint Grid, Coverage, NaN, Lag Jitter, 5-Arm Stress)",
    )

    _run(
        [py, "scripts/13_presubmission_hardening_audit.py"],
        "Step 7B: Pre-Submission Hardening Audits (Dev-Only q GT, Model 2 Floor Sweep, Fixed-Bounds Static P99)",
    )

    _run(
        [py, "scripts/14_schemeB_attribution_ablation.py"],
        "Step 7C: Scheme B Same-Kernel Attribution Ablation, Lag Perturbation & Real-Cohort Parity Audit",
    )

    if args.with_octave:
        _run(
            [py, "scripts/11_eval_dechazal_octave.py"],
            "Step 8A: Unmodified Third-Party MATLAB Reference (de Chazal calcHB.m via GNU Octave)",
        )
        _run(
            [py, "scripts/12_make_figS2_dechazal.py"],
            "Step 8B: Third-Party Reference Comparison Figure (Supplementary Fig S2)",
        )

    from osa_hb_attr.config import load_config
    cfg = load_config(args.config)
    total_s = time.perf_counter() - t_all
    print(f"\nALL PIPELINE STEPS COMPLETED SUCCESSFULLY IN {total_s:.1f} s.")
    print(f"Tables  -> {Path(cfg['paths']['results']).resolve()}")
    print(f"Figures -> {Path(cfg['paths']['figures']).resolve()}")


if __name__ == "__main__":
    main()
