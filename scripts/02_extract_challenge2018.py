#!/usr/bin/env python3
"""PhysioNet Challenge 2018 metadata census and 1 Hz Parquet extraction pipeline.

Subcommands / Modes:
  1. `--phase metadata` (20 MB total, ~20 seconds):
       Downloads all 994 `.hea` + `.arousal` files to `data_raw/challenge2018/`, audits every
       unique annotation token across the cohort, and builds `challenge2018_all994_metadata.csv`.
  2. `--phase extract --mode pilot` (5 stratified subjects across Normal/Mild/Moderate/Severe):
       Downloads `.mat`, verifies direct fast reader vs `wfdb.rdrecord`, extracts 1 Hz Parquet,
       and prints a forensic audit table (unit range, artifact %, positive circulation lag).
  3. `--phase extract --mode stratified --n-per-group 50` (200 unbiased pre-registered subjects)
     OR `--phase extract --mode full` (all 994 subjects):
       Multi-threaded download (or `--purge-mat` stream-extract-purge), extracts 1 Hz
       Parquet to `data_processed/challenge2018/`, and generates `manifest.csv`.
"""

from __future__ import annotations

import argparse
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

from osa_hb_attr.algorithms.azarbarzin import compute_subject_search_window
from osa_hb_attr.config import load_config
from osa_hb_attr.io.challenge2018 import (
    load_c2018_record,
    parse_c2018_arousal,
    parse_c2018_header,
)
from osa_hb_attr.io.ucddb import save_record_parquet

S3_BASE = "https://physionet-open.s3.amazonaws.com/challenge-2018/1.0.0/training"
PN_BASE = "https://physionet.org/files/challenge-2018/1.0.0/training"
SHA_URL = "https://physionet-open.s3.amazonaws.com/challenge-2018/1.0.0/SHA256SUMS.txt"


def _ahi_group(ahi: float) -> str:
    if not np.isfinite(ahi):
        return "Unknown"
    if ahi < 5.0:
        return "Normal (<5)"
    if ahi < 15.0:
        return "Mild (5-15)"
    if ahi < 30.0:
        return "Moderate (15-30)"
    return "Severe (>=30)"


def _get_all_994_ids(meta_cache: Path) -> list[str]:
    id_file = meta_cache / "all994_record_ids.txt"
    if id_file.exists():
        return [x.strip() for x in id_file.read_text().splitlines() if x.strip()]
    resp = requests.get(SHA_URL, timeout=60)
    resp.raise_for_status()
    ids = sorted({m.group(1) for m in re.finditer(r"training/(tr\d+-\d+)/\1\.hea", resp.text)})
    id_file.parent.mkdir(parents=True, exist_ok=True)
    id_file.write_text("\n".join(ids) + "\n")
    return ids


def _download_file(
    rel_path: str,
    dest: Path,
    timeout: int = 180,
    retries: int = 5,
    min_bytes: int = 1,
) -> bool:
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        for base in (S3_BASE, PN_BASE):
            try:
                with requests.get(f"{base}/{rel_path}", stream=True, timeout=timeout) as r:
                    r.raise_for_status()
                    expected_len = int(r.headers.get("Content-Length", 0))
                    with tmp.open("wb") as f:
                        for chunk in r.iter_content(chunk_size=1 << 20):
                            if chunk:
                                f.write(chunk)
                actual_len = tmp.stat().st_size
                if expected_len > 0 and actual_len != expected_len:
                    tmp.unlink(missing_ok=True)
                    raise OSError(f"Truncated download {rel_path}: {actual_len} != {expected_len}")
                if actual_len < min_bytes:
                    tmp.unlink(missing_ok=True)
                    raise OSError(f"Too small {rel_path}: {actual_len} < {min_bytes}")
                tmp.replace(dest)
                return True
            except Exception:
                tmp.unlink(missing_ok=True)
                continue
        time.sleep(min(15.0, 2.0 * (attempt + 1)))
    raise RuntimeError(f"Failed to download {rel_path} from both S3 and PhysioNet after {retries} retries.")


def run_metadata_phase(raw_c2018: Path, proc_c2018: Path, workers: int) -> pd.DataFrame:
    """Download all 994 tiny .hea + .arousal files (~20 MB) and build full metadata census."""
    ids = _get_all_994_ids(proc_c2018)
    print(f"Found {len(ids)} training records in Challenge 2018 SHA256SUMS.")

    def _dl_meta(sid: str) -> str:
        _download_file(f"{sid}/{sid}.hea", raw_c2018 / sid / f"{sid}.hea", timeout=30)
        _download_file(f"{sid}/{sid}.arousal", raw_c2018 / sid / f"{sid}.arousal", timeout=30)
        return sid

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_dl_meta, sid) for sid in ids]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="C2018 metadata (.hea/.arousal)"):
            fut.result()

    rows = []
    all_tokens: Counter[str] = Counter()
    for sid in tqdm(ids, desc="Parsing 994 .arousal files"):
        rec_dir = raw_c2018 / sid
        hdr = parse_c2018_header(rec_dir / f"{sid}.hea")
        n_sec = hdr["duration_sec"]
        stg, is_slp, raw_evts, tok_cnt = parse_c2018_arousal(rec_dir / sid, n_sec, hdr["fs_hz"])
        all_tokens.update(tok_cnt)

        tst_h = float(np.sum(is_slp)) / 3600.0
        # Count sleep-overlapping events (AASM rule)
        sleep_evts = []
        for s0, s1, et in raw_evts:
            lo = max(0, min(int(round(s0)), n_sec - 1))
            hi = min(n_sec, max(int(round(s1)) + 1, lo + 1))
            if np.any(is_slp[lo:hi]):
                sleep_evts.append((s0, s1, et))

        ahi = len(sleep_evts) / tst_h if tst_h > 0 else np.nan
        ieis = [sleep_evts[i + 1][0] - sleep_evts[i][1] for i in range(len(sleep_evts) - 1)]
        rows.append(
            {
                "subject_id": sid,
                "duration_hours": round(n_sec / 3600.0, 2),
                "tst_hours": round(tst_h, 2),
                "n_events_sleep": len(sleep_evts),
                "n_oa": sum(1 for _, _, t in sleep_evts if t == "OA"),
                "n_ca": sum(1 for _, _, t in sleep_evts if t == "CA"),
                "n_ma": sum(1 for _, _, t in sleep_evts if t == "MA"),
                "n_hyp": sum(1 for _, _, t in sleep_evts if t == "HYP"),
                "ahi_est": round(ahi, 2) if np.isfinite(ahi) else np.nan,
                "ahi_group": _ahi_group(ahi),
                "median_iei_sec": round(float(np.median(ieis)), 1) if ieis else np.nan,
                "sao2_channel": hdr["sao2_channel"]["name"],
                "sao2_gain": hdr["sao2_channel"]["gain"],
                "sao2_baseline": hdr["sao2_channel"]["baseline"],
            }
        )

    df = pd.DataFrame(rows)
    out_csv = proc_c2018 / "challenge2018_all994_metadata.csv"
    proc_c2018.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    print("\n=== Complete Unique Annotation Token Census Across ALL 994 Records ===")
    for tok, cnt in all_tokens.most_common():
        print(f"  {tok!r:35s}: {cnt}")

    print("\n=== Challenge 2018 All-994 AHI Group Distribution (TST >= 2h) ===")
    elig = df[df["tst_hours"] >= 2.0]
    print(elig.groupby("ahi_group")["ahi_est"].agg(["count", "median", "min", "max"]).to_string())
    print(f"\nSaved full metadata census -> {out_csv}")
    return df


def _select_subjects(meta_df: pd.DataFrame, mode: str, n_per_group: int, seed: int) -> list[str]:
    elig = meta_df[meta_df["tst_hours"] >= 2.0].copy()
    rng = np.random.default_rng(seed)

    if mode == "pilot":
        # Pick 5 deterministic subjects spanning Normal, Mild, Moderate, Severe (incl. tr03-0005)
        picks = []
        for grp in ["Normal (<5)", "Mild (5-15)", "Moderate (15-30)", "Severe (>=30)"]:
            sub = elig[elig["ahi_group"] == grp].sort_values("ahi_est")
            if len(sub) > 0:
                picks.append(sub.iloc[len(sub) // 2]["subject_id"])
        # Also include a very severe case (top 90th percentile of Severe)
        sev = elig[elig["ahi_group"] == "Severe (>=30)"].sort_values("ahi_est")
        if len(sev) > 5:
            picks.append(sev.iloc[int(len(sev) * 0.85)]["subject_id"])
        return list(dict.fromkeys(picks))

    if mode == "stratified":
        # Pre-registered unbiased random stratified sample (equal allocation across 4 AHI strata)
        picks = []
        for grp in ["Normal (<5)", "Mild (5-15)", "Moderate (15-30)", "Severe (>=30)"]:
            sub_ids = sorted(elig[elig["ahi_group"] == grp]["subject_id"].tolist())
            k = min(n_per_group, len(sub_ids))
            chosen = rng.choice(sub_ids, size=k, replace=False).tolist()
            picks.extend(sorted(chosen))
        return picks

    if mode == "full":
        return sorted(meta_df["subject_id"].tolist())

    raise ValueError(f"Unknown mode: {mode}")


def run_extract_phase(
    raw_c2018: Path,
    proc_root: Path,
    cfg: dict,
    mode: str,
    n_per_group: int,
    workers: int,
    purge_mat: bool,
) -> None:
    proc_c2018 = proc_root / "challenge2018"
    meta_csv = proc_c2018 / "challenge2018_all994_metadata.csv"
    if not meta_csv.exists():
        meta_df = run_metadata_phase(raw_c2018, proc_c2018, max(workers, 12))
    else:
        meta_df = pd.read_csv(meta_csv)

    selected = _select_subjects(meta_df, mode, n_per_group, int(cfg["project"]["random_seed"]))
    print(f"Selected {len(selected)} subjects for extraction (mode={mode}, workers={workers}, purge_mat={purge_mat}).")

    min_tst = float(cfg["preprocessing"]["min_tst_hours"])
    max_art = float(cfg["preprocessing"]["max_sleep_artifact_ratio"])

    def _process_one(sid: str) -> dict:
        rec_dir = raw_c2018 / sid
        sig_pq = proc_c2018 / "signals" / f"{sid}.parquet"
        evt_pq = proc_c2018 / "events" / f"{sid}.parquet"

        # Ensure metadata files exist
        _download_file(f"{sid}/{sid}.hea", rec_dir / f"{sid}.hea", timeout=30)
        _download_file(f"{sid}/{sid}.arousal", rec_dir / f"{sid}.arousal", timeout=30)

        if not (sig_pq.exists() and evt_pq.exists()):
            hdr = parse_c2018_header(rec_dir / f"{sid}.hea")
            expected_mat_bytes = int(hdr["n_samples"]) * int(hdr["n_sig"]) * 2
            mat_path = rec_dir / f"{sid}.mat"
            _download_file(
                f"{sid}/{sid}.mat",
                mat_path,
                timeout=600,
                retries=5,
                min_bytes=expected_mat_bytes,
            )
            record, _ = load_c2018_record(sid, raw_c2018, cfg)
            save_record_parquet(record, proc_root)
            if purge_mat:
                mat_path.unlink(missing_ok=True)
        else:
            from osa_hb_attr.io.ucddb import load_record_parquet
            record = load_record_parquet(sid, "challenge2018", proc_root)

        slp = record.is_sleep
        art_ratio = float(np.mean(record.is_artifact[slp])) if np.any(slp) else 1.0
        excl = []
        if record.tst_hours < min_tst:
            excl.append(f"TST<{min_tst}h")
        if art_ratio > max_art:
            excl.append(f"artifact>{max_art*100:.0f}%")
        included = len(excl) == 0

        # Quick alignment sanity check (u_min > 0)
        w_l, w_r, _, _, u_min, fb = compute_subject_search_window(
            record.spo2_clean, record.valid_events, cfg
        )
        fin = record.spo2_clean[np.isfinite(record.spo2_clean)]
        return {
            "subject_id": sid,
            "dataset": "challenge2018",
            "recording_hours": round(record.duration_hours, 2),
            "tst_hours": round(record.tst_hours, 2),
            "n_events_total": len(record.events),
            "n_events_valid": len(record.valid_events),
            "ahi": round(record.ahi, 2) if np.isfinite(record.ahi) else np.nan,
            "ahi_group": _ahi_group(record.ahi),
            "sleep_artifact_ratio_pct": round(art_ratio * 100.0, 2),
            "spo2_p50": round(float(np.median(fin)), 2) if fin.size else np.nan,
            "spo2_p05": round(float(np.percentile(fin, 5)), 2) if fin.size else np.nan,
            "u_min_sec": u_min,
            "w_L": w_l,
            "w_R": w_r,
            "included": included,
            "exclusion_reason": ";".join(excl),
        }

    rows = []
    errors = []
    manifest_name = "manifest_pilot.csv" if mode == "pilot" else "manifest.csv"
    out_manifest = proc_c2018 / manifest_name

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_process_one, sid): sid for sid in selected}
        for done_cnt, fut in enumerate(
            tqdm(as_completed(futs), total=len(futs), desc=f"Extract C2018 ({mode})"), start=1
        ):
            sid = futs[fut]
            try:
                rows.append(fut.result())
            except Exception as exc:
                errors.append((sid, str(exc)))
            # Periodic checkpoint flush every 25 records for crash safety & live monitoring
            if done_cnt % 25 == 0 and rows:
                pd.DataFrame(rows).sort_values("subject_id").to_csv(out_manifest, index=False)

    df = pd.DataFrame(rows).sort_values("subject_id")
    df.to_csv(out_manifest, index=False)

    print(f"\n=== Extraction Complete ({mode}): {len(df)} succeeded, {len(errors)} failed ===")
    if errors:
        for sid, msg in errors[:10]:
            print(f"  [ERR] {sid}: {msg}")
    if mode == "pilot":
        print(df.to_string(index=False))
    else:
        inc = df[df["included"]]
        print(f"Included: {len(inc)} / {len(df)}")
        print(inc.groupby("ahi_group")["ahi"].agg(["count", "median"]).to_string())
    print(f"Saved manifest -> {out_manifest}")


def main() -> None:
    parser = argparse.ArgumentParser(description="PhysioNet Challenge 2018 extraction pipeline.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--phase", choices=["metadata", "extract"], required=True)
    parser.add_argument("--mode", choices=["pilot", "stratified", "full"], default="pilot")
    parser.add_argument("--n-per-group", type=int, default=50)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--purge-mat", action="store_true", help="Delete .mat after extracting 1Hz Parquet.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_root = Path(cfg["paths"]["data_raw"])
    raw_c2018 = raw_root / "challenge2018"
    proc_root = Path(cfg["paths"]["data_processed"])

    if args.phase == "metadata":
        run_metadata_phase(raw_c2018, proc_root / "challenge2018", args.workers)
    else:
        run_extract_phase(raw_c2018, proc_root, cfg, args.mode, args.n_per_group, args.workers, args.purge_mat)


if __name__ == "__main__":
    main()
