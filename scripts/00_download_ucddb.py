#!/usr/bin/env python3
"""Download PhysioNet UCDDB PSG (.rec) and annotation files to the configured raw data directory.

Skips `*_lifecard.edf` Holter ECG files to save bandwidth and space (~600 MB total for all 25 subjects).
Supports resume and optional SHA256 verification.
"""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from tqdm import tqdm

from osa_hb_attr.config import load_config
from osa_hb_attr.io.ucddb import UCDDB_SUBJECTS

BASE_URL = "https://physionet.org/files/ucddb/1.0.0"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_sha256_map() -> dict[str, str]:
    resp = requests.get(f"{BASE_URL}/SHA256SUMS.txt", timeout=30)
    resp.raise_for_status()
    out: dict[str, str] = {}
    for line in resp.text.splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            out[parts[1]] = parts[0]
    return out


def _download_one(
    filename: str, dest_dir: Path, expected_sha: str | None, verify_sha: bool
) -> tuple[str, str]:
    dest = dest_dir / filename
    if dest.exists() and dest.stat().st_size > 0:
        if not verify_sha or expected_sha is None:
            return filename, "exists"
        if _sha256_file(dest) == expected_sha:
            return filename, "verified"

    tmp = dest.with_suffix(dest.suffix + ".part")
    url = f"{BASE_URL}/{filename}"
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 18):
                if chunk:
                    f.write(chunk)
    tmp.replace(dest)

    if verify_sha and expected_sha is not None:
        actual = _sha256_file(dest)
        if actual != expected_sha:
            dest.unlink(missing_ok=True)
            raise RuntimeError(f"SHA256 mismatch for {filename}: {actual} != {expected_sha}")
    return filename, "downloaded"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download PhysioNet UCDDB PSG + annotations.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--subjects",
        nargs="*",
        default=None,
        help="Optional subset of subject IDs (default: all 25 UCDDB subjects).",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-verify", action="store_true", help="Skip SHA256 verification.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_root = Path(cfg["paths"]["data_raw"])
    dest_dir = raw_root / "ucddb"
    dest_dir.mkdir(parents=True, exist_ok=True)

    subjects = args.subjects if args.subjects else UCDDB_SUBJECTS
    files = ["SubjectDetails.xls", "RECORDS"]
    for sid in subjects:
        files.extend([f"{sid}.rec", f"{sid}_respevt.txt", f"{sid}_stage.txt"])

    print(f"Target directory: {dest_dir}")
    print(f"Subjects: {len(subjects)} ({len(files)} files)")
    sha_map = _fetch_sha256_map()

    counts = {"downloaded": 0, "exists": 0, "verified": 0}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                _download_one, fname, dest_dir, sha_map.get(fname), not args.no_verify
            ): fname
            for fname in files
        }
        for fut in tqdm(as_completed(futures), total=len(futures), desc="UCDDB download"):
            fname, status = fut.result()
            counts[status] = counts.get(status, 0) + 1

    print(f"Done: {counts}")


if __name__ == "__main__":
    main()
