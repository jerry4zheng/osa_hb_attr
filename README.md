# `osa_hb_attr`: Event-Level Attribution of Sleep Apnea Hypoxic Burden

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.10+-blue.svg" alt="Python 3.10+" height="20" style="height:20px;width:auto;display:inline-block;vertical-align:middle;margin-right:4px;"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT" height="20" style="height:20px;width:auto;display:inline-block;vertical-align:middle;margin-right:4px;"></a>
  <a href="tests/"><img src="https://img.shields.io/badge/tests-pytest-brightgreen.svg" alt="Tests: pytest" height="20" style="height:20px;width:auto;display:inline-block;vertical-align:middle;"></a>
</p>

Reproducible Python implementation for:

> **Event-Level Attribution of Hypoxic Burden in Obstructive Sleep Apnea: Adaptive Segmentation and Physiology-Informed Soft Attribution**

`osa_hb_attr` provides standardized 1 Hz artifact-aware $\text{SpO}_2$ preprocessing and two **offline** full-night hypoxic burden (HB) estimators sharing a rolling upper-envelope baseline (`W_B = 240 s`, `q = 90%`) and partition-of-unity conservation:

* **Scheme A (`HB_AdaptSeg`, Primary Default)** — Voronoi-constrained non-overlapping valley-peak segmentation (`CR ≡ 1.000`).
* **Scheme B (`HB_SoftAttr`, Dense-Cluster Extension)** — Window-free three-parameter physiology-informed soft attribution (no amplitude optimization or regularization tuning) with unsupervised apparent delay (`tau_circ`) estimation. Same-kernel unregularized NNLS (`HB_Deconv_NNLS`), equal split (`HB_EqualSplit`), and hard argmax (`HB_HardAssign`) are included as ablations.

### Graphical Abstract

<p align="center">
  <img src="docs/assets/graphical_abstract.png" alt="Graphical Abstract: Coupled HB Distortions, Parallel Event-Level Attribution Architecture, and Benchmark Results" width="96%">
</p>

### Algorithm Schematic

<p align="center">
  <img src="docs/assets/algorithm_schematic.png" alt="Algorithm Schematic: Scheme A Voronoi Valley-Peak Segmentation, Scheme B Physiology-Informed Soft Attribution, and Dual-Model Ground-Truth Physics" width="96%">
</p>

### Live Overlap Attribution Demo

<p align="center">
  <img src="docs/assets/overlap_attribution_demo.gif" alt="Live Overlap Attribution Demo as IEI shrinks from 45 s to 5 s" width="92%">
</p>

---

## 1. Quick Start (Zero Download)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[dev]"              # Also available as requirements.txt

python examples/quickstart_demo.py   # Self-contained synthetic demo
pytest -v                            # Unit tests (preprocessing, conservation, edge cases)
```

Python API on your own $\text{SpO}_2$ array + scored events (`configs/default.yaml` supplies the frozen paper hyperparameters; no edits required):

```python
import numpy as np
from osa_hb_attr.config import RespiratoryEvent, SpO2Record, load_config
from osa_hb_attr.preprocessing.spo2_clean import clean_spo2, downsample_to_1hz_median
from osa_hb_attr.algorithms import compute_adaptive_seg_hb, compute_soft_attribution_hb

cfg = load_config("configs/default.yaml")

# raw_spo2: 1D array read from EDF/CSV/MAT at raw_fs_hz; replace is_sleep with your 1 Hz sleep mask
spo2_1hz = downsample_to_1hz_median(raw_spo2, fs_hz=raw_fs_hz)
spo2_clean, is_artifact = clean_spo2(spo2_1hz, cfg)
is_sleep_1hz = np.ones(len(spo2_clean), dtype=bool)

events = [
    RespiratoryEvent(event_id=0, start_sec=120.0, end_sec=142.0, event_type="OA"),
    RespiratoryEvent(event_id=1, start_sec=152.0, end_sec=175.0, event_type="OA"),
]
record = SpO2Record(
    subject_id="patient_01", dataset="custom",
    spo2_raw=spo2_1hz, spo2_clean=spo2_clean, is_artifact=is_artifact,
    sleep_stage=np.full(len(spo2_clean), 2, dtype=np.int8),
    is_sleep=is_sleep_1hz, events=events,
)

scheme_a = compute_adaptive_seg_hb(record, cfg)
scheme_b = compute_soft_attribution_hb(record, cfg)
print(scheme_a.hb_pct_min_per_h, scheme_b.hb_pct_min_per_h)
```

---

## 2. Reproducing the Manuscript

**Cohort accounting (strictly isolated splits):** 1,019 PSGs screened → **1,013 included**:
* **Challenge 2018**: 994 screened → **988 included** (6 excluded: 5 `TST < 2 h`, 1 sleep artifact `> 15%`), split deterministically into **198 development** (sensitivity checks & attribution-rule selection) and **790 held-out test** (frozen-parameter evaluation + 1,209 isolated kernels).
* **UCDDB**: **25/25 included** (external cross-hardware validation, zero parameter retuning).

### Reproduction Tiers & Disk Footprint

| Tier | Data & Disk Footprint | Reproduced Outputs |
| :--- | :--- | :--- |
| **Tier 0 — Zero Download** | `0 MB` | Synthetic demo (`quickstart_demo.py`) + unit tests (`pytest`) |
| **Tier 1 — External Cohort** | UCDDB: `~600 MB` (25 PSGs; Holter ECG skipped) | **Table 1 & Table 3 UCDDB rows**, **Fig 6C/D**, UCDDB sensitivity |
| **Tier 2 — Full Pipeline** | UCDDB `~600 MB` + Challenge 2018 metadata `~20 MB` + stream-extracted Challenge 2018 (`--purge-mat`: **`~2 GB` peak / `~50 MB` Parquet**, avoiding `~130 GB` raw `.mat`) | **Tables 1–3**, **Supp. Tables S1 & S3**, **Figs 1–6**, **Fig S1**, **Graphical Abstract**, Scheme B ablation / lag / parity CSVs |
| **Tier 3 — MATLAB Reference (Optional)** | Tier 2 + GNU Octave 8.x (`signal`, `statistics`, `nan`) + `calcHB.m` (`< 1 MB`) | Unmodified de Chazal reference (**Supp. Table S2 & Fig S2**) |

### Step 1: Set Local Paths (Standalone Clone)

Update `paths:` in `configs/default.yaml` so data and outputs stay inside the cloned folder:

```yaml
paths:
  data_raw: "data_raw"
  data_processed: "data_processed"
  results: "results"
  figures: "figures"
```

### Step 2: Download, Verify & Run (Automated Pipeline)

```bash
# Tier 1 only (external UCDDB, ~600 MB):
python scripts/00_download_ucddb.py
python scripts/01_mvp_verify.py
python scripts/03_run_benchmark.py --dataset ucddb --split all

# Tier 2 full reproduction (adds Challenge 2018; re-running safely resumes):
python scripts/02_extract_challenge2018.py --phase metadata
python scripts/02_extract_challenge2018.py --phase extract --mode full --purge-mat
python scripts/run_full_pipeline.py --check-only        # Verify 994/988 C2018 + 25/25 UCDDB Parquet files
python scripts/run_full_pipeline.py --sim-replicates 30 # Run full pipeline (auto-verifies data first)

# Tier 3 optional third-party MATLAB reference via GNU Octave (see third_party/README_THIRD_PARTY.md):
./third_party/fetch_dechazal_ref.sh
python scripts/run_full_pipeline.py --sim-replicates 30 --with-octave
```

---

## 3. Verified Manuscript Summary

| Metric | Conventional Baselines | Scheme A (`HB_AdaptSeg`) | Scheme B (`HB_SoftAttr`) |
| :--- | :--- | :---: | :---: |
| Dense-cluster (IEI ≤ 20 s) median error | `87.6–92.3%` (Fixed)<br>`13.5–20.6%` (Conv. Overlap)<br>`8.17–9.68%` (Conv. Trunc) | **`3.44–4.10%`** | **`2.46–3.50%`** |
| HB MAE reduction vs Conv. Overlap | — | **`78.6–89.8%`** | **`80.7–92.5%`** |
| Per-event MAE (%·s) | `38.5–57.0` | `25.0–28.2` | **`25.5–27.2`** |
| Real-cohort consistency `ICC(A,1)` | `0.736` (Fixed vs A) | **`0.997`** (C2018 test & UCDDB) | **`0.997`** (C2018 test & UCDDB) |
| Median single-core runtime per night* | `11.0 ms` | **`2.7 ms`** | **`7.8 ms`** |

*\*Single-threaded Python 3.10.21 on Apple M4 (macOS 15.7), excluding disk I/O and using precomputed shared `B_env` (see `scripts/03_run_benchmark.py`); wall-clock runtime varies by CPU across Linux x86_64 and macOS. Both estimators are fully deterministic on real PSG inputs; `random_seed: 42` in `configs/default.yaml` controls only the stochastic experimental steps (Challenge 2018 20%/80% dev/test split, semi-synthetic kernel sampling/drift phase/noise draws, and 95% CI bootstrap resampling) to match exact manuscript table digits. Both methods are designed for **offline post-night scoring**, not zero-latency causal streaming.*

---

## 4. Data Sources, Copyright, Third-Party Provenance & License

* **Clinical PSG Data (Not Redistributed)**: Public, de-identified PhysioNet archives governed by PhysioNet open-data terms:
  * Challenge 2018 (*You Snooze, You Win*): [`doi:10.13026/6PHB-R450`](https://doi.org/10.13026/6PHB-R450)
  * St. Vincent's / UCD Sleep Apnea Database (UCDDB): [`doi:10.13026/C26C7D`](https://doi.org/10.13026/C26C7D)
* **Third-Party Reference Code (Not Redistributed)**: Upstream `pdechazal/Hypoxic-Burden` (commit `aecbdc26`, Sutherland *et al.*, *Sleep* 2022) is excluded via `.gitignore` and fetched directly with SHA256 verification via `third_party/fetch_dechazal_ref.sh` (see [`third_party/README_THIRD_PARTY.md`](third_party/README_THIRD_PARTY.md)).
* **Software License**: Original code in this repository is released under the [MIT License](LICENSE) (does not cover PhysioNet data or third-party upstream code).

## Citation

Citation details (BibTeX and DOI) will be added upon publication.
