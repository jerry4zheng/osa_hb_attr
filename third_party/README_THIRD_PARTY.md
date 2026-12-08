# Third-Party Reference Implementation Verification (`HB_DeChazal_Ref`)

This directory provides a **reproducible, license-safe harness** for evaluating the publicly available third-party MATLAB implementation of the Azarbarzin *et al.* (2019) hypoxic burden algorithm authored by **Philip de Chazal** (Version 1.1, 21 November 2022).

## Attribution & Non-Redistribution Policy
* **Author:** Philip de Chazal
* **Upstream Repository:** https://github.com/pdechazal/Hypoxic-Burden
* **Pinned Commit SHA:** `aecbdc263075a5f78b321130072816f57c5bea5b`
* **Original `calcHB.m` SHA256:** `2fbe5af12ef5cf935840084b6571e0bf477ec07672e6abbcd0ccd6fedbcf48eb`
* **Modifications to upstream code:** **None (0 bytes modified; locked read-only after fetch).**
* **Requested Citation:**
  > Kate Sutherland, Nadi Sadr, Yu Sun Bin, Kristina Cook, Hasthi U. Dissanayake, Peter A. Cistulli, and Philip de Chazal. "Comparative associations of oximetry patterns in Obstructive Sleep Apnea with incident cardiovascular disease." *Sleep*, 2022; 45(12): zsac179. DOI: `10.1093/sleep/zsac179`.

Because the upstream GitHub repository does not include a standalone SPDX license file (its `README.txt` states *"You are free to use this code"* with citation of Sutherland *et al.*, 2022), **this repository intentionally does NOT redistribute the upstream `.m` source files** (`dechazal_hypoxic_burden/` is listed in `.gitignore`). Instead, anyone can fetch and verify the exact pinned commit with one command.

## Tested Runtime Provenance
* **GNU Octave:** `8.4.0`
* **Official Octave Forge Packages:** `signal 1.4.5`, `statistics 1.6.3`, `nan 3.7.0` (providing official `nanmean` and `nansum`, while `statistics 1.6.3` provides `nanmax`), `control 4.0.1`
* **Single Minimal Compatibility Wrapper (`octave_compat/findpeaks.m`):** By design across all releases, GNU Octave's `signal::findpeaks` rejects negative input vectors (`calcHB.m` line 168 passes `-SpO2avgfilt`). `octave_compat/findpeaks.m` shifts negative inputs upward by a constant offset, delegates peak detection directly to official `signal 1.4.5::findpeaks`, and subtracts the exact same offset from returned peak values. Upstream `calcHB.m` remains 100% unmodified.
* **Verified Official Example (`SignalsExample.mat`):** `HB = 19.433049 %·min/h` (85 events, 32,520 s); dense overlap, 3 s staircase, and NaN edge cases all passed with 0 errors.

## Two-Command Reproduction Guide

1. **Install GNU Octave** (with official Signal, Statistics, and NaN packages; Ubuntu/Debian):
   ```bash
   sudo apt-get install -y octave octave-signal octave-statistics octave-nan
   ```
2. **Fetch, hash-verify, and run the unmodified reference benchmark:**
   ```bash
   ./third_party/fetch_dechazal_ref.sh
   python scripts/11_eval_dechazal_octave.py          # auto-scales workers: min(8, cpu_count)
   # Optional for low-RAM or single-core machines:
   python scripts/11_eval_dechazal_octave.py --workers 1
   # Generate Supplementary Figure S2 (English):
   python scripts/12_make_figS2_dechazal.py
   ```

The runner automatically verifies the upstream commit SHA and `calcHB.m` SHA256 before execution, logs exact GNU Octave and package versions to `paper/tables/dechazal_reference_provenance.json`, executes the upstream official example (`SignalsExample.mat`) plus edge-case checks, and writes full comparison tables to:
* `paper/tables/dechazal_reference_real_cohorts.csv`
* `paper/tables/dechazal_reference_disjoint_sim.csv`
