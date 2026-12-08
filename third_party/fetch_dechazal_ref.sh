#!/usr/bin/env bash
# Deterministically fetch Philip de Chazal's unmodified MATLAB Hypoxic-Burden reference
# implementation without redistributing third-party source code in this repository.
#
# Upstream repository: https://github.com/pdechazal/Hypoxic-Burden
# Pinned commit SHA:   aecbdc263075a5f78b321130072816f57c5bea5b
# Expected calcHB.m SHA256:
#   2fbe5af12ef5cf935840084b6571e0bf477ec07672e6abbcd0ccd6fedbcf48eb
#
# Citation requested by upstream author:
#   Sutherland K, Sadr N, Bin YS, Cook K, Dissanayake HU, Cistulli PA, de Chazal P.
#   "Comparative associations of oximetry patterns in Obstructive Sleep Apnea with
#   incident cardiovascular disease", Sleep, 2022; 45(12): zsac179.
#   DOI: 10.1093/sleep/zsac179

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_DIR="${SCRIPT_DIR}/dechazal_hypoxic_burden"
UPSTREAM_URL="https://github.com/pdechazal/Hypoxic-Burden.git"
PINNED_COMMIT="aecbdc263075a5f78b321130072816f57c5bea5b"
EXPECTED_SHA256="2fbe5af12ef5cf935840084b6571e0bf477ec07672e6abbcd0ccd6fedbcf48eb"

if [ -d "${TARGET_DIR}" ]; then
  chmod -R u+w "${TARGET_DIR}" 2>/dev/null || true
  rm -rf "${TARGET_DIR}"
fi

echo "[fetch_dechazal_ref] Cloning ${UPSTREAM_URL}..."
git clone --quiet "${UPSTREAM_URL}" "${TARGET_DIR}"
git -C "${TARGET_DIR}" checkout --quiet "${PINNED_COMMIT}"

ACTUAL_COMMIT="$(git -C "${TARGET_DIR}" rev-parse HEAD)"
if [ "${ACTUAL_COMMIT}" != "${PINNED_COMMIT}" ]; then
  echo "ERROR: commit mismatch (${ACTUAL_COMMIT} != ${PINNED_COMMIT})" >&2
  exit 1
fi

ACTUAL_SHA256="$(sha256sum "${TARGET_DIR}/calcHB.m" | awk '{print $1}')"
if [ "${ACTUAL_SHA256}" != "${EXPECTED_SHA256}" ]; then
  echo "ERROR: calcHB.m SHA256 mismatch (${ACTUAL_SHA256} != ${EXPECTED_SHA256})" >&2
  exit 1
fi

# Lock original upstream files read-only to guarantee zero modification
chmod a-w "${TARGET_DIR}/calcHB.m" "${TARGET_DIR}/HBexample.m" "${TARGET_DIR}/README.txt" "${TARGET_DIR}/SignalsExample.mat"

echo "[fetch_dechazal_ref] Verified commit ${ACTUAL_COMMIT}"
echo "[fetch_dechazal_ref] Verified calcHB.m SHA256 ${ACTUAL_SHA256} (read-only locked)"
