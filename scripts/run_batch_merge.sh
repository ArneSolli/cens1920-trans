#!/usr/bin/env bash
# Konverterer fire eksterne batch-køyringar (batch0, batch1, batch2, batch4) til
# census1920 v2.0-format i ei temporær mappe, og byggjer felt-for-felt samrøyst
# per kommune inn i /scan2/cens/odta/1920/sams/komm/<knr>/<level>.jsonl.
#
# Merk: For batch0 blir personse side 2 sett til blank/ekskludert (--blank-personse-side2)
# pga. feltforskuvinga i batch0, medan side 1 + husliste + husholdn + husoghhl er med.
#
# Bruk:
#   ./scripts/run_batch_merge.sh
#   ./scripts/run_batch_merge.sh --knr 0202 1555

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON="${PROJECT_ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
  PYTHON="python3"
fi

TRANS_ROOT="${TRANS_ROOT:-/scan2/cens/transcriptions}"
ODTA_ROOT="${ODTA_ROOT:-/scan2/cens/odta/1920}"
TMP_ROOT="${ODTA_ROOT}/tmp"
SAMS_OUT="${ODTA_ROOT}/sams"
WORKERS="${MERGE_WORKERS:-12}"

EXTRA_KNR_ARGS=()
if [[ $# -gt 0 ]]; then
  EXTRA_KNR_ARGS=("$@")
fi

cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

echo "=== 1. Konverterer batch0..batch4 til ${TMP_ROOT}/batchX ==="
"${PYTHON}" -m py_scripts.census1920 convert-batch4 \
  --src "${TRANS_ROOT}/transcriptions_batch0" \
  --out-root "${TMP_ROOT}/batch0" \
  --blank-personse-side2 \
  "${EXTRA_KNR_ARGS[@]}" &
P0=$!

"${PYTHON}" -m py_scripts.census1920 convert-batch4 \
  --src "${TRANS_ROOT}/transcriptions_batch1" \
  --out-root "${TMP_ROOT}/batch1" \
  "${EXTRA_KNR_ARGS[@]}" &
P1=$!

"${PYTHON}" -m py_scripts.census1920 convert-batch4 \
  --src "${TRANS_ROOT}/transcriptions_batch2" \
  --out-root "${TMP_ROOT}/batch2" \
  "${EXTRA_KNR_ARGS[@]}" &
P2=$!

"${PYTHON}" -m py_scripts.census1920 convert-batch4 \
  --src "${TRANS_ROOT}/transcriptions_batch4" \
  --out-root "${TMP_ROOT}/batch4" \
  "${EXTRA_KNR_ARGS[@]}" &
P4=$!

wait "${P0}" "${P1}" "${P2}" "${P4}"

echo ""
echo "=== 2. Byggjer felt-for-felt samrøyst til ${SAMS_OUT} ==="
"${PYTHON}" -m py_scripts.census1920 merge-batches \
  --batch "batch4:${TMP_ROOT}/batch4" \
  --batch "batch1:${TMP_ROOT}/batch1" \
  --batch "batch2:${TMP_ROOT}/batch2" \
  --batch "batch0:${TMP_ROOT}/batch0" \
  --out-root "${SAMS_OUT}" \
  --workers "${WORKERS}" \
  "${EXTRA_KNR_ARGS[@]}"

echo "Ferdig! Samrøyst lagra i ${SAMS_OUT}/komm/"
