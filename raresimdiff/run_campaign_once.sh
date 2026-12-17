#!/usr/bin/env bash
# THE single launch for the whole project (diffusion training + downstream study + report):   bash run_campaign_once.sh
#   --estimate-only   measure this machine (GPU probe, env/PPO throughput, validation speed) and print the time estimate
#   --preflight-only  all checks + estimate, NO training
#   --resume          continue the SAME interrupted campaign (never a new experiment)
# The diffusion stage uses the unchanged official config (same run id as run_gpu_once.sh).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export RSD_DATA_DIR="${RSD_DATA_DIR:-data/raresimdiff_v1}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

echo "== [1/4] package integrity =="
[ -f MANIFEST.sha256 ] || { echo "ABORT: MANIFEST.sha256 missing"; exit 1; }
bad=0
while read -r h f; do
  rel="${f#raresimdiff/}"
  [ "${rel}" = "MANIFEST.sha256" ] && continue
  if [ ! -f "${rel}" ]; then echo "MISSING ${rel}"; bad=1; continue; fi
  [ "$(sha256sum "${rel}" | cut -d' ' -f1)" = "${h}" ] || { echo "CHECKSUM MISMATCH ${rel}"; bad=1; }
done < MANIFEST.sha256
[ "${bad}" = 0 ] || { echo "ABORT: package integrity check failed (nothing was trained)"; exit 1; }
echo "package integrity OK"

echo "== [2/4] environment =="
# shellcheck disable=SC1091
source scripts/setup_env.sh || { echo "ABORT: could not prepare a Python environment"; exit 1; }
export PYTHON PYTHONPATH="$(pwd)/src${PYTHONPATH:+:${PYTHONPATH}}"

echo "== [3/4] GPU / dataset / config preflight + measured time estimate (no training) =="
"${PYTHON}" -m raresimdiff.campaign --config-dir configs --data-dir "${RSD_DATA_DIR}" --estimate-only \
  || { echo "ABORT: preflight failed or estimate exceeds campaign.max_hours (see campaigns/ESTIMATE.json)"; exit 2; }
for a in "$@"; do
  case "$a" in --estimate-only|--preflight-only) echo "Stopping after preflight as requested."; exit 0;; esac
done

echo "== [4/4] campaign =="
exec "${PYTHON}" -m raresimdiff.campaign --config-dir configs --data-dir "${RSD_DATA_DIR}" "$@"
