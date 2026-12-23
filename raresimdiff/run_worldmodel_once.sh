#!/usr/bin/env bash
# The single launch of the video world model (RTX 4090, 24 GB):   bash run_worldmodel_once.sh
#   --estimate-only   check this machine, measure its speed and print the finish time; trains nothing
#   --resume          continue the same interrupted run
# The videos must be in data/worldmodel_v1/video (560 .tar files, branch wm-data). Missing ones are rendered here only with RENDER=1 (needs Node.js + Playwright).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
DATA="${WM_DATA_DIR:-data/worldmodel_v1}"

echo "== [1/3] environment =="
# shellcheck disable=SC1091
source scripts/setup_env.sh || { echo "ABORT: could not prepare a Python environment"; exit 1; }
"${PYTHON}" -c "import imageio_ffmpeg, PIL" 2>/dev/null || "${PYTHON}" -m pip install --quiet imageio-ffmpeg pillow
export PYTHON PYTHONPATH="$(pwd)/src${PYTHONPATH:+:${PYTHONPATH}}" PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "== [2/3] dataset =="
if [ -f "${DATA}/SHA256SUMS" ]; then (cd "${DATA}" && sha256sum --quiet -c SHA256SUMS) || { echo "ABORT: dataset files are damaged or missing"; exit 1; }; echo "dataset checksums OK"; fi
if [ "${RENDER:-0}" = "1" ]; then
  FFMPEG="$("${PYTHON}" -c 'import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())')" node scripts/render_worldmodel_data.js "${DATA}" --workers "$(nproc)"
fi

echo "== [3/3] measure, then train =="
exec "${PYTHON}" -m raresimdiff.worldmodel.run --config "${WM_CONFIG:-configs/worldmodel_4090.yaml}" --data "${DATA}" "$@"
