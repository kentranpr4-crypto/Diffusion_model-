#!/usr/bin/env bash
# Inner launcher for the one-shot campaign (normally invoked through ../run_campaign_once.sh).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
"${PYTHON}" -m raresimdiff.campaign --config-dir configs --data-dir "${RSD_DATA_DIR}" "$@"
