#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/run_bg_hue_reconstruction.sh" --consistency "$@"
