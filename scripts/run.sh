#!/usr/bin/env bash
#
# Kept as the historical entry point. The Stage-1 runner is run_stage1.sh; this
# file used to carry a second, divergent copy of the same steps, which is how
# the two drifted apart. One implementation now, in one place.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${ROOT}/scripts/run_stage1.sh" "$@"
