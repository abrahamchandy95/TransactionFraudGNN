#!/usr/bin/env bash
#
# The TigerGraph feature build on its own, one snapshot per split.
#
# Resumable: the manifest records the last successful call index, and
# `--from-index N` picks up from there. Pass any pipeline flag through, e.g.
#   scripts/run_features.sh --builds b_test
#   scripts/run_features.sh --from-index 24
#   scripts/run_features.sh --list
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
cd "${ROOT}"

exec "${ROOT}/.venv/bin/python" -m tfgnn.tigergraph.pipeline "$@"
