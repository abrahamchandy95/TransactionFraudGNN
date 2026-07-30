#!/usr/bin/env bash
#
# CREATE and INSTALL the TF_GNN GSQL query set. CREATE alone does not produce a
# REST endpoint, so the installer issues one batched INSTALL after all the
# CREATEs; that compiles once instead of once per query.
#
#   scripts/install_all_gsql.sh                     core set
#   scripts/install_all_gsql.sh --include-optional   plus louvain, k-core, ...
#   scripts/install_all_gsql.sh --list               show what would run
#   scripts/install_all_gsql.sh --with-schema        FRESH INSTANCES ONLY
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
cd "${ROOT}"

exec "${ROOT}/.venv/bin/python" -m tfgnn.tigergraph.install_gsql "$@"
