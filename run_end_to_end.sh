#!/usr/bin/env bash
# =============================================================================
# run_end_to_end.sh — Convenience Entry Point for Full AVID Publication Gate
# =============================================================================
set -euo pipefail
REPO_ROOT="$(cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
exec bash "${REPO_ROOT}/run_publication_gate.sh" "$@"
