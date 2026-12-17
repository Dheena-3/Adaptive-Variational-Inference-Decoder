#!/usr/bin/env bash
set -euo pipefail

echo "[AVID-DQ ERROR] Full AVID-DQ dataset collection and WP1-WP3 qualification are prohibited locally." >&2
echo "Run on Google Cloud Shell (GCS) using:" >&2
echo "  bash scripts/setup_avid_dq_cloudshell.sh" >&2
echo "  bash scripts/run_avid_dq_gcs.sh" >&2
exit 1
