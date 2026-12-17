#!/usr/bin/env bash
set -euo pipefail

REMOTE_REPO="${1:-avid_dq_gcs/Adaptive-Variational-Inference-Decoder}"
LOCAL_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGE_TAR="avid_dq_gcs_results.tar.gz"

gcloud cloud-shell ssh --command "cd \"\$HOME/${REMOTE_REPO}\" && tar --exclude='__pycache__' --exclude='.pytest_cache' -czf \"\$HOME/${STAGE_TAR}\" dataset/ datasets/avid_dq_v1/raw datasets/avid_dq_v1/manifests datasets/avid_dq_v1/metadata"
gcloud cloud-shell scp "cloudshell:~/${STAGE_TAR}" "localhost:${LOCAL_REPO}/${STAGE_TAR}"
tar -xzf "${LOCAL_REPO}/${STAGE_TAR}" -C "${LOCAL_REPO}"
rm -f "${LOCAL_REPO}/${STAGE_TAR}"
echo "[download_avid_dq_artifacts] Downloaded and extracted GCS artifacts cleanly."
