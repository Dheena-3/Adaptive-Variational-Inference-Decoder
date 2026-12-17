"""Integration test verifying completeness and SHA-256 validity of AVID-DQ manifests."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.provenance import sha256_file
from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test


def test_all_manifests_and_sha256sums_match_disk() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    ds_root = ctx["dataset_root"]
    m_dir = ds_root / "manifests"

    for mname in ("DATASET_MANIFEST.json", "PROVENANCE_MANIFEST.json", "SHA256SUMS.txt", "TEST_EXECUTION_MANIFEST.json"):
        assert (m_dir / mname).is_file(), f"Missing manifest file: {mname}"

    ds_man = json.loads((m_dir / "DATASET_MANIFEST.json").read_text(encoding="utf-8"))
    assert ds_man["artifact_count"] == len(ds_man["artifacts"])
    assert ds_man["artifact_count"] >= 45

    sha_lines = [ln.strip() for ln in (m_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(sha_lines) == ds_man["artifact_count"]
    for ln in sha_lines:
        digest, rel = ln.split("  ", 1)
        fp = ds_root / rel
        assert fp.is_file(), f"SHA256SUMS references missing file: {rel}"
        assert sha256_file(fp) == digest
