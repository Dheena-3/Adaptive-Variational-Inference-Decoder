"""Provenance Validation: Checkpoint & Configuration SHA-256 Fingerprints (`12_reproducibility_and_provenance`)."""

from __future__ import annotations

import json
import yaml
import pytest

from common.paths import RESEARCH_ROOT
from common.provenance import sha256_canonical_json, sha256_file


@pytest.mark.publication
def test_archived_manifests_match_checkpoint_and_config_bytes(v2_checkpoint: dict) -> None:
    fm = RESEARCH_ROOT / "results" / "manifests" / "final_run_manifest.json"
    cfg_p = RESEARCH_ROOT / "configs" / "experiment_matrix.yaml"
    assert fm.is_file() and cfg_p.is_file()

    manifest = json.loads(fm.read_text(encoding="utf-8"))
    expected_ckpt = sha256_file(v2_checkpoint["bin_path"])
    expected_cfg = sha256_canonical_json(yaml.safe_load(cfg_p.read_text(encoding="utf-8")))

    assert manifest["checkpoint_sha256"] == expected_ckpt
    assert manifest["v2_checkpoint_sha256"] == expected_ckpt
    assert manifest["configuration_sha256"] == expected_cfg
