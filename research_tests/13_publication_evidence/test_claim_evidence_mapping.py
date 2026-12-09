"""Publication Evidence: Claim-to-Evidence Traceability Verification (`13_publication_evidence`)."""

from __future__ import annotations

import json
import yaml
import pytest

from common.paths import REPO_ROOT, RESEARCH_ROOT


@pytest.mark.publication
def test_all_declared_claims_map_to_verified_components_and_artifacts() -> None:
    claims_p = RESEARCH_ROOT / "13_publication_evidence" / "claims.yaml"
    pub_claims_p = REPO_ROOT / "publication" / "evidence" / "claim_to_evidence.yaml"
    assert claims_p.is_file() and pub_claims_p.is_file()

    c1 = yaml.safe_load(claims_p.read_text(encoding="utf-8"))["claims"]
    c2 = yaml.safe_load(pub_claims_p.read_text(encoding="utf-8"))["claims"]
    assert [x["id"] for x in c1] == [x["id"] for x in c2]

    paired = json.loads((RESEARCH_ROOT / "results" / "processed" / "paired_comparisons.json").read_text(encoding="utf-8"))["comparisons"]
    paired_idx = {(c["experiment_id"], c["comparison_id"]): c for c in paired}

    for cl in c1:
        comp_path = REPO_ROOT / cl["implementation"]["repository_component"]
        assert comp_path.is_file(), f"Missing component {comp_path} for {cl['id']}"
        assert len(cl.get("limitations", [])) >= 1, f"Missing explicit limitations on {cl['id']}"
        for evf in cl.get("evidence_files", []):
            p = REPO_ROOT / evf
            assert p.is_file() and p.stat().st_size > 0, f"Missing evidence {p} for {cl['id']}"
        if "comparison" in cl:
            eid = cl["experiment"]["id"]
            key = (eid, "C2_vs_C0")
            assert key in paired_idx, f"Missing statistical comparison {key} for {cl['id']}"
            assert paired_idx[key]["stimulus_match_verified"] is True
