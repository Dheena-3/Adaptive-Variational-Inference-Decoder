"""Category 15 Research Readiness: Every Manuscript Claim Mapped to Real Evidence (`15_research_readiness`)."""

from __future__ import annotations

import yaml
import pytest

from common.paths import REPO_ROOT


@pytest.mark.publication
def test_every_claim_in_publication_evidence_resolves() -> None:
    p = REPO_ROOT / "publication" / "evidence" / "claim_to_evidence.yaml"
    assert p.is_file(), f"Missing {p}"
    claims = yaml.safe_load(p.read_text(encoding="utf-8"))["claims"]
    assert len(claims) >= 6
    for cl in claims:
        assert cl.get("id") and cl.get("statement")
        for rel in cl.get("evidence_files", []):
            fp = REPO_ROOT / rel
            assert fp.is_file() and fp.stat().st_size > 0, f"Broken claim evidence file {fp}"
