"""Category 15 Research Readiness: Explicit Limitations Ledger Audit (`15_research_readiness`)."""

from __future__ import annotations

import pytest

from common.paths import REPO_ROOT


@pytest.mark.publication
def test_limitations_ledger_explicitly_covers_all_required_caveats() -> None:
    p = REPO_ROOT / "publication" / "limitations" / "limitations_ledger.md"
    assert p.is_file(), f"Missing {p}"
    txt = p.read_text(encoding="utf-8").lower()
    for term in (
        "fpga",
        "verilator",
        "d=3",
        "d=5",
        "exploratory",
        "dhaya",
        "trajector",
    ):
        assert term in txt, f"Limitations ledger must explicitly discuss '{term}'"
    assert "file:///home/" not in txt
