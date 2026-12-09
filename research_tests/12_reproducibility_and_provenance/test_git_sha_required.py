"""Provenance Validation: Mandatory Git SHA & Non-Unknown Enforcement (`12_reproducibility_and_provenance`)."""

from __future__ import annotations

import json
import pytest

from common.paths import REPO_ROOT, RESEARCH_ROOT
from common.provenance import collect_git_provenance


@pytest.mark.contract
@pytest.mark.publication
def test_git_provenance_api_and_archived_manifests_have_full_40char_sha() -> None:
    g = collect_git_provenance(repo_root=REPO_ROOT, require_clean=False)
    assert len(g["git_commit"]) == 40 and g["git_commit"] != "unknown"
    assert len(g["git_branch"]) > 0

    with pytest.raises(RuntimeError, match="Mandatory Git provenance failed"):
        collect_git_provenance(repo_root=RESEARCH_ROOT.parent.parent / "nonexistent_dir_xyz")

    fm = RESEARCH_ROOT / "results" / "manifests" / "final_run_manifest.json"
    assert fm.is_file(), f"Missing {fm}"
    m = json.loads(fm.read_text(encoding="utf-8"))
    assert m["git_commit"] != "unknown" and len(m["git_commit"]) == 40
    assert int(m["trial_count"]) > 0
