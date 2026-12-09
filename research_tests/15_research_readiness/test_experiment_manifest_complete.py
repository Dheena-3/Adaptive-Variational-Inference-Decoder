"""Category 15 Research Readiness: Complete Experiment Manifests Schema Check (`15_research_readiness`)."""

from __future__ import annotations

import json
import pytest

from common.paths import RESEARCH_ROOT


def _validate_required(schema_path: str, payload: dict) -> None:
    schema = json.loads((RESEARCH_ROOT / "schemas" / schema_path).read_text(encoding="utf-8"))
    missing = set(schema["required"]) - set(payload.keys())
    assert not missing, f"Missing required keys for {schema['title']}: {sorted(missing)}"


@pytest.mark.publication
def test_all_experiment_manifests_present_and_schema_valid() -> None:
    mdir = RESEARCH_ROOT / "results" / "raw" / "experiment_manifests"
    assert mdir.is_dir(), f"Missing {mdir}"
    for eid in ("EXP-01", "EXP-02", "EXP-03", "EXP-04", "EXP-05", "EXP-06", "EXP-07", "EXP-08", "EXP-09", "EXP-10", "EXP-11"):
        p = mdir / f"{eid}_manifest.json"
        assert p.is_file(), f"Missing manifest {p}"
        obj = json.loads(p.read_text(encoding="utf-8"))
        _validate_required("experiment_manifest.schema.json", obj)
        assert obj["git_commit"] != "unknown" and len(obj["git_commit"]) == 40

    fm_p = RESEARCH_ROOT / "results" / "manifests" / "final_run_manifest.json"
    assert fm_p.is_file()
    _validate_required("experiment_manifest.schema.json", json.loads(fm_p.read_text(encoding="utf-8")))
