"""Category 15 Research Readiness: Immutable Archived Raw Trials Check (`15_research_readiness`)."""

from __future__ import annotations

import json
import pytest

from common.paths import RESEARCH_ROOT


@pytest.mark.scientific
@pytest.mark.publication
def test_raw_trials_archived_and_schema_valid() -> None:
    raw_p = RESEARCH_ROOT / "results" / "raw" / "scientific_campaign_trials.jsonl"
    assert raw_p.is_file(), f"Missing archived raw trials: {raw_p}"
    schema = json.loads((RESEARCH_ROOT / "schemas" / "trial_record.schema.json").read_text(encoding="utf-8"))
    req = set(schema["required"])

    rows = [json.loads(ln) for ln in raw_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) >= 400
    for idx, r in enumerate(rows):
        missing = req - set(r.keys())
        assert not missing, f"Trial row {idx} missing fields: {sorted(missing)}"
        assert len(r["stimulus_sha256"]) == 64
        assert len(r["consumed_event_ids_sha256"]) == 64
        assert int(r["shot_count"]) > 0
