"""End-to-end integration test executing the full 6-stage AVID-DQ pipeline into a fresh tmp workspace."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_avid_dq_pipeline import run_pipeline


def test_end_to_end_pipeline_tmp_workspace(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    raw_root = tmp_path / "datasets" / "avid_dq_v1"

    out = run_pipeline(
        dataset_root=ds_root,
        raw_root=raw_root,
        num_rounds=256,
        trajectories_per_scenario=4,
        window_rounds=32,
        duration_seconds=0.0,
        require_clean=False,
        allow_local_dev=True,
    )
    assert out["stage2"]["status"] == "PASS"
    assert out["stage4"]["status"] == "PASS"
    assert out["main"]["total_shots"] == 16 * 256
    assert out["main"]["source_layer"] == "layer1_canonical_stimulus_only"
    assert out["main"]["use_rtl_daemon"] is False
    assert (ds_root / "reports" / "AVID_DQ_FINAL_CONSOLIDATED_REPORT.md").is_file()
    assert (raw_root / "manifests" / "avid_dq_v1_manifest.json").is_file()
