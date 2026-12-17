"""Integration test verifying 6-stage AVID-DQ execution order and logging."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test


def test_pipeline_execution_log_stages_ordered() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    log_txt = (ctx["dataset_root"] / "logs" / "pipeline_execution.log").read_text(encoding="utf-8")

    expected_markers = (
        "[Stage 0]",
        "[Stage 1]",
        "[Stage 2]",
        "[Stage 3a]",
        "[Stage 3b]",
        "[Stage 3c]",
        "[Stage 4]",
        "[Stage 5 PASS]",
    )
    positions = [log_txt.find(m) for m in expected_markers]
    assert all(p >= 0 for p in positions), f"Missing stage marker in pipeline log: {expected_markers}"
    assert positions == sorted(positions), "Pipeline stage markers appeared out of order"
