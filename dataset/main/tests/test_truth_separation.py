"""Truth separation and fail-closed leakage refusal tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import (
    DatasetValidationError,
    FORBIDDEN_INFERENCE_FIELDS,
    resolve_dataset_dirs_for_test,
    validate_main_dataset,
)


def test_zero_ground_truth_fields_in_inference_files() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    main_dir = ctx["main_dir"]

    with (main_dir / "avid_dq_inputs_shots.csv").open("r", encoding="utf-8") as fh:
        cols = [c.lower() for c in (csv.DictReader(fh).fieldnames or [])]
    for col in cols:
        for pat in FORBIDDEN_INFERENCE_FIELDS:
            assert pat not in col, f"Forbidden truth pattern {pat} leaked into {col}"

    with (main_dir / "avid_dq_epochs_inputs.jsonl").open("r", encoding="utf-8") as fh:
        ep = json.loads(fh.readline())
    for k in ep.keys():
        for pat in FORBIDDEN_INFERENCE_FIELDS:
            assert pat not in k.lower()


def test_validator_rejects_injected_truth_column(tmp_path: Path) -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    bad_dir = tmp_path / "main_leaked"
    shutil.copytree(ctx["main_dir"], bad_dir)

    # Inject logical_z column into avid_dq_inputs_shots.csv
    orig = (bad_dir / "avid_dq_inputs_shots.csv").read_text(encoding="utf-8").splitlines()
    mutated = [orig[0] + ",logical_z"] + [ln + ",0" for ln in orig[1:20]]
    (bad_dir / "avid_dq_inputs_shots.csv").write_text("\n".join(mutated) + "\n", encoding="utf-8")

    with pytest.raises(DatasetValidationError):
        validate_main_dataset(bad_dir)
