"""Schema contract verification tests for shots inputs, truth targets, and 82-D epochs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test


def test_shots_and_truth_schema_contracts() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    main_dir = ctx["main_dir"]
    schemas_dir = REPO_ROOT / "datasets" / "avid_dq_v1" / "schemas"
    in_schema = json.loads((schemas_dir / "shots_input_schema.json").read_text(encoding="utf-8"))
    tr_schema = json.loads((schemas_dir / "truth_targets_schema.json").read_text(encoding="utf-8"))

    with (main_dir / "avid_dq_inputs_shots.csv").open("r", encoding="utf-8") as f_in:
        r_in = csv.DictReader(f_in)
        assert list(r_in.fieldnames or []) == [f["name"] for f in in_schema["fields"]]
        first = next(r_in)
        assert 0 <= int(first["s_x"]) <= 15
        assert 0 <= int(first["s_z"]) <= 15
        assert int(first["valid_x"]) in (0, 1)
        assert int(first["valid_z"]) in (0, 1)

    with (main_dir / "avid_dq_truth_targets.csv").open("r", encoding="utf-8") as f_tr:
        r_tr = csv.DictReader(f_tr)
        assert list(r_tr.fieldnames or []) == [f["name"] for f in tr_schema["fields"]]
        first_t = next(r_tr)
        assert 0 <= int(first_t["err_z_mask"]) <= 511
        assert 0 <= int(first_t["err_x_mask"]) <= 511
        assert int(first_t["logical_z"]) in (0, 1)
        assert 0.0 <= float(first_t["bayes_posterior_p1_z"]) <= 1.0


def test_epochs_obs82_schema_contract() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    main_dir = ctx["main_dir"]
    obs82_schema = json.loads((REPO_ROOT / "datasets" / "avid_dq_v1" / "schemas" / "epochs_obs82_schema.json").read_text(encoding="utf-8"))
    assert obs82_schema["obs_82_dim"] == 82
    assert obs82_schema["noise_param_dim"] == 21

    with (main_dir / "avid_dq_epochs_inputs.jsonl").open("r", encoding="utf-8") as f_ep:
        row = json.loads(f_ep.readline())
        obs = np.asarray(row["obs_82"], dtype=np.float64)
        assert obs.shape == (82,)
        assert np.all(np.isfinite(obs))
        assert abs(float(np.sum(obs[42:58])) - 1.0) < 1e-4
        assert abs(float(np.sum(obs[58:74])) - 1.0) < 1e-4
