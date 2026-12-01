"""Category 00: Cross-Layer Contract, Schema & Truth-Isolation Validation (`00_contracts`)."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
import numpy as np
import pytest

from common.paths import REPO_ROOT, RESEARCH_ROOT

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from layer3.inference.calibration import CalibrationEngine
from layer3.inference.posterior_estimator import SequentialPosteriorEstimator
from simulation.stimulus.canonical_stream import generate_canonical_stimulus, strip_truth_for_decoder
from training.observations.observation_builder import ObservationBuilder

SCHEMA_DIR = RESEARCH_ROOT / "schemas"
EXPECTED_SCHEMAS = (
    "syndrome_event.schema.json",
    "truth_record.schema.json",
    "observation_v2.schema.json",
    "posterior_update.schema.json",
    "calibration_record.schema.json",
    "commit_request.schema.json",
    "commit_ack.schema.json",
    "correction_record.schema.json",
)


def _check_required_and_types(schema: dict, payload: dict) -> None:
    req = set(schema.get("required", []))
    missing = req - set(payload.keys())
    assert not missing, f"Missing required fields for {schema.get('title')}: {sorted(missing)}"
    if schema.get("additionalProperties") is False:
        extra = set(payload.keys()) - set(schema.get("properties", {}).keys())
        assert not extra, f"Unexpected properties for {schema.get('title')}: {sorted(extra)}"
    for key, spec in schema.get("properties", {}).items():
        if key not in payload:
            continue
        val = payload[key]
        t = spec.get("type")
        if t == "string":
            assert isinstance(val, str)
            if "minLength" in spec:
                assert len(val) >= int(spec["minLength"])
            if "const" in spec:
                assert val == spec["const"]
            if "enum" in spec:
                assert val in spec["enum"]
        elif t == "integer":
            assert isinstance(val, int) and not isinstance(val, bool)
            if "minimum" in spec:
                assert val >= spec["minimum"]
            if "maximum" in spec:
                assert val <= spec["maximum"]
        elif t == "number":
            assert isinstance(val, (int, float)) and not isinstance(val, bool)
            assert np.isfinite(val)
            if "minimum" in spec:
                assert val >= spec["minimum"]
            if "maximum" in spec:
                assert val <= spec["maximum"]
        elif t == "boolean":
            assert isinstance(val, bool)
        elif t == "array":
            assert isinstance(val, list)
            if "minItems" in spec:
                assert len(val) >= int(spec["minItems"])
            if "maxItems" in spec:
                assert len(val) <= int(spec["maxItems"])


@pytest.mark.contract
def test_all_eight_schemas_valid_json() -> None:
    for fname in EXPECTED_SCHEMAS:
        p = SCHEMA_DIR / fname
        assert p.is_file(), f"Missing schema: {p}"
        obj = json.loads(p.read_text(encoding="utf-8"))
        assert "title" in obj and "required" in obj and "properties" in obj


@pytest.mark.contract
def test_syndrome_event_and_truth_isolation_contracts() -> None:
    ev_schema = json.loads((SCHEMA_DIR / "syndrome_event.schema.json").read_text(encoding="utf-8"))
    tr_schema = json.loads((SCHEMA_DIR / "truth_record.schema.json").read_text(encoding="utf-8"))

    bundle = generate_canonical_stimulus("contract_trial_01", seed=101, num_rounds=32, noise_family="hot_pair")
    ev_dict = asdict(bundle.events[0])
    tr_dict = asdict(bundle.truth[0])
    tr_dict["true_theta_z_21"] = list(tr_dict["true_theta_z_21"])
    tr_dict["true_theta_x_21"] = list(tr_dict["true_theta_x_21"])

    _check_required_and_types(ev_schema, ev_dict)
    _check_required_and_types(tr_schema, tr_dict)

    merged = {**ev_dict, "err_z_mask": tr_dict["err_z_mask"], "true_theta": tr_dict["true_theta_z_21"]}
    stripped = strip_truth_for_decoder(merged)
    assert "err_z_mask" not in stripped and "true_theta" not in stripped

    # ObservationBuilder hard-blocks forbidden ground truth keys
    obs_b = ObservationBuilder()
    pkt = {
        "posterior_mean_21": np.full(21, 0.012),
        "posterior_var_21": np.full(21, 1e-4),
        "hist_x_16": np.eye(16)[0],
        "hist_z_16": np.eye(16)[0],
        "true_theta": np.full(21, 0.05),
    }
    with pytest.raises(ValueError, match="Ground-truth leakage blocked"):
        obs_b.build_from_posterior_and_syndromes(pkt)


@pytest.mark.contract
def test_observation_posterior_calibration_commit_and_correction_schemas() -> None:
    obs_schema = json.loads((SCHEMA_DIR / "observation_v2.schema.json").read_text(encoding="utf-8"))
    post_schema = json.loads((SCHEMA_DIR / "posterior_update.schema.json").read_text(encoding="utf-8"))
    cal_schema = json.loads((SCHEMA_DIR / "calibration_record.schema.json").read_text(encoding="utf-8"))
    req_schema = json.loads((SCHEMA_DIR / "commit_request.schema.json").read_text(encoding="utf-8"))
    ack_schema = json.loads((SCHEMA_DIR / "commit_ack.schema.json").read_text(encoding="utf-8"))
    corr_schema = json.loads((SCHEMA_DIR / "correction_record.schema.json").read_text(encoding="utf-8"))

    bundle = generate_canonical_stimulus("contract_trial_02", seed=202, num_rounds=256, noise_family="hot_pair")
    sx = np.array([e.s_x for e in bundle.events], dtype=np.uint8)
    sz = np.array([e.s_z for e in bundle.events], dtype=np.uint8)

    est = SequentialPosteriorEstimator()
    pkt = est.step_from_syndrome_windows(sx, sz)
    pkt_dict = pkt.to_layer2_dict()
    pkt_json = {
        "epoch_id": pkt_dict["epoch_id"],
        "posterior_mean_21": pkt_dict["posterior_mean_21"].tolist(),
        "posterior_var_21": pkt_dict["posterior_var_21"].tolist(),
        "hist_x_16": pkt_dict["hist_x_16"].tolist(),
        "hist_z_16": pkt_dict["hist_z_16"].tolist(),
        "valid_rounds_x": pkt_dict["valid_rounds_x"],
        "valid_rounds_z": pkt_dict["valid_rounds_z"],
        "estimator_residual_tvd": pkt_dict["estimator_residual_tvd"],
    }
    _check_required_and_types(post_schema, pkt_json)

    obs82 = ObservationBuilder().build_from_posterior_and_syndromes(pkt_dict)["observation_82"].tolist()
    _check_required_and_types(obs_schema, {"observation_82": obs82})

    cal = CalibrationEngine().calibrate(sx, sz, source_trial_ids=["contract_trial_02"], shot_budget=128)
    _check_required_and_types(cal_schema, cal.to_contract_dict())

    req = {
        "request_id": "req_0001",
        "epoch_id": 1,
        "bank_target": "shadow",
        "weights_x_q78": [1128] * 9,
        "weights_z_q78": [960] * 9,
        "checksum_before": "0x11223344",
    }
    ack = {
        "request_id": "req_0001",
        "ack_id": "ack_0001",
        "hw_epoch_before": 1,
        "hw_epoch_after": 2,
        "checksum_before": "0x11223344",
        "checksum_after": "0x55667788",
        "status": "OK",
    }
    corr = {
        "trial_id": "contract_trial_02",
        "round_idx": 0,
        "s_x": int(sx[0]),
        "s_z": int(sz[0]),
        "corr_x_mask": 0,
        "corr_z_mask": 0,
        "bp_cycles": 17,
        "hw_epoch": 2,
        "logical_error_z": False,
        "logical_error_x": False,
        "valid": True,
    }
    _check_required_and_types(req_schema, req)
    _check_required_and_types(ack_schema, ack)
    _check_required_and_types(corr_schema, corr)
