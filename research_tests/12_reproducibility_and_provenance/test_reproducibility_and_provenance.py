"""Category 12: Determinism, Checkpoint Fingerprinting & Provenance Traceability (`12_reproducibility_and_provenance`)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import pytest

from common.paths import REPO_ROOT, RESEARCH_ROOT
from simulation.stimulus.canonical_stream import export_stimulus_bundle, generate_canonical_stimulus


@pytest.mark.publication
def test_canonical_stimulus_and_daemon_bit_reproducibility(
    daemon_bin: Path, live_bridge_socket: Path, tmp_path: Path, repo_root: Path
) -> None:
    """Two independent executions with identical seed produce byte-identical binary stimulus & deterministic daemon metrics."""
    b1 = generate_canonical_stimulus(
        trial_id="repro_t", seed=424242, num_rounds=512, noise_family="hot_pair", correlation_strength=0.10
    )
    b2 = generate_canonical_stimulus(
        trial_id="repro_t", seed=424242, num_rounds=512, noise_family="hot_pair", correlation_strength=0.10
    )
    e1 = export_stimulus_bundle(b1, tmp_path / "run1")
    e2 = export_stimulus_bundle(b2, tmp_path / "run2")
    assert b1.binary_sha256 == b2.binary_sha256
    assert hashlib.sha256(Path(e1["bin"]).read_bytes()).hexdigest() == b1.binary_sha256
    assert hashlib.sha256(Path(e2["bin"]).read_bytes()).hexdigest() == b2.binary_sha256

    def _run(tag: str, stim_bin: str) -> dict:
        out = tmp_path / f"{tag}.json"
        subprocess.run(
            [
                str(daemon_bin),
                "--backend", "sim",
                "--socket", str(live_bridge_socket),
                "--controller-mode", "avid_r2d2",
                "--controller-model-version", "2",
                "--calibration-mode", "on",
                "--calibration-shots", "128",
                "--stim-bin", stim_bin,
                "--rounds", "512",
                "--seed", "424242",
                "--metrics-out", str(out),
            ],
            cwd=str(repo_root),
            check=True,
            capture_output=True,
        )
        return json.loads(out.read_text(encoding="utf-8"))

    r1 = _run("r1", str(e1["bin"]))
    r2 = _run("r2", str(e2["bin"]))
    for key in (
        "r2d2_checkpoint_fingerprint",
        "total_rounds",
        "raw_avid_z_failures",
        "raw_avid_x_failures",
        "final_q78_z",
        "commit_audit",
    ):
        assert r1[key] == r2[key], f"Non-reproducible field {key}: {r1[key]} vs {r2[key]}"


@pytest.mark.scientific
@pytest.mark.publication
def test_campaign_summary_matches_raw_jsonl_provenance(v2_checkpoint: dict) -> None:
    """Every aggregate count in scientific_campaign_summary.json must sum identically from raw trial JSONL logs."""
    summary_path = RESEARCH_ROOT / "results" / "json" / "scientific_campaign_summary.json"
    jsonl_path = RESEARCH_ROOT / "results" / "jsonl" / "scientific_campaign_trials.jsonl"
    assert summary_path.is_file(), f"Missing {summary_path}"
    assert jsonl_path.is_file(), f"Missing {jsonl_path}"

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["provenance"]["v2_checkpoint_sha256"] == v2_checkpoint["fingerprint"]

    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) > 0

    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["experiment_id"], row["arm"]), []).append(row)

    def _iter_leaf_experiments(exps_dict: dict):
        for eid, rec in exps_dict.items():
            if "arms" in rec:
                yield eid, rec
            if "sweep" in rec:
                for _, sub in rec["sweep"].items():
                    yield sub["experiment_id"], sub

    for exp_id, rec in _iter_leaf_experiments(summary["experiments"]):
        for arm_name, arm_obj in rec["arms"].items():
            matched_rows = grouped.get((exp_id, arm_name), [])
            assert len(matched_rows) > 0, f"Missing raw JSONL trials for {exp_id}.{arm_name}"
            assert sum(int(r["shot_count"]) for r in matched_rows) == int(arm_obj["total_shots"])
            assert sum(int(r["logical_failures"]) for r in matched_rows) == int(
                arm_obj["total_logical_failures"]
            )
            if "seed" in matched_rows[0]:
                assert all(isinstance(r["stimulus_sha256"], str) and len(r["stimulus_sha256"]) == 64 for r in matched_rows)
