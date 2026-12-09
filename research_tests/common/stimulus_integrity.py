"""Consumed-Input Stimulus Integrity & Event Verification (`stimulus_integrity.py`)."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Sequence


def compute_consumed_events_hash(event_ids: Sequence[int]) -> str:
    """Compute canonical SHA-256 digest of exact ordered consumed event IDs."""
    payload = ",".join(str(int(e)) for e in event_ids).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_arm_consumption_record(
    *,
    experiment_id: str,
    trajectory_id: str,
    trial_id: str,
    arm: str,
    stimulus_sha256: str,
    consumed_event_ids: Sequence[int],
    checkpoint_sha256: str,
    configuration_sha256: str,
) -> Dict[str, Any]:
    """Create canonical consumption record verifying exact input identity for an arm."""
    ev_list = [int(x) for x in consumed_event_ids]
    if not ev_list:
        raise ValueError(f"Empty consumed_event_ids for {experiment_id}/{arm}/{trajectory_id}")
    return {
        "experiment_id": str(experiment_id),
        "trajectory_id": str(trajectory_id),
        "trial_id": str(trial_id),
        "arm": str(arm),
        "stimulus_record_count": len(ev_list),
        "stimulus_sha256": str(stimulus_sha256),
        "consumed_event_ids_sha256": compute_consumed_events_hash(ev_list),
        "first_event_id": ev_list[0],
        "last_event_id": ev_list[-1],
        "checkpoint_sha256": str(checkpoint_sha256),
        "configuration_sha256": str(configuration_sha256),
    }


def verify_pair_stimulus_match(
    ctrl: Dict[str, Any],
    treat: Dict[str, Any],
    *,
    check_identical_checkpoint: bool = True,
    check_identical_config: bool = True,
) -> None:
    """Raise ValueError if control and treatment records did not consume identical stimuli."""
    tid = ctrl.get("trajectory_id")
    if ctrl.get("trajectory_id") != treat.get("trajectory_id"):
        raise ValueError(f"Trajectory ID mismatch: {ctrl.get('trajectory_id')} vs {treat.get('trajectory_id')}")

    for fld in (
        "stimulus_record_count",
        "stimulus_sha256",
        "first_event_id",
        "last_event_id",
        "consumed_event_ids_sha256",
    ):
        cv = ctrl.get(fld)
        tv = treat.get(fld)
        if cv is None or tv is None:
            raise ValueError(f"Missing mandatory stimulus integrity field '{fld}' for trajectory {tid}")
        if cv != tv:
            raise ValueError(
                f"Matched stimulus violation on trajectory {tid} for field '{fld}': control={cv!r} != treatment={tv!r}"
            )

    if check_identical_checkpoint and ctrl.get("checkpoint_sha256") != treat.get("checkpoint_sha256"):
        raise ValueError(
            f"Checkpoint mismatch on trajectory {tid}: "
            f"{ctrl.get('checkpoint_sha256')} != {treat.get('checkpoint_sha256')}"
        )
    if check_identical_config and ctrl.get("configuration_sha256") != treat.get("configuration_sha256"):
        raise ValueError(
            f"Configuration mismatch on trajectory {tid}: "
            f"{ctrl.get('configuration_sha256')} != {treat.get('configuration_sha256')}"
        )
