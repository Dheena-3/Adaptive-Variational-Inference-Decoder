"""Matched Paired-Trial Indexing & Stimulus Verification (`paired_trials.py`)."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Tuple

from common.stimulus_integrity import verify_pair_stimulus_match


def align_paired_trial_records(
    records: Iterable[Dict[str, Any]],
    *,
    experiment_id: str,
    control_arm: str,
    treatment_arm: str,
    check_identical_checkpoint: bool = True,
    check_identical_config: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Index control and treatment records by `trajectory_id` and validate strict matching."""
    ctrl_by_traj: Dict[str, Dict[str, Any]] = {}
    treat_by_traj: Dict[str, Dict[str, Any]] = {}

    for rec in records:
        if rec.get("experiment_id") != experiment_id:
            continue
        arm = rec.get("arm")
        tid = rec.get("trajectory_id") or rec.get("trial_id")
        if not tid:
            raise ValueError(f"Record missing trajectory_id/trial_id in {experiment_id}: {rec}")
        if arm == control_arm:
            if tid in ctrl_by_traj:
                raise ValueError(f"Duplicate trajectory '{tid}' in control arm '{control_arm}' ({experiment_id})")
            ctrl_by_traj[tid] = rec
        elif arm == treatment_arm:
            if tid in treat_by_traj:
                raise ValueError(f"Duplicate trajectory '{tid}' in treatment arm '{treatment_arm}' ({experiment_id})")
            treat_by_traj[tid] = rec

    if not ctrl_by_traj or not treat_by_traj:
        raise ValueError(
            f"Missing arm records for {experiment_id} ({control_arm} count={len(ctrl_by_traj)}, "
            f"{treatment_arm} count={len(treat_by_traj)})"
        )

    c_keys = set(ctrl_by_traj.keys())
    t_keys = set(treat_by_traj.keys())
    if c_keys != t_keys:
        raise ValueError(
            f"Unmatched trajectories in {experiment_id} ({control_arm} vs {treatment_arm}): "
            f"only_control={sorted(c_keys - t_keys)}, only_treatment={sorted(t_keys - c_keys)}"
        )

    ordered_ids = sorted(c_keys)
    aligned_ctrl: List[Dict[str, Any]] = []
    aligned_treat: List[Dict[str, Any]] = []
    for tid in ordered_ids:
        c_rec = ctrl_by_traj[tid]
        t_rec = treat_by_traj[tid]
        verify_pair_stimulus_match(
            c_rec,
            t_rec,
            check_identical_checkpoint=check_identical_checkpoint,
            check_identical_config=check_identical_config,
        )
        aligned_ctrl.append(c_rec)
        aligned_treat.append(t_rec)

    report = {
        "experiment_id": experiment_id,
        "control_arm": control_arm,
        "treatment_arm": treatment_arm,
        "independent_units": len(ordered_ids),
        "matched_units": len(ordered_ids),
        "trajectory_ids": ordered_ids,
        "stimulus_match_verified": True,
    }
    return aligned_ctrl, aligned_treat, report
