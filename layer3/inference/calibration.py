"""Bridge 4: Auditable Uncertainty Calibration -> Weight Projection Interface (`calibration.py`).

Reconciles the calibration contract (`CalibrationRecord`) directly with Layer 3's
`LogitLaplacePosteriorHead`, `analyze_jacobian_svd`, `evaluate_uncertainty_calibration`,
and Layer 2/5 Q7.8 weight projection (`project_q78_weights_d3`) without creating a duplicate
estimator stack.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np

from layer3.forward_model.parameter_transition_model import logit_to_prob, prob_to_logit
from layer3.identifiability.svd_analysis import analyze_jacobian_svd
from layer3.inference.posterior_estimator import SequentialPosteriorEstimator, _hist_from_syndromes
from layer3.inference.labeled_fit import fit_rule_a
from layer3.inference.posterior_head import LogitLaplacePosteriorHead
from layer3.interfaces.posterior_packet import PosteriorPacket
from training.environments.decoder_in_loop import project_q78_weights_d3

CALIBRATION_MODEL_VERSION = "avid-laplace-cal-v2.0"


@dataclass(frozen=True)
class CalibrationRecord:
    calibration_id: str
    source_trial_ids: Tuple[str, ...]
    shot_count: int
    elapsed_time: float
    posterior_mean_21: Tuple[float, ...]
    posterior_var_21: Tuple[float, ...]
    uncertainty: Dict[str, Any]
    model_version: str
    input_hash: str
    status: str  # "success" | "rejected" | "incomplete" | "failed"
    epoch_created: int = 0
    reason: str = ""
    # Logical calibration shots. None / 0 means the record is syndrome-only.
    counts_sl: Optional[Tuple[Tuple[int, int], ...]] = None  # [syndrome][logical bit], 16 x 2
    n_labeled: int = 0
    label_source: str = "none"  # "none" | "simulated" | "measured"
    label_flip_prob: Optional[float] = None
    label_seed: Optional[int] = None
    logical_convention: str = "parity_q0_q3_q6"

    def labels_ok(self) -> bool:
        if self.counts_sl is None:
            return self.n_labeled == 0 and self.label_source == "none"
        c = np.asarray(self.counts_sl)
        return bool(
            c.shape == (16, 2)
            and np.issubdtype(c.dtype, np.integer)
            and np.all(c >= 0)
            and int(c.sum()) == self.n_labeled
            and self.label_source in ("simulated", "measured")
        )

    def is_valid_for_projection(
        self,
        current_epoch: Optional[int] = None,
        max_staleness_epochs: int = 16,
    ) -> Tuple[bool, str]:
        if self.status != "success":
            return False, f"status_not_success:{self.status}"
        if self.shot_count <= 0:
            return False, "zero_shots"
        if not self.labels_ok():
            return False, "label_counts_invalid"
        mean_arr = np.asarray(self.posterior_mean_21, dtype=np.float64)
        var_arr = np.asarray(self.posterior_var_21, dtype=np.float64)
        if mean_arr.shape != (21,) or var_arr.shape != (21,):
            return False, "shape_mismatch"
        if not (np.all(np.isfinite(mean_arr)) and np.all(np.isfinite(var_arr))):
            return False, "non_finite"
        if np.any(mean_arr < 0.0) or np.any(mean_arr > 0.495) or np.any(var_arr < 0.0):
            return False, "physical_bounds_violated"
        if current_epoch is not None and (int(current_epoch) - int(self.epoch_created)) > int(max_staleness_epochs):
            return False, "stale_calibration"
        return True, "ok"

    def to_contract_dict(self) -> Dict[str, Any]:
        return {
            "calibration_id": self.calibration_id,
            "source_trial_ids": list(self.source_trial_ids),
            "shot_count": int(self.shot_count),
            "elapsed_time": float(self.elapsed_time),
            "posterior": {
                "mean_21": list(self.posterior_mean_21),
                "var_21": list(self.posterior_var_21),
            },
            "uncertainty": dict(self.uncertainty),
            "model_version": self.model_version,
            "input_hash": self.input_hash,
            "status": self.status,
            "epoch_created": int(self.epoch_created),
            "reason": self.reason,
            "labels": {
                "counts_sl": None if self.counts_sl is None else [list(r) for r in self.counts_sl],
                "n_labeled": int(self.n_labeled),
                "label_source": self.label_source,
                "label_flip_prob": self.label_flip_prob,
                "label_seed": self.label_seed,
                "logical_convention": self.logical_convention,
            },
        }


class CalibrationEngine:
    """Layer 3 calibration module converting calibration shots into a `CalibrationRecord`."""

    def __init__(
        self,
        readout_flip_prob: float = 0.002,
        forbidden_train_trial_ids: Optional[Iterable[str]] = None,
        forbidden_eval_trial_ids: Optional[Iterable[str]] = None,
        base_prior_mean_21: Optional[np.ndarray] = None,
    ) -> None:
        self.head = LogitLaplacePosteriorHead(max_iters=8, readout_flip_prob=float(readout_flip_prob))
        self.forbidden_train_trial_ids = set(forbidden_train_trial_ids or ())
        self.forbidden_eval_trial_ids = set(forbidden_eval_trial_ids or ())
        if base_prior_mean_21 is not None:
            self.base_prior = np.asarray(base_prior_mean_21, dtype=np.float64).copy()
        else:
            p0 = np.full(21, 0.004, dtype=np.float64)
            p0[:9] = 0.012
            self.base_prior = p0

    def calibrate(
        self,
        syndromes_x: np.ndarray,
        syndromes_z: np.ndarray,
        source_trial_ids: Sequence[str],
        shot_budget: int = 256,
        enabled: bool = True,
        timeout_ms: float = 1000.0,
        epoch_id: int = 0,
        forced_elapsed_ms: Optional[float] = None,
        counts_sl: Optional[np.ndarray] = None,
        label_source: str = "simulated",
        label_flip_prob: Optional[float] = None,
        label_seed: Optional[int] = None,
    ) -> CalibrationRecord:
        """Syndromes only (default), or with labeled counts n(s, l) from calibration shots.

        With `counts_sl` (shape 16 x 2, non-negative integers) the estimate is Rule A: one likelihood over the labeled
        counts and the unlabeled syndrome window `syndromes_x[:shot_budget]`. Labels reach the estimator only here.
        """
        t0 = time.perf_counter()
        trial_tuple = tuple(str(t) for t in source_trial_ids)
        cal_id = f"cal_{epoch_id}_{shot_budget}_{int(hashlib.sha256(repr(trial_tuple).encode()).hexdigest(), 16) % 100000:05d}"

        # Enforce train/calibration/heldout split isolation
        if any(t in self.forbidden_train_trial_ids for t in trial_tuple):
            return CalibrationRecord(
                calibration_id=cal_id,
                source_trial_ids=trial_tuple,
                shot_count=0,
                elapsed_time=time.perf_counter() - t0,
                posterior_mean_21=tuple(float(v) for v in self.base_prior),
                posterior_var_21=tuple(1.0e-4 for _ in range(21)),
                uncertainty={"std_21": [1.0e-2] * 21, "observable_cv_mean": 0.0, "null_cv_mean": 0.0},
                model_version=CALIBRATION_MODEL_VERSION,
                input_hash="isolation_violation",
                status="rejected",
                epoch_created=int(epoch_id),
                reason="train_trial_leakage_blocked",
            )
        if any(t in self.forbidden_eval_trial_ids for t in trial_tuple):
            return CalibrationRecord(
                calibration_id=cal_id,
                source_trial_ids=trial_tuple,
                shot_count=0,
                elapsed_time=time.perf_counter() - t0,
                posterior_mean_21=tuple(float(v) for v in self.base_prior),
                posterior_var_21=tuple(1.0e-4 for _ in range(21)),
                uncertainty={"std_21": [1.0e-2] * 21, "observable_cv_mean": 0.0, "null_cv_mean": 0.0},
                model_version=CALIBRATION_MODEL_VERSION,
                input_hash="isolation_violation",
                status="rejected",
                epoch_created=int(epoch_id),
                reason="heldout_trial_leakage_blocked",
            )

        sx = np.asarray(syndromes_x, dtype=np.uint8)
        sz = np.asarray(syndromes_z, dtype=np.uint8)
        n_avail = min(len(sx), len(sz))
        used_shots = min(max(0, int(shot_budget)), n_avail) if enabled else 0

        if not enabled or used_shots <= 0:
            raw_hash = hashlib.sha256(b"uncalibrated").hexdigest()
            return CalibrationRecord(
                calibration_id=cal_id,
                source_trial_ids=trial_tuple,
                shot_count=0,
                elapsed_time=time.perf_counter() - t0,
                posterior_mean_21=tuple(float(v) for v in self.base_prior),
                posterior_var_21=tuple(2.0e-4 for _ in range(21)),
                uncertainty={"std_21": [float(np.sqrt(2.0e-4))] * 21, "observable_cv_mean": 0.5, "null_cv_mean": 1.0, "calibrated": False},
                model_version=CALIBRATION_MODEL_VERSION,
                input_hash=raw_hash,
                status="incomplete",
                epoch_created=int(epoch_id),
                reason="calibration_disabled_or_zero_shots",
            )

        sx_sub = sx[:used_shots]
        sz_sub = sz[:used_shots]
        input_hash = hashlib.sha256(sx_sub.tobytes() + sz_sub.tobytes()).hexdigest()
        labeled = counts_sl is not None
        if labeled:
            c_sl = np.asarray(counts_sl)
            if not (c_sl.shape == (16, 2) and np.issubdtype(c_sl.dtype, np.integer) and np.all(c_sl >= 0)
                    and label_source in ("simulated", "measured")):
                return CalibrationRecord(
                    calibration_id=cal_id, source_trial_ids=trial_tuple, shot_count=used_shots,
                    elapsed_time=time.perf_counter() - t0, posterior_mean_21=tuple(float(v) for v in self.base_prior),
                    posterior_var_21=tuple(2.0e-4 for _ in range(21)),
                    uncertainty={"std_21": [float(np.sqrt(2.0e-4))] * 21}, model_version=CALIBRATION_MODEL_VERSION,
                    input_hash=input_hash, status="failed", epoch_created=int(epoch_id),
                    reason="label_counts_invalid",
                )
            input_hash = hashlib.sha256(input_hash.encode() + c_sl.astype(np.int64).tobytes()).hexdigest()

        try:
            if labeled:
                hist, n_valid = _hist_from_syndromes(sx_sub)
                fit = fit_rule_a(c_sl, hist * n_valid)
                mean_21 = np.clip(fit["theta"], 1.0e-5, 0.49)
                var_21 = np.maximum(fit["var_prob"], 1.0e-9)
            else:
                seq_est = SequentialPosteriorEstimator(
                    temporal_beta=0.55,
                    readout_flip_prob=float(self.head.readout_flip_prob),
                )
                seq_est._prev_mean_logit = prob_to_logit(self.base_prior)
                seq_est._prev_var_logit = np.full(21, 1.5, dtype=np.float64)
                seq_est._prev_mean_prob = self.base_prior.copy()

                step_sz = 64
                last_pkt = None
                for start_i in range(0, used_shots, step_sz):
                    end_i = min(used_shots, start_i + step_sz)
                    last_pkt = seq_est.step_from_syndrome_windows(sx_sub[start_i:end_i], sz_sub[start_i:end_i])

                assert last_pkt is not None
                mean_21 = np.clip(np.asarray(last_pkt.posterior_mean_21, dtype=np.float64), 1.0e-5, 0.49)
                var_21 = np.maximum(np.asarray(last_pkt.posterior_var_21, dtype=np.float64), 1.0e-9)

            svd_info = analyze_jacobian_svd(mean_21, basis_checks="X")
            leverage = np.asarray(svd_info["parameter_observability_leverage"], dtype=np.float64)
            std_21 = np.sqrt(var_21)
            cv_21 = std_21 / np.maximum(mean_21, 1.0e-5)
            obs_mask = leverage >= 0.45
            null_mask = leverage < 0.25

            elapsed = (
                float(forced_elapsed_ms) / 1000.0
                if forced_elapsed_ms is not None
                else (time.perf_counter() - t0)
            )
            if (elapsed * 1000.0) > float(timeout_ms):
                return CalibrationRecord(
                    calibration_id=cal_id,
                    source_trial_ids=trial_tuple,
                    shot_count=used_shots,
                    elapsed_time=elapsed,
                    posterior_mean_21=tuple(float(v) for v in self.base_prior),
                    posterior_var_21=tuple(2.0e-4 for _ in range(21)),
                    uncertainty={"std_21": [float(np.sqrt(2.0e-4))] * 21, "timeout_exceeded": True},
                    model_version=CALIBRATION_MODEL_VERSION,
                    input_hash=input_hash,
                    status="failed",
                    epoch_created=int(epoch_id),
                    reason="calibration_timeout",
                )

            if not (np.all(np.isfinite(mean_21)) and np.all(np.isfinite(var_21))):
                raise ValueError("Non-finite calibration posterior")

            unc = {
                "std_21": [float(x) for x in std_21],
                "observable_cv_mean": float(np.mean(cv_21[obs_mask])) if np.any(obs_mask) else float(np.mean(cv_21)),
                "null_cv_mean": float(np.mean(cv_21[null_mask])) if np.any(null_mask) else float(np.mean(cv_21)),
                "jacobian_rank": int(svd_info["rank"]),
                "calibrated": True,
                "labeled": bool(labeled),
            }
            return CalibrationRecord(
                calibration_id=cal_id,
                source_trial_ids=trial_tuple,
                shot_count=int(used_shots),
                elapsed_time=float(elapsed),
                posterior_mean_21=tuple(float(v) for v in mean_21),
                posterior_var_21=tuple(float(v) for v in var_21),
                uncertainty=unc,
                model_version=CALIBRATION_MODEL_VERSION,
                input_hash=input_hash,
                status="success",
                epoch_created=int(epoch_id),
                reason="ok",
                counts_sl=tuple(tuple(int(v) for v in r) for r in c_sl) if labeled else None,
                n_labeled=int(c_sl.sum()) if labeled else 0,
                label_source=label_source if labeled else "none",
                label_flip_prob=label_flip_prob if labeled else None,
                label_seed=label_seed if labeled else None,
            )
        except Exception as exc:
            return CalibrationRecord(
                calibration_id=cal_id,
                source_trial_ids=trial_tuple,
                shot_count=used_shots,
                elapsed_time=time.perf_counter() - t0,
                posterior_mean_21=tuple(float(v) for v in self.base_prior),
                posterior_var_21=tuple(2.0e-4 for _ in range(21)),
                uncertainty={"std_21": [float(np.sqrt(2.0e-4))] * 21, "error": str(exc)},
                model_version=CALIBRATION_MODEL_VERSION,
                input_hash=input_hash,
                status="failed",
                epoch_created=int(epoch_id),
                reason=str(exc),
            )


def project_calibrated_candidate_weights(
    calibration_record: CalibrationRecord,
    pair_weight_scale: float = 1.15,
    qubit_gains: Optional[np.ndarray] = None,
    fallback_weights_q78: Optional[np.ndarray] = None,
    current_epoch: Optional[int] = None,
    max_staleness_epochs: int = 16,
) -> Dict[str, Any]:
    """Consume an auditable `CalibrationRecord` via existing `project_q78_weights_d3`."""
    default_bank = (
        np.asarray(fallback_weights_q78, dtype=np.int16).copy()
        if fallback_weights_q78 is not None
        else np.full(9, 1128, dtype=np.int16)  # ~llr(0.012) in Q7.8
    )
    ok, reason = calibration_record.is_valid_for_projection(
        current_epoch=current_epoch,
        max_staleness_epochs=max_staleness_epochs,
    )
    if not ok:
        return {
            "accepted": False,
            "reason": reason,
            "calibration_id": calibration_record.calibration_id,
            "input_hash": calibration_record.input_hash,
            "weights_q78": default_bank,
            "posterior_used": False,
        }

    theta_21 = np.asarray(calibration_record.posterior_mean_21, dtype=np.float64)
    gains = np.ones(9, dtype=np.float64) if qubit_gains is None else np.asarray(qubit_gains, dtype=np.float64)
    q78 = project_q78_weights_d3(
        theta_21[:9],
        theta_21[9:],
        pair_weight_scale=float(pair_weight_scale),
        qubit_gains=gains,
    )
    q78 = np.clip(q78, 0x0040, 0x2000).astype(np.int16)
    return {
        "accepted": True,
        "reason": "ok",
        "calibration_id": calibration_record.calibration_id,
        "input_hash": calibration_record.input_hash,
        "shot_count": calibration_record.shot_count,
        "weights_q78": q78,
        "posterior_used": True,
    }
