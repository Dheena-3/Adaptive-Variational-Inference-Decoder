"""CalibrationRecord logical-label fields: format and validation only (the estimator does not use them yet)."""
import dataclasses

import numpy as np

from layer3.inference.calibration import CalibrationRecord


def _record(**kw):
    base = dict(calibration_id="c", source_trial_ids=("t",), shot_count=64, elapsed_time=0.0,
                posterior_mean_21=(0.01,) * 21, posterior_var_21=(1e-4,) * 21, uncertainty={},
                model_version="v", input_hash="h", status="success")
    return CalibrationRecord(**{**base, **kw})


def _counts(n):
    c = np.zeros((16, 2), dtype=int)
    c[4, 0] = n
    return tuple(tuple(int(v) for v in row) for row in c)


def test_syndrome_only_record_is_still_valid():
    assert _record().is_valid_for_projection() == (True, "ok")


def test_labeled_record_is_valid_and_exported():
    r = _record(counts_sl=_counts(8), n_labeled=8, label_source="simulated", label_seed=6000)
    assert r.is_valid_for_projection() == (True, "ok")
    assert r.to_contract_dict()["labels"]["n_labeled"] == 8


def test_inconsistent_labels_are_rejected():
    good = _record(counts_sl=_counts(8), n_labeled=8, label_source="simulated")
    for bad in (dict(n_labeled=9), dict(label_source="none"), dict(counts_sl=None)):
        r = dataclasses.replace(good, **bad)
        assert r.is_valid_for_projection() == (False, "label_counts_invalid")
