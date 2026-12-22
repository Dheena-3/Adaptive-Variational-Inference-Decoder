"""Layer 3 calibrate(counts_sl=...) is the same Rule A estimator the harness validated."""
import numpy as np
import pytest

try:
    import test_label_budget as TLB
except ImportError:
    from tests.unit import test_label_budget as TLB
from layer3.inference.calibration import CalibrationEngine, project_calibrated_candidate_weights
from layer3.inference.labeled_fit import fit_rule_a

TH = TLB.theta_burst(TLB.BURSTS["Z4Z5 burst"])
THS = TLB.theta_burst(TLB.BURSTS["Z3 burst"])


def _case(theta, n, rep=0):
    lab = TLB.draw_labeled(theta, n, np.random.default_rng([6111, 1, n, rep]))
    win = TLB.draw_window(theta, 4096, np.random.default_rng([6222, 1, rep]))
    return lab, win


def _syndromes(win):
    return np.repeat(np.arange(16), win.astype(int)).astype(np.uint8)


@pytest.mark.parametrize("theta,n", [(TH, 64), (TH, 512), (THS, 256)])
def test_calibrate_weights_equal_the_harness_rule_a(theta, n):
    lab, win = _case(theta, n)
    rec = CalibrationEngine().calibrate(_syndromes(win), _syndromes(win), ["cal-1"], shot_budget=4096,
                                        timeout_ms=1e9, counts_sl=lab.astype(int))
    assert rec.status == "success" and rec.is_valid_for_projection() == (True, "ok")
    mine = TLB.llrs(np.array(rec.posterior_mean_21))
    assert np.array_equal(mine, TLB.fit_hybrid(lab, win))      # exact, int16 weights


def test_labels_move_the_estimate_the_right_way():
    """Z3-heavy labels favour the single fault; Z4Z5-heavy labels favour the pair, same window shape."""
    s_lab, s_win = _case(THS, 512)
    p_lab, p_win = _case(TH, 512)
    ts = fit_rule_a(s_lab, s_win, with_laplace=False)["theta"]
    tp = fit_rule_a(p_lab, p_win, with_laplace=False)["theta"]
    z3, z45 = TLB.BURSTS["Z3 burst"], TLB.BURSTS["Z4Z5 burst"]
    assert ts[z3] > ts[z45] and tp[z45] > tp[z3]


def test_record_carries_labels_and_a_wider_variance_on_unseen_directions():
    lab, win = _case(TH, 256)
    rec = CalibrationEngine().calibrate(_syndromes(win), _syndromes(win), ["cal-2"], shot_budget=4096,
                                        timeout_ms=1e9, counts_sl=lab.astype(int), label_seed=6000)
    d = rec.to_contract_dict()
    assert d["labels"]["n_labeled"] == 256 and d["labels"]["label_source"] == "simulated"
    assert d["labels"]["label_seed"] == 6000 and sum(map(sum, d["labels"]["counts_sl"])) == 256
    var = np.array(rec.posterior_var_21)
    assert np.all(np.isfinite(var)) and var.max() / var.min() > 10
    out = project_calibrated_candidate_weights(rec)
    assert out["accepted"] and out["weights_q78"].shape == (9,)


def test_syndrome_only_path_is_unchanged_and_bad_labels_are_refused():
    lab, win = _case(TH, 64)
    eng = CalibrationEngine()
    plain = eng.calibrate(_syndromes(win)[:256], _syndromes(win)[:256], ["c"], shot_budget=256, timeout_ms=1e9)
    assert plain.status == "success" and plain.n_labeled == 0 and plain.label_source == "none"
    bad = eng.calibrate(_syndromes(win), _syndromes(win), ["c"], shot_budget=4096, counts_sl=lab * 0.5)
    assert bad.status == "failed" and bad.reason == "label_counts_invalid"
    assert eng.calibrate(_syndromes(win), _syndromes(win), ["c"], shot_budget=4096,
                         counts_sl=np.zeros((16, 3), int)).reason == "label_counts_invalid"
