"""Gate G2: the coset oracle against Sachin's independent exact model (avid_model.dp_joint)."""
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "verification" / "sachin" / "roadmap" / "scripts"))
try:
    import sachin_avid_model as sm
except ImportError:
    from tests.unit import sachin_avid_model as sm
import simulation.reference.noise_model.coset_oracle as co  # noqa: E402


def _m(ps, pp, pb):
    return 0.5 * (1 - (1 - 2 * ps) * (1 - 2 * pp) / (1 - 2 * pb))


def theta(name):
    t = np.full(21, 0.004)
    t[:9] = 0.012
    if name == "correlated_noise":
        t[4] = 0.055; t[12] = 0.075
    elif name == "alias_single_hot_matched":
        t[4] = 0.055; t[3] = _m(0.012, 0.075, 0.004)
    elif name == "heldout_multi_pair_12_67":
        t[1] = t[2] = 0.042; t[6] = t[7] = 0.045; t[10] = 0.078; t[13] = 0.082
    elif name == "heldout_alias_single_08":
        t[1] = t[2] = 0.042; t[6] = t[7] = 0.045
        t[0] = _m(0.012, 0.078, 0.004); t[8] = _m(0.012, 0.082, 0.004)
    return t


FLOORS = {"correlated_noise": 4.05, "alias_single_hot_matched": 3.25,
          "heldout_multi_pair_12_67": 5.17, "heldout_alias_single_08": 4.53}


def test_mechanism_order_matches_sachins_model():
    rows = co.mechanism_table("X")
    assert [r["syndrome"] for r in rows] == [int(s) for s in sm.SIG]
    assert [r["logical_bit"] for r in rows] == [int(l) for l in sm.ELL]


@pytest.mark.parametrize("name", FLOORS)
def test_joint_and_floor_agree_with_sachin(name):
    t = theta(name)
    mine = np.asarray(co.oracle_report(t, "X")["joint"]).reshape(16, 2)
    his = sm.dp_joint(t)
    assert np.abs(mine - his).max() < 1e-12
    floor = 100 * np.minimum(mine[:, 0], mine[:, 1]).sum()
    assert floor == pytest.approx(FLOORS[name], abs=0.005)

@pytest.mark.parametrize("name", ["S1", "S2", "S3"])
def test_sachins_model_reproduces_my_scenarios(name):
    t = co.scenario_theta(name)
    mine = np.asarray(co.oracle_report(t, "X")["joint"]).reshape(16, 2)
    his = sm.dp_joint(np.asarray(t, dtype=float))
    print(f"{name}: mine={mine}, his={his}, diff={np.abs(mine - his)}")
    assert np.abs(mine - his).max() < 1e-12
    assert 100 * np.minimum(his[:, 0], his[:, 1]).sum() == pytest.approx(5.708, abs=0.005)


