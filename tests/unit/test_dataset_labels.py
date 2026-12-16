"""Dataset label checks (Wed 16 Dec): exact classes, valid corrections, ambiguity, truth/observed separation."""
import csv
import itertools

import numpy as np
import pytest

import simulation.reference.noise_model.coset_oracle as co
import simulation.reference.noise_model.dataset_labels as dl


@pytest.mark.parametrize("basis", ["X", "Z"])
def test_every_class_has_16_equivalent_corrections(basis):
    t = dl.tables(basis)
    assert sorted(len(v) for v in t.coset.values()) == [16] * 32
    assert sum(len(v) for v in t.coset.values()) == 512


@pytest.mark.parametrize("basis", ["X", "Z"])
def test_valid_targets_are_exactly_the_stabilizer_equivalent_corrections(basis):
    """c is correct for e  <=>  c XOR e is a stabilizer (a product of the trivially-acting checks)."""
    t = dl.tables(basis)
    other = t.eng.code.hz if basis == "X" else t.eng.code.hx
    rows = [int(sum(int(b) << q for q, b in enumerate(r))) for r in np.asarray(other)]
    stab = {0}
    for k in range(1, len(rows) + 1):
        for combo in itertools.combinations(rows, k):
            v = 0
            for r in combo:
                v ^= r
            stab.add(v)
    for e in range(512):
        same_class = {c for c in range(512) if t.syn[c] == t.syn[e] and t.log[c] == t.log[e]}
        by_stabilizer = {e ^ g for g in stab}
        assert same_class == by_stabilizer


def test_logical_class_is_parity_on_qubits_0_3_6():
    t = dl.tables("X")
    for e in range(512):
        assert t.log[e] == ((e >> 0) ^ (e >> 3) ^ (e >> 6)) & 1


@pytest.mark.parametrize("name", ["S1", "S2", "S3", "R0", "R1", "R3"])
def test_label_table_is_a_probability_table_and_matches_brute_force(name):
    th = co.scenario_theta(name)
    tab = dl.label_table(th)
    J = co.brute_force_joint(th, "X")
    for r in tab:
        s = r["syndrome"]
        assert r["p_s"] == pytest.approx(J[s].sum(), abs=1e-12)
        assert r["p_l0"] + r["p_l1"] == pytest.approx(1.0, abs=1e-12)
        assert r["p_l1"] == pytest.approx(J[s, 1] / J[s].sum(), abs=1e-12)
        assert r["reference_correction"]["0"] in r["equivalent_corrections"]["0"]
    assert 100 * sum(r["irreducible_error"] for r in tab) == pytest.approx(co.oracle_report(th)["ler_oracle"] * 100, abs=1e-9)


def test_reference_correction_is_minimum_weight_in_its_class():
    t = dl.tables("X")
    for (s, l), members in t.coset.items():
        ref = t.reference[(s, l)]
        assert t.weight[ref] == min(t.weight[e] for e in members)
        assert t.syn[ref] == s and t.log[ref] == l


def test_structural_aliases_and_wider_probabilistic_ambiguity():
    tab = {r["syndrome_hex"]: r for r in dl.label_table(co.scenario_theta("S2"))}
    assert sorted(k for k, r in tab.items() if r["structurally_aliased"]) == ["0x1", "0x2", "0x4", "0x8"]
    assert tab["0x4"]["p_l0"] == pytest.approx(0.8243, abs=1e-3)
    assert tab["0x4"]["map_class"] == 0
    assert tab["0x0"]["ambiguity"] == "confident"


def test_opposite_worlds_share_syndrome_but_not_label_at_0x4():
    a = {r["syndrome"]: r for r in dl.label_table(co.scenario_theta("S2"))}
    b = {r["syndrome"]: r for r in dl.label_table(co.scenario_theta("S3"))}
    assert a[4]["p_s"] == pytest.approx(b[4]["p_s"], abs=1e-12)
    assert (a[4]["map_class"], b[4]["map_class"]) == (0, 1)


def test_sampled_records_follow_the_oracle_joint_distribution():
    th = co.scenario_theta("S2")
    n = 400_000
    pat = dl.sample_errors(th, n, np.random.default_rng(6001))
    t = dl.tables("X")
    cnt = np.bincount(2 * t.syn[pat] + t.log[pat], minlength=32).reshape(16, 2)
    P = np.asarray(co.oracle_report(th)["joint"]).reshape(16, 2)
    z = np.abs(cnt - n * P) / np.sqrt(n * P * (1 - P))
    assert z.max() < 4.5


def test_written_dataset_separates_observed_from_truth(tmp_path):
    meta = dl.write_dataset(tmp_path, "S2", 2000, 6002)
    obs = list(csv.DictReader(open(tmp_path / "observed.csv")))
    tru = list(csv.DictReader(open(tmp_path / "labels_truth.csv")))
    assert set(obs[0]) == {"record_id", "trajectory_id", "scenario", "basis", "seed", "syndrome"}
    banned = ("logical", "label", "error", "p_l", "map", "correction", "class")
    assert not [c for c in obs[0] if any(b in c for b in banned)]
    assert [r["record_id"] for r in obs] == [r["record_id"] for r in tru]
    for o, r in zip(obs, tru):                     # every stored label is consistent with its error pattern
        real = dl.realized_label(int(r["error_pattern"]))
        assert real["syndrome"] == int(o["syndrome"]) and real["logical_class"] == int(r["logical_class"])
        assert dl.tables("X").syn[int(r["reference_correction"])] == int(o["syndrome"])
    assert meta["bayes_floor_percent"] == pytest.approx(5.708, abs=0.005)
