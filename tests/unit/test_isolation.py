"""Data-isolation tests (6 Dec): oracle truth and labels stay out of normal inference."""
import ast
import inspect
import pathlib

import numpy as np
import pytest

from simulation.reference.noise_model.logical_aware_estimator import (
    LabeledShotAccumulator,
    logical_bit_from_readout,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
SKIP_DIRS = {".git", "__pycache__", "node_modules", "build", "obj_dir", "venv", ".venv"}
ALLOWED_TOP = {"tests", "scripts"}          # places that may import the oracle
# Truth-side dataset tooling: it needs the oracle by design, and the test below checks that nothing on the
# decoder / estimator / Layer 3 path imports it.
TRUTH_SIDE_FILES = {"simulation/reference/noise_model/dataset_labels.py"}


def _imports_oracle(tree, name="coset_oracle"):
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            if any(name in a.name for a in n.names):
                return True
        elif isinstance(n, ast.ImportFrom):
            if name in (n.module or "") or any(a.name == name for a in n.names):
                return True
    return False


def test_oracle_is_imported_only_by_tests_and_scripts():
    offenders = []
    for p in ROOT.rglob("*.py"):
        rel = p.relative_to(ROOT)
        if set(rel.parts) & SKIP_DIRS or rel.parts[0] in ALLOWED_TOP:
            continue
        if p.name == "coset_oracle.py" or rel.as_posix() in TRUTH_SIDE_FILES:
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        if _imports_oracle(tree):
            offenders.append(str(rel))
    assert offenders == [], f"oracle imported by non-test code: {offenders}"


def test_unlabeled_shots_never_change_labeled_counts():
    acc = LabeledShotAccumulator()
    for s in range(16):
        acc.add_shot(s)
    acc.add_batch(np.arange(16))
    assert acc.counts_sl.sum() == 0 and acc.n_labeled == 0
    assert acc.counts_s.sum() == 32


def test_a_label_enters_only_through_an_explicit_logical_bit():
    acc = LabeledShotAccumulator()
    acc.add_shot(3, 1)
    assert acc.counts_sl[3, 1] == 1 and acc.counts_s.sum() == 0
    assert acc.marginal_histogram()[3] == 1


def test_readout_label_is_the_parity_and_is_counted():
    acc = LabeledShotAccumulator(logical_support=np.array([1, 1, 1, 0, 0, 0, 0, 0, 0]))
    r = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0])
    assert logical_bit_from_readout(r, acc.logical_support) == 0
    assert acc.add_readout_shot(5, r) == 0
    assert acc.add_readout_shot(5, r, prepared_logical=1) == 1
    assert acc.counts_sl[5, 0] == 1 and acc.counts_sl[5, 1] == 1


def test_readout_label_needs_a_logical_support_and_matching_shape():
    with pytest.raises(ValueError):
        LabeledShotAccumulator().add_readout_shot(0, np.zeros(9))
    with pytest.raises(ValueError):
        logical_bit_from_readout(np.zeros(9), np.zeros(8))


def test_accumulator_code_names_no_truth_side_object():
    forbidden = {"theta", "joint", "truth", "rng", "seed", "oracle", "err_dist", "ler", "rtl"}
    for name, member in vars(LabeledShotAccumulator).items():
        fn = member.fget if isinstance(member, property) else member
        if not inspect.isfunction(fn):
            continue
        names, stack = set(), [fn.__code__]
        while stack:
            c = stack.pop()
            names |= set(c.co_names) | set(c.co_varnames) | set(c.co_freevars)
            stack += [k for k in c.co_consts if hasattr(k, "co_names")]
        assert not (names & forbidden), f"{name} uses {names & forbidden}"

import dataclasses
from layer3.interfaces.posterior_packet import PosteriorPacket

BANNED_SUBSTRINGS = ("logical", "label", "truth", "oracle", "true_", "ground")

def test_posterior_packet_has_no_truth_or_label_field():
    names = [f.name for f in dataclasses.fields(PosteriorPacket)]
    bad = [n for n in names if any(b in n.lower() for b in BANNED_SUBSTRINGS)]
    assert bad == [], f"packet fields that look like truth/labels: {bad}"

def test_truth_side_label_module_is_imported_only_by_tests_and_scripts():
    offenders = []
    for p in ROOT.rglob("*.py"):
        rel = p.relative_to(ROOT)
        if set(rel.parts) & SKIP_DIRS or rel.parts[0] in ALLOWED_TOP or p.name == "dataset_labels.py":
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        if _imports_oracle(tree, "dataset_labels"):
            offenders.append(str(rel))
    assert offenders == [], f"truth-side label module imported by non-test code: {offenders}"
