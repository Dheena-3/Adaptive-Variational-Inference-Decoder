#!/usr/bin/env python3
"""Figure and number audit (plan day 29: 'cross-check ... audit figures').

Run from the repo root:   python3 scripts/audit_figures.py [--with-tests] [--skip-regen]

A. Every number quoted in the manuscript tables is re-read from its source CSV (CLAIMS below).
B. The cost / time-share numbers are recomputed from the CSV with the stated assumptions.
C. The label-readout-noise table is checked against label_noise_*.csv (columns found by name).
D. The figures are regenerated from the committed CSVs into a temp folder; numbers.md must be
   identical and every PNG must match the committed one (pixel difference).
E. (--with-tests) the fast claim-backing tests are run and must pass.
Exit status 1 if anything FAILS.  SKIP means the check could not be made (not a pass).
"""
import argparse
import csv
import filecmp
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--art", default=str(ROOT / "tests/unit/artifacts"))
ap.add_argument("--fig-dir", default=str(ROOT / "figures/07_logical_oracle_calibration"))
ap.add_argument("--skip-regen", action="store_true")
ap.add_argument("--with-tests", action="store_true")
a = ap.parse_args()
ART, FIG = Path(a.art), Path(a.fig_dir)
res = {"PASS": 0, "FAIL": 0, "SKIP": 0}


def report(status, msg):
    res[status] += 1
    print(f"  [{status}] {msg}")


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------ A. label-budget claims
# (burst csv, N): (mean LER %, 95% half-width, wrong-alias fraction)   -- Section 2.3 of the manuscript
CLAIMS = {
    "Z4Z5": {0: (11.82, 0.00, 1.00), 64: (7.78, 0.55, 0.32), 128: (7.48, 0.52, 0.27),
             256: (6.65, 0.39, 0.13), 512: (6.05, 0.20, 0.03), 1024: (5.93, 0.12, 0.01)},
    "Z3":   {0: (5.99, 0.00, 0.00), 64: (6.04, 0.12, 0.01), 128: (5.99, 0.00, 0.00),
             256: (5.99, 0.00, 0.00), 512: (5.98, 0.00, 0.00), 1024: (5.99, 0.00, 0.00)},
}
REPO16 = {"Z4Z5": 6.20, "Z3": 11.79}
BAYES, ORACLE_W = 5.708, {"Z4Z5": 5.86, "Z3": 5.99}
print("A. label-budget claims vs source CSV")
rows_by = {}
for z, claims in CLAIMS.items():
    p = ART / f"label_budget_{z}.csv"
    if not p.exists():
        report("FAIL", f"{p.name} missing"); continue
    rows = {int(r["N"]): r for r in read(p)}
    rows_by[z] = rows
    for n, (m, ci, fw) in claims.items():
        r = rows.get(n)
        if r is None:
            report("FAIL", f"{z} N={n}: row missing"); continue
        ok = (abs(float(r["mean_ler"]) - m) <= 0.006 and abs(float(r["ci95"]) - ci) <= 0.006
              and abs(float(r["frac_wrong_alias"]) - fw) <= 0.0051)
        report("PASS" if ok else "FAIL", f"{z} N={n}: CSV {float(r['mean_ler']):.3f} +-{float(r['ci95']):.3f} "
                                         f"wrong {float(r['frac_wrong_alias']):.2f}  vs text {m} +-{ci} wrong {fw:.2f}")
    rep = float(next(iter(rows.values()))["repo16_mean"])
    report("PASS" if abs(rep - REPO16[z]) <= 0.006 else "FAIL", f"{z} repo 16-bin mean {rep:.3f} vs text {REPO16[z]}")
if "Z4Z5" in rows_by:
    g = float(rows_by["Z4Z5"][1024]["mean_ler"])
    report("PASS" if abs((g - BAYES) - 0.22) <= 0.006 and abs((g - ORACLE_W["Z4Z5"]) - 0.07) <= 0.006 else "FAIL",
           f"Z4Z5 N=1024 gap: {g - BAYES:.3f} to Bayes (text 0.22), {g - ORACLE_W['Z4Z5']:.3f} to oracle weights (text 0.07)")

# ------------------------------------------------------------------ B. cost recomputed
print("B. cost and time share (T_round = 1 us from Tirtha; T_extra = 1 us ASSUMED; W = 4096 rounds)")
TEXT = {64: (128, 3.0), 128: (256, 5.9), 256: (512, 11.1), 512: (1024, 20.0), 1024: (2048, 33.3)}
BOUNDS = {512: (11.1, 27.3)}                     # time share at T = 1 us and T = 3 us
for n, (cost, share) in TEXT.items():
    c = n * 2.0; s = 100 * c / (4096 + c)
    report("PASS" if abs(c - cost) < 1e-9 and abs(s - share) <= 0.05 else "FAIL",
           f"N={n}: cost {c:.0f} us, share {s:.1f}%  vs text {cost} us, {share}%")
for n, (lo, hi) in BOUNDS.items():
    s1, s3 = 100 * n / (4096 + n), 100 * 3 * n / (4096 + 3 * n)
    report("PASS" if abs(s1 - lo) <= 0.05 and abs(s3 - hi) <= 0.05 else "FAIL",
           f"N={n} bounds: {s1:.1f}% (T=1) and {s3:.1f}% (T=3)  vs text {lo}% and {hi}%")
for z in ("Z3", "Z4Z5"):                         # the overhead column in the CSV is N/(N+W), not the time share
    if z in rows_by:
        r = rows_by[z][512]
        report("PASS" if abs(float(r["overhead_pct"]) - 100 * 512 / (512 + 4096)) <= 0.01 else "FAIL",
               f"{z} CSV overhead_pct at N=512 = {float(r['overhead_pct']):.2f} (= N/(N+W) shot-count share, 11.1%)")

# ------------------------------------------------------------------ C. readout noise
print("C. label-readout-noise table vs label_noise_*.csv")
TEXT_NOISE = {  # q: (naive, aware) at N = 1024
    0.0: (6.07, 6.07), 0.01: (6.28, 6.07), 0.03: (8.08, 6.07), 0.05: (10.64, 6.27), 0.10: (11.82, 6.28)}
npaths = sorted(ART.glob("label_noise_*.csv"))
if not npaths:
    report("SKIP", "no label_noise_*.csv found")
for p in npaths:
    rows = read(p)
    cols = {c.lower(): c for c in rows[0]}
    pick = lambda who: next((cols[c] for c in cols if who in c and not any(b in c for b in ("ci", "wrong", "frac", "pm", "std", "se"))), None)
    qc = next((cols[c] for c in cols if c in ("q", "flip", "flip_prob", "label_flip")), None)
    nc = next((cols[c] for c in cols if c in ("n", "n_labels", "labeled")), None)
    nv, aw = pick("naive"), pick("aware")
    if None in (qc, nc, nv, aw):
        report("SKIP", f"{p.name}: columns not recognised {list(rows[0])}"); continue
    get = lambda q, n, col: next(float(r[col]) for r in rows if abs(float(r[qc]) - q) < 1e-9 and int(float(r[nc])) == n)
    for q, (tn, ta) in TEXT_NOISE.items():
        try:
            vn, va = get(q, 1024, nv), get(q, 1024, aw)
        except StopIteration:
            report("FAIL", f"{p.name}: no row q={q}, N=1024"); continue
        report("PASS" if abs(vn - tn) <= 0.006 and abs(va - ta) <= 0.006 else "FAIL",
               f"q={q}: naive {vn:.2f} (text {tn}), aware {va:.2f} (text {ta})")
    ctrl = [float(r[c]) for r in rows if abs(float(r[qc]) - 0.5) < 1e-9 for c in (nv, aw)]
    report("PASS" if ctrl and all(abs(v - 11.82) <= 0.01 for v in ctrl) else "FAIL",
           f"control q=0.5: all {len(ctrl)} values equal the wrong-alias LER 11.82")
    z0 = [abs(float(r[nv]) - float(r[aw])) for r in rows if abs(float(r[qc])) < 1e-12]
    report("PASS" if z0 and max(z0) < 1e-9 else "FAIL", "q=0: naive and aware fits are identical")

# ------------------------------------------------------------------ D. regenerate the figures
print("D. regenerate figures from the committed CSVs and compare")
mk = ROOT / "scripts/make_figures.py"
if a.skip_regen:
    report("SKIP", "regeneration skipped (--skip-regen)")
elif not mk.exists() or not FIG.exists():
    report("SKIP", f"{mk} or {FIG} not found")
elif "--out" not in mk.read_text():
    report("SKIP", "make_figures.py has no --out option; cannot regenerate into a temp folder")
else:
    tmp = Path(tempfile.mkdtemp(prefix="avid_fig_"))
    r = subprocess.run([sys.executable, str(mk), "--out", str(tmp)], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        report("FAIL", f"make_figures.py failed: {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else r.returncode}")
    else:
        import matplotlib.image as mpimg
        new = {p.name: p for p in tmp.iterdir() if p.is_file()}
        for p in sorted(FIG.iterdir()):
            if not p.is_file():
                continue
            q = new.get(p.name)
            if q is None:
                report("FAIL", f"{p.name}: not produced by make_figures.py"); continue
            if p.suffix == ".md":
                same = filecmp.cmp(p, q, shallow=False)
                report("PASS" if same else "FAIL", f"{p.name}: regenerated text {'identical' if same else 'DIFFERS (diff it)'}")
            elif p.suffix == ".png":
                x, y = mpimg.imread(p), mpimg.imread(q)
                if x.shape != y.shape:
                    report("FAIL", f"{p.name}: size {x.shape} vs {y.shape}"); continue
                d = np.abs(x.astype(float) - y.astype(float))
                report("PASS" if d.mean() <= 0.002 else "FAIL",
                       f"{p.name}: mean pixel diff {d.mean():.5f}, max {d.max():.3f} (limit mean 0.002)")
    shutil.rmtree(tmp, ignore_errors=True)

# ------------------------------------------------------------------ E. fast tests behind the claims
if a.with_tests:
    print("E. fast claim-backing tests")
    fast = ["tests/unit/test_coset_oracle.py", "tests/unit/test_leakage_audit.py", "tests/unit/test_bayes_gap.py",
            "tests/unit/test_osd_table_floor.py", "tests/unit/test_syndrome_ambiguity.py"]
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", *fast], cwd=ROOT, capture_output=True, text=True)
    last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr.strip()[-200:]
    report("PASS" if r.returncode == 0 else "FAIL", f"pytest {' '.join(Path(f).name for f in fast)} -> {last}")

print(f"\nAUDIT: {res['PASS']} pass, {res['FAIL']} fail, {res['SKIP']} skipped")
sys.exit(1 if res["FAIL"] else 0)
