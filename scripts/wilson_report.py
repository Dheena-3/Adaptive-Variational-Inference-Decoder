#!/usr/bin/env python3
"""L9: Wilson 95% intervals for every wrong-alias fraction, from the committed CSVs (no RTL needed).

    python3 scripts/wilson_report.py [--art tests/unit/artifacts] [--out results/wilson_intervals.md]

Reads label_budget_*.csv, heldout_aliases.csv and label_budget_strength.csv (whichever exist; each needs the columns
burst, N, repeats, frac_wrong_alias).  The count of wrong repeats is round(frac * repeats).  Also reports, for the
pre-registered G3 limit (<= 10% wrong at N = 512), whether the Wilson UPPER bound also stays below 10%, 15% or 20%.
"""
import argparse
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--art", default=str(ROOT / "tests/unit/artifacts"))
ap.add_argument("--out", default=str(ROOT / "results/wilson_intervals.md"))
ap.add_argument("--nstar", type=int, default=512)
a = ap.parse_args()


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


lines = ["# Wilson 95% intervals for the wrong-alias fraction", ""]
for path in sorted(Path(a.art).glob("label_budget_*.csv")) + sorted(Path(a.art).glob("heldout_aliases.csv")):
    if path.name.endswith(("_cost.csv",)) or "cost_assumed" in path.name:
        continue
    rows = list(csv.DictReader(open(path, newline="")))
    if not rows or not {"burst", "N", "repeats", "frac_wrong_alias"} <= set(rows[0]):
        print(f"skip {path.name}: columns not recognised"); continue
    extra = "p" if "p" in rows[0] else None
    lines += [f"## {path.name}", "", "| burst | " + ("p | " if extra else "") + "N | repeats | wrong | k/n | Wilson 95% | upper <= 10%? |",
              "|---|" + ("---|" if extra else "") + "---|---|---|---|---|---|"]
    for r in rows:
        n = int(float(r["repeats"])); k = round(float(r["frac_wrong_alias"]) * n); lo, hi = wilson(k, n)
        lines.append(f"| {r['burst']} | " + (f"{r['p']} | " if extra else "") + f"{r['N']} | {n} | {float(r['frac_wrong_alias']):.0%} | {k}/{n} | "
                     f"{100*lo:.1f}% to {100*hi:.1f}% | {'yes' if hi <= 0.10 else 'no'} |")
    if path.name == "heldout_aliases.csv":
        at = [r for r in rows if int(float(r["N"])) == a.nstar]
        lines += ["", f"At N = {a.nstar}: wrong-alias point estimate and Wilson upper bound per held-out burst:", ""]
        for r in at:
            n = int(float(r["repeats"])); k = round(float(r["frac_wrong_alias"]) * n); hi = wilson(k, n)[1]
            lines.append(f"- {r['burst']}: {k}/{n}, upper bound {100*hi:.1f}% -> "
                         f"{'<=10%' if hi <= 0.10 else '<=15%' if hi <= 0.15 else '<=20%' if hi <= 0.20 else '>20%'}")
    lines.append("")
out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True); out.write_text("\n".join(lines))
print("\n".join(lines)); print(f"\nwrote {out}")
