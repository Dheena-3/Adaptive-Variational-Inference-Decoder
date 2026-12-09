"""Shared machinery for the five pipeline tests: result schema, statistics, verdicts and the CLI.

Result record (one JSON object per line of results.jsonl); a pipeline produces one record per run:
  required: test, scenario, mode, seed, rounds, window, decoded_rounds, avid_failures, static_failures,
            scoring_source, backend, pipeline_commit
            commit_delay (default 0), labels (default 0)
  optional: weight_bank_commits, health_flag, calibration_seed, stimulus_sha256, bp_core_cycles_mean,
            trace  (list of per-epoch dicts: epoch, commit_requested, commit_acked, hw_epoch, checksum_before, checksum_after)
  scoring_source says what the failure counts are scored against:
     "sidecar"          a true-error file that was supplied with the stimulus
     "generator_truth"  the pipeline's own stimulus generator knows the true error (no replay file involved)
     "static_output"    the static decoder's own correction is used as the truth (not a real LER)
     "seqno_bits"       bits 32-49 of the packet (the sequence number) are used as the truth (not a real LER)
     "none"             the pipeline refused to score
Exit codes of every test: 0 PASS, 1 FAIL, 2 INCONCLUSIVE (a needed field or comparison is missing)."""
import argparse, hashlib, json, math, sys
import numpy as np

B_RESAMPLES = 5000
DRY_RUN_SEEDS = list(range(7000, 7030))      # public, for debugging a pipeline; never used for evaluation
EVAL_SEED_FLOOR = 8000                       # evaluation seeds are >= 8000 and revealed when the pipeline commit is frozen
CAL_SEED_OFFSET = 20000                      # calibration seeds = 20000 + evaluation seed (disjoint by construction)
GOOD_SCORING = ("sidecar", "generator_truth")


def commitment(seed_base, salt):
    return hashlib.sha256(f"{seed_base}:{salt}".encode()).hexdigest()


def load(path):
    rows = []
    for line in open(path):
        line = line.strip()
        if line: rows.append(json.loads(line))
    return rows


def sel(rows, **kw):
    return [r for r in rows if all(r.get(k, 0 if k in ("commit_delay", "labels") else None) == v for k, v in kw.items())]


def by_seed(rows, field):
    out = {}
    for r in rows:
        if r.get(field) is not None: out[r["seed"]] = r[field]
    return out


def ler(rows, field):
    n = sum(r["decoded_rounds"] for r in rows); f = sum(r[field] for r in rows)
    return f / n if n else float("nan"), n


def paired_rel_change(base, other, seed=0):
    """Relative change (%) of mean failures other vs base, paired by seed; percentile bootstrap over seeds.
    Returns (point, samples) where samples are bootstrap draws."""
    seeds = sorted(set(base) & set(other))
    a = np.array([base[s] for s in seeds], float); b = np.array([other[s] for s in seeds], float)
    if len(seeds) < 5 or a.mean() == 0: return None, None, len(seeds)
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(seeds), (B_RESAMPLES, len(seeds)))
    draws = 100 * (b[idx].mean(1) / a[idx].mean(1) - 1)
    return 100 * (b.mean() / a.mean() - 1), draws, len(seeds)


def ci(draws, level=0.95):
    a = (1 - level) / 2
    return float(np.percentile(draws, 100 * a)), float(np.percentile(draws, 100 * (1 - a)))


class Verdict:
    def __init__(self, test, title):
        self.test, self.title, self.checks = test, title, []

    def add(self, cid, status, detail):
        assert status in ("PASS", "FAIL", "INCONCLUSIVE")
        self.checks.append((cid, status, detail))

    def overall(self):
        st = [c[1] for c in self.checks]
        if "FAIL" in st: return "FAIL"
        if "INCONCLUSIVE" in st or not st: return "INCONCLUSIVE"
        return "PASS"

    def report(self):
        lines = [f"{self.test}: {self.title}"]
        for cid, st, d in self.checks: lines.append(f"  [{st:12s}] {cid}: {d}")
        lines.append(f"  => {self.overall()}")
        return "\n".join(lines)

    def code(self):
        return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}[self.overall()]


def require_fields(rows, fields, v, cid):
    missing = sorted({f for r in rows for f in fields if f not in r})
    if missing:
        v.add(cid, "INCONCLUSIVE", f"missing field(s) {missing} in the results"); return False
    return True


def within_se(rows, field, exact, k=4.0):
    """True if the pooled failure rate is within k binomial standard errors of the exact value."""
    p, n = ler(rows, field); se = math.sqrt(exact * (1 - exact) / n)
    z = (p - exact) / se
    return abs(z) <= k, p, z


def make_cli(test_id, jobs_fn, check_fn, extra_args=None):
    ap = argparse.ArgumentParser(prog=test_id)
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("jobs", help="print the list of runs the pipeline must perform (JSON)")
    j.add_argument("--seed-base", type=int, default=DRY_RUN_SEEDS[0]); j.add_argument("--n-seeds", type=int, default=30)
    j.add_argument("--out", default="-")
    c = sub.add_parser("check", help="check a results.jsonl against the pre-registered rules")
    c.add_argument("--results", required=True)
    c.add_argument("--json", default=None, help="also write the verdict as JSON")
    for p in (j, c):
        for a in (extra_args or []): p.add_argument(*a[0], **a[1])
    args = ap.parse_args()
    if args.cmd == "jobs":
        jobs = jobs_fn(args)
        txt = json.dumps(jobs, indent=1)
        (sys.stdout if args.out == "-" else open(args.out, "w")).write(txt + "\n")
        return 0
    v = check_fn(load(args.results), args)
    print(v.report())
    if args.json: json.dump({"test": v.test, "overall": v.overall(), "checks": v.checks}, open(args.json, "w"), indent=1)
    return v.code()
