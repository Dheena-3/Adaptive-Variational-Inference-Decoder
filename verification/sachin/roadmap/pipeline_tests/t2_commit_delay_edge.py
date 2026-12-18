"""T2  Commit delay versus window: do commits actually land?
The stock scheduler loses nearly all commits once the delay exceeds the window.  --expect stock documents that behaviour
(PASS = defect present as measured); --expect fixed is the acceptance test for a repaired scheduler (PASS = commits land).
Runs needed: scenario burst_len (burst 5000 rounds from round 2048, 11144 rounds), mode joint_dp_proj, windows {256, 1024},
delays {0, W, W+1, 2W, 3W+1, 1500, 5000}, N seeds per cell (default 5)."""
import math
from common import Verdict, make_cli, require_fields

ROUNDS, BURST = 11144, 5000


def delays(W):
    return sorted({0, W, W + 1, 2 * W, 3 * W + 1, 1500, 5000})


def jobs(a):
    return [dict(test="T2", scenario="burst_len", mode=m, seed=s, rounds=ROUNDS, window=W, commit_delay=D, labels=0, burst_start=2048, burst_rounds=BURST, trace=False)
            for W in (256, 1024) for D in delays(W) for m in ("joint_dp_proj",) for s in range(a.seed_base, a.seed_base + a.n_seeds)]


def check(rows, a):
    v = Verdict("T2", f"commit delay vs window (expect {a.expect})")
    rows = [r for r in rows if r.get("test") == "T2"]
    if not require_fields(rows, ["window", "commit_delay", "seed", "weight_bank_commits", "avid_failures", "static_failures", "backend", "pipeline_commit"], v, "schema"):
        return v
    for W in (256, 1024):
        epochs = ROUNDS // W
        for D in delays(W):
            cell = [r for r in rows if r["window"] == W and r.get("commit_delay", 0) == D]
            tag = f"W={W} D={D}"
            if len(cell) < 3: v.add(f"{tag}", "INCONCLUSIVE", f"{len(cell)} runs in the cell, need >= 3"); continue
            commits = [r["weight_bank_commits"] for r in cell]
            same = all(r["avid_failures"] == r["static_failures"] for r in cell)
            if D <= W:
                ok = min(commits) >= 0.5 * epochs
                v.add(f"{tag} commits normal", "PASS" if ok else "FAIL", f"commits {min(commits)}-{max(commits)} of {epochs} epochs (need >= {0.5*epochs:.0f})")
            elif a.expect == "stock":
                if D >= 3 * W + 1:
                    ok = max(commits) == 1 and same
                    v.add(f"{tag} boot-only (documents defect)", "PASS" if ok else "FAIL", f"commits {min(commits)}-{max(commits)}, adaptive==static in all seeds: {same}")
            else:
                base0 = [r["weight_bank_commits"] for r in rows if r["window"] == W and r.get("commit_delay", 0) == 0]
                if len(base0) < 3: v.add(f"{tag} commits land (fixed)", "INCONCLUSIVE", "no zero-delay cell to compare with"); continue
                need = min(base0) - math.ceil(D / W) - 1
                ok = min(commits) >= need and not same
                v.add(f"{tag} commits land (fixed)", "PASS" if ok else "FAIL", f"commits {min(commits)}-{max(commits)} (need >= {need} = zero-delay minimum {min(base0)} - ceil(D/W) in flight - 1), adaptive differs from static: {not same}")
    return v


if __name__ == "__main__":
    raise SystemExit(make_cli("t2", jobs, check, [(["--expect"], dict(choices=["stock", "fixed"], default="fixed"))]))
