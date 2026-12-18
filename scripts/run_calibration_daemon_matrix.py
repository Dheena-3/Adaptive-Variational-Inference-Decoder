#!/usr/bin/env python3
"""Calibration rules inside avid_daemon + Verilator RTL, checked against the exact oracle.

static vs uncalibrated vs veto / hybrid_a / hybrid_ab, 256 and 512 labels, clean and 3% flipped labels,
paired by seed. Resumable: rerun the same command until it prints the tables.
Usage: python3 scripts/run_calibration_daemon_matrix.py [--seeds 30] [--jobs 4]
"""
import argparse, csv, json, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import simulation.reference.noise_model.coset_oracle as co  # noqa: E402

DAEMON = ROOT / "software" / "build_native" / "avid_daemon"
BRIDGE = ROOT / "emulator" / "verilator" / "models" / "avid_cosim_bridge"
OUT = ROOT / "results" / "calibration_daemon"
SCEN = {"alias_single_hot_matched": "single", "heldout_alias_single_08": "single",
        "correlated_noise": "pair", "heldout_multi_pair_12_67": "pair"}


def theta(name):
    """The four daemon scenarios' Z rates (same vectors as the G2 cross-check)."""
    m = lambda ps, pp, pb: 0.5 * (1 - (1 - 2 * ps) * (1 - 2 * pp) / (1 - 2 * pb))
    t = np.full(21, 0.004)
    t[:9] = 0.012
    if name == "correlated_noise":
        t[4], t[12] = 0.055, 0.075
    elif name == "alias_single_hot_matched":
        t[4], t[3] = 0.055, m(0.012, 0.075, 0.004)
    else:
        t[1] = t[2] = 0.042
        t[6] = t[7] = 0.045
        if name == "heldout_multi_pair_12_67":
            t[10], t[13] = 0.078, 0.082
        else:
            t[0], t[8] = m(0.012, 0.078, 0.004), m(0.012, 0.082, 0.004)
    return t


def jobs(seeds):
    for sc in SCEN:
        for ctl in ("joint_dp_proj", "avid_r2d2"):
            for seed in range(6000, 6000 + seeds):
                yield (sc, ctl, "off", 0, 0.0, seed)
                for rule in ("veto", "hybrid_a", "hybrid_ab"):
                    for n in (256, 512):
                        for flip in (0.0, 0.03):
                            yield (sc, ctl, rule, n, flip, seed)


def key(j):
    return "_".join(str(x) for x in j)


def run(j, tmp):
    sc, ctl, rule, n, flip, seed = j
    k = key(j)
    out = OUT / "raw" / f"{k}.json"
    if out.exists():
        return
    sock, part = Path(tmp) / f"{abs(hash(k))}.sock", Path(tmp) / f"{k}.json"
    srv = subprocess.Popen([str(BRIDGE), "--socket", str(sock), "--max-clients", "1"], cwd=ROOT,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(250):
            if sock.exists():
                break
            time.sleep(0.02)
        cmd = [str(DAEMON), "--backend", "sim", "--socket", str(sock), "--scenario", sc,
               "--controller-mode", ctl, "--controller-model-version", "2", "--calibration-mode", "off",
               "--calibration-labels", str(n), "--calibration-seed", str(100_000_000 + seed),
               "--calibration-rule", "veto" if rule == "off" else rule,
               "--calibration-label-flip", str(flip), "--rounds", "4096", "--window", "256",
               "--seed", str(seed), "--metrics-out", str(part)]
        subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True, timeout=120)
        out.write_text(part.read_text())
    finally:
        srv.kill()
        srv.wait()
        sock.unlink(missing_ok=True)


def report(all_jobs):
    rng = np.random.default_rng(1)
    cells, counts = {}, {}
    for j in all_jobs:
        sc, ctl, rule, n, flip, seed = j
        d = json.loads((OUT / "raw" / f"{key(j)}.json").read_text())
        if ctl == "avid_r2d2":
            assert d["used_v2_controller"] is True and d["observation_dimension"] == 82
        cells.setdefault((sc, ctl, rule, n, flip), []).append(
            (100 * d["logical_error_rate"], 100 * d["static_b0_logical_error_rate"]))
        if n:
            lab = d["calibration"]["labels"]
            c = np.array(lab["counts_sl"])
            assert c.shape == (16, 2) and c.sum() == lab["n_labeled"] == n
            if rule == "veto" and ctl == "joint_dp_proj":
                counts[(sc, n, flip)] = counts.get((sc, n, flip), 0) + c

    print("\n=== Daemon labeled counts vs oracle P(s,l) (pooled over seeds; largest |z| over 32 cells) ===")
    for (sc, n, flip), c in sorted(counts.items()):
        if n != 512:
            continue
        P = np.asarray(co.oracle_report(theta(sc), "X")["joint"]).reshape(16, 2)
        P = (1 - flip) * P + flip * P[:, ::-1]
        N = c.sum()
        z = np.abs(c - N * P) / np.sqrt(N * P * (1 - P))
        print(f"  {sc:28s} flip={flip:.2f} N={N} max|z|={z.max():.2f}")

    rows = []
    for (sc, ctl, rule, n, flip), v in sorted(cells.items()):
        v = np.array(v)
        d = v[:, 0] - v[:, 1]
        boot = rng.choice(d, (10000, len(d))).mean(axis=1)
        P = np.asarray(co.oracle_report(theta(sc), "X")["joint"]).reshape(16, 2)
        floor = 100 * P.min(axis=1).sum()
        rows.append(dict(scenario=sc, kind=SCEN[sc], controller=ctl, rule=rule, labels=n, flip=flip, seeds=len(v),
                         floor=round(floor, 3), static=round(v[:, 1].mean(), 3), ler=round(v[:, 0].mean(), 3),
                         minus_static=round(d.mean(), 3), ci_lo=round(np.quantile(boot, .025), 3),
                         ci_hi=round(np.quantile(boot, .975), 3)))
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print("{scenario:26s} {controller:13s} {rule:9s} N={labels:3d} flip={flip:.2f} LER={ler:6.2f} "
              "static={static:6.2f} floor={floor:5.2f} diff={minus_static:+6.2f} [{ci_lo:+.2f},{ci_hi:+.2f}]".format(**r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--budget", type=float, default=0, help="stop after this many seconds (0 = no limit)")
    a = ap.parse_args()
    assert DAEMON.is_file() and BRIDGE.is_file(), "build the daemon and run emulator/verilator/build.sh first"
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    all_jobs, t0 = list(jobs(a.seeds)), time.time()
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(a.jobs) as ex:
        def one(j):
            if not a.budget or time.time() - t0 < a.budget:
                run(j, tmp)
        list(ex.map(one, all_jobs))
    left = sum(not (OUT / "raw" / f"{key(j)}.json").exists() for j in all_jobs)
    if left:
        print(f"{left} of {len(all_jobs)} runs left; rerun the same command")
    else:
        report(all_jobs)


if __name__ == "__main__":
    main()
