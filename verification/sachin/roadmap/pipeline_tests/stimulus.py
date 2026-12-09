"""Write replay stimulus (packets + true-error sidecar) for a scenario and seed, e.g. the matched alias fixtures.
  python stimulus.py correlated_noise 7000 --rounds 4096 --out stimulus/
  python stimulus.py alias_single_hot_matched 7000 --out stimulus/
Files: <scenario>_<seed>_<kind>.bin for kind in sidecar, zeros, seqno; <scenario>_<seed>_sidecar.truth.u16; <scenario>_<seed>.meta.json
(sha256 of every file). The sidecar kind carries the true Z error per round (uint16 little endian) next to the packets, which is what
a replay pipeline needs in order to score against the truth; see t4_truth_scoring.py."""
import argparse, json
import exact_model as em
ap = argparse.ArgumentParser(); ap.add_argument("scenario"); ap.add_argument("seed", type=int)
ap.add_argument("--rounds", type=int, default=4096); ap.add_argument("--window", type=int, default=256); ap.add_argument("--out", default="stimulus")
a = ap.parse_args()
meta = em.write_stimulus(a.scenario, a.rounds, a.seed, a.out, a.window)
print(json.dumps(meta, indent=1))
