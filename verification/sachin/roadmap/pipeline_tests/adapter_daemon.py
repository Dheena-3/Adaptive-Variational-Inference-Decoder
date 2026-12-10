"""Reference adapter: runs a tN.py jobs list on the repository's avid_daemon and writes results.jsonl in the common schema.
It is an example of the interface a pipeline must provide (see common.py), and it measures the baseline of the current stack.
  python adapter_daemon.py jobs.json results.jsonl [--repo REPO] [--workers 8] [--bridge PATH] [--daemon PATH]
Limits of this adapter (they are exactly what the tests are there to expose):
  * syndromes come from the daemon's built-in scenario generator (scoring_source = generator_truth) unless
    stimulus_file is set;
  * --stim-bin replay passes --truth-bin when truth_file is present (scoring_source = sidecar) and refuses
    to score syndrome-only replay files without truth_file (scoring_source = none);
  * backend is the C++ mirror unless --rtl-bridge is given (then T5 jobs also run on verilator_rtl);
  * health_flag is the daemon's commit_starved field when present, otherwise epoch_commit_reconciled turned around (the old, blind check)."""
import argparse, json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser(); ap.add_argument("jobs"); ap.add_argument("out")
ap.add_argument("--repo", default=subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
ap.add_argument("--workers", type=int, default=8); ap.add_argument("--bridge", default=None); ap.add_argument("--daemon", default=None)
ap.add_argument("--daemon-extra", default="", help="extra daemon arguments, e.g. \"--scheduler-fifo\"")
ap.add_argument("--rtl-bridge", default=None, help="native Verilator bridge; enables backend verilator_rtl for jobs that list it")
ap.add_argument("--layer1-stim", action="store_true", help="generate one shared Layer-1 sidecar .bin + .truth.u16 per (scenario, seed, rounds, window) and replay it byte-identically across all modes/backends")
a = ap.parse_args()
REPO = a.repo; DM = a.daemon or f"{REPO}/software/build_native/avid_daemon"; BR = a.bridge or f"{REPO}/emulator/bridge/build/avid_cosim_bridge"
COMMIT = subprocess.check_output(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], text=True).strip()
WORK = f"{REPO}/run"; os.makedirs(WORK, exist_ok=True)


def run_one(i, job, backend):
    bridge = a.rtl_bridge if backend == "verilator_rtl" else BR
    sock = f"run/p{os.getpid()}_{i}_{backend[:3]}.sock"; mf = f"run/p{os.getpid()}_{i}_{backend[:3]}.json"; tf = f"run/p{os.getpid()}_{i}_{backend[:3]}.trace"
    for f in (sock, mf, tf):
        if os.path.exists(f"{REPO}/{f}"): os.remove(f"{REPO}/{f}")
    br = subprocess.Popen([bridge, "--socket", sock], cwd=REPO, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(50):
        if os.path.exists(f"{REPO}/{sock}"): break
        time.sleep(0.02)
    cmd = [DM, "--backend", "sim", "--socket", sock, "--scenario", job["scenario"], "--controller-mode", job["mode"],
           "--rounds", str(job["rounds"]), "--window", str(job["window"]), "--seed", str(job["seed"]), "--metrics-out", mf]
    if job.get("commit_delay"): cmd += ["--commit-delay", str(job["commit_delay"])]
    if job["scenario"] == "burst_len": cmd += ["--burst-start", str(job.get("burst_start", 2048)), "--burst-rounds", str(job.get("burst_rounds", 5000))]
    if job.get("labels"): cmd += ["--calibration-mode", str(job.get("calibration_mode", "off")), "--calibration-labels", str(job["labels"]), "--calibration-seed", str(job["calibration_seed"])]
    elif job.get("calibration_mode"): cmd += ["--calibration-mode", str(job["calibration_mode"]), "--calibration-shots", str(job.get("calibration_shots", 0))]
    if job.get("stimulus_file"): cmd += ["--stim-bin", job["stimulus_file"]]
    if job.get("truth_file"): cmd += ["--truth-bin", job["truth_file"]]
    if a.daemon_extra: cmd += a.daemon_extra.split()
    if job.get("trace"): cmd += ["--trace-out", tf]
    try:
        r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=1800)
    finally:
        br.kill(); br.wait()
    if r.returncode != 0 or not os.path.exists(f"{REPO}/{mf}"):
        return dict(test=job["test"], failed=True, scenario=job["scenario"], mode=job["mode"], seed=job["seed"], stderr=r.stderr[-200:])
    d = json.load(open(f"{REPO}/{mf}")); os.remove(f"{REPO}/{mf}")
    kind = job.get("kind")
    src = d.get("scoring_source", "none" if job.get("stimulus_file") else "generator_truth")
    rec = dict(test=job["test"], scenario=job["scenario"], mode=job["mode"], seed=job["seed"], rounds=job["rounds"], window=job["window"],
               commit_delay=job.get("commit_delay", 0), labels=job.get("labels", 0), decoded_rounds=d["decoded_rtl_transactions"],
               avid_failures=d["raw_avid_z_failures"], static_failures=d["raw_static_b0_failures"], scoring_source=src,
               backend=backend if backend != "reference" else "cpp_mirror", pipeline_commit=COMMIT, weight_bank_commits=d.get("weight_bank_commits"),
               health_flag=bool(d["commit_starved"]) if "commit_starved" in d else not bool(d.get("epoch_commit_reconciled", True)), bp_core_cycles_mean=d.get("bp_core_cycles_mean"))
    if job.get("calibration_seed") is not None: rec["calibration_seed"] = job["calibration_seed"]
    if kind: rec["kind"] = kind
    if job.get("stimulus_sha256"): rec["stimulus_sha256"] = job["stimulus_sha256"]
    if job.get("trace") and os.path.exists(f"{REPO}/{tf}"):
        rec["trace"] = [{k: e.get(k) for k in ("epoch", "commit_requested", "commit_acked", "hw_epoch", "checksum_before", "checksum_after")}
                        for e in map(json.loads, open(f"{REPO}/{tf}"))]
        os.remove(f"{REPO}/{tf}")
    return rec


jobs = json.load(open(a.jobs)); work = []
if a.layer1_stim:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import exact_model as em
    stim_root = os.path.join(WORK, f"l1_stim_{os.getpid()}")
    stim_cache = {}
    for j in jobs:
        if j.get("stimulus_file"):
            continue
        key = (j["scenario"], j["seed"], j["rounds"], j["window"], j.get("burst_start", 2048), j.get("burst_rounds", 0))
        if key not in stim_cache:
            sub = os.path.join(stim_root, f"{key[0]}_s{key[1]}_r{key[2]}_w{key[3]}_b{key[4]}_{key[5]}")
            meta = em.write_stimulus(key[0], key[2], key[1], sub, window=key[3], kinds=("sidecar",),
                                     burst_start=key[4], burst_rounds=key[5])
            info = meta["files"]["sidecar"]
            stim_cache[key] = (os.path.join(sub, info["path"]), os.path.join(sub, info["truth"]["path"]), info["sha256"])
        j["stimulus_file"], j["truth_file"], j["stimulus_sha256"] = stim_cache[key]
        j["kind"] = j.get("kind") or "sidecar"
for j in jobs:
    for b in j.get("backends", ["reference"]):
        if b == "verilator_rtl" and not a.rtl_bridge: continue
        work.append((j, b))
n = 0; fails = 0
try:
    with ThreadPoolExecutor(a.workers) as ex, open(a.out, "w") as fo:
        for rec in ex.map(lambda it: run_one(it[0], *it[1]), enumerate(work)):
            if rec.get("failed"): fails += 1; print("FAIL", rec); continue
            fo.write(json.dumps(rec) + "\n"); n += 1
finally:
    if a.layer1_stim and os.path.isdir(stim_root):
        shutil.rmtree(stim_root, ignore_errors=True)
print(f"{n} records written, {fails} failed, pipeline_commit {COMMIT}")
sys.exit(1 if fails else 0)
