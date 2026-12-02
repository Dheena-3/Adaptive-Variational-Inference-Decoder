"""Parallel AVID daemon batch runner (Sachin, analysis only).
Usage (cwd = 3e75ef7 worktree): python3 -I run_matrix.py JOBS.json OUT.jsonl WORKERS [BRIDGE]
JOBS.json: list of {"tag","scenario","mode","seed","rounds","window","extra":[...], "trace":bool}
Each job starts its own bridge on a short relative socket, runs the daemon, appends one JSON line. Resumable:
jobs whose key is already in OUT.jsonl are skipped. Failures are written as {"failed":true,...} lines."""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
jobs = json.load(open(sys.argv[1])); out = sys.argv[2]; workers = int(sys.argv[3])
BR = sys.argv[4] if len(sys.argv) > 4 else "emulator/bridge/build/avid_cosim_bridge"
DM = "software/build_native/avid_daemon"
key = lambda j: json.dumps([j["tag"], j["scenario"], j["mode"], j["seed"], j["rounds"], j["window"], j.get("extra", [])])
done = set()
if os.path.exists(out):
    for line in open(out):
        try: done.add(json.loads(line)["key"])
        except Exception: pass
todo = [j for j in jobs if key(j) not in done]
print(f"{len(jobs)} jobs, {len(done)} already done, {len(todo)} to run", flush=True)
os.makedirs("run", exist_ok=True)
def run(i, j):
    sock = f"run/w{os.getpid()}_{i}.sock"; mf = f"run/w{os.getpid()}_{i}.json"; tf = f"run/w{os.getpid()}_{i}.trace"
    for f in (sock, mf, tf):
        if os.path.exists(f): os.remove(f)
    br = subprocess.Popen([BR, "--socket", sock], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(50):
        if os.path.exists(sock): break
        time.sleep(0.02)
    cmd = [DM, "--backend", "sim", "--socket", sock, "--scenario", j["scenario"], "--controller-mode", j["mode"],
           "--rounds", str(j["rounds"]), "--window", str(j["window"]), "--seed", str(j["seed"]), "--metrics-out", mf] + j.get("extra", [])
    if j.get("trace"): cmd += ["--trace-out", tf]
    t0 = time.time(); r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600); wall = time.time() - t0
    br.kill(); br.wait()
    rec = {"key": key(j), **{k: j[k] for k in ("tag", "scenario", "mode", "seed", "rounds", "window")}, "extra": j.get("extra", []), "wall_s": round(wall, 2)}
    if r.returncode != 0 or not os.path.exists(mf):
        rec.update(failed=True, rc=r.returncode, stderr=r.stderr[-300:]); return rec
    d = json.load(open(mf)); os.remove(mf)
    for k in ("raw_static_b0_failures", "raw_avid_z_failures", "logical_error_rate", "static_b0_logical_error_rate", "decoded_rtl_transactions",
              "burst_window_rounds", "burst_window_static_ler", "burst_window_avid_ler", "bp_core_cycles_mean", "used_v2_controller",
              "scheduler_commit_delay_rounds", "weight_bank_commits", "fallback_events", "adaptation_delay_rounds", "backend"):
        rec[k] = d.get(k)
    rec["calibration"] = d.get("calibration")
    if j.get("trace") and os.path.exists(tf):
        rec["trace"] = [{k: e.get(k) for k in ("epoch", "rounds", "cum_static_fail", "cum_avid_fail", "pair_weight_scale", "commit_acked")}
                        for e in map(json.loads, open(tf))]
        os.remove(tf)
    rec["failed"] = False
    return rec
n = 0; t0 = time.time()
with ThreadPoolExecutor(workers) as ex, open(out, "a") as fo:
    futs = [ex.submit(run, i, j) for i, j in enumerate(todo)]
    for f in as_completed(futs):
        rec = f.result(); fo.write(json.dumps(rec) + "\n"); fo.flush(); n += 1
        if rec["failed"]: print("FAIL", rec["scenario"], rec["mode"], rec["seed"], rec.get("rc"), rec.get("stderr", "")[-120:], flush=True)
        if n % 200 == 0: print(f"{n}/{len(todo)} done, {time.time()-t0:.0f}s", flush=True)
print(f"ALL DONE {n} runs in {time.time()-t0:.0f}s", flush=True)
