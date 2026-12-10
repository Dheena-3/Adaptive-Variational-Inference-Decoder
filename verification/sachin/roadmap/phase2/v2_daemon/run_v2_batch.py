"""V2 layer3 daemon (b49d0ea) batch through the layer4 Verilator bridge.
Usage: run_v2_batch.py SCENARIOS CONTROLLERS SEEDS ROUNDS WINDOW OUT.json
Paths come from the environment (no machine-specific defaults):
  V2_BRIDGE  path to avid_cosim_bridge (layer4 build)      V2_DAEMON  path to the b49d0ea avid_daemon
  V2_WORKDIR scratch directory (default ./run)
Controllers: any layer3 mode except avid_r2d2. The b49d0ea daemon loads only the V1 checkpoint format (157,984 bytes), so the 310,720-byte V2
policy cannot be loaded there; avid_r2d2 is refused instead of silently producing no rows (see Table IX of the report)."""
import subprocess, json, os, sys, time, itertools
BR=os.environ["V2_BRIDGE"]; DM=os.environ["V2_DAEMON"]; WORK=os.environ.get("V2_WORKDIR","run"); os.makedirs(WORK,exist_ok=True)
SCEN=sys.argv[1].split(","); CTRL=sys.argv[2].split(","); SEEDS=[int(x) for x in sys.argv[3].split(",")]
ROUNDS=int(sys.argv[4]); WIN=int(sys.argv[5]); OUT=sys.argv[6]
if "avid_r2d2" in CTRL: sys.exit("avid_r2d2 is not supported on the b49d0ea daemon (V1-format checkpoints only); remove it from CONTROLLERS")
rows=[]; failed=[]
for sc,ct,sd in itertools.product(SCEN,CTRL,SEEDS):
    sock=f"{WORK}/s{os.getpid()}.sock"; mfile=f"{WORK}/dm_{os.getpid()}.json"
    for f in (sock,mfile):
        if os.path.exists(f): os.remove(f)
    b=subprocess.Popen([BR,"--socket",sock],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); time.sleep(0.4)
    cmd=[DM,"--backend","sim","--socket",sock,"--scenario",sc,"--controller-mode",ct,"--rounds",str(ROUNDS),"--window",str(WIN),"--seed",str(sd),"--metrics-out",mfile]
    try:
        r=subprocess.run(cmd,capture_output=True,text=True,timeout=600)
    except subprocess.TimeoutExpired:
        print("TIMEOUT",sc,ct,sd); failed.append((sc,ct,sd)); continue
    finally:
        b.kill(); b.wait()
    if r.returncode!=0 or not os.path.exists(mfile): print("FAIL",sc,ct,sd,r.returncode,r.stderr[-200:]); failed.append((sc,ct,sd)); continue
    d=json.load(open(mfile)); os.remove(mfile)
    rows.append(dict(scenario=sc,controller=ct,seed=sd,rounds=ROUNDS,static_fail=d["raw_static_b0_failures"],avid_fail=d["raw_avid_z_failures"],ler_static=d["static_b0_logical_error_rate"],ler=d["logical_error_rate"],cycles=d["bp_core_cycles_mean"]))
    json.dump(rows,open(OUT,"w"))   # saved after every job
print("done",len(rows),"failed",len(failed))
if failed: print("FAILED JOBS:",failed); sys.exit(1)
