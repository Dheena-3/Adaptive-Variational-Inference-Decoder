import json,gzip,collections,sys,os
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","data")
S=os.environ.get("RERUN_DIR","rerun")     # directory holding head.jsonl (output of run_matrix.py on the upstream head)
def load(p,op):
    return [json.loads(l) for l in op(p,"rt") if l.strip()]
old={}
for n in ("r1","r2","r3","r7"):
    for r in load(f"{R}/{n}.jsonl.gz",gzip.open):
        if not r.get("failed"): old[r["key"] if isinstance(r["key"],str) else json.dumps(r["key"])]=r
new=[r for r in load(f"{S}/head.jsonl",open)]
print("new runs",len(new),"failed",sum(r.get("failed",False) for r in new))
fields=("raw_avid_z_failures","raw_static_b0_failures","weight_bank_commits","bp_core_cycles_mean")
agg=collections.defaultdict(lambda:[0,0,0,0]); diffs=[]
for r in new:
    if r.get("failed"): continue
    k=r["key"] if isinstance(r["key"],str) else json.dumps(r["key"]); o=old.get(k)
    fam=r["tag"].split("_")[0]
    if o is None: agg[fam][3]+=1; continue
    agg[fam][0]+=1
    fail_same=(o["raw_avid_z_failures"],o["raw_static_b0_failures"])==(r["raw_avid_z_failures"],r["raw_static_b0_failures"])
    commit_same=o.get("weight_bank_commits")==r.get("weight_bank_commits")
    agg[fam][1]+=fail_same; agg[fam][2]+=commit_same
    if not (fail_same and commit_same): diffs.append((r["tag"],r["scenario"],r["mode"],r["seed"],(o["raw_avid_z_failures"],o["raw_static_b0_failures"],o.get("weight_bank_commits")),(r["raw_avid_z_failures"],r["raw_static_b0_failures"],r.get("weight_bank_commits"))))
print("family: compared / failures identical / commit counts identical / unmatched")
for f,(n,a,b,u) in sorted(agg.items()): print(f"  {f}: {n} / {a} / {b} / {u}")
print("differences:",len(diffs))
for d in diffs[:15]: print("  ",d)
json.dump({"agg":agg,"diffs":[list(map(str,d)) for d in diffs]},open(f"{S}/compare.json","w"),indent=1)
