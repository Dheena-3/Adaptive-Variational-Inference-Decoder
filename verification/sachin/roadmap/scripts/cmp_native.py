import json, sys
S = sys.argv[1]
nat = [json.loads(l) for l in open(f"{S}/res/native.jsonl")]
# fallback references: noop runs (old runner) and R2
fb = {}
for f in ("a", "b"):
    for r in json.load(open(f"{S}/noop/{f}.json")):
        fb[("V_cal", r["scenario"], r["controller"], r["cal_mode"], r["seed"])] = (r["fail"], r["static_fail"])
for l in open(f"{S}/res/r2.jsonl"):
    r = json.loads(l)
    if r["tag"] in ("R2_L0", "R2_L256"): fb[("V_" + r["tag"], r["scenario"], r["mode"], tuple(r["extra"]), r["seed"])] = (r["raw_avid_z_failures"], r["raw_static_b0_failures"])
n = same = 0; diffs = []; backends = set()
for r in nat:
    backends.add(r.get("backend"))
    if r["tag"] == "V_cal":
        cm = "on" if "on" in r["extra"] else "off"; k = ("V_cal", r["scenario"], r["mode"], cm, r["seed"])
    else:
        k = (r["tag"], r["scenario"], r["mode"], tuple(r["extra"]), r["seed"])
    if k not in fb: continue
    n += 1; v = (r["raw_avid_z_failures"], r["raw_static_b0_failures"])
    if v == fb[k]: same += 1
    else: diffs.append((k, v, fb[k]))
print(f"native vs fallback: {same}/{n} runs identical (failures and static failures); {len(diffs)} differ; backend field {backends}")
for d in diffs[:10]: print(d)
json.dump(dict(compared=n, identical=same, diffs=[list(map(str, d)) for d in diffs]), open(f"{S}/res/native_compare.json", "w"), indent=1)
