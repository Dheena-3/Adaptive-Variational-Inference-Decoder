import json, sys
k = lambda r: (r["scenario"], r["controller"], r["cal_mode"], r["seed"])
old = {k(r): (r["fail"], r["static_fail"]) for r in json.load(open(sys.argv[1]))}
new = {k(r): (r["fail"], r["static_fail"]) for r in json.load(open(sys.argv[2]))}
common = old.keys() & new.keys(); diff = [x for x in common if old[x] != new[x]]
print(f"compared {len(common)} runs (old {len(old)}, new {len(new)}): {len(diff)} differ", diff[:5])
