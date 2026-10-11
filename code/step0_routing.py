import json, os, csv, collections, sys
sys.path.insert(0, os.path.dirname(__file__))
import step0_freeze as S
OUT = S.OUT
main = json.load(open(os.path.join(OUT, "main_record_rule_scenarios.json")))
keep = S.scored_pairs()
rows_out, mismatch = [], {}
for name, fmt, files, models in S.BATCHES:
    if fmt != "flat": continue
    per = collections.defaultdict(dict)
    for p in files:
        for r in json.load(open(p))["results"]:
            if r.get("model") not in models or r["case_id"] not in keep: continue
            per[(r["condition"], r["model"])][r["case_id"]] = (r.get("kg_scenario_at_build"), r.get("kg_scenario_at_run"), r.get("scenario_drift"))
    diff_pairs = set()
    for (cond, m), d in sorted(per.items()):
        at_run = collections.Counter(v[1] for v in d.values())
        if name == "Ext":
            diff = []
        else:
            diff = [c for c, v in d.items() if v[1] is not None and main.get(c) is not None and v[1] != main[c]]
        diff_pairs |= set(diff)
        rows_out.append({"batch": name, "arm": cond, "model": m, "pairs": len(d),
                         "run_D": at_run.get("D", 0), "run_C": at_run.get("C", 0), "run_B": at_run.get("B", 0), "run_A": at_run.get("A", 0),
                         "run_missing": at_run.get(None, 0), "routed_differently_from_record_rule": len(diff)})
    if name != "Ext": mismatch[name] = sorted(diff_pairs)
with open(os.path.join(OUT, "routing_at_run.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys())); w.writeheader(); w.writerows(rows_out)
json.dump(mismatch, open(os.path.join(OUT, "routing_mismatch_pairs.json"), "w"), indent=0, sort_keys=True)
for r in rows_out:
    print(f"{r['batch']:<16} {r['arm']:<20} {r['model']:<14} pairs {r['pairs']:5d} | at run D {r['run_D']:4d} C {r['run_C']:4d} B {r['run_B']:4d} A {r['run_A']:4d} missing {r['run_missing']:4d} | routed differently {r['routed_differently_from_record_rule']}")
trans = collections.Counter()
for c in mismatch.get("E13_frontier", []):
    pass
print({k: len(v) for k, v in mismatch.items()})
