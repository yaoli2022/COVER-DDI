from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_main_table as rmt
from evaluation import classify_errors
from run_ablation_c6 import classify_c6_errors
import ddi_kg

CONDS = ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C11", "C4_hard")


def failed_conditions(row):
    out = []
    for c in CONDS:
        if c in row and row[c].get("api_error") and row[c].get("_source") != "C4_reused":
            out.append(c)
    return out


def repair_row(runner, tc, row):
    a = runner._agents()
    da, db = tc["drug_a"], tc["drug_b"]
    has_int = tc["ground_truth_interaction"] == "YES"
    kg = ddi_kg.kg_lookup(da, db)
    tc = dict(tc); tc["kg_scenario"] = kg.scenario
    todo = set(failed_conditions(row))
    if "C1" in todo:
        todo.add("C2")
    done = []

    def stamp(cond, res):
        res = rmt._stamp(res, runner.caller)
        row[cond] = res; done.append(cond)

    if "C1" in todo:
        c1 = a.agent.run_c1(da, db); c1["errors"] = classify_errors(c1["parsed"], tc, has_int); stamp("C1", c1)
    c1_raw = row["C1"]["raw_response"] if not row["C1"]["api_error"] else ""
    if "C2" in todo:
        c2 = a.agent.run_c2(da, db, c1_raw); c2["errors"] = classify_errors(c2["parsed"], tc, has_int); stamp("C2", c2)
    if "C3" in todo:
        c3 = a.agent.run_c3(da, db); c3["errors"] = classify_errors(c3["parsed"], tc, has_int); stamp("C3", c3)
    if "C4" in todo:
        c4 = a.agent.run_c4(da, db, c1_raw, kg_covered=False); c4["errors"] = classify_errors(c4["parsed"], tc, has_int); stamp("C4", c4)
        if kg.scenario == "D":
            out = json.loads(json.dumps(row["C4"])); out["condition"] = "C11"; out["_source"] = "C4_reused"
            row["C11"] = out; done.append("C11(reused)")
    if "C5" in todo:
        c5 = a.agent.run_c5(da, db); c5["errors"] = classify_errors(c5["parsed"], tc, has_int); stamp("C5", c5)
    if "C6" in todo:
        c6 = a.c6.run_c6(da, db); c6["errors"] = classify_c6_errors(c6["parsed"], tc); stamp("C6", c6)
    if "C7" in todo:
        stamp("C7", a.c7.run(da, db, tc)["C7"])
    if "C8" in todo:
        stamp("C8", a.c8.run(da, db, tc)["C8"])
    if "C9" in todo:
        stamp("C9", a.c9.run(da, db, tc)["C9"])
    if "C11" in todo and kg.scenario != "D":
        gt = {"interaction": tc["ground_truth_interaction"], "severity": tc["ground_truth_severity"],
              "itype": tc["ground_truth_itype"], "mechanism": tc["ground_truth_mechanism"]}
        c11 = rmt._c11(a.agent, runner.caller, da, db, gt, row["C4"])
        c11["errors"] = classify_errors(c11["parsed"], tc, has_int) if c11.get("parsed") else {}
        row["C11"] = c11; done.append("C11")
    if "C4_hard" in todo:
        c4h = a.agent.run_c4(da, db, c1_raw, kg_covered=True); c4h["condition"] = "C4_hard"
        c4h["errors"] = classify_errors(c4h["parsed"], tc, has_int); stamp("C4_hard", c4h)
    row["api_errors"] = sum(1 for k in CONDS if k in row and row[k].get("api_error"))
    row.setdefault("repairs", []).append({"at_utc": datetime.now(timezone.utc).isoformat(), "conditions": done})
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(rmt.clients.MODELS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry", action="store_true", help="list the failed calls without re-running")
    ap.add_argument("--path", default=None)
    args = ap.parse_args()
    path = args.path or os.path.join(rmt.RESULTS_DIR, f"main_{args.model}.json")
    d = json.load(open(path)); rows = d["results"]; meta = d["metadata"]
    cases = {c["case_id"]: c for c in rmt.load_cases()}
    targets = [(r, failed_conditions(r)) for r in rows if failed_conditions(r)]
    n_calls = sum(len(f) for _, f in targets)
    print(f"[{args.model}] rows with API errors: {len(targets)}, failed calls: {n_calls}")
    for r, f in targets:
        print(f"   {r['case_id']} {r.get('kg_scenario')} {f}")
    if args.dry or not targets:
        return
    runner = rmt.Runner(args.model, args.workers)
    probe = rmt.clients.probe([args.model])
    print(f"served (probe): {probe[args.model].get('served')}")
    t0 = time.time(); lock = threading.Lock(); log = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(repair_row, runner, cases[r["case_id"]], r): r["case_id"] for r, _ in targets}
        for fut in as_completed(futs):
            cid = futs[fut]
            try:
                done = fut.result()
            except Exception as exc:
                done = [f"FAILED: {str(exc)[:200]}"]
            with lock:
                log.append({"case_id": cid, "repaired": done}); print(f"   {cid}: {done}")
    remaining = sum(r.get("api_errors", 0) for r in rows)
    meta.setdefault("repairs", []).append({"at_utc": datetime.now(timezone.utc).isoformat(), "served": probe[args.model].get("served"),
                                           "n_rows": len(targets), "n_calls_reissued": runner.caller.n_calls,
                                           "remaining_api_errors": remaining, "log": log})
    rmt._atomic_write(path, {"metadata": meta, "results": sorted(rows, key=lambda r: r["case_id"])})
    print(f"[{args.model}] reissued {runner.caller.n_calls} calls in {time.time()-t0:.0f}s; remaining API errors: {remaining}; wrote {path}")


if __name__ == "__main__":
    main()
