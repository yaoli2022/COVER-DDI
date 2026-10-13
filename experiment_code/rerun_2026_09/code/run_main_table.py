from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import clients

import ddi_kg
from drugbank_data import get_drug_profile
from evaluation import classify_errors, parse_llm_response
from verification_agent_v2 import DDIVerificationAgent
from run_ablation_c6 import C6Agent, classify_c6_errors
from mindmap_agent import MindMapAgent
from mindmap_kg import MindMapDB
from structgpt_agent import StructGPTAgent
from structgpt_kg import StructGPTDB
from kpaths_agent import KPathsAgent
from kpaths_kg import KPathsDB
import run_c11
from ddi_rag import rag_retrieve
from ddi_kg import CONF_MEDIUM, CONF_LOW, CONF_VERY_LOW

DB_PATH = os.path.join(ROOT, "drugbank_kg.db")
CASES_PATH = os.path.join(ROOT, "test_cases_stratified.py")
RESULTS_DIR = os.path.join(ROOT, "rerun_2026_09", "results")
CHECKPOINT_EVERY = 10
CONDITIONS = ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C11", "C4_hard")


def _drug_in_kg_record_rule(name: str) -> bool:
    p = get_drug_profile(name)
    return bool(p) and p.get("n_records", 0) > 0


ddi_kg._drug_in_kg = _drug_in_kg_record_rule


def load_cases() -> list[dict]:
    import importlib.util
    spec = importlib.util.spec_from_file_location("tc", CASES_PATH)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return [dict(c) for c in m.ALL_TEST_CASES]


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _atomic_write(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def _stamp(cond_result: dict, caller: clients.Caller):
    last = caller.last()
    cond_result["served_model"] = last.get("served_model")
    cond_result["prompt_sha256"] = last.get("prompt_sha256")
    cond_result["elapsed_s"] = last.get("elapsed_s")
    cond_result["finish_reason"] = last.get("finish_reason")
    cond_result["attempts"] = last.get("attempts")
    return cond_result


def _c11(agent: DDIVerificationAgent, caller, drug_a, drug_b, gt, c4_result):
    kg = ddi_kg.kg_lookup(drug_a, drug_b)
    if kg.scenario == "D":
        out = json.loads(json.dumps(c4_result))
        out["condition"] = "C11"; out["_source"] = "C4_reused"
        return out
    rag = rag_retrieve(drug_a, drug_b)
    if kg.scenario == "C":
        pa = kg.profile_a["summary"] if kg.profile_a else "No profile available."
        pb = kg.profile_b["summary"] if kg.profile_b else "No profile available."
        query = run_c11._C11C_USER.format(drug_a=drug_a, drug_b=drug_b, profile_a_summary=pa,
                                          profile_b_summary=pb, rag_context=rag.context_text)
        conf, vpath = CONF_MEDIUM, "KG_C_RAG"
    elif kg.scenario == "B":
        if kg.drug_a_in_kg:
            known, unknown, prof = drug_a, drug_b, kg.profile_a
        else:
            known, unknown, prof = drug_b, drug_a, kg.profile_b
        query = run_c11._C11B_USER.format(drug_a=drug_a, drug_b=drug_b, known_drug=known, unknown_drug=unknown,
                                          known_profile_summary=(prof["summary"] if prof else "No profile available."),
                                          rag_context=rag.context_text)
        conf, vpath = CONF_LOW, "KG_B_RAG"
    else:
        query = run_c11._C11A_USER.format(drug_a=drug_a, drug_b=drug_b, rag_context=rag.context_text)
        conf, vpath = CONF_VERY_LOW, "KG_A_RAG"
    response, had_error = agent._call(query, run_c11._C11_SYSTEM)
    parsed = parse_llm_response(response); parsed["confidence"] = conf
    out = {"condition": "C11", "verification_path": vpath, "raw_response": response, "parsed": parsed,
           "confidence": conf, "kg_metadata": kg.to_dict(), "rag_metadata": rag.to_dict(),
           "rag_sim": round(rag.max_similarity, 4), "api_error": had_error, "_source": "fresh"}
    return _stamp(out, caller)


class Runner:
    def __init__(self, model_key: str, workers: int):
        self.model_key = model_key
        self.caller = clients.make_caller(model_key)
        self.workers = workers
        self.mm_db = MindMapDB(DB_PATH)
        self.sg_db = StructGPTDB(DB_PATH)
        self.kp_db = KPathsDB(DB_PATH)
        self._tls = threading.local()

    def _agents(self):
        t = self._tls
        if not hasattr(t, "agent"):
            t.agent = DDIVerificationAgent(self.caller, self.model_key)
            t.c6 = C6Agent(self.caller, self.model_key)
            t.c7 = MindMapAgent(self.caller, self.model_key, self.mm_db)
            t.c8 = StructGPTAgent(self.caller, self.model_key, self.sg_db)
            t.c9 = KPathsAgent(self.caller, self.model_key, self.kp_db)
        return t

    def run_case(self, tc: dict) -> dict:
        a = self._agents()
        da, db = tc["drug_a"], tc["drug_b"]
        gt = {"interaction": tc["ground_truth_interaction"], "severity": tc["ground_truth_severity"],
              "itype": tc["ground_truth_itype"], "mechanism": tc["ground_truth_mechanism"]}
        has_int = tc["ground_truth_interaction"] == "YES"
        kg = ddi_kg.kg_lookup(da, db)
        tc = dict(tc); tc["kg_scenario"] = kg.scenario
        row = {"case_id": tc["case_id"], "drug_a": da, "drug_b": db, "model": self.model_key,
               "kg_scenario": kg.scenario, "ground_truth": gt}

        c1 = _stamp(a.agent.run_c1(da, db), self.caller)
        c1_raw = c1["raw_response"] if not c1["api_error"] else ""
        c2 = _stamp(a.agent.run_c2(da, db, c1_raw), self.caller)
        c3 = _stamp(a.agent.run_c3(da, db), self.caller)
        c4 = _stamp(a.agent.run_c4(da, db, c1_raw, kg_covered=False), self.caller)
        c5 = _stamp(a.agent.run_c5(da, db), self.caller)
        for c in (c1, c2, c3, c4, c5):
            c["errors"] = classify_errors(c["parsed"], tc, has_int)
        row.update({"C1": c1, "C2": c2, "C3": c3, "C4": c4, "C5": c5})

        c6 = _stamp(a.c6.run_c6(da, db), self.caller)
        c6["errors"] = classify_c6_errors(c6["parsed"], tc)
        row["C6"] = c6
        row["C7"] = _stamp(a.c7.run(da, db, tc)["C7"], self.caller)
        row["C8"] = _stamp(a.c8.run(da, db, tc)["C8"], self.caller)
        row["C9"] = _stamp(a.c9.run(da, db, tc)["C9"], self.caller)
        c11 = _c11(a.agent, self.caller, da, db, gt, c4)
        c11["errors"] = classify_errors(c11["parsed"], tc, has_int) if c11.get("parsed") else {}
        row["C11"] = c11
        if kg.scenario == "D":
            c4h = _stamp(a.agent.run_c4(da, db, c1_raw, kg_covered=True), self.caller)
            c4h["condition"] = "C4_hard"; c4h["errors"] = classify_errors(c4h["parsed"], tc, has_int)
            row["C4_hard"] = c4h
        row["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        row["api_errors"] = sum(1 for k in CONDITIONS if k in row and row[k].get("api_error"))
        return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(clients.MODELS))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="dry run on the first N cases")
    ap.add_argument("--per-scenario", type=int, default=0, help="dry run on N cases from each coverage scenario")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = args.output or os.path.join(RESULTS_DIR, f"main_{args.model}{'_dry' if (args.limit or args.per_scenario) else ''}.json")
    cases = load_cases()
    if args.per_scenario:
        picked, seen = [], {}
        for c in cases:
            sc = ddi_kg.kg_lookup(c["drug_a"], c["drug_b"]).scenario
            if seen.get(sc, 0) < args.per_scenario:
                picked.append(c); seen[sc] = seen.get(sc, 0) + 1
        cases = picked
    elif args.limit:
        cases = cases[: args.limit]

    done = {}
    if args.resume and os.path.exists(out):
        prev = json.load(open(out))
        done = {r["case_id"]: r for r in prev.get("results", [])}
        print(f"resuming: {len(done)} cases already done")
    todo = [c for c in cases if c["case_id"] not in done]

    runner = Runner(args.model, args.workers)
    probe_before = clients.probe([args.model])
    meta = {"experiment": "main table rerun 2026-09", "model": args.model,
            "requested_model_id": clients.MODELS[args.model][1],
            "probe_before": probe_before,
            "temperature": clients.TEMPERATURE, "max_tokens": clients.MAX_TOKENS, "max_tokens_note": "applies to OpenAI/xAI/Together; Gemini uncapped as in the archived client",
            "coverage_rule": "record rule: drug in KG iff it appears in >=1 interaction record",
            "conditions": list(CONDITIONS), "n_cases": len(cases), "workers": args.workers,
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "code_sha256": {f: _sha(os.path.join(ROOT, f)) for f in
                            ("verification_agent_v2.py", "ddi_kg.py", "ddi_rag.py", "evaluation.py", "run_ablation_c6.py",
                             "mindmap_agent.py", "structgpt_agent.py", "kpaths_agent.py", "run_c11.py",
                             "test_cases_stratified.py", "drugbank_data.py")},
            "kg_db_sha256": _sha(DB_PATH)}
    print(f"[{args.model}] served (probe): {probe_before[args.model].get('served')}  cases to run: {len(todo)}")

    results = list(done.values())
    lock = threading.Lock()
    t0 = time.time()

    def _save():
        meta["n_done"] = len(results); meta["n_api_calls"] = runner.caller.n_calls
        meta["elapsed_s"] = round(time.time() - t0, 1)
        _atomic_write(out, {"metadata": meta, "results": sorted(results, key=lambda r: r["case_id"])})

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(runner.run_case, c): c["case_id"] for c in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            cid = futs[fut]
            try:
                row = fut.result()
            except Exception as exc:
                row = {"case_id": cid, "model": args.model, "fatal_error": str(exc)[:300]}
            with lock:
                results.append(row)
                if i % CHECKPOINT_EVERY == 0:
                    _save()
            print(f"\r  {i}/{len(todo)} cases  calls={runner.caller.n_calls}  {time.time()-t0:.0f}s", end="", flush=True)
    print()
    meta["probe_after"] = clients.probe([args.model])
    meta["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    _save()

    from collections import Counter
    sc = Counter(r.get("kg_scenario") for r in results)
    errs = sum(r.get("api_errors", 0) for r in results) + sum(1 for r in results if "fatal_error" in r)
    print(f"[{args.model}] done {len(results)} cases, {runner.caller.n_calls} calls, api errors {errs}, scenarios {dict(sc)}")
    print(f"served before/after: {probe_before[args.model].get('served')} / {meta['probe_after'][args.model].get('served')}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
