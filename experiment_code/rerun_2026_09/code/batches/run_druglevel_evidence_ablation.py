from __future__ import annotations

import os as _os, sys as _sys
_B = _os.path.dirname(_os.path.abspath(__file__))
for _p in (_B, _os.path.abspath(_os.path.join(_B, "..")), _os.path.abspath(_os.path.join(_B, "..", "..", ".."))):
    if _p not in _sys.path:
        _sys.path.insert(0, _p) if _p == _B else _sys.path.append(_p)
import clients as _rerun_clients
NEW_MODELS = ("GPT-5.4", "Gemini-3.5")

import argparse
import json
import os
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import ddi_specific_baselines as B
from ddi_kg import CONF_MEDIUM, kg_lookup
from evaluation import classify_errors, parse_llm_response
from run_coverage_disclosure_ablation import (
    MODEL_IDS, SOURCE_C15, SOURCE_LLAMA, _atomic_write, _load_real_callers,
    _make_mock_caller, _sha256_file, _sha256_text, _utc_now, load_frozen_cases,
)
from verification_agent_v2 import _C4C_USER, _C4_KG_SYSTEM

DEFAULT_OUTPUT = "results_druglevel_evidence_ablation.json"
CHECKPOINT_SUFFIX = ".checkpoint.json"
PROMPT_VERSION = "druglevel-evidence-ablation-v1"
CONDITIONS = ("DL-Base", "DL-2HOP", "DL-ANALOG")
MODELS = ("GPT-4o", "Gemini", "Grok", "Llama", "GPT-5.4", "Gemini-3.5")
TOP_SHARED = 6
N_ANALOG = 3

_SCHEMA = """INTERACTION_EXISTS: [YES / NO / UNKNOWN]
SEVERITY: [MAJOR / MODERATE / MINOR / NONE / UNKNOWN]
INTERACTION_TYPE: [PHARMACOKINETIC / PHARMACODYNAMIC / MIXED / UNKNOWN]
MECHANISM_TYPE: [CYP_METABOLISM / PROTEIN_BINDING / TRANSPORTER / PD_SYNERGISM / PD_ANTAGONISM / OTHER / UNKNOWN]
MECHANISM: [reasoning based on the evidence above]
CLINICAL_RECOMMENDATION: [what the clinician should do]
CONFIDENCE: [MEDIUM]"""

_EXTRA_USER = """\
Evaluate the drug-drug interaction between:
Drug A: {drug_a}
Drug B: {drug_b}

--- KNOWLEDGE BASE STATUS ---
DrugBank contains individual records for BOTH {drug_a} and {drug_b},
but does NOT have a direct pair interaction record for this combination.

Known pharmacological profile of {drug_a}:
{profile_a}

Known pharmacological profile of {drug_b}:
{profile_b}

{extra_label}
{extra_body}
--- END ---

Using the knowledge base evidence above, assess whether an interaction is likely:
""" + _SCHEMA


def kgc_cases():
    cases = load_frozen_cases([Path(SOURCE_C15), Path(SOURCE_LLAMA)])
    kgc = [c for c in cases if c["kg_scenario"] == "C"]
    pos = sum(1 for c in kgc if c["ground_truth"]["interaction"] == "YES")
    if len(kgc) != 266 or pos != 75:
        raise ValueError(f"Frozen KG-C subset changed: {len(kgc)} cases, {pos} positive.")
    return kgc, {tuple(sorted((c["drug_a"].lower(), c["drug_b"].lower())))
                 for c in cases}


def _profiles(a, b):
    kg = kg_lookup(a, b)
    if kg.scenario != "C":
        raise RuntimeError(f"KG-C drift for {a} + {b}: now {kg.scenario}.")
    return (kg.profile_a["summary"] if kg.profile_a else "No profile available.",
            kg.profile_b["summary"] if kg.profile_b else "No profile available.",
            kg)


def _shared_partner_text(a, b):
    ctx = B.ddigpt_context(a, b, top_k=200)
    shared = ctx["shared_partners"][:TOP_SHARED]
    if not shared:
        return "No drug in the knowledge base is recorded as interacting with both.", 0
    desc_a = {p: d for p, d in B.reader().neighbours(a)}
    desc_b = {p: d for p, d in B.reader().neighbours(b)}
    lines = []
    for p in shared:
        lines.append(f"- {p}")
        if desc_a.get(p):
            lines.append(f"    with {a}: {desc_a[p]}")
        if desc_b.get(p):
            lines.append(f"    with {b}: {desc_b[p]}")
    return ("\n".join(lines) + f"\n({ctx['n_shared']} such drugs in total.)",
            ctx["n_shared"])


def _analog_text(a, b, excluded):
    ctx = B.cbr_context(a, b, excluded, k_cases=N_ANALOG)
    if not ctx["cases"]:
        return "No documented case for a similar drug pair was retrieved.", 0
    lines = [f"- {c['drug_a']} + {c['drug_b']}: {c['description']}"
             for c in ctx["cases"]]
    lines.append(f"(Similar to {a}: {', '.join(ctx['similar_to_a'][:3])}; "
                 f"similar to {b}: {', '.join(ctx['similar_to_b'][:3])}.)")
    return "\n".join(lines), ctx["n_cases"]


def build_prompt(condition, case, excluded):
    a, b = case["drug_a"], case["drug_b"]
    pa, pb, _ = _profiles(a, b)
    if condition == "DL-Base":
        return (_C4_KG_SYSTEM,
                _C4C_USER.format(drug_a=a, drug_b=b,
                                 profile_a_summary=pa, profile_b_summary=pb),
                {"evidence": "profiles only"})
    if condition == "DL-2HOP":
        body, n = _shared_partner_text(a, b)
        label = ("Drugs that the knowledge base records as interacting with BOTH "
                 f"{a} and {b}:")
        meta = {"n_shared_partners": n}
    else:
        body, n = _analog_text(a, b, excluded)
        label = "Documented interactions for pharmacologically similar drug pairs:"
        meta = {"n_analog_cases": n}
    return (_C4_KG_SYSTEM,
            _EXTRA_USER.format(drug_a=a, drug_b=b, profile_a=pa, profile_b=pb,
                               extra_label=label, extra_body=body),
            meta)


def run_task(case, model, condition, caller, temperature, excluded):
    api_error = None
    system_prompt = user_prompt = ""
    meta = {}
    try:
        system_prompt, user_prompt, meta = build_prompt(condition, case, excluded)
        response = caller(user_prompt, system_prompt)
    except Exception as exc:
        response, api_error = "", str(exc)

    parsed = parse_llm_response(response)
    parsed["confidence"] = CONF_MEDIUM
    gt = case["ground_truth_case"]
    errors = classify_errors(parsed, gt, gt["ground_truth_interaction"] == "YES")
    return {
        "case_id": case["case_id"], "model": model, "model_id": MODEL_IDS[model],
        "condition": condition, "prompt_version": PROMPT_VERSION,
        "prompt_sha256": _sha256_text(system_prompt + "\n--- USER ---\n" + user_prompt),
        "system_prompt": system_prompt, "user_prompt": user_prompt,
        "evidence_metadata": meta,
        "drug_a": case["drug_a"], "drug_b": case["drug_b"], "kg_scenario": "C",
        "ground_truth": case["ground_truth"], "raw_response": response,
        "parsed": parsed, "errors": errors, "confidence": CONF_MEDIUM,
        "temperature": temperature, "max_tokens": 1024,
        "api_error": api_error, "completed_at_utc": _utc_now(),
    }


class Store:
    def __init__(self, path, metadata, existing):
        self.path = path; self.cp = Path(str(path) + CHECKPOINT_SUFFIX)
        self.metadata, self.results = metadata, existing
        self.done = {(r["case_id"], r["model"], r["condition"]) for r in existing}
        self.lock, self.pending = threading.Lock(), 0

    def add(self, row):
        with self.lock:
            k = (row["case_id"], row["model"], row["condition"])
            if k in self.done:
                return
            self.results.append(row); self.done.add(k); self.pending += 1
            if self.pending >= 25:
                _atomic_write(self.cp, self.payload()); self.pending = 0

    def payload(self):
        return {"metadata": self.metadata, "results": self.results}

    def finalize(self):
        _atomic_write(self.path, self.payload())
        if self.cp.exists():
            self.cp.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=DEFAULT_OUTPUT)
    ap.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    ap.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mini-cases", type=int, default=0)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    cases, excluded = kgc_cases()
    if args.mini_cases:
        cases = cases[:args.mini_cases]
    total = len(cases) * len(args.models) * len(args.conditions)
    print(f"\nFrozen KG-C cases : {len(cases)} "
          f"({sum(1 for c in cases if c['ground_truth']['interaction']=='YES')} positive)")
    print(f"Excluded from analog retrieval: {len(excluded)} evaluation pairs")
    print(f"Models            : {', '.join(args.models)}")
    print(f"Conditions        : {', '.join(args.conditions)}")
    print(f"Planned calls     : {total}"
          f"{'  (dry run)' if args.dry_run else ''}")

    out = Path(args.output)
    cp = Path(str(out) + CHECKPOINT_SUFFIX)
    src = cp if args.resume and cp.exists() else out
    existing = []
    if src.exists():
        if not args.resume:
            raise FileExistsError(f"{src} exists. Use --resume or another --output.")
        existing = json.load(src.open()).get("results", [])
        print(f"Resuming with {len(existing)} rows.")

    metadata = {
        "experiment": "Drug-level evidence ablation (E8, reduced)",
        "prompt_version": PROMPT_VERSION, "started_at_utc": _utc_now(),
        "mode": "dry_run" if args.dry_run else "real_api",
        "models": list(args.models), "conditions": list(args.conditions),
        "n_cases": len(cases), "planned_calls": total,
        "temperature": args.temperature, "max_tokens": 1024,
        "excluded_pairs": len(excluded),
        "source_code_sha256": {n: _sha256_file(Path(n)) for n in
                               ("run_druglevel_evidence_ablation.py",
                                "ddi_specific_baselines.py", "verification_agent_v2.py")},
        "notes": [
            "All conditions share the same base profiles; only the added evidence varies.",
            "DL-Base is rerun as a contemporaneous control, not taken from the archive.",
            "A shared-mechanism condition was dropped after a pre-check: 22.9% of the "
            "423 KG-C drugs mention any CYP enzyme and 1-3% of pairs share one.",
            "Analog retrieval excludes every one of the 995 evaluation pairs.",
        ],
    }

    store = Store(out, metadata, existing)
    callers = ({m: _make_mock_caller(m) for m in args.models} if args.dry_run
               else _load_real_callers(tuple(args.models), args.temperature))

    started, done = time.time(), 0
    for model in args.models:
        tasks = [(c, cond) for c in cases for cond in args.conditions
                 if (c["case_id"], model, cond) not in store.done]
        if not tasks:
            print(f"\n[{model}] already complete."); continue
        print(f"\n[{model}] {len(tasks)} calls with {args.workers} workers")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(run_task, c, model, cond, callers[model],
                                args.temperature, excluded) for c, cond in tasks]
            for f in as_completed(futs):
                store.add(f.result()); done += 1
                if not args.quiet and done % 50 == 0:
                    print(f"  {done}/{total} ({done/max(time.time()-started,1e-9):.1f}/s)")

    errs = [r for r in store.results if r.get("api_error")]
    store.metadata.update({"finished_at_utc": _utc_now(),
                           "elapsed_seconds": round(time.time() - started, 1),
                           "n_rows": len(store.results), "n_api_errors": len(errs)})
    store.finalize()
    print(f"\nSaved {len(store.results)} rows -> {out}\nAPI errors: {len(errs)}")
    for cond in args.conditions:
        c = Counter(r["parsed"].get("interaction_exists")
                    for r in store.results if r["condition"] == cond)
        print(f"  {cond:<12} {dict(c)}")


if __name__ == "__main__":
    main()
