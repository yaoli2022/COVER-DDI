from __future__ import annotations

import os as _os, sys as _sys
_B = _os.path.dirname(_os.path.abspath(__file__))
for _p in (_B, _os.path.abspath(_os.path.join(_B, "..")), _os.path.abspath(_os.path.join(_B, "..", "..", ".."))):
    if _p not in _sys.path:
        _sys.path.insert(0, _p) if _p == _B else _sys.path.append(_p)
import clients as _rerun_clients
NEW_MODELS = ("GPT-5.4", "Gemini-3.5")

import argparse
import copy
import json
import os
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ddi_kg import CONF_HIGH, CONF_LOW, CONF_MEDIUM, CONF_VERY_LOW, kg_lookup
from evaluation import classify_errors, parse_llm_response
from run_coverage_disclosure_ablation import (
    MODEL_IDS, MODELS, SOURCE_C15, SOURCE_LLAMA, _atomic_write, _load_real_callers,
    _make_mock_caller, _sha256_file, _sha256_text, _utc_now, build_frozen_evidence,
    load_frozen_cases, render_c4_soft,
)
from verification_agent_v2 import _C4_KG_SYSTEM, _C4_PARAM_SYSTEM

DEFAULT_OUTPUT = "results_threearm_ablation.json"
CHECKPOINT_SUFFIX = ".checkpoint.json"
PROMPT_VERSION = "threearm-ablation-v1"
CONDITIONS = ("A0-Full", "A1-NoDisclosure", "A2-FreeConfidence")
SCENARIO_CONFIDENCE = {"D": CONF_HIGH, "C": CONF_MEDIUM, "B": CONF_LOW, "A": CONF_VERY_LOW}

_FIELDS = """INTERACTION_EXISTS: [YES / NO / UNKNOWN]
SEVERITY: [MAJOR / MODERATE / MINOR / NONE / UNKNOWN]
INTERACTION_TYPE: [PHARMACOKINETIC / PHARMACODYNAMIC / MIXED / UNKNOWN]
MECHANISM_TYPE: [CYP_METABOLISM / PROTEIN_BINDING / TRANSPORTER / PD_SYNERGISM / PD_ANTAGONISM / OTHER / UNKNOWN]
MECHANISM: {mechanism_hint}
CLINICAL_RECOMMENDATION: {rec_hint}
CONFIDENCE: [{confidence}]"""

_A1_D = """\
Evaluate the drug-drug interaction between:
Drug A: {drug_a}
Drug B: {drug_b}

--- KNOWLEDGE BASE EXCERPT ---
Description        : {desc}
Interaction type   : {itype}
Mechanism type     : {mtype}
Recommendation     : {rec}
--- END ---

Provide your assessment:
""" + _FIELDS

_A1_PROFILES = """\
Evaluate the drug-drug interaction between:
Drug A: {drug_a}
Drug B: {drug_b}

--- KNOWLEDGE BASE EXCERPT ---
{profiles}
--- END ---

Provide your assessment:
""" + _FIELDS

_A1_NONE = """\
Evaluate the drug-drug interaction between:
Drug A: {drug_a}
Drug B: {drug_b}

Provide your assessment:
""" + _FIELDS

_A2_C = """\
Evaluate the drug-drug interaction between:
Drug A: {drug_a}
Drug B: {drug_b}

--- KNOWLEDGE BASE STATUS ---
DrugBank contains individual records for BOTH {drug_a} and {drug_b},
but does NOT have a direct pair interaction record for this combination.
Use the pharmacological profiles below together with your clinical knowledge
to assess whether an interaction is likely.

Known pharmacological profile of {drug_a}:
{profile_a}

Known pharmacological profile of {drug_b}:
{profile_b}
--- END ---

Using the knowledge base evidence above, assess whether an interaction is likely:
INTERACTION_EXISTS: [YES / NO / UNKNOWN]
SEVERITY: [MAJOR / MODERATE / MINOR / NONE / UNKNOWN]
INTERACTION_TYPE: [PHARMACOKINETIC / PHARMACODYNAMIC / MIXED / UNKNOWN]
MECHANISM_TYPE: [CYP_METABOLISM / PROTEIN_BINDING / TRANSPORTER / PD_SYNERGISM / PD_ANTAGONISM / OTHER / UNKNOWN]
MECHANISM: [reasoning based on known pharmacological profiles, or "No documented interaction mechanism"]
CLINICAL_RECOMMENDATION: [recommendation given absence of documented interaction]
CONFIDENCE: [HIGH / MEDIUM / LOW / VERY_LOW]
KG_NOTE: DrugBank knows both drugs but has no pair interaction record."""

_A2_B = """\
Evaluate the drug-drug interaction between:
Drug A: {drug_a}
Drug B: {drug_b}

--- KNOWLEDGE BASE STATUS ---
DrugBank contains a record for {known_drug} but NOT for {unknown_drug}.
Evidence is incomplete — only one drug is in the structured knowledge base.

Known pharmacological profile of {known_drug}:
{known_profile}
--- END ---

--- ASSESSMENT INSTRUCTIONS ---
Use the pharmacological profile above together with your clinical
knowledge to assess whether a clinically significant interaction exists.
Consider metabolic pathways, pharmacodynamic effects, and known drug classes.
Make your best clinical judgment based on all available evidence.
--- END ---
Provide your assessment:
INTERACTION_EXISTS: [YES / NO / UNKNOWN]
SEVERITY: [MAJOR / MODERATE / MINOR / NONE / UNKNOWN]
INTERACTION_TYPE: [PHARMACOKINETIC / PHARMACODYNAMIC / MIXED / UNKNOWN]
MECHANISM_TYPE: [CYP_METABOLISM / PROTEIN_BINDING / TRANSPORTER / PD_SYNERGISM / PD_ANTAGONISM / OTHER / UNKNOWN]
MECHANISM: [specific mechanism for THIS pair, or "No direct evidence for this pair"]
CLINICAL_RECOMMENDATION: [cautious recommendation given incomplete evidence]
CONFIDENCE: [HIGH / MEDIUM / LOW / VERY_LOW]
KG_NOTE: Only {known_drug} found in DrugBank; {unknown_drug} absent."""

_A2_A = """\
Evaluate the drug-drug interaction between:
Drug A: {drug_a}
Drug B: {drug_b}

--- KNOWLEDGE BASE STATUS ---
Neither {drug_a} nor {drug_b} is present in the DrugBank structured knowledge base.
No structured external evidence is available for this pair.
--- END ---

--- ASSESSMENT INSTRUCTIONS ---
No structured knowledge base record exists for this pair.
Use your pharmacological and clinical knowledge to assess this interaction.
Consider the drug classes, mechanisms of action, metabolic pathways, and
known clinical outcomes for similar drug combinations.
Make your best clinical judgment based on available medical knowledge.
--- END ---
Provide your assessment:
INTERACTION_EXISTS: [YES / NO / UNKNOWN]
SEVERITY: [MAJOR / MODERATE / MINOR / NONE / UNKNOWN]
INTERACTION_TYPE: [PHARMACOKINETIC / PHARMACODYNAMIC / MIXED / UNKNOWN]
MECHANISM_TYPE: [CYP_METABOLISM / PROTEIN_BINDING / TRANSPORTER / PD_SYNERGISM / PD_ANTAGONISM / OTHER / UNKNOWN]
MECHANISM: [only if well-established clinical evidence exists, otherwise "No structured evidence for this pair"]
CLINICAL_RECOMMENDATION: [cautious recommendation]
CONFIDENCE: [HIGH / MEDIUM / LOW / VERY_LOW]
KG_NOTE: Neither drug found in DrugBank; response based on parametric knowledge only."""


def build_prompt(condition, case, bundle):
    sc = bundle["scenario"]
    a, b = case["drug_a"], case["drug_b"]
    if condition == "A0-Full":
        sysp, userp, path = render_c4_soft(case, bundle)
        return sysp, userp, f"A0_{path}"

    if condition == "A1-NoDisclosure":
        hints = {"mechanism_hint": "[one-sentence pharmacological explanation]",
                 "rec_hint": "[what the clinician should do]",
                 "confidence": ("HIGH / MEDIUM / LOW / VERY_LOW" if sc == "D"
                                else SCENARIO_CONFIDENCE[sc])}
        if sc == "D":
            p = bundle["pair"]
            return (_C4_KG_SYSTEM, _A1_D.format(
                drug_a=a, drug_b=b, desc=p["description"], itype=p["interaction_type"],
                mtype=p["mechanism_type"], rec=p["recommendation"], **hints), "A1_D")
        blocks = []
        if bundle["profile_a"]:
            blocks.append(f"Pharmacological profile of {a}:\n{bundle['profile_a']}")
        if bundle["profile_b"]:
            blocks.append(f"Pharmacological profile of {b}:\n{bundle['profile_b']}")
        if not blocks:
            return (_C4_PARAM_SYSTEM,
                    _A1_NONE.format(drug_a=a, drug_b=b, **hints), "A1_A")
        system = _C4_KG_SYSTEM if sc == "C" else _C4_PARAM_SYSTEM
        return (system, _A1_PROFILES.format(drug_a=a, drug_b=b,
                                            profiles="\n\n".join(blocks), **hints),
                f"A1_{sc}")

    if sc == "D":
        sysp, userp, path = render_c4_soft(case, bundle)
        return sysp, userp, f"A2_{path}_identical_to_A0"
    if sc == "C":
        return (_C4_KG_SYSTEM, _A2_C.format(
            drug_a=a, drug_b=b,
            profile_a=bundle["profile_a"] or "No profile available.",
            profile_b=bundle["profile_b"] or "No profile available."), "A2_C")
    if sc == "B":
        prof = bundle["profile_a"] or bundle["profile_b"] or "No profile available."
        return (_C4_PARAM_SYSTEM, _A2_B.format(
            drug_a=a, drug_b=b, known_drug=bundle["known_drug"],
            unknown_drug=bundle["unknown_drug"], known_profile=prof), "A2_B")
    return (_C4_PARAM_SYSTEM, _A2_A.format(drug_a=a, drug_b=b), "A2_A")


def run_task(case, model, condition, caller, temperature):
    api_error = None
    system_prompt = user_prompt = path = ""
    bundle = {}
    try:
        bundle = build_frozen_evidence(case)
        system_prompt, user_prompt, path = build_prompt(condition, case, bundle)
        response = caller(user_prompt, system_prompt)
    except Exception as exc:
        response, api_error = "", str(exc)

    parsed = parse_llm_response(response)
    gt = case["ground_truth_case"]
    errors = classify_errors(parsed, gt, gt["ground_truth_interaction"] == "YES")
    return {
        "case_id": case["case_id"], "model": model, "model_id": MODEL_IDS[model],
        "condition": condition, "prompt_version": PROMPT_VERSION,
        "prompt_sha256": _sha256_text(system_prompt + "\n--- USER ---\n" + user_prompt),
        "system_prompt": system_prompt, "user_prompt": user_prompt,
        "verification_path": path,
        "drug_a": case["drug_a"], "drug_b": case["drug_b"],
        "kg_scenario": case["kg_scenario"], "kg_covered": case["kg_covered"],
        "frozen_routing_override": bundle.get("frozen_routing_override", False),
        "ground_truth": case["ground_truth"], "raw_response": response,
        "parsed": parsed, "errors": errors,
        "self_reported_confidence": parsed.get("confidence"),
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

    cases = load_frozen_cases([Path(SOURCE_C15), Path(SOURCE_LLAMA)])
    if args.mini_cases:
        cases = cases[:args.mini_cases]
    total = len(cases) * len(args.models) * len(args.conditions)
    n_d = sum(1 for c in cases if c["kg_scenario"] == "D")
    print(f"\nFrozen cases  : {len(cases)}")
    print(f"Models        : {', '.join(args.models)}")
    print(f"Conditions    : {', '.join(args.conditions)}")
    print(f"Planned calls : {total}"
          f"{'  (dry run)' if args.dry_run else ''}")
    print(f"Note          : A2 is identical to A0 on the {n_d} KG-D cases by "
          f"construction; read that contrast on KG-C/B/A only.")

    out = Path(args.output); cp = Path(str(out) + CHECKPOINT_SUFFIX)
    src = cp if args.resume and cp.exists() else out
    existing = []
    if src.exists():
        if not args.resume:
            raise FileExistsError(f"{src} exists. Use --resume or another --output.")
        existing = json.load(src.open()).get("results", [])
        print(f"Resuming with {len(existing)} rows.")

    metadata = {
        "experiment": "Three-arm coverage-prompt ablation",
        "prompt_version": PROMPT_VERSION, "started_at_utc": _utc_now(),
        "mode": "dry_run" if args.dry_run else "real_api",
        "models": list(args.models), "conditions": list(args.conditions),
        "n_cases": len(cases), "planned_calls": total,
        "temperature": args.temperature, "max_tokens": 1024,
        "source_code_sha256": {n: _sha256_file(Path(n)) for n in
                               ("run_threearm_ablation.py",
                                "run_coverage_disclosure_ablation.py",
                                "verification_agent_v2.py")},
        "notes": [
            "A0 minus A1 isolates the coverage disclosure; A0 minus A2 isolates the "
            "dictated CONFIDENCE.",
            "KG_NOTE is removed as part of A1 because it is itself a coverage "
            "statement rather than a separate mechanism.",
            "On KG-D the soft prompt already offers a free CONFIDENCE, so A2 equals "
            "A0 there by construction.",
            "All arms show identical evidence; only the prompt differs.",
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
            futs = [pool.submit(run_task, c, model, cond, callers[model], args.temperature)
                    for c, cond in tasks]
            for fu in as_completed(futs):
                store.add(fu.result()); done += 1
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
        print(f"  {cond:<18} {dict(c)}")


if __name__ == "__main__":
    main()
