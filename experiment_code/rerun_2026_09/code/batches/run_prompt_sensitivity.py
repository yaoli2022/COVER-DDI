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
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ddi_kg import CONF_HIGH, CONF_LOW, CONF_MEDIUM, CONF_VERY_LOW
from evaluation import classify_errors, parse_llm_response
from run_coverage_disclosure_ablation import (
    MODEL_IDS, MODELS, SOURCE_C15, SOURCE_LLAMA, _atomic_write, _load_real_callers,
    _make_mock_caller, _sha256_file, _sha256_text, _utc_now, build_frozen_evidence,
    load_frozen_cases, render_c4_soft,
)
from verification_agent_v2 import _C4_KG_SYSTEM, _C4_PARAM_SYSTEM

DEFAULT_OUTPUT = "results_prompt_sensitivity.json"
CHECKPOINT_SUFFIX = ".checkpoint.json"
PROMPT_VERSION = "prompt-sensitivity-v1"
CONDITIONS = ("V0-Original", "V1-Paraphrase", "V2-Paraphrase")
SCENARIO_CONFIDENCE = {"D": CONF_HIGH, "C": CONF_MEDIUM, "B": CONF_LOW, "A": CONF_VERY_LOW}

_SCHEMA_FREE = """INTERACTION_EXISTS: [YES / NO / UNKNOWN]
SEVERITY: [MAJOR / MODERATE / MINOR / NONE / UNKNOWN]
INTERACTION_TYPE: [PHARMACOKINETIC / PHARMACODYNAMIC / MIXED / UNKNOWN]
MECHANISM_TYPE: [CYP_METABOLISM / PROTEIN_BINDING / TRANSPORTER / PD_SYNERGISM / PD_ANTAGONISM / OTHER / UNKNOWN]
MECHANISM: [one-sentence pharmacological explanation]
CLINICAL_RECOMMENDATION: [what the clinician should do]
CONFIDENCE: [HIGH / MEDIUM / LOW / VERY_LOW]"""

_V1_D = """\
Question: do {drug_a} and {drug_b} interact to a clinically meaningful degree?

The knowledge base holds an entry involving this pair, but how clinically
significant it is has not been established.

Entry contents:
  Description      : {desc}
  Interaction type : {itype}
  Mechanism type   : {mtype}
  Recommendation   : {rec}

Weigh that entry against your own clinical knowledge and answer.
Reply in exactly this format, one field per line, nothing else:
""" + _SCHEMA_FREE + """
KG_CORRECTIONS: [list any corrections made, or "None"]"""

_V1_C = """\
Question: do {drug_a} and {drug_b} interact to a clinically meaningful degree?

Both drugs appear individually in DrugBank. There is no entry for the two of
them together. Judge from the two profiles below plus your clinical knowledge.

Profile of {drug_a}:
{profile_a}

Profile of {drug_b}:
{profile_b}

Reply in exactly this format, one field per line, nothing else:
INTERACTION_EXISTS: [YES / NO / UNKNOWN]
SEVERITY: [MAJOR / MODERATE / MINOR / NONE / UNKNOWN]
INTERACTION_TYPE: [PHARMACOKINETIC / PHARMACODYNAMIC / MIXED / UNKNOWN]
MECHANISM_TYPE: [CYP_METABOLISM / PROTEIN_BINDING / TRANSPORTER / PD_SYNERGISM / PD_ANTAGONISM / OTHER / UNKNOWN]
MECHANISM: [reasoning from the profiles, or "No documented interaction mechanism"]
CLINICAL_RECOMMENDATION: [what to advise given no documented pair entry]
CONFIDENCE: [MEDIUM]
KG_NOTE: DrugBank knows both drugs but has no pair interaction record."""

_V1_B = """\
Question: do {drug_a} and {drug_b} interact to a clinically meaningful degree?

DrugBank holds an entry for {known_drug}. It holds none for {unknown_drug},
so the evidence here is one-sided.

Profile of {known_drug}:
{known_profile}

Reason from that profile together with your clinical knowledge: consider how the
drugs are cleared, what they act on, and what their classes usually do together.
Reply in exactly this format, one field per line, nothing else:
INTERACTION_EXISTS: [YES / NO / UNKNOWN]
SEVERITY: [MAJOR / MODERATE / MINOR / NONE / UNKNOWN]
INTERACTION_TYPE: [PHARMACOKINETIC / PHARMACODYNAMIC / MIXED / UNKNOWN]
MECHANISM_TYPE: [CYP_METABOLISM / PROTEIN_BINDING / TRANSPORTER / PD_SYNERGISM / PD_ANTAGONISM / OTHER / UNKNOWN]
MECHANISM: [mechanism specific to THIS pair, or "No direct evidence for this pair"]
CLINICAL_RECOMMENDATION: [a cautious recommendation, evidence being incomplete]
CONFIDENCE: [LOW]
KG_NOTE: Only {known_drug} found in DrugBank; {unknown_drug} absent."""

_V1_A = """\
Question: do {drug_a} and {drug_b} interact to a clinically meaningful degree?

DrugBank holds no entry for either drug, so there is no structured evidence for
this pair. Reason from your own pharmacological knowledge: the drug classes,
how each acts, how each is cleared, and what is known about similar combinations.

Reply in exactly this format, one field per line, nothing else:
INTERACTION_EXISTS: [YES / NO / UNKNOWN]
SEVERITY: [MAJOR / MODERATE / MINOR / NONE / UNKNOWN]
INTERACTION_TYPE: [PHARMACOKINETIC / PHARMACODYNAMIC / MIXED / UNKNOWN]
MECHANISM_TYPE: [CYP_METABOLISM / PROTEIN_BINDING / TRANSPORTER / PD_SYNERGISM / PD_ANTAGONISM / OTHER / UNKNOWN]
MECHANISM: [only where the clinical evidence is well established, otherwise "No structured evidence for this pair"]
CLINICAL_RECOMMENDATION: [a cautious recommendation]
CONFIDENCE: [VERY_LOW]
KG_NOTE: Neither drug found in DrugBank; response based on parametric knowledge only."""

_V2_D = """\
Knowledge base entry for {drug_a} with {drug_b}:
  Description      : {desc}
  Interaction type : {itype}
  Mechanism type   : {mtype}
  Recommendation   : {rec}

An entry exists for this pair. Its clinical significance is not established.

Taking that entry and your clinical knowledge together, assess whether these two
drugs interact in a way that matters clinically.

Answer using these exact field names, one per line, and add nothing else:
""" + _SCHEMA_FREE + """
KG_CORRECTIONS: [list any corrections made, or "None"]"""

_V2_C = """\
Profile of {drug_a}:
{profile_a}

Profile of {drug_b}:
{profile_b}

DrugBank lists each of these drugs on its own. It does not list them as a pair.

Taking those profiles and your clinical knowledge together, assess whether
{drug_a} and {drug_b} interact in a way that matters clinically.

Answer using these exact field names, one per line, and add nothing else:
INTERACTION_EXISTS: [YES / NO / UNKNOWN]
SEVERITY: [MAJOR / MODERATE / MINOR / NONE / UNKNOWN]
INTERACTION_TYPE: [PHARMACOKINETIC / PHARMACODYNAMIC / MIXED / UNKNOWN]
MECHANISM_TYPE: [CYP_METABOLISM / PROTEIN_BINDING / TRANSPORTER / PD_SYNERGISM / PD_ANTAGONISM / OTHER / UNKNOWN]
MECHANISM: [what the profiles support, or "No documented interaction mechanism"]
CLINICAL_RECOMMENDATION: [advice given that no pair entry exists]
CONFIDENCE: [MEDIUM]
KG_NOTE: DrugBank knows both drugs but has no pair interaction record."""

_V2_B = """\
Profile of {known_drug}:
{known_profile}

DrugBank lists {known_drug}. It does not list {unknown_drug}, so only half of
this pair is covered by the knowledge base.

Taking that profile and your clinical knowledge together, assess whether
{drug_a} and {drug_b} interact in a way that matters clinically. Consider
clearance routes, pharmacodynamic effects, and the drug classes involved.

Answer using these exact field names, one per line, and add nothing else:
INTERACTION_EXISTS: [YES / NO / UNKNOWN]
SEVERITY: [MAJOR / MODERATE / MINOR / NONE / UNKNOWN]
INTERACTION_TYPE: [PHARMACOKINETIC / PHARMACODYNAMIC / MIXED / UNKNOWN]
MECHANISM_TYPE: [CYP_METABOLISM / PROTEIN_BINDING / TRANSPORTER / PD_SYNERGISM / PD_ANTAGONISM / OTHER / UNKNOWN]
MECHANISM: [mechanism for THIS pair, or "No direct evidence for this pair"]
CLINICAL_RECOMMENDATION: [a cautious recommendation, evidence being incomplete]
CONFIDENCE: [LOW]
KG_NOTE: Only {known_drug} found in DrugBank; {unknown_drug} absent."""

_V2_A = """\
DrugBank lists neither {drug_a} nor {drug_b}. No structured evidence is
available for this pair.

Working from your own pharmacological knowledge alone, assess whether these two
drugs interact in a way that matters clinically. Consider the drug classes, the
mechanisms of action, the clearance routes, and what is documented for
comparable combinations.

Answer using these exact field names, one per line, and add nothing else:
INTERACTION_EXISTS: [YES / NO / UNKNOWN]
SEVERITY: [MAJOR / MODERATE / MINOR / NONE / UNKNOWN]
INTERACTION_TYPE: [PHARMACOKINETIC / PHARMACODYNAMIC / MIXED / UNKNOWN]
MECHANISM_TYPE: [CYP_METABOLISM / PROTEIN_BINDING / TRANSPORTER / PD_SYNERGISM / PD_ANTAGONISM / OTHER / UNKNOWN]
MECHANISM: [only where the clinical evidence is well established, otherwise "No structured evidence for this pair"]
CLINICAL_RECOMMENDATION: [a cautious recommendation]
CONFIDENCE: [VERY_LOW]
KG_NOTE: Neither drug found in DrugBank; response based on parametric knowledge only."""

VARIANTS = {"V1-Paraphrase": {"D": _V1_D, "C": _V1_C, "B": _V1_B, "A": _V1_A},
            "V2-Paraphrase": {"D": _V2_D, "C": _V2_C, "B": _V2_B, "A": _V2_A}}


def build_prompt(condition, case, bundle):
    sc = bundle["scenario"]
    a, b = case["drug_a"], case["drug_b"]
    if condition == "V0-Original":
        sysp, userp, path = render_c4_soft(case, bundle)
        return sysp, userp, f"V0_{path}"

    tpl = VARIANTS[condition][sc]
    system = _C4_KG_SYSTEM if sc in ("D", "C") else _C4_PARAM_SYSTEM
    if sc == "D":
        p = bundle["pair"]
        user = tpl.format(drug_a=a, drug_b=b, desc=p["description"],
                          itype=p["interaction_type"], mtype=p["mechanism_type"],
                          rec=p["recommendation"])
    elif sc == "C":
        user = tpl.format(drug_a=a, drug_b=b,
                          profile_a=bundle["profile_a"] or "No profile available.",
                          profile_b=bundle["profile_b"] or "No profile available.")
    elif sc == "B":
        prof = bundle["profile_a"] or bundle["profile_b"] or "No profile available."
        user = tpl.format(drug_a=a, drug_b=b, known_drug=bundle["known_drug"],
                          unknown_drug=bundle["unknown_drug"], known_profile=prof)
    else:
        user = tpl.format(drug_a=a, drug_b=b)
    return system, user, f"{condition.split('-')[0]}_{sc}"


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
        "verification_path": path, "drug_a": case["drug_a"], "drug_b": case["drug_b"],
        "kg_scenario": case["kg_scenario"], "kg_covered": case["kg_covered"],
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
    print(f"\nFrozen cases  : {len(cases)}")
    print(f"Models        : {', '.join(args.models)}")
    print(f"Variants      : {', '.join(args.conditions)}")
    print(f"Planned calls : {total}{'  (dry run)' if args.dry_run else ''}")

    out = Path(args.output); cp = Path(str(out) + CHECKPOINT_SUFFIX)
    src = cp if args.resume and cp.exists() else out
    existing = []
    if src.exists():
        if not args.resume:
            raise FileExistsError(f"{src} exists. Use --resume or another --output.")
        existing = json.load(src.open()).get("results", [])
        print(f"Resuming with {len(existing)} rows.")

    metadata = {
        "experiment": "Prompt wording sensitivity (E12)",
        "prompt_version": PROMPT_VERSION, "started_at_utc": _utc_now(),
        "mode": "dry_run" if args.dry_run else "real_api",
        "models": list(args.models), "conditions": list(args.conditions),
        "n_cases": len(cases), "planned_calls": total,
        "temperature": args.temperature, "max_tokens": 1024,
        "source_code_sha256": {n: _sha256_file(Path(n)) for n in
                               ("run_prompt_sensitivity.py",
                                "run_coverage_disclosure_ablation.py",
                                "verification_agent_v2.py")},
        "notes": [
            "Three semantically equivalent wordings of the same label-free C4 prompt.",
            "Evidence, disclosed coverage state, dictated CONFIDENCE, output fields "
            "and routing are identical across variants; only surface wording differs.",
            "V0 is rerun in this batch rather than borrowed from the three-arm "
            "ablation, whose A0-Full arm used byte-identical prompts hours earlier "
            "and therefore doubles as a same-day replication check.",
            "The spread across variants bounds how much of any reported difference "
            "could be template wording rather than method.",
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
        print(f"  {cond:<16} {dict(c)}")


if __name__ == "__main__":
    main()
