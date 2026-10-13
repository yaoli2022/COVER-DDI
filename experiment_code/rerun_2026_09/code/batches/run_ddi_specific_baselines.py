from __future__ import annotations

import os as _os, sys as _sys
_B = _os.path.dirname(_os.path.abspath(__file__))
for _p in (_B, _os.path.abspath(_os.path.join(_B, "..")), _os.path.abspath(_os.path.join(_B, "..", "..", ".."))):
    if _p not in _sys.path:
        _sys.path.insert(0, _p) if _p == _B else _sys.path.append(_p)
import clients as _rerun_clients
NEW_MODELS = ("GPT-5.4", "Gemini-3.5")

import argparse
import hashlib
import json
import os
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import ddi_specific_baselines as B
from evaluation import classify_errors, parse_llm_response
from run_coverage_disclosure_ablation import (
    MODEL_IDS,
    MODELS,
    SCENARIO_CONFIDENCE,
    SOURCE_C15,
    SOURCE_LLAMA,
    _atomic_write,
    _load_real_callers,
    _make_mock_caller,
    _sha256_file,
    _sha256_text,
    _utc_now,
    build_frozen_evidence,
    load_frozen_cases,
    render_c4_soft,
)
from verification_agent_v2 import _BASE_SYSTEM, _C1_USER
from ddi_kg import CONF_VERY_LOW

DEFAULT_OUTPUT = "results_ddi_specific_baselines.json"
CHECKPOINT_SUFFIX = ".checkpoint.json"
PROMPT_VERSION = "ddi-specific-baselines-v1"
CONDITIONS = ("C1-Control", "C4-SoftControl", "TextDDI", "DDI-GPT", "CBR-DDI")

_SCHEMA = """INTERACTION_EXISTS: [YES / NO / UNKNOWN]
SEVERITY: [MAJOR / MODERATE / MINOR / NONE / UNKNOWN]
INTERACTION_TYPE: [PHARMACOKINETIC / PHARMACODYNAMIC / MIXED / UNKNOWN]
MECHANISM_TYPE: [CYP_METABOLISM / PROTEIN_BINDING / TRANSPORTER / PD_SYNERGISM / PD_ANTAGONISM / OTHER / UNKNOWN]
MECHANISM: [one-sentence pharmacological explanation]
CLINICAL_RECOMMENDATION: [what the clinician should do]
CONFIDENCE: [HIGH / MEDIUM / LOW / VERY_LOW]"""

_TEXTDDI_SYSTEM = (
    "You are a clinical pharmacist assistant with expertise in drug-drug interactions.\n"
    "You are given the passages of each drug's description that are most relevant to "
    "the queried pair. Reason over the described pharmacology.\n"
    "Use only the exact response format requested — no preamble or extra text."
)
_TEXTDDI_USER = """\
Predict the drug-drug interaction between:
Drug A: {drug_a}
Drug B: {drug_b}

--- SELECTED DESCRIPTION PASSAGES ---
{context}
--- END ---

Respond using EXACTLY this format (one line per field, no extra text):
""" + _SCHEMA

_DDIGPT_SYSTEM = (
    "You are a clinical pharmacist assistant with expertise in drug-drug interactions.\n"
    "You are given the one-hop interaction neighbourhood of each drug from a "
    "biomedical knowledge graph. Reason over the graph evidence.\n"
    "Use only the exact response format requested — no preamble or extra text."
)
_DDIGPT_USER = """\
Predict the drug-drug interaction between:
Drug A: {drug_a}
Drug B: {drug_b}

--- KNOWLEDGE GRAPH NEIGHBOURHOOD ---
{context}
--- END ---

Respond using EXACTLY this format (one line per field, no extra text):
""" + _SCHEMA

_CBR_SYSTEM = (
    "You are a clinical pharmacist assistant with expertise in drug-drug interactions.\n"
    "You are given previously documented interaction cases involving drugs that are "
    "pharmacologically similar to the queried pair. Reason by analogy, and say so "
    "when the analogy does not hold.\n"
    "Use only the exact response format requested — no preamble or extra text."
)
_CBR_USER = """\
Predict the drug-drug interaction between:
Drug A: {drug_a}
Drug B: {drug_b}

--- ANALOGOUS DOCUMENTED CASES ---
{context}
--- END ---

Respond using EXACTLY this format (one line per field, no extra text):
""" + _SCHEMA


def _fmt_textddi(ctx: dict, a: str, b: str) -> str:
    blocks = []
    if ctx["drug_a_sentences"]:
        blocks.append(f"Passages for {a}:\n" +
                      "\n".join(f"- {s}" for s in ctx["drug_a_sentences"]))
    if ctx["drug_b_sentences"]:
        blocks.append(f"Passages for {b}:\n" +
                      "\n".join(f"- {s}" for s in ctx["drug_b_sentences"]))
    return "\n\n".join(blocks) if blocks else "No description passages were retrieved."


def _fmt_ddigpt(ctx: dict, a: str, b: str) -> str:
    lines = []
    for label, triples, n in ((a, ctx["triples_a"], ctx["n_neighbours_a"]),
                              (b, ctx["triples_b"], ctx["n_neighbours_b"])):
        lines.append(f"{label}: {n} one-hop interaction partners in the graph.")
        for s, rel, o, desc in triples:
            lines.append(f"  ({s}) -[{rel}]-> ({o}): {desc}")
    if ctx["shared_partners"]:
        lines.append(f"\nPartners shared by both drugs ({ctx['n_shared']} total): "
                     + ", ".join(ctx["shared_partners"]))
    if ctx["direct_pair_description"]:
        lines.append(f"\nDirect edge between the two drugs: {ctx['direct_pair_description']}")
    return "\n".join(lines) if lines else "No graph neighbourhood was retrieved."


def _fmt_cbr(ctx: dict, a: str, b: str) -> str:
    if not ctx["cases"]:
        return ("No analogous documented case was retrieved for this pair. "
                "Decide from pharmacology alone.")
    lines = []
    for i, c in enumerate(ctx["cases"], 1):
        lines.append(f"Case {i}: {c['drug_a']} + {c['drug_b']}\n"
                     f"  Documented outcome: {c['description']}")
    lines.append(f"\nDrugs similar to {a}: " + ", ".join(ctx["similar_to_a"]))
    lines.append(f"Drugs similar to {b}: " + ", ".join(ctx["similar_to_b"]))
    return "\n".join(lines)


def build_prompt(condition: str, case: dict, excluded: frozenset) -> tuple[str, str, str, dict]:
    a, b = case["drug_a"], case["drug_b"]
    if condition == "C1-Control":
        return (_BASE_SYSTEM,
                _C1_USER.format(drug_a=a, drug_b=b, confidence=CONF_VERY_LOW),
                "C1", {})
    if condition == "C4-SoftControl":
        bundle = build_frozen_evidence(case)
        sysp, userp, path = render_c4_soft(case, bundle)
        return sysp, userp, path, {"frozen_routing_override": bundle["frozen_routing_override"]}
    if condition == "TextDDI":
        ctx = B.textddi_context(a, b)
        return (_TEXTDDI_SYSTEM,
                _TEXTDDI_USER.format(drug_a=a, drug_b=b, context=_fmt_textddi(ctx, a, b)),
                "TEXTDDI",
                {"n_sentences_a": len(ctx["drug_a_sentences"]),
                 "n_sentences_b": len(ctx["drug_b_sentences"])})
    if condition == "DDI-GPT":
        ctx = B.ddigpt_context(a, b)
        return (_DDIGPT_SYSTEM,
                _DDIGPT_USER.format(drug_a=a, drug_b=b, context=_fmt_ddigpt(ctx, a, b)),
                "DDIGPT",
                {"n_neighbours_a": ctx["n_neighbours_a"], "n_neighbours_b": ctx["n_neighbours_b"],
                 "n_shared": ctx["n_shared"],
                 "direct_edge": bool(ctx["direct_pair_description"])})
    ctx = B.cbr_context(a, b, excluded)
    return (_CBR_SYSTEM,
            _CBR_USER.format(drug_a=a, drug_b=b, context=_fmt_cbr(ctx, a, b)),
            "CBR", {"n_cases": ctx["n_cases"]})


def run_task(case: dict, model: str, condition: str, caller,
             temperature: float, excluded: frozenset) -> dict:
    api_error = None
    system_prompt = user_prompt = path = ""
    retrieval: dict = {}
    try:
        system_prompt, user_prompt, path, retrieval = build_prompt(condition, case, excluded)
        response = caller(user_prompt, system_prompt)
    except Exception as exc:
        response = ""
        api_error = str(exc)

    parsed = parse_llm_response(response)
    if condition == "C4-SoftControl":
        parsed["confidence"] = SCENARIO_CONFIDENCE[case["kg_scenario"]]
    elif condition == "C1-Control":
        parsed["confidence"] = CONF_VERY_LOW

    has_interaction = case["ground_truth_case"]["ground_truth_interaction"] == "YES"
    errors = classify_errors(parsed, case["ground_truth_case"], has_interaction)
    return {
        "case_id": case["case_id"], "model": model, "model_id": MODEL_IDS[model],
        "condition": condition, "prompt_version": PROMPT_VERSION,
        "prompt_sha256": _sha256_text(system_prompt + "\n--- USER ---\n" + user_prompt),
        "system_prompt": system_prompt, "user_prompt": user_prompt,
        "verification_path": path, "retrieval_metadata": retrieval,
        "drug_a": case["drug_a"], "drug_b": case["drug_b"],
        "kg_scenario": case["kg_scenario"], "kg_covered": case["kg_covered"],
        "ground_truth": case["ground_truth"],
        "raw_response": response, "parsed": parsed, "errors": errors,
        "confidence": parsed.get("confidence"),
        "temperature": temperature, "max_tokens": 1024,
        "api_error": api_error, "completed_at_utc": _utc_now(),
    }


class ResultStore:
    def __init__(self, output_path: Path, metadata: dict, existing: list[dict]):
        self.output_path = output_path
        self.checkpoint_path = Path(str(output_path) + CHECKPOINT_SUFFIX)
        self.metadata = metadata
        self.results = existing
        self.done = {(r["case_id"], r["model"], r["condition"]) for r in existing}
        self.lock = threading.Lock()
        self.pending = 0

    def add(self, row: dict) -> None:
        with self.lock:
            key = (row["case_id"], row["model"], row["condition"])
            if key in self.done:
                return
            self.results.append(row)
            self.done.add(key)
            self.pending += 1
            if self.pending >= 25:
                _atomic_write(self.checkpoint_path, self.payload())
                self.pending = 0

    def payload(self) -> dict:
        return {"metadata": self.metadata, "results": self.results}

    def finalize(self) -> None:
        _atomic_write(self.output_path, self.payload())
        if self.checkpoint_path.exists():
            self.checkpoint_path.unlink()


def _load_existing(output_path: Path, resume: bool) -> list[dict]:
    checkpoint = Path(str(output_path) + CHECKPOINT_SUFFIX)
    source = checkpoint if resume and checkpoint.exists() else output_path
    if not source.exists():
        return []
    if not resume:
        raise FileExistsError(f"{source} exists. Use --resume or a different --output.")
    with source.open() as handle:
        return json.load(handle).get("results", [])


def main() -> None:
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

    source_paths = [Path(SOURCE_C15), Path(SOURCE_LLAMA)]
    cases = load_frozen_cases(source_paths)
    excluded = frozenset(tuple(sorted((c["drug_a"].lower(), c["drug_b"].lower())))
                         for c in cases)
    if args.mini_cases:
        cases = cases[:args.mini_cases]

    total = len(cases) * len(args.models) * len(args.conditions)
    print(f"\nFrozen cases      : {len(cases)}")
    print(f"Excluded from CBR : {len(excluded)} evaluation pairs")
    print(f"Models            : {', '.join(args.models)}")
    print(f"Conditions        : {', '.join(args.conditions)}")
    print(f"Planned calls     : {total}"
          f"{'  (dry run, no API traffic)' if args.dry_run else ''}")

    output_path = Path(args.output)
    existing = _load_existing(output_path, args.resume)
    if existing:
        print(f"Resuming with {len(existing)} completed rows.")

    metadata = {
        "experiment": "DDI-specific baselines (E9)",
        "prompt_version": PROMPT_VERSION,
        "started_at_utc": _utc_now(),
        "mode": "dry_run" if args.dry_run else "real_api",
        "models": list(args.models),
        "model_ids": {m: MODEL_IDS[m] for m in args.models},
        "conditions": list(args.conditions),
        "temperature": args.temperature, "max_tokens": 1024,
        "n_cases": len(cases), "planned_calls": total,
        "cbr_excluded_pairs": len(excluded),
        "archived_raw_sha256": {p.name: _sha256_file(p) for p in source_paths},
        "source_code_sha256": {
            n: _sha256_file(Path(n)) for n in
            ("run_ddi_specific_baselines.py", "ddi_specific_baselines.py",
             "run_coverage_disclosure_ablation.py", "verification_agent_v2.py")},
        "notes": [
            "All five conditions were called in one run; compare only within it.",
            "TextDDI/DDI-GPT/CBR-DDI are zero-shot adaptations under the paper's "
            "output schema; see ddi_specific_baselines.py for the deviations.",
            "CBR-DDI exemplars exclude every one of the 995 evaluation pairs.",
            "DDI-GPT overlaps conceptually with the paper's MindMap baseline (C7); "
            "it marks shared one-hop partners, which C7 does not.",
        ],
    }

    store = ResultStore(output_path, metadata, existing)
    callers = ({m: _make_mock_caller(m) for m in args.models} if args.dry_run
               else _load_real_callers(tuple(args.models), args.temperature))

    started, completed = time.time(), 0
    for model in args.models:
        tasks = [(c, cond) for c in cases for cond in args.conditions
                 if (c["case_id"], model, cond) not in store.done]
        if not tasks:
            print(f"\n[{model}] already complete.")
            continue
        print(f"\n[{model}] {len(tasks)} calls with {args.workers} workers")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_task, case, model, cond, callers[model],
                                   args.temperature, excluded)
                       for case, cond in tasks]
            for future in as_completed(futures):
                store.add(future.result())
                completed += 1
                if not args.quiet and completed % 50 == 0:
                    rate = completed / max(time.time() - started, 1e-9)
                    print(f"  {completed}/{total} done  ({rate:.1f} calls/s)")

    errors = [r for r in store.results if r.get("api_error")]
    store.metadata.update({
        "finished_at_utc": _utc_now(),
        "elapsed_seconds": round(time.time() - started, 1),
        "n_rows": len(store.results), "n_api_errors": len(errors)})
    store.finalize()
    print(f"\nSaved {len(store.results)} rows -> {output_path}")
    print(f"API errors: {len(errors)}")
    for cond in args.conditions:
        c = Counter(r["parsed"].get("interaction_exists")
                    for r in store.results if r["condition"] == cond)
        print(f"  {cond:<16} {dict(c)}")


if __name__ == "__main__":
    main()
