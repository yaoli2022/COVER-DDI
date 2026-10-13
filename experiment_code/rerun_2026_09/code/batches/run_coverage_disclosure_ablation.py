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
import hashlib
import json
import os
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from ddi_kg import CONF_HIGH, CONF_LOW, CONF_MEDIUM, CONF_VERY_LOW, kg_lookup
from evaluation import classify_errors, parse_llm_response
from verification_agent_v2 import (
    _C4A_USER,
    _C4B_USER,
    _C4C_USER,
    _C4D_SOFT_USER,
    _C4_KG_SYSTEM,
    _C4_PARAM_SYSTEM,
)

SOURCE_C15 = "results_995_stratified_fixed.json"
SOURCE_LLAMA = "results_llama_only_fixed.json"
DEFAULT_OUTPUT = "results_coverage_disclosure_ablation.json"
CHECKPOINT_SUFFIX = ".checkpoint.json"
PROMPT_VERSION = "coverage-disclosure-ablation-v1"

MODELS = ("GPT-4o", "Gemini", "Grok", "Llama", "GPT-5.4", "Gemini-3.5")
MODEL_IDS = {
    "GPT-4o": "gpt-4o",
    "Gemini": "gemini-2.5-flash",
    "Grok": "grok-3",
    "Llama": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
    "GPT-5.4": "gpt-5.4-2026-03-05",
    "Gemini-3.5": "gemini-3.5-flash",
}
CONDITIONS = ("C4-SoftControl", "C12-EvidenceOnly")
EXPECTED_SCENARIOS = {"D": 303, "C": 266, "B": 325, "A": 101}
EXPECTED_LABELS = {"YES": 595, "NO": 400}
SCENARIO_CONFIDENCE = {"D": CONF_HIGH, "C": CONF_MEDIUM, "B": CONF_LOW, "A": CONF_VERY_LOW}
ALLOWED_DRIFT = {("A", "B"), ("A", "C"), ("B", "C")}

_RESPONSE_SCHEMA = """INTERACTION_EXISTS: [YES / NO / UNKNOWN]
SEVERITY: [MAJOR / MODERATE / MINOR / NONE / UNKNOWN]
INTERACTION_TYPE: [PHARMACOKINETIC / PHARMACODYNAMIC / MIXED / UNKNOWN]
MECHANISM_TYPE: [CYP_METABOLISM / PROTEIN_BINDING / TRANSPORTER / PD_SYNERGISM / PD_ANTAGONISM / OTHER / UNKNOWN]
MECHANISM: [one-sentence pharmacological explanation]
CLINICAL_RECOMMENDATION: [what the clinician should do]
CONFIDENCE: [HIGH / MEDIUM / LOW / VERY_LOW]"""

_C12_SYSTEM = (
    "You are a clinical pharmacist assistant with expertise in drug-drug interactions.\n"
    "Use any knowledge base excerpt provided together with your clinical knowledge.\n"
    "Use only the exact response format requested — no preamble or extra text."
)

_C12_USER_WITH_EVIDENCE = """\
Evaluate the drug-drug interaction between:
Drug A: {drug_a}
Drug B: {drug_b}

--- KNOWLEDGE BASE EXCERPT ---
{evidence}
--- END ---

Respond using EXACTLY this format (one line per field, no extra text):
""" + _RESPONSE_SCHEMA

_C12_USER_NO_EVIDENCE = """\
Evaluate the drug-drug interaction between:
Drug A: {drug_a}
Drug B: {drug_b}

Respond using EXACTLY this format (one line per field, no extra text):
""" + _RESPONSE_SCHEMA


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_rows(path: Path) -> list[dict]:
    with path.open() as handle:
        payload = json.load(handle)
    rows = payload.get("results", payload) if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError(f"{path} does not contain a list of raw result rows.")
    return rows


def _ground_truth_case(row: dict) -> dict:
    gt = row.get("ground_truth", {})
    return {
        "ground_truth_interaction": gt.get("interaction", "NO"),
        "ground_truth_severity": gt.get("severity", "NONE"),
        "ground_truth_itype": gt.get("itype", "NONE"),
        "ground_truth_mechanism": gt.get("mechanism", "NONE"),
    }


def load_frozen_cases(paths: list[Path]) -> list[dict]:
    cases: dict[str, dict] = {}
    signatures: dict[str, tuple] = {}
    for path in paths:
        for row in _load_rows(path):
            case_id = row.get("case_id")
            if not case_id:
                raise ValueError(f"Missing case_id in {path}.")
            gt = row.get("ground_truth", {})
            kg_meta = row.get("C4", {}).get("kg_metadata", {})
            signature = (
                row.get("drug_a"), row.get("drug_b"), row.get("kg_scenario"),
                gt.get("interaction"), gt.get("severity"),
                kg_meta.get("drug_a_in_kg"), kg_meta.get("drug_b_in_kg"),
            )
            if case_id in signatures and signatures[case_id] != signature:
                raise ValueError(f"Frozen metadata mismatch for {case_id}.")
            signatures[case_id] = signature
            if case_id not in cases:
                cases[case_id] = {
                    "case_id": case_id,
                    "drug_a": row["drug_a"],
                    "drug_b": row["drug_b"],
                    "kg_covered": row.get("kg_covered", False),
                    "kg_scenario": row["kg_scenario"],
                    "ground_truth": copy.deepcopy(row["ground_truth"]),
                    "ground_truth_case": _ground_truth_case(row),
                    "frozen_kg_metadata": copy.deepcopy(kg_meta),
                }

    ordered = [cases[cid] for cid in sorted(cases)]
    scen = Counter(c["kg_scenario"] for c in ordered)
    labels = Counter(c["ground_truth"]["interaction"] for c in ordered)
    if len(ordered) != 995 or dict(scen) != EXPECTED_SCENARIOS or dict(labels) != EXPECTED_LABELS:
        raise ValueError(
            f"Frozen case set changed: n={len(ordered)}, scenarios={dict(scen)}, "
            f"labels={dict(labels)}."
        )
    return ordered


def build_frozen_evidence(case: dict) -> dict:
    live = kg_lookup(case["drug_a"], case["drug_b"])
    frozen = case["kg_scenario"]
    override = live.scenario != frozen
    if override and (frozen, live.scenario) not in ALLOWED_DRIFT:
        raise RuntimeError(
            f"Unsafe KG drift for {case['case_id']}: archived={frozen}, live={live.scenario}."
        )

    bundle = {
        "scenario": frozen,
        "runtime_scenario": live.scenario,
        "frozen_routing_override": override,
        "kg_metadata": live.to_dict(),
        "pair": None,
        "profile_a": None,
        "profile_b": None,
        "known_drug": None,
        "unknown_drug": None,
    }

    if frozen == "D":
        bundle["pair"] = {
            "description": live.mechanism_description,
            "interaction_type": live.interaction_type,
            "mechanism_type": live.mechanism_type,
            "recommendation": live.clinical_recommendation,
        }
        return bundle

    if frozen == "C":
        bundle["profile_a"] = live.profile_a["summary"] if live.profile_a else None
        bundle["profile_b"] = live.profile_b["summary"] if live.profile_b else None
        return bundle

    if frozen == "B":
        meta = case.get("frozen_kg_metadata", {})
        a_known = meta.get("drug_a_in_kg") is True
        b_known = meta.get("drug_b_in_kg") is True
        if a_known == b_known:
            raise RuntimeError(f"Archived KG-B metadata invalid for {case['case_id']}.")
        if a_known:
            bundle["known_drug"], bundle["unknown_drug"] = case["drug_a"], case["drug_b"]
            bundle["profile_a"] = live.profile_a["summary"] if live.profile_a else None
        else:
            bundle["known_drug"], bundle["unknown_drug"] = case["drug_b"], case["drug_a"]
            bundle["profile_b"] = live.profile_b["summary"] if live.profile_b else None
        return bundle

    return bundle


def _known_profile_text(bundle: dict) -> str:
    text = bundle["profile_a"] if bundle["profile_a"] else bundle["profile_b"]
    return text if text else "No profile available."


def render_c4_soft(case: dict, bundle: dict) -> tuple[str, str, str]:
    sc = bundle["scenario"]
    if sc == "D":
        p = bundle["pair"]
        return (_C4_KG_SYSTEM, _C4D_SOFT_USER.format(
            drug_a=case["drug_a"], drug_b=case["drug_b"],
            kg_mechanism_desc=p["description"], kg_itype=p["interaction_type"],
            kg_mechanism_type=p["mechanism_type"], kg_recommendation=p["recommendation"],
        ), "KG_D_SOFT")
    if sc == "C":
        return (_C4_KG_SYSTEM, _C4C_USER.format(
            drug_a=case["drug_a"], drug_b=case["drug_b"],
            profile_a_summary=bundle["profile_a"] or "No profile available.",
            profile_b_summary=bundle["profile_b"] or "No profile available.",
        ), "KG_C")
    if sc == "B":
        return (_C4_PARAM_SYSTEM, _C4B_USER.format(
            drug_a=case["drug_a"], drug_b=case["drug_b"],
            known_drug=bundle["known_drug"], unknown_drug=bundle["unknown_drug"],
            known_profile_summary=_known_profile_text(bundle),
        ), "KG_B")
    return (_C4_PARAM_SYSTEM,
            _C4A_USER.format(drug_a=case["drug_a"], drug_b=case["drug_b"]),
            "KG_A")


def render_c12(case: dict, bundle: dict) -> tuple[str, str, str]:
    sc = bundle["scenario"]
    blocks: list[str] = []
    if sc == "D":
        p = bundle["pair"]
        blocks.append(
            f"Description        : {p['description']}\n"
            f"Interaction type   : {p['interaction_type']}\n"
            f"Mechanism type     : {p['mechanism_type']}\n"
            f"Recommendation     : {p['recommendation']}"
        )
    else:
        if bundle["profile_a"]:
            blocks.append(f"Pharmacological profile of {case['drug_a']}:\n{bundle['profile_a']}")
        if bundle["profile_b"]:
            blocks.append(f"Pharmacological profile of {case['drug_b']}:\n{bundle['profile_b']}")

    if not blocks:
        return (_C12_SYSTEM,
                _C12_USER_NO_EVIDENCE.format(drug_a=case["drug_a"], drug_b=case["drug_b"]),
                "UNIFORM_NO_EVIDENCE")
    return (_C12_SYSTEM,
            _C12_USER_WITH_EVIDENCE.format(
                drug_a=case["drug_a"], drug_b=case["drug_b"],
                evidence="\n\n".join(blocks)),
            "UNIFORM_WITH_EVIDENCE")


def _make_mock_caller(model_name: str):
    def caller(_user_prompt: str, _system_prompt: str) -> str:
        return (
            "INTERACTION_EXISTS: UNKNOWN\n"
            "SEVERITY: UNKNOWN\n"
            "INTERACTION_TYPE: UNKNOWN\n"
            "MECHANISM_TYPE: UNKNOWN\n"
            f"MECHANISM: Dry-run response for {model_name}.\n"
            "CLINICAL_RECOMMENDATION: No clinical recommendation.\n"
            "CONFIDENCE: MEDIUM"
        )
    return caller


def _load_real_callers(models: tuple[str, ...], temperature: float):
    required = {"GPT-4o": "OPENAI_API_KEY", "Gemini": "GOOGLE_API_KEY",
                "Grok": "XAI_API_KEY", "Llama": "TOGETHER_API_KEY",
                "GPT-5.4": "OPENAI_API_KEY", "Gemini-3.5": "GOOGLE_API_KEY"}
    missing = [required[m] for m in models if not os.environ.get(required[m])]
    if missing:
        raise EnvironmentError("Missing API key variables: " + ", ".join(sorted(missing)))

    import llm_clients
    import llm_clients_together

    def standard(model_name: str):
        def caller(user_prompt: str, system_prompt: str) -> str:
            r = llm_clients.call_model_safe(
                model_name, user_prompt, system_prompt, temperature=temperature)
            if r.startswith("[ERROR]") or r.startswith("[API ERROR]"):
                raise RuntimeError(r)
            return r
        return caller

    def llama(user_prompt: str, system_prompt: str) -> str:
        r = llm_clients_together.call_model_safe(
            "Llama", user_prompt, system_prompt, temperature=temperature)
        if r.startswith("[ERROR]") or r.startswith("[API ERROR]"):
            raise RuntimeError(r)
        return r

    callers = {m: standard(m) for m in models if m != "Llama"}
    for _m in models:
        if _m in NEW_MODELS:
            callers[_m] = _rerun_clients.make_caller(_m)
    if "Llama" in models:
        callers["Llama"] = llama
    return callers


def run_task(case: dict, model: str, condition: str, caller, temperature: float) -> dict:
    api_error = None
    system_prompt = user_prompt = ""
    path = ""
    bundle: dict = {}
    try:
        bundle = build_frozen_evidence(case)
        if condition == "C4-SoftControl":
            system_prompt, user_prompt, path = render_c4_soft(case, bundle)
        else:
            system_prompt, user_prompt, path = render_c12(case, bundle)
        response = caller(user_prompt, system_prompt)
    except Exception as exc:
        response = ""
        api_error = str(exc)

    parsed = parse_llm_response(response)
    if condition == "C4-SoftControl":
        parsed["confidence"] = SCENARIO_CONFIDENCE[case["kg_scenario"]]
    confidence = parsed.get("confidence")

    has_interaction = case["ground_truth_case"]["ground_truth_interaction"] == "YES"
    errors = classify_errors(parsed, case["ground_truth_case"], has_interaction)

    return {
        "case_id": case["case_id"],
        "model": model,
        "model_id": MODEL_IDS[model],
        "condition": condition,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": _sha256_text(system_prompt + "\n--- USER ---\n" + user_prompt),
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "verification_path": path,
        "drug_a": case["drug_a"],
        "drug_b": case["drug_b"],
        "kg_scenario": case["kg_scenario"],
        "kg_covered": case["kg_covered"],
        "runtime_kg_scenario": bundle.get("runtime_scenario"),
        "frozen_routing_override": bundle.get("frozen_routing_override", False),
        "kg_metadata": bundle.get("kg_metadata", {}),
        "ground_truth": case["ground_truth"],
        "raw_response": response,
        "parsed": parsed,
        "errors": errors,
        "confidence": confidence,
        "temperature": temperature,
        "max_tokens": 1024,
        "api_error": api_error,
        "completed_at_utc": _utc_now(),
    }


def _atomic_write(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as handle:
        json.dump(payload, handle, indent=2)
    tmp.replace(path)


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
            if self.pending >= 10:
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
        payload = json.load(handle)
    return payload.get("results", [])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=DEFAULT_OUTPUT)
    ap.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    ap.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    ap.add_argument("--workers", type=int, default=2,
                    help="Concurrent requests for the model currently being processed.")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Mock callers; no API traffic.")
    ap.add_argument("--mini-cases", type=int, default=0, help="Use only the first N cases.")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    source_paths = [Path(SOURCE_C15), Path(SOURCE_LLAMA)]
    missing = [str(p) for p in source_paths if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing archived raw files: " + ", ".join(missing))

    cases = load_frozen_cases(source_paths)
    if args.mini_cases:
        cases = cases[:args.mini_cases]

    print(f"\nFrozen cases           : {len(cases)}")
    print(f"Models                 : {', '.join(args.models)}")
    print(f"Conditions             : {', '.join(args.conditions)}")

    drift = []
    for case in cases:
        bundle = build_frozen_evidence(case)
        if bundle["frozen_routing_override"]:
            drift.append((case["kg_scenario"], bundle["runtime_scenario"]))
    if drift:
        print(f"Frozen routing overrides: {len(drift)} cases {dict(Counter(drift))}")
    else:
        print("Frozen routing overrides: 0")

    total = len(cases) * len(args.models) * len(args.conditions)
    print(f"Planned calls          : {total}"
          f"{'  (dry run, no API traffic)' if args.dry_run else ''}")

    output_path = Path(args.output)
    existing = _load_existing(output_path, args.resume)
    if existing:
        print(f"Resuming with {len(existing)} completed rows.")

    metadata = {
        "experiment": "coverage-disclosure ablation (a)",
        "prompt_version": PROMPT_VERSION,
        "started_at_utc": _utc_now(),
        "mode": "dry_run" if args.dry_run else "real_api",
        "models": list(args.models),
        "model_ids": {m: MODEL_IDS[m] for m in args.models},
        "conditions": list(args.conditions),
        "temperature": args.temperature,
        "max_tokens": 1024,
        "n_cases": len(cases),
        "planned_calls": total,
        "frozen_routing_overrides": len(drift),
        "archived_raw_sha256": {p.name: _sha256_file(p) for p in source_paths},
        "source_code_sha256": {
            name: _sha256_file(Path(name))
            for name in ("run_coverage_disclosure_ablation.py",
                         "verification_agent_v2.py", "ddi_kg.py", "evaluation.py")
        },
        "notes": [
            "Both conditions are called in the same run; do not compare either "
            "directly against the archived four-model tables.",
            "C4-SoftControl is the label-free soft-all policy: KG-D always uses "
            "the soft prompt, so kg_covered is never read.",
            "C12-EvidenceOnly shows identical evidence with no coverage "
            "disclosure and no dictated CONFIDENCE.",
            "Archived Out-of-KG cases have no evidence block in C12; the "
            "ablation removes explicit coverage statements, not the implicit "
            "signal of an absent evidence block.",
        ],
    }

    store = ResultStore(output_path, metadata, existing)
    callers = ({m: _make_mock_caller(m) for m in args.models} if args.dry_run
               else _load_real_callers(tuple(args.models), args.temperature))

    started = time.time()
    completed = 0
    for model in args.models:
        tasks = [(c, cond) for c in cases for cond in args.conditions
                 if (c["case_id"], model, cond) not in store.done]
        if not tasks:
            print(f"\n[{model}] already complete.")
            continue
        print(f"\n[{model}] {len(tasks)} calls with {args.workers} workers")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(run_task, case, model, cond, callers[model], args.temperature):
                    (case["case_id"], cond)
                for case, cond in tasks
            }
            for future in as_completed(futures):
                row = future.result()
                store.add(row)
                completed += 1
                if not args.quiet and completed % 25 == 0:
                    rate = completed / max(time.time() - started, 1e-9)
                    print(f"  {completed}/{total} done  ({rate:.1f} calls/s)")

    errors = [r for r in store.results if r.get("api_error")]
    store.metadata["finished_at_utc"] = _utc_now()
    store.metadata["elapsed_seconds"] = round(time.time() - started, 1)
    store.metadata["n_rows"] = len(store.results)
    store.metadata["n_api_errors"] = len(errors)
    store.finalize()

    print(f"\nSaved {len(store.results)} rows -> {output_path}")
    print(f"API errors: {len(errors)}")
    by_cond = Counter((r["condition"], r["parsed"].get("interaction_exists"))
                      for r in store.results)
    for cond in args.conditions:
        row = {k[1]: v for k, v in by_cond.items() if k[0] == cond}
        print(f"  {cond:<18} {row}")


if __name__ == "__main__":
    main()
