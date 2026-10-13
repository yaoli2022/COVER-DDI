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
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from ddi_kg import CONF_MEDIUM, kg_lookup
from evaluation import classify_errors, parse_llm_response
from verification_agent_v2 import _C4C_USER, _C4_KG_SYSTEM


INPUT_C15 = "results_995_stratified_fixed.json"
INPUT_LLAMA = "results_llama_only_fixed.json"
DEFAULT_OUTPUT = "results_druglevel_prompt_ablation.json"
CHECKPOINT_SUFFIX = ".checkpoint.json"
MODELS = ("GPT-4o", "Gemini", "Grok", "Llama", "GPT-5.4", "Gemini-3.5")
CONDITIONS = ("DL-Base", "DL-UA", "DL-UA-Struct")
MODEL_IDS = {
    "GPT-4o": "gpt-4o",
    "Gemini": "gemini-2.5-flash",
    "Grok": "grok-3",
    "Llama": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
    "GPT-5.4": "gpt-5.4-2026-03-05",
    "Gemini-3.5": "gemini-3.5-flash",
}

_RESPONSE_FIELDS = """INTERACTION_EXISTS: [YES / NO / UNKNOWN]
SEVERITY: [MAJOR / MODERATE / MINOR / NONE / UNKNOWN]
INTERACTION_TYPE: [PHARMACOKINETIC / PHARMACODYNAMIC / MIXED / UNKNOWN]
MECHANISM_TYPE: [CYP_METABOLISM / PROTEIN_BINDING / TRANSPORTER / PD_SYNERGISM / PD_ANTAGONISM / OTHER / UNKNOWN]
MECHANISM: [reasoning based on the supplied pharmacological profiles]
CLINICAL_RECOMMENDATION: [clinically appropriate recommendation]
CONFIDENCE: [MEDIUM]
KG_NOTE: DrugBank knows both drugs but has no pair interaction record."""

_DL_UA_USER = """Evaluate the drug-drug interaction between:
Drug A: {drug_a}
Drug B: {drug_b}

--- KNOWLEDGE BASE STATUS ---
DrugBank contains individual records for BOTH {drug_a} and {drug_b},
but does NOT have a direct pair interaction record for this combination.

Known pharmacological profile of {drug_a}:
{profile_a_summary}

Known pharmacological profile of {drug_b}:
{profile_b_summary}
--- END ---

--- ASSESSMENT RULES ---
The absence of a direct DrugBank interaction record is incomplete pair-level
coverage. It is NOT evidence that no interaction exists. Do not choose NO
solely because a direct pair record is absent.

Using only the pharmacological profiles above, internally assess:
1. shared metabolic enzymes, transporters, elimination, or protein binding;
2. potentially additive, antagonistic, or otherwise interacting
   pharmacodynamic effects; and
3. whether the supplied evidence supports YES, NO, or remains insufficient.

Return only the requested structured fields. Do not include step-by-step text.
--- END ---

{response_fields}"""

_DL_UA_STRUCT_USER = """Evaluate the drug-drug interaction between:
Drug A: {drug_a}
Drug B: {drug_b}

--- KNOWLEDGE BASE STATUS ---
DrugBank contains individual records for BOTH drugs, but no direct pair
interaction record exists for this combination.
--- END ---

--- DRUG A: {drug_a} ---
{profile_a_structured}
--- END DRUG A ---

--- DRUG B: {drug_b} ---
{profile_b_structured}
--- END DRUG B ---

--- MECHANISTIC ASSESSMENT RULES ---
The absence of a direct DrugBank interaction record is incomplete pair-level
coverage. It is NOT evidence that no interaction exists. Do not choose NO
solely because a direct pair record is absent.

Using only the supplied DrugBank profiles, internally check:
- metabolic enzymes, transporters, elimination, and protein binding;
- potential pharmacodynamic overlap, synergism, or antagonism; and
- whether the evidence supports YES, NO, or remains insufficient.

Return only the requested structured fields. Do not include step-by-step text.
--- END ---

{response_fields}"""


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


def _load_result_rows(path: Path) -> list[dict]:
    with path.open() as handle:
        payload = json.load(handle)
    rows = payload.get("results", payload) if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError(f"{path} does not contain a list of result rows.")
    return rows


def _ground_truth_case(row: dict) -> dict:
    gt = row.get("ground_truth", {})
    return {
        "ground_truth_interaction": gt.get("interaction", "NO"),
        "ground_truth_severity": gt.get("severity", "NONE"),
        "ground_truth_itype": gt.get("itype", "NONE"),
        "ground_truth_mechanism": gt.get("mechanism", "NONE"),
    }


def _build_cases(paths: list[Path], models: tuple[str, ...]) -> list[dict]:
    cases: dict[tuple[str, str], dict] = {}
    for path in paths:
        for row in _load_result_rows(path):
            model = row.get("model")
            if (model not in models and not (model == "GPT-4o" and any(_m in NEW_MODELS for _m in models))) or row.get("kg_scenario") != "C":
                continue

            case_id = row.get("case_id")
            key = (case_id, model)
            if not case_id:
                raise ValueError(f"Missing case_id in {path}.")
            if key in cases:
                raise ValueError(f"Duplicate source case for {key}.")

            cases[key] = {
                "case_id": case_id,
                "model": model,
                "drug_a": row["drug_a"],
                "drug_b": row["drug_b"],
                "ground_truth": copy.deepcopy(row.get("ground_truth", {})),
                "ground_truth_case": _ground_truth_case(row),
                "kg_covered": row.get("kg_covered", False),
                "source_result_file": path.name,
            }

    by_model: dict[str, list[dict]] = {model: [] for model in models}
    for case in cases.values():
        if case["model"] in by_model:
            by_model[case["model"]].append(case)
    _template = [c for c in cases.values() if c["model"] == "GPT-4o"]
    for _m in models:
        if _m in NEW_MODELS and not by_model[_m]:
            for c in _template:
                cc = copy.deepcopy(c); cc["model"] = _m; cc["source_result_file"] = c["source_result_file"] + " (frozen KG-C list reused)"
                by_model[_m].append(cc)

    expected_ids: set[str] | None = None
    for model, model_cases in by_model.items():
        model_cases.sort(key=lambda item: str(item["case_id"]))
        if not model_cases:
            raise ValueError(f"No KG-C cases found for model {model}.")
        ids = {item["case_id"] for item in model_cases}
        if expected_ids is None:
            expected_ids = ids
        elif ids != expected_ids:
            raise ValueError(
                f"KG-C case IDs for {model} differ from the other selected models."
            )

    total_pos = sum(
        case["ground_truth"].get("interaction") == "YES"
        for case in by_model[models[0]]
    )
    total_neg = len(by_model[models[0]]) - total_pos
    if len(by_model[models[0]]) != 266 or total_pos != 75 or total_neg != 191:
        raise ValueError(
            "Frozen KG-C subset does not match the expected 266 cases "
            f"(75 positive / 191 negative): found {len(by_model[models[0]])} "
            f"({total_pos} positive / {total_neg} negative)."
        )

    return [case for model in models for case in by_model[model]]


def _structured_profile(summary: str) -> str:
    marker = " Known interactions with: "
    pharmacology, found, interaction_context = summary.partition(marker)
    if not found:
        interaction_context = "Not separately available in the supplied profile."
    return (
        f"PHARMACOLOGY:\n{pharmacology.strip()}\n\n"
        f"KNOWN DRUGBANK INTERACTION CONTEXT:\n{interaction_context.strip()}"
    )


def _build_prompt(condition: str, case: dict, kg) -> tuple[str, str]:
    profile_a = kg.profile_a["summary"] if kg.profile_a else "No profile available."
    profile_b = kg.profile_b["summary"] if kg.profile_b else "No profile available."
    if condition == "DL-Base":
        user_prompt = _C4C_USER.format(
            drug_a=case["drug_a"],
            drug_b=case["drug_b"],
            profile_a_summary=profile_a,
            profile_b_summary=profile_b,
        )
    elif condition == "DL-UA":
        user_prompt = _DL_UA_USER.format(
            drug_a=case["drug_a"],
            drug_b=case["drug_b"],
            profile_a_summary=profile_a,
            profile_b_summary=profile_b,
            response_fields=_RESPONSE_FIELDS,
        )
    elif condition == "DL-UA-Struct":
        user_prompt = _DL_UA_STRUCT_USER.format(
            drug_a=case["drug_a"],
            drug_b=case["drug_b"],
            profile_a_structured=_structured_profile(profile_a),
            profile_b_structured=_structured_profile(profile_b),
            response_fields=_RESPONSE_FIELDS,
        )
    else:
        raise ValueError(f"Unsupported condition: {condition}")
    return _C4_KG_SYSTEM, user_prompt


def _make_mock_caller(model_name: str):
    def caller(_user_prompt: str, _system_prompt: str) -> str:
        return (
            "INTERACTION_EXISTS: UNKNOWN\n"
            "SEVERITY: UNKNOWN\n"
            "INTERACTION_TYPE: UNKNOWN\n"
            "MECHANISM_TYPE: UNKNOWN\n"
            f"MECHANISM: Dry-run response for {model_name}.\n"
            "CLINICAL_RECOMMENDATION: No clinical recommendation.\n"
            "CONFIDENCE: MEDIUM\n"
            "KG_NOTE: Dry run."
        )
    return caller


def _load_real_callers(models: tuple[str, ...], temperature: float):
    required_keys = {
        "GPT-4o": "OPENAI_API_KEY",
        "Gemini": "GOOGLE_API_KEY",
        "Grok": "XAI_API_KEY",
        "Llama": "TOGETHER_API_KEY",
        "GPT-5.4": "OPENAI_API_KEY",
        "Gemini-3.5": "GOOGLE_API_KEY",
    }
    missing = [required_keys[model] for model in models if not os.environ.get(required_keys[model])]
    if missing:
        raise EnvironmentError(
            "Missing required API key environment variables: " + ", ".join(sorted(missing))
        )

    import llm_clients
    import llm_clients_together

    def make_standard_caller(model_name: str):
        def caller(user_prompt: str, system_prompt: str) -> str:
            response = llm_clients.call_model_safe(
                model_name, user_prompt, system_prompt, temperature=temperature
            )
            if response.startswith("[ERROR]") or response.startswith("[API ERROR]"):
                raise RuntimeError(response)
            return response
        return caller

    def llama_caller(user_prompt: str, system_prompt: str) -> str:
        response = llm_clients_together.call_model_safe(
            "Llama", user_prompt, system_prompt, temperature=temperature
        )
        if response.startswith("[ERROR]") or response.startswith("[API ERROR]"):
            raise RuntimeError(response)
        return response

    callers = {model: make_standard_caller(model) for model in models if model != "Llama"}
    for _m in models:
        if _m in NEW_MODELS:
            callers[_m] = _rerun_clients.make_caller(_m)
    if "Llama" in models:
        callers["Llama"] = llama_caller
    return callers


def _task_key(case: dict, condition: str) -> tuple[str, str, str]:
    return case["case_id"], case["model"], condition


def _run_task(case: dict, condition: str, caller, temperature: float) -> dict:
    system_prompt = ""
    user_prompt = ""
    kg_metadata: dict = {}
    api_error = None
    try:
        kg = kg_lookup(case["drug_a"], case["drug_b"])
        kg_metadata = kg.to_dict()
        if kg.scenario != "C":
            raise RuntimeError(
                f"KG scenario drift for {case['case_id']}: expected C, got {kg.scenario}."
            )
        system_prompt, user_prompt = _build_prompt(condition, case, kg)
        response = caller(user_prompt, system_prompt)
    except Exception as exc:
        response = ""
        api_error = str(exc)

    parsed = parse_llm_response(response)
    parsed["confidence"] = CONF_MEDIUM
    has_interaction = case["ground_truth_case"]["ground_truth_interaction"] == "YES"
    errors = classify_errors(parsed, case["ground_truth_case"], has_interaction)
    prompt_hash = _sha256_text(system_prompt + "\n--- USER ---\n" + user_prompt)

    return {
        "case_id": case["case_id"],
        "model": case["model"],
        "model_id": MODEL_IDS[case["model"]],
        "condition": condition,
        "prompt_version": "druglevel-ablation-v1",
        "prompt_sha256": prompt_hash,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "drug_a": case["drug_a"],
        "drug_b": case["drug_b"],
        "kg_scenario": "C",
        "kg_covered": case["kg_covered"],
        "kg_metadata": kg_metadata,
        "ground_truth": case["ground_truth"],
        "raw_response": response,
        "parsed": parsed,
        "errors": errors,
        "confidence": CONF_MEDIUM,
        "temperature": temperature,
        "max_tokens": 1024,
        "source_result_file": case["source_result_file"],
        "api_error": api_error,
        "completed_at_utc": _utc_now(),
    }


def _atomic_write(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2)
    temporary.replace(path)


class ResultStore:
    def __init__(self, output_path: Path, metadata: dict, existing_results: list[dict]):
        self.output_path = output_path
        self.checkpoint_path = Path(str(output_path) + CHECKPOINT_SUFFIX)
        self.metadata = metadata
        self.results = existing_results
        self.done = {
            (row["case_id"], row["model"], row["condition"])
            for row in existing_results
        }
        self.lock = threading.Lock()
        self.new_since_checkpoint = 0

    def add(self, result: dict) -> None:
        with self.lock:
            key = (result["case_id"], result["model"], result["condition"])
            if key in self.done:
                return
            self.results.append(result)
            self.done.add(key)
            self.new_since_checkpoint += 1
            if self.new_since_checkpoint >= 10:
                self.save_checkpoint()
                self.new_since_checkpoint = 0

    def payload(self) -> dict:
        return {"metadata": self.metadata, "results": self.results}

    def save_checkpoint(self) -> None:
        _atomic_write(self.checkpoint_path, self.payload())

    def finalize(self) -> None:
        _atomic_write(self.output_path, self.payload())
        if self.checkpoint_path.exists():
            self.checkpoint_path.unlink()


def _load_existing(output_path: Path, resume: bool) -> list[dict]:
    checkpoint_path = Path(str(output_path) + CHECKPOINT_SUFFIX)
    source = checkpoint_path if resume and checkpoint_path.exists() else output_path
    if not source.exists():
        return []
    if not resume:
        raise FileExistsError(
            f"{source} already exists. Use --resume to continue it or choose --output."
        )
    with source.open() as handle:
        payload = json.load(handle)
    results = payload.get("results", [])
    if not isinstance(results, list):
        raise ValueError(f"{source} has an invalid results payload.")
    return results


def _preflight_kg(cases: list[dict]) -> None:
    for case in cases:
        kg = kg_lookup(case["drug_a"], case["drug_b"])
        if kg.scenario != "C":
            raise RuntimeError(
                "Frozen KG-C sample no longer resolves to KG-C: "
                f"{case['case_id']} ({case['drug_a']} + {case['drug_b']}) -> {kg.scenario}."
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the controlled Drug-level prompt-and-evidence ablation."
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument("--workers", type=int, default=2,
                        help="Concurrent cases per model; lower this after rate limits.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="Use deterministic mock outputs and make no API calls.")
    parser.add_argument("--mini-cases", type=int, default=0,
                        help="Run the first N frozen KG-C cases per model for a smoke test.")
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be at least 1.")
    if args.mini_cases < 0:
        parser.error("--mini-cases cannot be negative.")

    selected_models = tuple(args.models)
    selected_conditions = tuple(args.conditions)
    input_paths = [Path(INPUT_C15), Path(INPUT_LLAMA)]
    missing_inputs = [str(path) for path in input_paths if not path.exists()]
    if missing_inputs:
        raise FileNotFoundError("Missing frozen result files: " + ", ".join(missing_inputs))

    cases = _build_cases(input_paths, selected_models)
    if args.mini_cases:
        keep_ids = {
            case["case_id"]
            for case in cases
            if case["model"] == selected_models[0]
        }
        keep_ids = set(sorted(keep_ids)[:args.mini_cases])
        cases = [case for case in cases if case["case_id"] in keep_ids]

    print("=" * 72)
    print("Drug-level prompt-and-evidence ablation")
    print(f"Models     : {', '.join(selected_models)}")
    print(f"Conditions : {', '.join(selected_conditions)}")
    print(f"Cases      : {len(cases) // len(selected_models)} unique KG-C cases/model")
    print(f"Calls      : {len(cases) * len(selected_conditions)}")
    print(f"Workers    : {args.workers} per model")
    print(f"Output     : {args.output}")
    print(f"Mode       : {'DRY-RUN' if args.dry_run else 'REAL API'}")
    print("=" * 72)

    print("Checking that every frozen case still resolves to KG-C...")
    _preflight_kg(cases)

    output_path = Path(args.output)
    existing_results = _load_existing(output_path, args.resume)
    metadata = {
        "experiment": "Drug-level (KG-C) prompt-and-evidence ablation",
        "prompt_version": "druglevel-ablation-v1",
        "created_at_utc": _utc_now(),
        "models": list(selected_models),
        "conditions": list(selected_conditions),
        "temperature": args.temperature,
        "max_tokens": 1024,
        "mini_cases_per_model": args.mini_cases or None,
        "frozen_subset": {
            "kg_scenario": "C",
            "unique_cases_per_model": len(cases) // len(selected_models),
            "expected_full_subset": "266 cases (75 positive / 191 negative)",
        },
        "input_files": {
            path.name: _sha256_file(path) for path in input_paths
        },
        "notes": [
            "Only original KG-C cases are evaluated.",
            "No DDInter labels or discordant-case annotations are included in prompts.",
            "DL-Base is rerun in the same experiment for a contemporaneous comparison.",
        ],
    }
    store = ResultStore(output_path, metadata, existing_results)

    if args.dry_run:
        callers = {model: _make_mock_caller(model) for model in selected_models}
    else:
        callers = _load_real_callers(selected_models, args.temperature)

    total = len(cases) * len(selected_conditions)
    completed = len(store.done)
    print(f"Already completed: {completed}/{total}")
    started = time.monotonic()

    for model in selected_models:
        model_cases = [case for case in cases if case["model"] == model]
        pending = [
            (case, condition)
            for case in model_cases
            for condition in selected_conditions
            if _task_key(case, condition) not in store.done
        ]
        print(f"\n{model}: {len(pending)} pending calls")
        if not pending:
            continue

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(_run_task, case, condition, callers[model], args.temperature):
                (case, condition)
                for case, condition in pending
            }
            for future in as_completed(futures):
                result = future.result()
                store.add(result)
                completed += 1
                prediction = result["parsed"].get("interaction_exists", "UNKNOWN")
                status = "API_ERROR" if result["api_error"] else prediction
                print(
                    f"  [{completed:>4}/{total}] {model:<7} "
                    f"{result['condition']:<12} {result['case_id']} -> {status}"
                )

        store.save_checkpoint()

    store.finalize()
    elapsed_minutes = (time.monotonic() - started) / 60
    print(f"\nSaved {len(store.results)} rows to {output_path}")
    print(f"Elapsed: {elapsed_minutes:.1f} minutes")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError, EnvironmentError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
