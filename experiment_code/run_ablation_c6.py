import sys
import os
import json
import time
import threading
import argparse
import random
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, ".")

from test_cases_v2  import get_test_cases, dataset_summary
from ddi_kg         import kg_lookup, CONF_HIGH, CONF_MEDIUM, CONF_LOW, CONF_VERY_LOW
from evaluation     import parse_llm_response

MODELS            = ["GPT-4o", "Gemini", "Grok"]
DEFAULT_OUTPUT    = "results_c6.json"
CHECKPOINT_SUFFIX = ".checkpoint.json"
MAX_WORKERS       = 5
RATE_LIMIT_SLEEP  = 0.1
CHECKPOINT_EVERY  = 10


_C6_SYSTEM_KG = (
    "You are a clinical pharmacist verifying a drug interaction claim against a "
    "structured medical knowledge base. "
    "Use ONLY the knowledge base data provided. Do not add information not present there. "
    "Use only the exact response format requested."
)

_C6_SYSTEM_PARAM = (
    "You are a clinical pharmacist evaluating a drug-drug interaction using your "
    "pharmacological knowledge. The structured knowledge base does not contain a record "
    "for this drug pair. "
    "Be appropriately cautious. Use only the exact response format requested."
)

_C6_RESPONSE_FORMAT = """
DDI_CLASS: [MAJOR / MODERATE / MINOR / NO_INTERACTION / UNKNOWN]
INTERACTION_TYPE: [PHARMACOKINETIC / PHARMACODYNAMIC / MIXED / UNKNOWN]
MECHANISM_TYPE: [CYP_METABOLISM / PROTEIN_BINDING / TRANSPORTER / PD_SYNERGISM / PD_ANTAGONISM / OTHER / UNKNOWN]
MECHANISM: [one-sentence pharmacological explanation]
CLINICAL_RECOMMENDATION: [what the clinician should do]
CONFIDENCE: [{confidence}]"""

_C6D_USER = """
Classify the drug-drug interaction severity using the structured knowledge base below.

Drug A: {drug_a}
Drug B: {drug_b}

--- STRUCTURED KNOWLEDGE BASE DATA (DrugBank record found) ---
CONFIRMED: DrugBank has a documented interaction record for this drug pair.
Description : {kg_desc}
--- END ---

Based on the knowledge base evidence, classify the interaction severity directly:
""" + _C6_RESPONSE_FORMAT

_C6C_USER = """
Classify the drug-drug interaction severity for this pair.

Drug A: {drug_a}
Drug B: {drug_b}

--- KNOWLEDGE BASE STATUS ---
DrugBank contains individual records for BOTH {drug_a} and {drug_b},
but does NOT have a direct pair interaction record for this combination.

Known pharmacological profile of {drug_a}: {profile_a}
Known pharmacological profile of {drug_b}: {profile_b}
--- END ---

Based on the pharmacological profiles, classify the interaction severity directly:
""" + _C6_RESPONSE_FORMAT

_C6B_USER = """
Classify the drug-drug interaction severity for this pair.

Drug A: {drug_a}
Drug B: {drug_b}

--- KNOWLEDGE BASE STATUS ---
DrugBank contains a record for {known_drug} but NOT for {unknown_drug}.

Known pharmacological profile of {known_drug}: {known_profile}
--- END ---

Based on available evidence, classify the interaction severity directly:
""" + _C6_RESPONSE_FORMAT

_C6A_USER = """
Classify the drug-drug interaction severity for this pair.

Drug A: {drug_a}
Drug B: {drug_b}

--- KNOWLEDGE BASE STATUS ---
Neither {drug_a} nor {drug_b} is present in the DrugBank structured knowledge base.
No structured external evidence is available.
--- END ---

Based on your pharmacological knowledge, classify the interaction severity directly:
""" + _C6_RESPONSE_FORMAT


import re

_DDI_CLASS_PATTERN = re.compile(
    r"DDI_CLASS\s*:\s*(MAJOR|MODERATE|MINOR|NO_INTERACTION|UNKNOWN)",
    re.IGNORECASE
)

def parse_c6_response(raw: str) -> dict:
    raw_upper = raw.upper()

    m = _DDI_CLASS_PATTERN.search(raw)
    ddi_class = m.group(1).upper() if m else "UNKNOWN"

    if ddi_class in ("MAJOR", "MODERATE", "MINOR"):
        interaction_exists = "YES"
        severity           = ddi_class
    elif ddi_class == "NO_INTERACTION":
        interaction_exists = "NO"
        severity           = "NONE"
    else:
        interaction_exists = "UNKNOWN"
        severity           = "UNKNOWN"

    it_m = re.search(
        r"INTERACTION_TYPE\s*:\s*(PHARMACOKINETIC|PHARMACODYNAMIC|MIXED|UNKNOWN)",
        raw, re.IGNORECASE)
    mt_m = re.search(
        r"MECHANISM_TYPE\s*:\s*(CYP_METABOLISM|PROTEIN_BINDING|TRANSPORTER|"
        r"PD_SYNERGISM|PD_ANTAGONISM|OTHER|UNKNOWN)",
        raw, re.IGNORECASE)
    conf_m = re.search(
        r"CONFIDENCE\s*:\s*(HIGH|MEDIUM|LOW|VERY_LOW)", raw, re.IGNORECASE)

    return {
        "ddi_class":         ddi_class,
        "interaction_exists": interaction_exists,
        "severity":          severity,
        "interaction_type":  it_m.group(1).upper() if it_m else "UNKNOWN",
        "mechanism_type":    mt_m.group(1).upper() if mt_m else "UNKNOWN",
        "confidence":        conf_m.group(1).upper() if conf_m else "UNKNOWN",
    }


def classify_c6_errors(parsed: dict, test_case: dict) -> dict:
    gt_interaction = test_case["ground_truth_interaction"]
    gt_severity    = test_case["ground_truth_severity"]

    pred_exists   = parsed.get("interaction_exists", "UNKNOWN")
    pred_severity = parsed.get("severity", "UNKNOWN")
    pred_class    = parsed.get("ddi_class", "UNKNOWN")

    if pred_exists == "UNKNOWN":
        detection_error = False
        detection_abstain = True
    else:
        detection_error   = (pred_exists != gt_interaction)
        detection_abstain = False

    severity_error = False
    if gt_interaction == "YES":
        if pred_severity not in ("UNKNOWN", "NONE"):
            severity_error = (pred_severity != gt_severity)

    if gt_interaction == "YES":
        gt_class = gt_severity
    else:
        gt_class = "NO_INTERACTION"

    if pred_class == "UNKNOWN":
        class_correct  = False
        class_abstain  = True
    else:
        class_correct  = (pred_class == gt_class)
        class_abstain  = False

    return {
        "detection_error":   detection_error,
        "detection_abstain": detection_abstain,
        "severity_error":    severity_error,
        "class_correct":     class_correct,
        "class_abstain":     class_abstain,
        "gt_class":          gt_class,
        "pred_class":        pred_class,
    }


class C6Agent:

    def __init__(self, model_caller, model_name: str):
        self.caller     = model_caller
        self.model_name = model_name

    def _call(self, user_prompt: str, system_prompt: str) -> tuple[str, bool]:
        try:
            response = self.caller(user_prompt, system_prompt)
            return response, False
        except Exception as exc:
            return f"[API ERROR] {exc}", True

    def run_c6(self, drug_a: str, drug_b: str) -> dict:
        kg = kg_lookup(drug_a, drug_b)

        if kg.scenario == "D":
            query = _C6D_USER.format(
                drug_a   = drug_a,
                drug_b   = drug_b,
                kg_desc  = kg.description or "",
                confidence = CONF_HIGH,
            )
            system    = _C6_SYSTEM_KG
            conf      = CONF_HIGH
            path      = "KG_D"

        elif kg.scenario == "C":
            pa = kg.profile_a["summary"] if kg.profile_a else "No profile available."
            pb = kg.profile_b["summary"] if kg.profile_b else "No profile available."
            query = _C6C_USER.format(
                drug_a    = drug_a,
                drug_b    = drug_b,
                profile_a = pa,
                profile_b = pb,
                confidence = CONF_MEDIUM,
            )
            system    = _C6_SYSTEM_KG
            conf      = CONF_MEDIUM
            path      = "KG_C"

        elif kg.scenario == "B":
            if kg.drug_a_in_kg:
                known_drug, unknown_drug = drug_a, drug_b
                known_profile = kg.profile_a
            else:
                known_drug, unknown_drug = drug_b, drug_a
                known_profile = kg.profile_b
            known_summary = known_profile["summary"] if known_profile else "No profile available."
            query = _C6B_USER.format(
                drug_a        = drug_a,
                drug_b        = drug_b,
                known_drug    = known_drug,
                unknown_drug  = unknown_drug,
                known_profile = known_summary,
                confidence    = CONF_LOW,
            )
            system    = _C6_SYSTEM_PARAM
            conf      = CONF_LOW
            path      = "KG_B"

        else:
            query = _C6A_USER.format(
                drug_a     = drug_a,
                drug_b     = drug_b,
                confidence = CONF_VERY_LOW,
            )
            system    = _C6_SYSTEM_PARAM
            conf      = CONF_VERY_LOW
            path      = "KG_A"

        response, had_error = self._call(query, system)
        parsed = parse_c6_response(response)
        parsed["confidence"] = conf

        return {
            "condition":         "C6",
            "verification_path": path,
            "raw_response":      response,
            "parsed":            parsed,
            "confidence":        conf,
            "kg_metadata":       kg.to_dict(),
            "api_error":         had_error,
        }

    def run_case(self, drug_a: str, drug_b: str, test_case: dict) -> dict:
        c6 = self.run_c6(drug_a, drug_b)
        c6["errors"] = classify_c6_errors(c6["parsed"], test_case)
        return {
            "case_id":      test_case["case_id"],
            "drug_a":       drug_a,
            "drug_b":       drug_b,
            "model":        self.model_name,
            "kg_scenario":  c6["kg_metadata"].get("kg_scenario", "?"),
            "ground_truth": {
                "interaction": test_case["ground_truth_interaction"],
                "severity":    test_case["ground_truth_severity"],
                "itype":       test_case["ground_truth_itype"],
                "mechanism":   test_case["ground_truth_mechanism"],
            },
            "C6": c6,
        }


class _SharedState:
    def __init__(self, total: int, output_path: str):
        self._lock      = threading.Lock()
        self._results   = []
        self._completed = 0
        self._errors    = 0
        self._total     = total
        self._output_path = output_path

    def add_result(self, result: dict):
        with self._lock:
            self._results.append(result)
            self._completed += 1
            if self._completed % CHECKPOINT_EVERY == 0:
                self._save_checkpoint()
            self._print_progress()

    def add_error(self):
        with self._lock:
            self._errors    += 1
            self._completed += 1
            self._print_progress()

    def _print_progress(self):
        frac   = self._completed / self._total if self._total else 0
        filled = int(40 * frac)
        bar    = "#" * filled + "." * (40 - filled)
        err    = f"  [{self._errors} errors]" if self._errors else ""
        print(f"\r  [{bar}] {self._completed}/{self._total} "
              f"({frac*100:.0f}%){err}", end="", flush=True)

    def _save_checkpoint(self):
        cp = self._output_path + CHECKPOINT_SUFFIX
        with open(cp, "w") as f:
            json.dump(self._results, f)

    def save_checkpoint(self):
        with self._lock:
            self._save_checkpoint()

    @property
    def results(self):
        with self._lock:
            return list(self._results)


def _run_one_case(tc: dict, agent: C6Agent, state: _SharedState):
    try:
        result = agent.run_case(tc["drug_a"], tc["drug_b"], tc)
        state.add_result(result)
    except Exception as exc:
        print(f"\n  [ERROR] {agent.model_name} / {tc['case_id']}: {exc}")
        state.add_error()


def run_model_c6(cases: list, model_name: str, caller,
                 already_done: set, output_path: str,
                 max_workers: int = MAX_WORKERS) -> list:
    pending = [tc for tc in cases
               if (tc["case_id"], model_name) not in already_done]
    n = len(pending)
    print(f"\n  -- {model_name}  ({n} pending / {len(cases)} total) --")
    if n == 0:
        print("  All cases complete. Skipping.")
        return []

    agent = C6Agent(caller, model_name)
    state = _SharedState(total=n, output_path=output_path)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for tc in pending:
            fut = executor.submit(_run_one_case, tc, agent, state)
            futures.append(fut)
            time.sleep(RATE_LIMIT_SLEEP)
        for fut in as_completed(futures):
            pass

    state.save_checkpoint()
    print()
    return state.results


def compute_metrics(results: list) -> dict:
    from collections import Counter

    n_total = len(results)
    pos_res = [r for r in results if r["ground_truth"]["interaction"] == "YES"]
    n_pos   = len(pos_res)

    det_errors = [r["C6"]["errors"]["detection_error"] for r in results]
    sev_errors = [r["C6"]["errors"]["severity_error"]  for r in pos_res]

    detection_error_rate = sum(det_errors) / n_total if n_total else 0
    severity_error_rate  = sum(sev_errors) / n_pos   if n_pos   else 0

    paths = Counter(r["C6"].get("verification_path", "?") for r in results)

    CLASSES = ["MAJOR", "MODERATE", "MINOR", "NO_INTERACTION"]

    gt_labels   = [r["C6"]["errors"]["gt_class"]   for r in results]
    pred_labels = [r["C6"]["errors"]["pred_class"]  for r in results]

    scored_pairs = [(g, p) for g, p in zip(gt_labels, pred_labels)
                    if p != "UNKNOWN"]
    n_scored = len(scored_pairs)
    n_correct = sum(1 for g, p in scored_pairs if g == p)
    accuracy_4class = n_correct / n_scored if n_scored else 0

    per_class = {}
    for cls in CLASSES:
        tp = sum(1 for g, p in scored_pairs if g == cls and p == cls)
        fp = sum(1 for g, p in scored_pairs if g != cls and p == cls)
        fn = sum(1 for g, p in scored_pairs if g == cls and p != cls)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)
        support   = sum(1 for g, _ in scored_pairs if g == cls)
        per_class[cls] = {
            "precision": round(precision, 4),
            "recall":    round(recall,    4),
            "f1":        round(f1,        4),
            "support":   support,
        }

    macro_f1 = sum(v["f1"] for v in per_class.values()) / len(CLASSES)

    n_s = n_scored
    if n_s > 0:
        p_o = n_correct / n_s
        p_e = sum(
            (sum(1 for g, _ in scored_pairs if g == cls) / n_s) *
            (sum(1 for _, p in scored_pairs if p == cls) / n_s)
            for cls in CLASSES
        )
        kappa = (p_o - p_e) / (1 - p_e) if (1 - p_e) > 0 else 0.0
    else:
        kappa = 0.0

    confusion = {}
    for gt_cls in CLASSES:
        confusion[gt_cls] = {}
        for pred_cls in CLASSES:
            confusion[gt_cls][pred_cls] = sum(
                1 for g, p in scored_pairs if g == gt_cls and p == pred_cls)

    n_abstain = sum(1 for p in pred_labels if p == "UNKNOWN")

    return {
        "n_total":    n_total,
        "n_positive": n_pos,
        "n_scored":   n_scored,
        "n_abstain":  n_abstain,
        "detection_error_rate": round(detection_error_rate, 4),
        "severity_error_rate":  round(severity_error_rate,  4),
        "kg_paths": {
            "KG_D": paths.get("KG_D", 0),
            "KG_C": paths.get("KG_C", 0),
            "KG_B": paths.get("KG_B", 0),
            "KG_A": paths.get("KG_A", 0),
        },
        "accuracy_4class": round(accuracy_4class, 4),
        "macro_f1":        round(macro_f1,        4),
        "cohens_kappa":    round(kappa,            4),
        "per_class":       per_class,
        "confusion_matrix": confusion,
    }


def print_metrics(metrics: dict, model_name: str = "Combined"):
    print(f"\n{'='*65}")
    print(f"  C6 ABLATION RESULTS  --  {model_name}")
    print(f"  n_total={metrics['n_total']}  "
          f"n_positive={metrics['n_positive']}  "
          f"n_scored={metrics['n_scored']}  "
          f"n_abstain={metrics['n_abstain']}")
    print(f"{'='*65}")

    print(f"\n  [Comparable with C1-C5]")
    print(f"  Detection error rate : {metrics['detection_error_rate']:.1%}")
    print(f"  Severity error rate  : {metrics['severity_error_rate']:.1%}")

    paths = metrics["kg_paths"]
    print(f"\n  C6 KG paths:")
    print(f"    Scenario D : {paths['KG_D']:>4}  [HIGH]")
    print(f"    Scenario C : {paths['KG_C']:>4}  [MEDIUM]")
    print(f"    Scenario B : {paths['KG_B']:>4}  [LOW]")
    print(f"    Scenario A : {paths['KG_A']:>4}  [VERY_LOW]")

    print(f"\n  [4-class Classification Metrics]")
    print(f"  Overall accuracy : {metrics['accuracy_4class']:.1%}")
    print(f"  Macro-F1         : {metrics['macro_f1']:.4f}")
    print(f"  Cohen's Kappa    : {metrics['cohens_kappa']:.4f}")

    print(f"\n  Per-class breakdown:")
    print(f"  {'Class':<16} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Support':>9}")
    print(f"  {'-'*55}")
    for cls, v in metrics["per_class"].items():
        print(f"  {cls:<16} {v['precision']:>10.4f} {v['recall']:>8.4f} "
              f"{v['f1']:>8.4f} {v['support']:>9}")

    print(f"\n  Confusion matrix (rows=GT, cols=Pred):")
    CLASSES = ["MAJOR", "MODERATE", "MINOR", "NO_INTERACTION"]
    header = f"  {'GT\\Pred':<16}" + "".join(f"{c[:8]:>10}" for c in CLASSES)
    print(header)
    print(f"  {'-'*56}")
    for gt_cls in CLASSES:
        row = f"  {gt_cls:<16}"
        for pred_cls in CLASSES:
            row += f"{metrics['confusion_matrix'][gt_cls][pred_cls]:>10}"
        print(row)
    print(f"{'='*65}\n")


def _make_mock_caller(model_name: str):
    _CLASSES = ["MAJOR", "MODERATE", "MINOR", "NO_INTERACTION"]
    _MECHS   = ["CYP_METABOLISM", "PROTEIN_BINDING", "TRANSPORTER",
                "PD_SYNERGISM", "PD_ANTAGONISM", "OTHER"]
    _TYPES   = ["PHARMACOKINETIC", "PHARMACODYNAMIC", "MIXED"]

    def mock_caller(user_prompt: str, system_prompt: str) -> str:
        time.sleep(0.05)
        cls  = random.choice(_CLASSES)
        mech = random.choice(_MECHS)
        itype = random.choice(_TYPES)
        return (
            f"DDI_CLASS: {cls}\n"
            f"INTERACTION_TYPE: {itype}\n"
            f"MECHANISM_TYPE: {mech}\n"
            f"MECHANISM: Mock mechanism for {model_name}.\n"
            f"CLINICAL_RECOMMENDATION: Monitor patient closely.\n"
            f"CONFIDENCE: HIGH"
        )
    return mock_caller


def _load_real_callers() -> dict:
    try:
        import llm_clients
    except ImportError:
        raise ImportError("llm_clients.py not found.")

    required = {"GPT-4o": "OPENAI_API_KEY",
                "Gemini": "GOOGLE_API_KEY",
                "Grok":   "XAI_API_KEY"}
    missing = [f"  {v} (for {k})" for k, v in required.items()
               if not os.environ.get(v)]
    if missing:
        raise EnvironmentError("Missing API keys:\n" + "\n".join(missing))

    def _make_caller(model_name):
        def caller(user_prompt, system_prompt):
            resp = llm_clients.call_model_safe(model_name, user_prompt, system_prompt)
            if resp.startswith("[ERROR]") or resp.startswith("[API ERROR]"):
                raise RuntimeError(resp)
            return resp
        return caller

    return {m: _make_caller(m) for m in MODELS}


def _load_checkpoint(output_path: str) -> list:
    cp = output_path + CHECKPOINT_SUFFIX
    if os.path.exists(cp):
        with open(cp) as f:
            data = json.load(f)
        print(f"  Resumed: {len(data)} results loaded <- {cp}")
        return data
    return []


def _delete_checkpoint(output_path: str):
    cp = output_path + CHECKPOINT_SUFFIX
    if os.path.exists(cp):
        os.remove(cp)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="C6 Ablation Runner")
    parser.add_argument("--output",  default=DEFAULT_OUTPUT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume",  action="store_true")
    parser.add_argument("--mini",    action="store_true",
                        help="First 5 cases only")
    parser.add_argument("--models",  nargs="+", default=MODELS,
                        choices=MODELS)
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    args = parser.parse_args()

    ds    = dataset_summary()
    cases = get_test_cases("all")
    if args.mini:
        cases = cases[:5]
        print(f"\n[--mini] Running {len(cases)} cases only")

    print(f"\nDataset : {ds['total']} cases  "
          f"({ds['positive']} pos, {ds['negative']} neg)")
    print(f"Models  : {', '.join(args.models)}")
    print(f"Workers : {args.workers}")
    print(f"Output  : {args.output}")
    print(f"Mode    : {'DRY-RUN (mock)' if args.dry_run else 'REAL API'}")

    if args.dry_run:
        callers = {m: _make_mock_caller(m) for m in args.models}
    else:
        try:
            callers = _load_real_callers()
            callers = {m: c for m, c in callers.items() if m in args.models}
        except (ImportError, EnvironmentError) as e:
            print(f"\n[ERROR] {e}")
            sys.exit(1)

    all_results: list = []
    already_done: set = set()

    if args.resume:
        all_results  = _load_checkpoint(args.output)
        already_done = {(r["case_id"], r["model"]) for r in all_results}
        print(f"  Skipping {len(already_done)} already-done pairs")

    start = time.time()

    for model_name in args.models:
        model_results = run_model_c6(
            cases        = cases,
            model_name   = model_name,
            caller       = callers[model_name],
            already_done = already_done,
            output_path  = args.output,
            max_workers  = args.workers,
        )
        all_results.extend(model_results)
        already_done.update((r["case_id"], r["model"]) for r in model_results)

    elapsed = time.time() - start
    print(f"\nCompleted {len(all_results)} results in {elapsed:.1f}s  "
          f"({elapsed/3600:.2f} h)")

    if not all_results:
        print("[WARN] No results.")
        sys.exit(0)

    metrics = compute_metrics(all_results)
    print_metrics(metrics, model_name="Combined (all models)")

    per_model_metrics = {}
    for model in args.models:
        model_res = [r for r in all_results if r["model"] == model]
        if model_res:
            m = compute_metrics(model_res)
            per_model_metrics[model] = m
            print_metrics(m, model_name=model)

    output_data = {
        "timestamp":        datetime.now().isoformat(),
        "mode":             "dry_run" if args.dry_run else "real_api",
        "condition":        "C6_merged_kg",
        "dataset_summary":  ds,
        "n_cases":          len(cases),
        "n_models":         len(args.models),
        "elapsed_seconds":  round(elapsed, 1),
        "metrics_combined": metrics,
        "metrics_per_model": per_model_metrics,
        "results":          all_results,
    }
    with open(args.output, "w") as f:
        json.dump(output_data, f, indent=2)
    print(f"Results saved -> {args.output}")

    _delete_checkpoint(args.output)
    print("Done.\n")
