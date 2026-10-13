import re
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kpaths_kg import KPathsDB, KPathsContext


_KPATHS_SYSTEM = (
    "You are a clinical pharmacist assistant with expertise in "
    "drug-drug interactions.\n"
    "You will be provided with reasoning paths extracted from the "
    "DrugBank knowledge graph connecting two drugs.\n"
    "Use the provided paths together with your clinical knowledge "
    "to assess whether a clinically significant interaction exists "
    "between the two drugs.\n"
    "Use only the exact response format requested."
)


_KPATHS_USER = """\
Evaluate the drug-drug interaction between:
Drug A: {drug_a}
Drug B: {drug_b}

The following reasoning paths have been extracted from the DrugBank \
knowledge graph:

{path_text}

Using the reasoning paths above together with your clinical knowledge, \
assess whether a clinically significant interaction exists between \
{drug_a} and {drug_b}.

Respond using EXACTLY this format (one line per field, no extra text):
INTERACTION_EXISTS: [YES / NO / UNKNOWN]
SEVERITY: [MAJOR / MODERATE / MINOR / NONE / UNKNOWN]
INTERACTION_TYPE: [PHARMACOKINETIC / PHARMACODYNAMIC / MIXED / UNKNOWN]
MECHANISM_TYPE: [CYP_METABOLISM / PROTEIN_BINDING / TRANSPORTER / \
PD_SYNERGISM / PD_ANTAGONISM / OTHER / UNKNOWN]
MECHANISM: [one-sentence pharmacological explanation]
CLINICAL_RECOMMENDATION: [what the clinician should do]
CONFIDENCE: [HIGH / MEDIUM / LOW / VERY_LOW]\
"""


_FIELD_PATTERNS = {
    "interaction_exists": r"INTERACTION_EXISTS\s*:\s*(\S+)",
    "severity":           r"SEVERITY\s*:\s*(\S+)",
    "interaction_type":   r"INTERACTION_TYPE\s*:\s*(\S+)",
    "mechanism_type":     r"MECHANISM_TYPE\s*:\s*(\S+)",
    "mechanism_raw":      r"MECHANISM\s*:\s*(.+?)(?=\n[A-Z_]+\s*:|$)",
    "clinical_rec":       r"CLINICAL_RECOMMENDATION\s*:\s*(.+?)(?=\n[A-Z_]+\s*:|$)",
    "confidence":         r"CONFIDENCE\s*:\s*(\S+)",
}

_VALID_EXISTS   = {"YES", "NO", "UNKNOWN"}
_VALID_SEVERITY = {"MAJOR", "MODERATE", "MINOR", "NONE", "UNKNOWN"}
_VALID_TYPE     = {"PHARMACOKINETIC", "PHARMACODYNAMIC", "MIXED", "UNKNOWN"}
_VALID_MECH     = {
    "CYP_METABOLISM", "PROTEIN_BINDING", "TRANSPORTER",
    "PD_SYNERGISM", "PD_ANTAGONISM", "OTHER", "UNKNOWN"
}


def _parse_response(raw: str) -> dict:
    parsed = {}
    for field, pattern in _FIELD_PATTERNS.items():
        m = re.search(pattern, raw, re.IGNORECASE | re.DOTALL)
        parsed[field] = m.group(1).strip().upper() if m else "UNKNOWN"
    if parsed["interaction_exists"] not in _VALID_EXISTS:
        parsed["interaction_exists"] = "UNKNOWN"
    if parsed["severity"] not in _VALID_SEVERITY:
        parsed["severity"] = "UNKNOWN"
    if parsed["interaction_type"] not in _VALID_TYPE:
        parsed["interaction_type"] = "UNKNOWN"
    if parsed["mechanism_type"] not in _VALID_MECH:
        parsed["mechanism_type"] = "UNKNOWN"
    return parsed


def _classify_errors(parsed: dict, test_case: dict) -> dict:
    gt_interaction  = test_case["ground_truth_interaction"]
    gt_severity     = test_case.get("ground_truth_severity", "UNKNOWN")
    has_interaction = (gt_interaction == "YES")
    llm_exists      = parsed.get("interaction_exists", "UNKNOWN")
    llm_sev         = parsed.get("severity", "UNKNOWN")

    if llm_exists == "UNKNOWN":
        detection_error, detection_abstain = False, True
    else:
        detection_error   = (llm_exists == "YES") != has_interaction
        detection_abstain = False

    severity_error = severity_abstain = False
    if has_interaction and llm_exists == "YES":
        if llm_sev in ("UNKNOWN", "NONE", ""):
            severity_abstain = True
        elif gt_severity not in ("UNKNOWN", "NONE", ""):
            severity_error = (llm_sev != gt_severity.upper())

    return {
        "detection_error":   detection_error,
        "detection_abstain": detection_abstain,
        "severity_error":    severity_error,
        "severity_abstain":  severity_abstain,
        "llm_interaction":   llm_exists,
        "llm_severity":      llm_sev,
        "gt_interaction":    gt_interaction,
        "gt_severity":       gt_severity,
    }


class KPathsAgent:

    def __init__(self,
                 model_caller,
                 model_name: str,
                 db: KPathsDB,
                 k: int = 3):
        self.caller     = model_caller
        self.model_name = model_name
        self.db         = db
        self.k          = k

    def _call(self, user_prompt: str) -> tuple[str, bool]:
        try:
            response = self.caller(user_prompt, _KPATHS_SYSTEM)
            return response, False
        except Exception as exc:
            return f"[API ERROR] {exc}", True

    def run(self, drug_a: str, drug_b: str, test_case: dict) -> dict:
        context   = self.db.extract_paths(drug_a, drug_b, self.k)
        path_text = context.to_path_text()

        user_prompt = _KPATHS_USER.format(
            drug_a=drug_a,
            drug_b=drug_b,
            path_text=path_text,
        )

        response, had_error = self._call(user_prompt)

        parsed = _parse_response(response)
        errors = _classify_errors(parsed, test_case)

        if context.direct_found:
            confidence = "HIGH"
        elif context.k >= 2:
            confidence = "MEDIUM"
        elif context.k == 1:
            confidence = "LOW"
        else:
            confidence = "VERY_LOW"

        return {
            "case_id":     test_case["case_id"],
            "drug_a":      drug_a,
            "drug_b":      drug_b,
            "model":       self.model_name,
            "kg_covered":  test_case.get("kg_covered", False),
            "kg_scenario": test_case.get("kg_scenario", "?"),
            "condition":   "C9",
            "ground_truth": {
                "interaction": test_case["ground_truth_interaction"],
                "severity":    test_case.get("ground_truth_severity",
                                             "UNKNOWN"),
                "itype":       test_case.get("ground_truth_itype",
                                             "UNKNOWN"),
                "mechanism":   test_case.get("ground_truth_mechanism",
                                             "UNKNOWN"),
            },
            "C9": {
                "condition":     "C9",
                "raw_response":  response,
                "parsed":        parsed,
                "confidence":    confidence,
                "api_error":     had_error,
                "errors":        errors,
                "n_paths":       context.k,
                "direct_found":  context.direct_found,
                "n_direct":      sum(1 for p in context.paths
                                     if p.hop == 1),
                "n_twohop":      sum(1 for p in context.paths
                                     if p.hop == 2),
            }
        }
