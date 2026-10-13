import re
from drugbank_data import (
    MECH_CYP, MECH_PROTEIN, MECH_TRANSPORTER,
    MECH_PD_SYN, MECH_PD_ANT, MECH_OTHER,
    SEV_MAJOR, SEV_MODERATE, SEV_MINOR, SEV_NONE,
)


_FIELD_PATTERNS: dict[str, re.Pattern] = {
    "interaction_exists": re.compile(
        r"INTERACTION_EXISTS\s*:\s*(YES|NO|UNKNOWN)", re.IGNORECASE),

    "severity": re.compile(
        r"SEVERITY\s*:\s*(CONTRAINDICATED|MAJOR|MODERATE|MINOR|NONE|UNKNOWN)",
        re.IGNORECASE),

    "interaction_type": re.compile(
        r"INTERACTION_TYPE\s*:\s*(PHARMACOKINETIC|PHARMACODYNAMIC|MIXED|UNKNOWN)",
        re.IGNORECASE),

    "mechanism_type_field": re.compile(
        r"MECHANISM_TYPE\s*:\s*"
        r"(CYP_METABOLISM|PROTEIN_BINDING|TRANSPORTER|"
        r"PD_SYNERGISM|PD_ANTAGONISM|OTHER|UNKNOWN)",
        re.IGNORECASE),

    "mechanism_raw": re.compile(
        r"^MECHANISM\s*:\s*(.+?)(?=\n[A-Z][A-Z_]+\s*:|$)",
        re.IGNORECASE | re.MULTILINE | re.DOTALL),

    "clinical_recommendation": re.compile(
        r"CLINICAL_RECOMMENDATION\s*:\s*(.+?)(?=\n[A-Z][A-Z_]+\s*:|$)",
        re.IGNORECASE | re.MULTILINE | re.DOTALL),
}

_SEV_MAP: dict[str, str | None] = {
    "CONTRAINDICATED": SEV_MAJOR,
    "MAJOR":           SEV_MAJOR,
    "MODERATE":        SEV_MODERATE,
    "MINOR":           SEV_MINOR,
    "NONE":            SEV_NONE,
    "UNKNOWN":         None,
}


def parse_llm_response(response_text: str) -> dict:
    result: dict = {
        "interaction_exists":      "UNKNOWN",
        "severity":                None,
        "interaction_type":        None,
        "mechanism_type":          None,
        "mechanism_raw":           "",
        "clinical_recommendation": "",
        "parse_confidence":        "high",
    }

    for field, pattern in _FIELD_PATTERNS.items():
        m = pattern.search(response_text)
        if m:
            result[field] = m.group(1).strip()
        else:
            result["parse_confidence"] = "low"

    raw_sev        = (result.get("severity") or "UNKNOWN").upper()
    result["severity"] = _SEV_MAP.get(raw_sev, None)

    explicit_mtype  = result.pop("mechanism_type_field", None)
    raw_mech_text   = (result.get("mechanism_raw") or "").strip()

    if explicit_mtype and explicit_mtype.upper() not in ("UNKNOWN", "NONE", ""):
        result["mechanism_type"] = explicit_mtype.upper()
    elif raw_mech_text:
        result["mechanism_type"] = classify_mechanism_by_rules(raw_mech_text)
    else:
        result["mechanism_type"] = None

    return result


_MECHANISM_RULES: list[tuple[str, list[str]]] = [

    (MECH_CYP, [
        r"\bcyp\s*3a4\b", r"\bcyp\s*2d6\b", r"\bcyp\s*2c9\b", r"\bcyp\s*2c19\b",
        r"\bcyp\s*1a2\b", r"\bcyp\s*2c8\b", r"\bcyp\s*2b6\b", r"\bcyp\s*2e1\b",
        r"\bcyp\s*[0-9]+[a-z][0-9]+\b",
        r"\bcytochrome\s+p450\b",
        r"\bfirst[\s\-]pass\s+metabolism\b",
        r"\bhepatic\s+enzyme\s+induction\b",
        r"\bhepatic\s+enzyme\s+inhibition\b",
        r"\bhydroxylation\b",
        r"\bepoxide\s+hydrolase\b",
        r"\bxanthine\s+oxidase\b",
        r"\bcyp\b",
    ]),

    (MECH_TRANSPORTER, [
        r"\bp[\s\-]glycoprotein\b", r"\bp[\s\-]gp\b", r"\bpgp\b",
        r"\boatp\b", r"\boat\b", r"\boct\b",
        r"\bmdr1\b", r"\babcb1\b", r"\bbcrp\b",
        r"\brenal\s+tubular\s+secretion\b",
        r"\btubular\s+transport\b",
        r"\bintestinal\s+efflux\b",
        r"\befflux\s+transporter\b",
        r"\buptake\s+transporter\b",
        r"\btransporter\b",
    ]),

    (MECH_PROTEIN, [
        r"\bplasma\s+protein\s+binding\b",
        r"\bprotein\s+binding\s+displacement\b",
        r"\bdisplac\w+\s+(from\s+)?(plasma\s+)?protein\b",
        r"\balbumin\s+binding\b",
        r"\balbumin\s+displacement\b",
        r"\bfree\s+(drug\s+)?fraction\b",
        r"\bprotein[\s\-]bound\b",
    ]),

    (MECH_PD_SYN, [
        r"\bserotonin\s+syndrome\b", r"\bserotonergic\b", r"\bserotonin\s+excess\b",
        r"\b5[\s\-]ht\b",
        r"\bbleeding\s+risk\b", r"\bhaemorrhag\w+\b", r"\bhemorrhag\w+\b",
        r"\bantiplatelet\b", r"\bplatelet\s+inhibition\b",
        r"\brespiratory\s+depression\b",
        r"\bcns\s+depression\b",
        r"\badditive\s+sedation\b", r"\bsynergistic\s+sedation\b",
        r"\bcgmp\b", r"\bguanylate\s+cyclase\b",
        r"\bsynergistic\s+nephrotox\w+\b", r"\bsynergistic\s+ototox\w+\b",
        r"\badditive\s+nephrotox\w+\b",  r"\badditive\s+ototox\w+\b",
        r"\bhyperkala?emia\b", r"\bpotassium\s+retention\b",
        r"\badditive\s+anticholinergic\b", r"\bsynergistic\s+anticholinergic\b",
        r"\bintracranial\s+hypertension\b", r"\bpseudotumor\s+cerebri\b",
        r"\bpharmacodynamic\s+synerg\w+\b",
        r"\badditive\s+(pharmacodynamic|toxicity)\b",
        r"\bsupra[\s\-]additive\b",
    ]),

    (MECH_PD_ANT, [
        r"\bd2\s+(receptor\s+)?antagoni\w+\b",
        r"\bd2\s+(receptor\s+)?block\w+\b",
        r"\bdopamine\s+receptor\s+block\w+\b",
        r"\bpharmacodynamic\s+antagoni\w+\b",
        r"\bdirect\s+antagoni\w+\b",
        r"\btherapeutic\s+antagoni\w+\b",
        r"\bmasks?\s+(the\s+)?(symptom|sign|warning)\b",
        r"\bworsening\s+parkinson\w+\b",
        r"\boppos\w+\s+(the\s+)?(therapeutic\s+)?effect\b",
    ]),
]

_PK_FALLBACK = re.compile(
    r"\bpharmacokinetic\b"
    r"|\bbioavailability\b"
    r"|\bhalf[\s\-]life\b"
    r"|\bauc\b"
    r"|\brenal\s+clearance\b"
    r"|\bhepatic\s+clearance\b"
    r"|\bdrug\s+metabolism\b",
    re.IGNORECASE,
)


def classify_mechanism_by_rules(mechanism_text: str) -> str | None:
    text_lower = mechanism_text.lower()

    for mech_type, patterns in _MECHANISM_RULES:
        for pattern in patterns:
            if re.search(pattern, text_lower, re.IGNORECASE):
                return mech_type

    if _PK_FALLBACK.search(text_lower):
        return MECH_OTHER

    return None


def classify_errors(llm_parsed:        dict,
                    ground_truth:       dict,
                    has_interaction_gt: bool) -> dict:
    gt_interaction = "YES" if has_interaction_gt else "NO"
    gt_severity    = ground_truth.get("ground_truth_severity", "NONE")
    gt_type        = ground_truth.get("ground_truth_itype",    "NONE")
    gt_mechanism   = ground_truth.get("ground_truth_mechanism","NONE")

    llm_interaction = llm_parsed.get("interaction_exists", "UNKNOWN")
    llm_severity    = llm_parsed.get("severity")
    llm_type        = llm_parsed.get("interaction_type")
    llm_mechanism   = llm_parsed.get("mechanism_type")

    if llm_interaction == "UNKNOWN":
        detection_error   = False
        detection_abstain = True
    else:
        detection_error   = (llm_interaction != gt_interaction)
        detection_abstain = False

    severity_error   = False
    severity_abstain = False
    if has_interaction_gt and llm_interaction == "YES":
        if llm_severity is None:
            severity_abstain = True
        else:
            severity_error = (llm_severity != gt_severity)

    type_error   = False
    type_abstain = False
    if has_interaction_gt and llm_interaction == "YES" and gt_type != "NONE":
        if llm_type is None:
            type_abstain = True
        elif gt_type == "MIXED":
            type_error = llm_type not in ("PHARMACOKINETIC","PHARMACODYNAMIC","MIXED")
        else:
            type_error = (llm_type != gt_type)

    mechanism_error    = False
    mechanism_abstain  = False
    mechanism_boundary = False
    if has_interaction_gt and llm_interaction == "YES" and gt_mechanism != "NONE":
        if llm_mechanism is None:
            mechanism_boundary = True
        else:
            mechanism_error = (llm_mechanism != gt_mechanism)

    return {
        "detection_error":    detection_error,
        "severity_error":     severity_error,
        "type_error":         type_error,
        "mechanism_error":    mechanism_error,
        "detection_abstain":  detection_abstain,
        "severity_abstain":   severity_abstain,
        "type_abstain":       type_abstain,
        "mechanism_boundary": mechanism_boundary,
        "llm_interaction":    llm_interaction,
        "llm_severity":       str(llm_severity),
        "llm_type":           str(llm_type),
        "llm_mechanism":      str(llm_mechanism),
        "gt_interaction":     gt_interaction,
        "gt_severity":        gt_severity,
        "gt_type":            gt_type,
        "gt_mechanism":       gt_mechanism,
    }


LLM_JUDGE_SYSTEM = (
    "You are a clinical pharmacology expert evaluating whether an AI-generated "
    "drug interaction description correctly identifies the mechanism of action. "
    "Be precise and concise."
)

LLM_JUDGE_TEMPLATE = """\
Classify the following LLM-generated drug interaction mechanism into exactly ONE category:

Categories:
  CYP_METABOLISM   — CYP enzyme inhibition or induction (CYP3A4, CYP2D6, CYP2C9, etc.)
  PROTEIN_BINDING  — plasma protein binding displacement
  TRANSPORTER      — P-glycoprotein, OATP, OAT, or OCT transporter inhibition/induction
  PD_SYNERGISM     — pharmacodynamic additive or synergistic toxicity
  PD_ANTAGONISM    — pharmacodynamic opposing or blocking effect
  OTHER            — renal clearance, chelation, non-CYP enzyme, etc.

Drug pair : {drug_a} + {drug_b}
Ground truth mechanism : {gt_mechanism}
LLM-generated mechanism description:
\"\"\"{mechanism_text}\"\"\"

Respond using EXACTLY this format:
CLASSIFIED_AS: [one category]
MATCHES_GROUND_TRUTH: [YES / NO]
REASONING: [one sentence]"""


def build_llm_judge_prompt(drug_a:         str,
                            drug_b:         str,
                            mechanism_text: str,
                            gt_mechanism:   str) -> tuple[str, str]:
    return LLM_JUDGE_SYSTEM, LLM_JUDGE_TEMPLATE.format(
        drug_a=drug_a, drug_b=drug_b,
        mechanism_text=mechanism_text, gt_mechanism=gt_mechanism,
    )


def parse_llm_judge_response(response_text: str) -> dict:
    cat = re.search(
        r"CLASSIFIED_AS\s*:\s*"
        r"(CYP_METABOLISM|PROTEIN_BINDING|TRANSPORTER|"
        r"PD_SYNERGISM|PD_ANTAGONISM|OTHER)",
        response_text, re.IGNORECASE)
    match = re.search(r"MATCHES_GROUND_TRUTH\s*:\s*(YES|NO)",
                      response_text, re.IGNORECASE)
    return {
        "classified_as":         cat.group(1).upper() if cat else "OTHER",
        "matches_ground_truth":  (match.group(1).upper() == "YES") if match else False,
    }
