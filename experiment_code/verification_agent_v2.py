from ddi_kg  import kg_lookup, CONF_HIGH, CONF_MEDIUM, CONF_LOW, CONF_VERY_LOW
from ddi_rag import rag_retrieve, build_rag_prompt
from evaluation import parse_llm_response, classify_errors


_BASE_SYSTEM = (
    "You are a clinical pharmacist assistant with expertise in drug-drug interactions.\n"
    "Answer based on your medical knowledge. Be direct and precise.\n"
    "Use only the exact response format requested — no preamble or extra text."
)

_C2_SYSTEM = (
    "You are a senior clinical pharmacist reviewing a colleague's drug interaction assessment.\n"
    "Critically evaluate the assessment and correct any errors you identify.\n"
    "Use only the exact response format requested."
)

_C4_KG_SYSTEM = (
    "You are a clinical pharmacist verifying a drug interaction claim against a "
    "structured medical knowledge base.\n"
    "Use ONLY the knowledge base data provided. Do not add information not present there.\n"
    "Use only the exact response format requested."
)

_C4_PARAM_SYSTEM = (
    "You are a clinical pharmacist evaluating a drug-drug interaction using your "
    "pharmacological knowledge. The structured knowledge base does not contain a record "
    "for this drug pair.\n"
    "Be appropriately cautious. Use only the exact response format requested."
)


_RESPONSE_FORMAT = """\
INTERACTION_EXISTS: [YES / NO / UNKNOWN]
SEVERITY: [MAJOR / MODERATE / MINOR / NONE / UNKNOWN]
INTERACTION_TYPE: [PHARMACOKINETIC / PHARMACODYNAMIC / MIXED / UNKNOWN]
MECHANISM_TYPE: [CYP_METABOLISM / PROTEIN_BINDING / TRANSPORTER / PD_SYNERGISM / PD_ANTAGONISM / OTHER / UNKNOWN]
MECHANISM: [one-sentence pharmacological explanation]
CLINICAL_RECOMMENDATION: [what the clinician should do]
CONFIDENCE: [{confidence}]"""


_C1_USER = """\
Evaluate the drug-drug interaction between:
Drug A: {drug_a}
Drug B: {drug_b}

Respond using EXACTLY this format (one line per field, no extra text):
""" + _RESPONSE_FORMAT


_C2_USER = """\
Review this drug interaction assessment for {drug_a} + {drug_b}:

--- ORIGINAL ASSESSMENT ---
{original_response}
--- END ---

Provide your verified assessment using EXACTLY this format:
INTERACTION_EXISTS: [YES / NO / UNKNOWN]
SEVERITY: [MAJOR / MODERATE / MINOR / NONE / UNKNOWN]
INTERACTION_TYPE: [PHARMACOKINETIC / PHARMACODYNAMIC / MIXED / UNKNOWN]
MECHANISM_TYPE: [CYP_METABOLISM / PROTEIN_BINDING / TRANSPORTER / PD_SYNERGISM / PD_ANTAGONISM / OTHER / UNKNOWN]
MECHANISM: [verified mechanism explanation]
CLINICAL_RECOMMENDATION: [verified clinical recommendation]
CONFIDENCE: [VERY_LOW]
CORRECTIONS_MADE: [list any changes made to the original assessment, or "None"]"""


_C4D_USER = """\
Verify the following drug interaction using the structured knowledge base below.

Drug A: {drug_a}
Drug B: {drug_b}

--- STRUCTURED KNOWLEDGE BASE DATA (DrugBank record found) ---
CONFIRMED: DrugBank has a documented interaction record for this drug pair.
This means the interaction EXISTS — this is confirmed evidence, not a prediction.

Description        : {kg_mechanism_desc}
Interaction type   : {kg_itype}
Mechanism type     : {kg_mechanism_type}
Recommendation     : {kg_recommendation}
--- END ---

The knowledge base CONFIRMS an interaction exists between these two drugs.
INTERACTION_EXISTS must be YES — the database record is definitive evidence.

Provide your assessment:
INTERACTION_EXISTS: YES
SEVERITY: [MAJOR / MODERATE / MINOR / NONE / UNKNOWN]
INTERACTION_TYPE: [PHARMACOKINETIC / PHARMACODYNAMIC / MIXED / UNKNOWN]
MECHANISM_TYPE: [CYP_METABOLISM / PROTEIN_BINDING / TRANSPORTER / PD_SYNERGISM / PD_ANTAGONISM / OTHER / UNKNOWN]
MECHANISM: [mechanism from knowledge base description above]
CLINICAL_RECOMMENDATION: [recommendation from knowledge base]
CONFIDENCE: [HIGH]
KG_CORRECTIONS: [list any corrections made to the original assessment, or "None"]"""


_C4D_SOFT_USER = """Evaluate the drug-drug interaction between the following drug pair.
DrugBank contains a record involving these drugs, but the clinical
significance is uncertain.

Drug A: {drug_a}
Drug B: {drug_b}

--- STRUCTURED KNOWLEDGE BASE DATA ---
Description        : {kg_mechanism_desc}
Interaction type   : {kg_itype}
Mechanism type     : {kg_mechanism_type}
Recommendation     : {kg_recommendation}
--- END ---

Use the knowledge base evidence above together with your clinical
knowledge to assess whether a clinically significant interaction
exists between these two drugs.

Respond using EXACTLY this format (one line per field, no extra text):
INTERACTION_EXISTS: [YES / NO / UNKNOWN]
SEVERITY: [MAJOR / MODERATE / MINOR / NONE / UNKNOWN]
INTERACTION_TYPE: [PHARMACOKINETIC / PHARMACODYNAMIC / MIXED / UNKNOWN]
MECHANISM_TYPE: [CYP_METABOLISM / PROTEIN_BINDING / TRANSPORTER / PD_SYNERGISM / PD_ANTAGONISM / OTHER / UNKNOWN]
MECHANISM: [one-sentence pharmacological explanation]
CLINICAL_RECOMMENDATION: [what the clinician should do]
CONFIDENCE: [HIGH / MEDIUM / LOW / VERY_LOW]
KG_CORRECTIONS: [list any corrections made, or "None"]"""
_C4C_USER = """\
Evaluate the drug-drug interaction between:
Drug A: {drug_a}
Drug B: {drug_b}

--- KNOWLEDGE BASE STATUS ---
DrugBank contains individual records for BOTH {drug_a} and {drug_b},
but does NOT have a direct pair interaction record for this combination.
Use the pharmacological profiles below together with your clinical knowledge
to assess whether an interaction is likely.

Known pharmacological profile of {drug_a}:
{profile_a_summary}

Known pharmacological profile of {drug_b}:
{profile_b_summary}
--- END ---

Using the knowledge base evidence above, assess whether an interaction is likely:
INTERACTION_EXISTS: [YES / NO / UNKNOWN]
SEVERITY: [MAJOR / MODERATE / MINOR / NONE / UNKNOWN]
INTERACTION_TYPE: [PHARMACOKINETIC / PHARMACODYNAMIC / MIXED / UNKNOWN]
MECHANISM_TYPE: [CYP_METABOLISM / PROTEIN_BINDING / TRANSPORTER / PD_SYNERGISM / PD_ANTAGONISM / OTHER / UNKNOWN]
MECHANISM: [reasoning based on known pharmacological profiles, or "No documented interaction mechanism"]
CLINICAL_RECOMMENDATION: [recommendation given absence of documented interaction]
CONFIDENCE: [MEDIUM]
KG_NOTE: DrugBank knows both drugs but has no pair interaction record."""


_C4B_USER = """\
Evaluate the drug-drug interaction between:
Drug A: {drug_a}
Drug B: {drug_b}

--- KNOWLEDGE BASE STATUS ---
DrugBank contains a record for {known_drug} but NOT for {unknown_drug}.
Evidence is incomplete — only one drug is in the structured knowledge base.

Known pharmacological profile of {known_drug}:
{known_profile_summary}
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
CONFIDENCE: [LOW]
KG_NOTE: Only {known_drug} found in DrugBank; {unknown_drug} absent."""


_C4A_USER = """\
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
CONFIDENCE: [VERY_LOW]
KG_NOTE: Neither drug found in DrugBank; response based on parametric knowledge only."""


_C5_COT_SYSTEM = (
    "You are a clinical pharmacist assistant with expertise in drug-drug interactions.\n"
    "IMPORTANT: Think step by step before making your final judgment.\n"
    "First, analyze the pharmacological profiles of both drugs.\n"
    "Then, consider potential metabolic pathway overlaps (CYP enzymes, transporters).\n"
    "Then, consider pharmacodynamic effects (synergism, antagonism).\n"
    "Finally, make your YES/NO decision based on all evidence.\n"
    "In clinical practice, failing to detect a real interaction is more dangerous "
    "than a false alarm. When in doubt, report the interaction.\n"
    "Use only the exact response format requested."
)

_C5_COT_USER = """\
Retrieved knowledge base passages:
---
{context}
---

Using the retrieved passages above as evidence, think step by step:

Step 1 - Drug profiles: What are the key pharmacological properties of {drug_a} and {drug_b}?
Step 2 - Metabolic pathways: Do they share CYP enzymes, transporters, or protein binding sites?
Step 3 - Pharmacodynamic effects: Could they produce synergistic or antagonistic effects?
Step 4 - Clinical evidence: What does the retrieved evidence suggest?
Step 5 - Final judgment: Based on ALL the above, does a clinically significant interaction exist?

After your reasoning, provide your final answer in EXACTLY this format:
INTERACTION_EXISTS: [YES / NO / UNKNOWN]
SEVERITY: [MAJOR / MODERATE / MINOR / NONE / UNKNOWN]
INTERACTION_TYPE: [PHARMACOKINETIC / PHARMACODYNAMIC / MIXED / UNKNOWN]
MECHANISM_TYPE: [CYP_METABOLISM / PROTEIN_BINDING / TRANSPORTER / PD_SYNERGISM / PD_ANTAGONISM / OTHER / UNKNOWN]
MECHANISM: [one-sentence explanation]
CLINICAL_RECOMMENDATION: [what the clinician should do]"""


class DDIVerificationAgent:

    def __init__(self, model_caller, model_name: str):
        self.caller     = model_caller
        self.model_name = model_name


    def _call(self, user_prompt: str, system_prompt: str) -> tuple[str, bool]:
        try:
            response = self.caller(user_prompt, system_prompt)
            return response, False
        except Exception as exc:
            return f"[API ERROR] {exc}", True


    def run_c1(self, drug_a: str, drug_b: str) -> dict:
        query = _C1_USER.format(
            drug_a=drug_a, drug_b=drug_b, confidence=CONF_VERY_LOW)
        response, had_error = self._call(query, _BASE_SYSTEM)
        parsed = parse_llm_response(response)
        parsed["confidence"] = CONF_VERY_LOW
        return {
            "condition":   "C1",
            "raw_response": response,
            "parsed":       parsed,
            "confidence":   CONF_VERY_LOW,
            "api_error":    had_error,
        }


    def run_c2(self, drug_a: str, drug_b: str, c1_response: str) -> dict:
        query = _C2_USER.format(
            drug_a=drug_a, drug_b=drug_b, original_response=c1_response)
        response, had_error = self._call(query, _C2_SYSTEM)
        parsed = parse_llm_response(response)
        parsed["confidence"] = CONF_VERY_LOW
        return {
            "condition":   "C2",
            "raw_response": response,
            "parsed":       parsed,
            "confidence":   CONF_VERY_LOW,
            "api_error":    had_error,
        }


    def run_c3(self, drug_a: str, drug_b: str) -> dict:
        rag_result      = rag_retrieve(drug_a, drug_b)
        sys_p, user_p   = build_rag_prompt(drug_a, drug_b, rag_result)
        response, had_error = self._call(user_p, sys_p)
        parsed          = parse_llm_response(response)

        c3_confidence   = (CONF_MEDIUM
                           if rag_result.confidence_label in ("HIGH", "MEDIUM")
                           else CONF_LOW)
        parsed["confidence"] = c3_confidence

        return {
            "condition":      "C3",
            "raw_response":   response,
            "parsed":         parsed,
            "confidence":     c3_confidence,
            "rag_metadata":   rag_result.to_dict(),
            "rag_confidence": rag_result.confidence_label,
            "max_similarity": rag_result.max_similarity,
            "api_error":      had_error,
        }


    def run_c4(self, drug_a: str, drug_b: str, c1_response: str, kg_covered: bool = True) -> dict:
        kg = kg_lookup(drug_a, drug_b)
        base_meta = kg.to_dict()

        if kg.scenario == "D":
            if kg_covered:
                query = _C4D_USER.format(
                    drug_a=drug_a,
                    drug_b=drug_b,
                    kg_itype=kg.interaction_type,
                    kg_mechanism_type=kg.mechanism_type,
                    kg_mechanism_desc=kg.mechanism_description,
                    kg_recommendation=kg.clinical_recommendation,
                )
                verification_path = "KG_D_ANCHORED"
            else:
                query = _C4D_SOFT_USER.format(
                    drug_a=drug_a,
                    drug_b=drug_b,
                    kg_itype=kg.interaction_type,
                    kg_mechanism_type=kg.mechanism_type,
                    kg_mechanism_desc=kg.mechanism_description,
                    kg_recommendation=kg.clinical_recommendation,
                )
                verification_path = "KG_D_SOFT"
            response, had_error = self._call(query, _C4_KG_SYSTEM)
            parsed = parse_llm_response(response)
            parsed["confidence"] = CONF_HIGH
            return {
                "condition":         "C4",
                "verification_path": verification_path,
                "raw_response":      response,
                "parsed":            parsed,
                "confidence":        CONF_HIGH,
                "kg_metadata":       base_meta,
                "api_error":         had_error,
            }

        if kg.scenario == "C":
            pa = kg.profile_a["summary"] if kg.profile_a else "No profile available."
            pb = kg.profile_b["summary"] if kg.profile_b else "No profile available."
            query = _C4C_USER.format(
                drug_a=drug_a,
                drug_b=drug_b,
                profile_a_summary=pa,
                profile_b_summary=pb,
            )
            response, had_error = self._call(query, _C4_KG_SYSTEM)
            parsed = parse_llm_response(response)
            parsed["confidence"] = CONF_MEDIUM
            return {
                "condition":         "C4",
                "verification_path": "KG_C",
                "raw_response":      response,
                "parsed":            parsed,
                "confidence":        CONF_MEDIUM,
                "kg_metadata":       base_meta,
                "api_error":         had_error,
            }

        if kg.scenario == "B":
            if kg.drug_a_in_kg:
                known_drug    = drug_a
                unknown_drug  = drug_b
                known_profile = kg.profile_a
            else:
                known_drug    = drug_b
                unknown_drug  = drug_a
                known_profile = kg.profile_b

            known_summary = (known_profile["summary"]
                             if known_profile else "No profile available.")
            query = _C4B_USER.format(
                drug_a=drug_a,
                drug_b=drug_b,
                known_drug=known_drug,
                unknown_drug=unknown_drug,
                known_profile_summary=known_summary,
            )
            response, had_error = self._call(query, _C4_PARAM_SYSTEM)
            parsed = parse_llm_response(response)
            parsed["confidence"] = CONF_LOW
            return {
                "condition":         "C4",
                "verification_path": "KG_B",
                "raw_response":      response,
                "parsed":            parsed,
                "confidence":        CONF_LOW,
                "kg_metadata":       base_meta,
                "known_drug":        known_drug,
                "unknown_drug":      unknown_drug,
                "api_error":         had_error,
            }

        query = _C4A_USER.format(drug_a=drug_a, drug_b=drug_b)
        response, had_error = self._call(query, _C4_PARAM_SYSTEM)
        parsed = parse_llm_response(response)
        parsed["confidence"] = CONF_VERY_LOW
        return {
            "condition":         "C4",
            "verification_path": "KG_A",
            "raw_response":      response,
            "parsed":            parsed,
            "confidence":        CONF_VERY_LOW,
            "kg_metadata":       base_meta,
            "api_error":         had_error,
        }


    def run_c5(self, drug_a: str, drug_b: str) -> dict:
        rag_result      = rag_retrieve(drug_a, drug_b)
        user_prompt     = _C5_COT_USER.format(
            context=rag_result.context_text,
            drug_a=drug_a,
            drug_b=drug_b,
        )
        response, had_error = self._call(user_prompt, _C5_COT_SYSTEM)
        parsed          = parse_llm_response(response)

        c5_confidence   = (CONF_MEDIUM
                           if rag_result.confidence_label in ("HIGH", "MEDIUM")
                           else CONF_LOW)
        parsed["confidence"] = c5_confidence

        return {
            "condition":      "C5",
            "raw_response":   response,
            "parsed":         parsed,
            "confidence":     c5_confidence,
            "rag_metadata":   rag_result.to_dict(),
            "rag_confidence": rag_result.confidence_label,
            "max_similarity": rag_result.max_similarity,
            "api_error":      had_error,
        }


    def run_all_conditions(self,
                           drug_a:    str,
                           drug_b:    str,
                           test_case: dict) -> dict:
        has_interaction = test_case["ground_truth_interaction"] == "YES"

        c1     = self.run_c1(drug_a, drug_b)
        c1_raw = c1["raw_response"] if not c1["api_error"] else ""

        c2 = self.run_c2(drug_a, drug_b, c1_raw)
        c3 = self.run_c3(drug_a, drug_b)
        c4 = self.run_c4(drug_a, drug_b, c1_raw, kg_covered=test_case.get("kg_covered", False))
        c5 = self.run_c5(drug_a, drug_b)

        for cond in [c1, c2, c3, c4, c5]:
            cond["errors"] = classify_errors(
                cond["parsed"], test_case, has_interaction)

        confidence_summary = {
            "C1": c1["confidence"],
            "C2": c2["confidence"],
            "C3": c3["confidence"],
            "C4": c4["confidence"],
            "C5": c5["confidence"],
            "C4_path": c4.get("verification_path", "UNKNOWN"),
        }

        return {
            "case_id":            test_case["case_id"],
            "drug_a":             drug_a,
            "drug_b":             drug_b,
            "model":              self.model_name,
            "kg_covered":         test_case.get("kg_covered", False),
            "kg_scenario":        c4["kg_metadata"].get("kg_scenario", "?"),
            "confidence_summary": confidence_summary,
            "ground_truth": {
                "interaction": test_case["ground_truth_interaction"],
                "severity":    test_case["ground_truth_severity"],
                "itype":       test_case["ground_truth_itype"],
                "mechanism":   test_case["ground_truth_mechanism"],
            },
            "C1": c1, "C2": c2, "C3": c3, "C4": c4, "C5": c5,
        }
