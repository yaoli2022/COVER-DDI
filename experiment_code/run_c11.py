import json
import copy
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

from ddi_kg import kg_lookup, CONF_HIGH, CONF_MEDIUM, CONF_LOW, CONF_VERY_LOW
from ddi_rag import rag_retrieve
from evaluation import parse_llm_response
from verification_agent_v2 import DDIVerificationAgent, _C4_KG_SYSTEM, _C4_PARAM_SYSTEM
import llm_clients
import llm_clients_together

INPUT_C15    = 'results_995_stratified_fixed.json'
INPUT_LLAMA  = 'results_llama_only_fixed.json'
OUTPUT_C15   = 'results_c11_kg_rag_c15.json'
OUTPUT_LLAMA = 'results_c11_kg_rag_llama.json'
MAX_WORKERS  = 4

AGENTS = {
    'GPT-4o': DDIVerificationAgent(llm_clients.call_gpt4,  "GPT-4o"),
    'Gemini': DDIVerificationAgent(llm_clients.call_gemini, "Gemini"),
    'Grok':   DDIVerificationAgent(llm_clients.call_grok,   "Grok"),
    'Llama':  DDIVerificationAgent(llm_clients_together.call_llama, "Llama"),
}


_C11_SYSTEM = (
    "You are a clinical pharmacist evaluating a drug-drug interaction.\n"
    "You have access to BOTH a structured knowledge base (DrugBank) AND "
    "retrieved text passages from a medical corpus.\n"
    "Integrate both sources of evidence. The structured profile tells you "
    "what DrugBank knows about each drug individually; the retrieved passages "
    "may provide additional interaction-specific evidence.\n"
    "Be direct — make a clear YES or NO judgment based on all available evidence.\n"
    "Use only the exact response format requested."
)

_C11C_USER = """\
Evaluate the drug-drug interaction between:
Drug A: {drug_a}
Drug B: {drug_b}

--- STRUCTURED KNOWLEDGE BASE (DrugBank) ---
DrugBank contains individual records for BOTH drugs but NO direct pair \
interaction record.

Pharmacological profile of {drug_a}:
{profile_a_summary}

Pharmacological profile of {drug_b}:
{profile_b_summary}
--- END STRUCTURED DATA ---

--- RETRIEVED TEXT PASSAGES ---
{rag_context}
--- END RETRIEVED PASSAGES ---

Using ALL evidence above (structured profiles + retrieved passages), assess \
whether an interaction is likely. The absence of a DrugBank pair record is \
informative but not definitive — use the retrieved passages and your clinical \
knowledge to reason about possible interactions.

INTERACTION_EXISTS: [YES / NO / UNKNOWN]
SEVERITY: [MAJOR / MODERATE / MINOR / NONE / UNKNOWN]
INTERACTION_TYPE: [PHARMACOKINETIC / PHARMACODYNAMIC / MIXED / UNKNOWN]
MECHANISM_TYPE: [CYP_METABOLISM / PROTEIN_BINDING / TRANSPORTER / PD_SYNERGISM \
/ PD_ANTAGONISM / OTHER / UNKNOWN]
MECHANISM: [one-sentence explanation integrating KG and RAG evidence]
CLINICAL_RECOMMENDATION: [what the clinician should do]
CONFIDENCE: [MEDIUM]
KG_NOTE: DrugBank knows both drugs but has no pair interaction record."""

_C11B_USER = """\
Evaluate the drug-drug interaction between:
Drug A: {drug_a}
Drug B: {drug_b}

--- STRUCTURED KNOWLEDGE BASE (DrugBank) ---
DrugBank contains a record for {known_drug} but NOT for {unknown_drug}.

Known pharmacological profile of {known_drug}:
{known_profile_summary}
--- END STRUCTURED DATA ---

--- RETRIEVED TEXT PASSAGES ---
{rag_context}
--- END RETRIEVED PASSAGES ---

Using the structured profile of {known_drug} together with the retrieved \
passages and your clinical knowledge, assess this interaction. Evidence is \
incomplete — make your best clinical judgment.

INTERACTION_EXISTS: [YES / NO / UNKNOWN]
SEVERITY: [MAJOR / MODERATE / MINOR / NONE / UNKNOWN]
INTERACTION_TYPE: [PHARMACOKINETIC / PHARMACODYNAMIC / MIXED / UNKNOWN]
MECHANISM_TYPE: [CYP_METABOLISM / PROTEIN_BINDING / TRANSPORTER / PD_SYNERGISM \
/ PD_ANTAGONISM / OTHER / UNKNOWN]
MECHANISM: [specific mechanism for this pair, or "No direct evidence for this pair"]
CLINICAL_RECOMMENDATION: [cautious recommendation given incomplete evidence]
CONFIDENCE: [LOW]
KG_NOTE: Only {known_drug} found in DrugBank; {unknown_drug} absent."""

_C11A_USER = """\
Evaluate the drug-drug interaction between:
Drug A: {drug_a}
Drug B: {drug_b}

--- KNOWLEDGE BASE STATUS ---
Neither drug is present in the DrugBank structured knowledge base.
--- END ---

--- RETRIEVED TEXT PASSAGES ---
{rag_context}
--- END RETRIEVED PASSAGES ---

No structured record exists for this pair. Use the retrieved passages together \
with your pharmacological knowledge to assess this interaction.

INTERACTION_EXISTS: [YES / NO / UNKNOWN]
SEVERITY: [MAJOR / MODERATE / MINOR / NONE / UNKNOWN]
INTERACTION_TYPE: [PHARMACOKINETIC / PHARMACODYNAMIC / MIXED / UNKNOWN]
MECHANISM_TYPE: [CYP_METABOLISM / PROTEIN_BINDING / TRANSPORTER / PD_SYNERGISM \
/ PD_ANTAGONISM / OTHER / UNKNOWN]
MECHANISM: [based on retrieved evidence or parametric knowledge]
CLINICAL_RECOMMENDATION: [cautious recommendation]
CONFIDENCE: [VERY_LOW]
KG_NOTE: Neither drug found in DrugBank; response based on RAG + parametric knowledge."""


def run_one_c11(case_id, drug_a, drug_b, model_name, gt):
    try:
        agent = AGENTS[model_name]
        kg    = kg_lookup(drug_a, drug_b)
        rag   = rag_retrieve(drug_a, drug_b)

        if kg.scenario == "C":
            pa = kg.profile_a["summary"] if kg.profile_a else "No profile available."
            pb = kg.profile_b["summary"] if kg.profile_b else "No profile available."
            query = _C11C_USER.format(
                drug_a=drug_a,
                drug_b=drug_b,
                profile_a_summary=pa,
                profile_b_summary=pb,
                rag_context=rag.context_text,
            )
            system        = _C11_SYSTEM
            conf          = CONF_MEDIUM
            vpath         = "KG_C_RAG"

        elif kg.scenario == "B":
            if kg.drug_a_in_kg:
                known_drug, unknown_drug = drug_a, drug_b
                known_profile = kg.profile_a
            else:
                known_drug, unknown_drug = drug_b, drug_a
                known_profile = kg.profile_b

            known_summary = (known_profile["summary"]
                             if known_profile else "No profile available.")
            query = _C11B_USER.format(
                drug_a=drug_a,
                drug_b=drug_b,
                known_drug=known_drug,
                unknown_drug=unknown_drug,
                known_profile_summary=known_summary,
                rag_context=rag.context_text,
            )
            system        = _C11_SYSTEM
            conf          = CONF_LOW
            vpath         = "KG_B_RAG"

        else:
            query = _C11A_USER.format(
                drug_a=drug_a,
                drug_b=drug_b,
                rag_context=rag.context_text,
            )
            system        = _C11_SYSTEM
            conf          = CONF_VERY_LOW
            vpath         = "KG_A_RAG"

        response, had_error = agent._call(query, system)
        parsed = parse_llm_response(response)
        parsed["confidence"] = conf

        gt_interaction  = gt.get('interaction', 'NO')
        gt_severity     = gt.get('severity', 'NONE')
        llm_interaction = parsed.get('interaction_exists', 'UNKNOWN')
        llm_severity    = parsed.get('severity', 'NONE') or 'NONE'

        detection_error   = (llm_interaction not in ('UNKNOWN', None) and
                             llm_interaction != gt_interaction)
        severity_error    = (llm_interaction == 'YES' and
                             gt_interaction  == 'YES' and
                             llm_severity not in ('NONE', 'UNKNOWN', None) and
                             llm_severity != gt_severity)
        detection_abstain = llm_interaction in ('UNKNOWN', None)

        errors = {
            'detection_error':   detection_error,
            'severity_error':    severity_error,
            'type_error':        False,
            'mechanism_error':   False,
            'detection_abstain': detection_abstain,
            'severity_abstain':  llm_severity in ('NONE', 'UNKNOWN', None),
            'type_abstain':      False,
            'mechanism_boundary': False,
            'llm_interaction':   llm_interaction,
            'llm_severity':      str(llm_severity),
            'llm_type':          parsed.get('interaction_type', 'UNKNOWN'),
            'llm_mechanism':     parsed.get('mechanism_type', 'UNKNOWN'),
            'gt_interaction':    gt_interaction,
            'gt_severity':       gt_severity,
            'gt_type':           gt.get('itype', 'NONE'),
            'gt_mechanism':      gt.get('mechanism', 'NONE'),
        }

        return case_id, model_name, {
            'verification_path': vpath,
            'raw_response':      response,
            'parsed':            parsed,
            'confidence':        conf,
            'errors':            errors,
            'kg_metadata':       kg.to_dict(),
            'rag_metadata':      rag.to_dict(),
            'rag_sim':           round(rag.max_similarity, 4),
            'api_error':         had_error,
        }

    except Exception as e:
        gt_interaction = gt.get('interaction', 'NO')
        gt_severity    = gt.get('severity', 'NONE')
        return case_id, model_name, {
            'verification_path': 'ERROR',
            'raw_response':      '',
            'parsed':            {},
            'confidence':        CONF_VERY_LOW,
            'errors': {
                'detection_error':   False,
                'severity_error':    False,
                'type_error':        False,
                'mechanism_error':   False,
                'detection_abstain': True,
                'severity_abstain':  True,
                'type_abstain':      False,
                'mechanism_boundary': False,
                'llm_interaction':   'UNKNOWN',
                'llm_severity':      'NONE',
                'llm_type':          'UNKNOWN',
                'llm_mechanism':     'UNKNOWN',
                'gt_interaction':    gt_interaction,
                'gt_severity':       gt_severity,
                'gt_type':           gt.get('itype', 'NONE'),
                'gt_mechanism':      gt.get('mechanism', 'NONE'),
            },
            'kg_metadata':  {},
            'rag_metadata': {},
            'rag_sim':      0.0,
            'api_error':    str(e),
        }


def main(mini=False):
    print("=" * 70)
    print("  C11: KG+RAG Coverage-Aware Hybrid")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    def load(path):
        with open(path) as f:
            data = json.load(f)
        return data, (data.get('results', data)
                      if isinstance(data, dict) else data)

    data_c15,   results_c15   = load(INPUT_C15)
    data_llama, results_llama = load(INPUT_LLAMA)
    all_results = results_c15 + results_llama

    d_cases  = [r for r in all_results if r.get('kg_scenario') == 'D']
    nond_cases = [r for r in all_results if r.get('kg_scenario') != 'D']

    print(f"\nScenario D (reuse C4): {len(d_cases)} results")
    print(f"Scenario C/B/A (new API calls): {len(nond_cases)} results")
    n_unique = len(set(r['case_id'] for r in nond_cases))
    print(f"  → {n_unique} unique cases × 4 models")

    tasks = [
        (r['case_id'], r['drug_a'], r['drug_b'], r['model'], r['ground_truth'])
        for r in nond_cases
    ]

    if mini:
        seen, keep = set(), []
        for t in tasks:
            if t[0] not in seen and len(seen) < 3:
                seen.add(t[0])
            if t[0] in seen:
                keep.append(t)
        tasks = keep
        print(f"[--mini] Smoke test: {len(tasks)} calls")

    index_c15   = {(r['case_id'], r['model']): i for i, r in enumerate(results_c15)}
    index_llama = {(r['case_id'], r['model']): i for i, r in enumerate(results_llama)}

    new_c15   = copy.deepcopy(results_c15)
    new_llama = copy.deepcopy(results_llama)

    for r in d_cases:
        cid, model = r['case_id'], r['model']
        c4_result = r.get('C4', {})
        c11_result = {
            'verification_path': 'KG_D_REUSED',
            'raw_response':      c4_result.get('raw_response', ''),
            'parsed':            c4_result.get('parsed', {}),
            'confidence':        CONF_HIGH,
            'errors':            c4_result.get('errors', {}),
            'kg_metadata':       c4_result.get('kg_metadata', {}),
            'rag_metadata':      None,
            'rag_sim':           None,
            'api_error':         c4_result.get('api_error', False),
            '_source':           'C4_reused',
        }
        if model == 'Llama':
            idx = index_llama.get((cid, model))
            if idx is not None:
                new_llama[idx]['C11'] = c11_result
        else:
            idx = index_c15.get((cid, model))
            if idx is not None:
                new_c15[idx]['C11'] = c11_result

    print(f"\nScenario D filled from C4: {len(d_cases)}")

    total = len(tasks)
    done  = 0
    patched = {'c15': 0, 'llama': 0}

    print(f"Running {total} API calls (MAX_WORKERS={MAX_WORKERS})...\n")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(run_one_c11, *t): t for t in tasks}
        for future in as_completed(futures):
            case_id, model_name, result = future.result()
            done += 1
            pred  = result['errors'].get('llm_interaction', 'ERR')
            vpath = result.get('verification_path', '?')
            mark  = '✗' if result['errors'].get('detection_error') else '✓'
            print(f"  [{done:>4}/{total}] {model_name:<8} {case_id} "
                  f"[{vpath}] → {pred} {mark}")

            if model_name == 'Llama':
                idx = index_llama.get((case_id, model_name))
                if idx is not None:
                    new_llama[idx]['C11'] = result
                    patched['llama'] += 1
            else:
                idx = index_c15.get((case_id, model_name))
                if idx is not None:
                    new_c15[idx]['C11'] = result
                    patched['c15'] += 1

    print(f"\nPatched — C15: {patched['c15']}, Llama: {patched['llama']}")

    def save(data_orig, new_results, path):
        if isinstance(data_orig, dict):
            data_orig['results'] = new_results
            out = data_orig
        else:
            out = new_results
        with open(path, 'w') as f:
            json.dump(out, f, indent=2)
        print(f"Saved → {path}")

    save(data_c15,   new_c15,   OUTPUT_C15)
    save(data_llama, new_llama, OUTPUT_LLAMA)
    print("\nDone.\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mini', action='store_true',
                        help='Smoke test: 3 unique non-D cases only')
    args = parser.parse_args()
    main(mini=args.mini)
