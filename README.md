# COVER-DDI: A Coverage-Stratified Evaluation of LLM-Based Drug–Drug Interaction Verification

This repository contains the results and the analysis code of **COVER-DDI**, a coverage-stratified diagnostic benchmark for
zero-shot drug–drug interaction (DDI) verification with large language models (LLMs).

Knowledge graphs (KGs) are increasingly used to ground LLM-based DDI verification, but a KG does not hold the same evidence
for every drug pair, and a missing relation may mean either that the drugs do not interact or that the evidence is missing.
COVER-DDI makes KG coverage an explicit evaluation variable. It contains **931 label-audited DDInter drug pairs**, each assigned
to one of four DrugBank coverage regimes, and evaluates interaction detection together with explicit abstention for
**ten verification methods** and **five LLMs**. **COVER-DDI-Ext** adds **1,959 scored pairs** drawn from the twelve other
first-level ATC groups of DDInter. **COVER-Probe** is the coverage-aware diagnostic probe used to measure how disclosing
coverage changes verifier behaviour.

## Coverage regimes

DDInter provides the interaction labels; DrugBank provides the grounding evidence and the coverage label of each pair.

| Regime | What DrugBank contains for the pair | Evidence given to COVER-Probe |
|---|---|---|
| **Pair-level** | a direct interaction record for the pair | the interaction description |
| **Drug-level** | both drugs, but no record for the pair | both drug profiles |
| **Partial** | only one of the two drugs | the available profile |
| **Out-of-KG** | neither drug | no structured evidence |

Each instance is a drug pair with a detection label (a documented interaction, or a presumed negative with no record in the
frozen download of all fourteen DDInter ATC files) and a coverage label. A verifier answers `YES`, `NO`, or `UNKNOWN`
(abstention).

## Benchmark

Scored pairs by DrugBank coverage regime (paper Table 1):

| Regime | COVER-DDI Pairs | Pos. | Neg. | Pos. % | COVER-DDI-Ext Pairs | Pos. | Neg. | Pos. % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pair-level | 240 | 240 | 0 | 100.0 | 739 | 739 | 0 | 100.0 |
| Drug-level | 265 | 85 | 180 | 32.1 | 720 | 285 | 435 | 39.6 |
| Partial | 325 | 235 | 90 | 72.3 | 368 | 157 | 211 | 42.7 |
| Out-of-KG | 101 | 84 | 17 | 83.2 | 132 | 120 | 12 | 90.9 |
| All | 931 | 644 | 287 | 69.2 | 1,959 | 1,301 | 658 | 66.4 |

Every pair is evaluated by each of the five main LLMs, giving 4,655 evaluations per method on COVER-DDI and 9,795 on
COVER-DDI-Ext.

## Methods and models

| Code in the result files | Method | Type |
|---|---|---|
| C1 | LLM-only | parametric |
| C2 | Self-verify | parametric |
| C3 | TF-IDF RAG | text retrieval |
| C5 | RAG+CoT | text retrieval |
| C7 | MindMap | graph retrieval |
| C8 | StructGPT | graph retrieval |
| C9 | K-Paths | graph retrieval |
| C11 | KG+RAG Hybrid | coverage-aware |
| C6 | Merged-label KG | coverage-aware |
| C4 | COVER-Probe (named `KG-Verifier` in the result files) | coverage-aware |

Main LLMs: GPT-4o, GPT-5.4, Gemini 2.5 Flash, Grok 4.3, and Llama 3.3 70B Instruct, all zero-shot at temperature 0.
Robustness runs add Grok-4.6, MiniMax-M3, Qwen3.8-Flash, and a second GPT-4o snapshot. Further batches cover prompt and
routing ablations and three adapted DDI systems (TextDDI, DDI-GPT, CBR-DDI).

## Metrics

- **Answered cases**: precision, recall, F1, FPR, and Matthews correlation coefficient (MCC), over non-abstained answers.
- **Whole set**: recall over all positive evaluations (R_all), Effective Reliability, and abstention-as-error F1.
- **Selective behaviour**: coverage (answered fraction), abstention rate, and risk–coverage over evidence tiers.
- Rates pool the five LLMs. Intervals are 95% percentile intervals from 5,000 paired bootstrap resamples of the pairs
  (seed 20260818), keeping all five evaluations of a pair together.

## Repository layout

| Folder | Content |
|---|---|
| `code/` | the analysis pipeline (see [Running the code](#running-the-code)) |
| `labels/` | label manifests of the 931 COVER-DDI pairs and the 1,959 COVER-DDI-Ext pairs (`labels/README.md`) |
| `freeze/` | MD5 list of every input the code reads and the inventory of the scored pairs (`freeze/README.md`) |
| `results/main/` | every result reported in the paper |
| `figures/` | the paper's figures, drawn from `results/main/` |
| `logs/` | reports written by the self-test, the step 3 run, and the paper-table check |

No script calls a model: every number is computed from the frozen model predictions and the label manifests.

## Requirements

- Python 3.12 with `numpy` and `matplotlib` 3.8.4.
- The folder must sit at the root of the experiment repository, because the code reads the frozen inputs relative to its
  parent directory (read-only):
  - the raw model predictions listed in `freeze/inputs_md5.csv` (`followup_2026_09/reparsed/...`) and
    `rerun_2026_09/results/main_*.json`;
  - the frozen DDInter download `external/ddinter2/ddinter_downloads_code_*.csv`;
  - the DrugBank KG database `drugbank_kg.db`;
  - the full-corpus retrieval index `followup_2026_09/index/full_rag_top3.json`;
  - the entity-resolution audit `followup_2026_09/analysis/entity_resolution_drugs.csv` and `entity_resolution_pairs.csv`;
  - for the evidence-budget and retrieval statistics only: the experiment's prompt-building modules (`ddi_rag.py`,
    `followup_2026_09/code/evidence_budget.py` and the modules it imports).

## Running the code

Run every command from this folder, in this order:

```bash
python3 code/step0_freeze.py --check
python3 code/step0_routing.py
python3 code/scoring_view.py --selftest
python3 code/step3_rescore.py
python3 code/step4_baselines.py
python3 code/step5_extra.py
python3 code/make_figures.py
```

| # | Command | What it does | Output |
|---|---|---|---|
| 1 | `step0_freeze.py --check` | recomputes the MD5 of every frozen input and reports any change | console |
| 2 | `step0_routing.py` | records the regime under which each batch routed each scored pair | `freeze/routing_at_run.csv`, `freeze/routing_mismatch_pairs.json` |
| 3 | `scoring_view.py --selftest` | joins every evaluation with its label and checks the structure of every batch and the frozen inputs | `logs/step2_selftest.txt` |
| 4 | `step3_rescore.py` | every label-dependent analysis: main results, regimes, severity, selection, Merged-label KG, ablations, batches, values | `results/main/`, run log `logs/step3_run.txt` (about 2 minutes) |
| 5 | `step4_baselines.py` | label-prior baselines: regime priors, always-`YES`, the coverage-only rule, class-balanced subsamples | `results/main/` |
| 6 | `step5_extra.py` | drug counts, entity audit, retrieval quality, parser audit, natural coverage, evidence budget | `results/main/` (about 40 minutes) |
| 7 | `make_figures.py` | draws the paper's figures | `figures/` |

Options:

- `python3 code/step0_freeze.py` (without `--check`) rebuilds `freeze/` from the frozen inputs.
- `step3_rescore.py` and `step4_baselines.py` accept `--out DIR` to write into another folder inside this one (for example
  `--out results/rerun`); `step3_rescore.py` also accepts `--sections` with a comma-separated subset of `main, scenario,
  severity, selection, merged, druglevel, t2, counts, unknown, batches, ablation, values`.
- `python3 code/step5_extra.py --no-budget` skips the evidence-budget computation, which is the long part and the only part
  that needs the experiment's prompt-building modules.
- `python3 code/verify_paper_tables.py --paper PAPER.tex [--dataset-table TABLE.tex] [--report FILE]` recomputes every
  results table of a LaTeX source of the paper from the predictions and labels and compares it cell by cell (default report:
  `logs/paper_table_check.txt`).

Steps 4–7 overwrite the corresponding files in `results/main/` and `figures/`. The K-Paths evidence length in the evidence
budget depends on the iteration order of Python string sets, so a rerun of `step5_extra.py` can give slightly different
K-Paths lengths than `results/main/evidence_budget.csv`.

| Script | Role |
|---|---|
| `step0_freeze.py`, `step0_routing.py` | input list with MD5 and its check; regimes each run was routed under |
| `scoring_view.py` | read-only, in-memory join of every evaluation with its label; `--selftest` |
| `step3_lib.py` | metrics, case-clustered paired bootstrap, McNemar's exact test, CSV writer |
| `step3_rescore.py`, `step3_batches.py`, `step3_ablation.py`, `step3_values.py` | every label-dependent analysis |
| `step4_baselines.py` | label-prior baselines |
| `step5_extra.py` | drug counts, entity audit, retrieval quality, parser audit, natural coverage, evidence budget |
| `make_figures.py` | figures |
| `verify_paper_tables.py` | cell-by-cell check of the paper's results tables |

## Main results

### Interaction detection (paper Table 2)

Interaction detection pooled over five LLMs on the 931 scored pairs (4,655 evaluations per method). P, R, F1_no_abst, and
MCC use answered cases; R_all and F1_abst_err include unanswered cases, and Cov is the answered fraction.

| Type | Method | P | R | F1_no_abst | MCC | R_all | F1_abst_err | Cov |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Parametric | LLM-only | 0.921 | 0.655 | 0.766 | 0.477 | 0.576 | 0.678 | 0.866 |
| | Self-verify | 0.895 | 0.664 | 0.763 | 0.445 | 0.606 | 0.702 | 0.905 |
| Text retrieval | TF-IDF RAG | 0.943 | 0.475 | 0.631 | 0.412 | 0.353 | 0.484 | 0.765 |
| | RAG+CoT | 0.927 | 0.632 | 0.752 | 0.436 | 0.331 | 0.410 | 0.493 |
| Graph retrieval | MindMap | 0.935 | 0.489 | 0.643 | 0.401 | 0.441 | 0.585 | 0.907 |
| | StructGPT | 0.937 | 0.710 | 0.808 | 0.571 | 0.590 | 0.702 | 0.848 |
| | K-Paths | 0.913 | 0.633 | 0.748 | 0.456 | 0.598 | 0.708 | 0.937 |
| Coverage-aware | KG+RAG Hybrid | 0.935 | 0.628 | 0.752 | 0.536 | 0.438 | 0.577 | 0.757 |
| | Merged-label KG | 0.963 | 0.886 | 0.923 | 0.696 | 0.466 | 0.521 | 0.461 |
| | COVER-Probe | 0.947 | 0.829 | 0.884 | 0.656 | 0.413 | 0.488 | 0.476 |

### Detection by coverage regime (paper Table 3)

Detection by coverage regime, pooled over five LLMs. Pair-level contains only positive pairs, so MCC is undefined; it is
reported by answered recall (R) and abstention. The other regimes report MCC on answered cases.

| Method | Pair-level R | Pair-level Abst | Drug-level MCC | Partial MCC | Out-of-KG MCC |
|---|---:|---:|---:|---:|---:|
| LLM-only | 0.836 | 0.082 | 0.379 | 0.401 | 0.299 |
| Self-verify | 0.833 | 0.068 | 0.350 | 0.395 | 0.273 |
| TF-IDF RAG | 0.661 | 0.248 | 0.358 | 0.334 | 0.264 |
| RAG+CoT | 0.809 | 0.432 | 0.363 | 0.344 | 0.349 |
| MindMap | 0.737 | 0.108 | 0.319 | 0.297 | 0.244 |
| StructGPT | 0.996 | 0.000 | 0.266 | 0.423 | 0.360 |
| K-Paths | 0.982 | 0.001 | 0.230 | 0.344 | 0.267 |
| KG+RAG Hybrid | 0.996 | 0.374 | 0.322 | 0.400 | 0.287 |
| Merged-label KG | 1.000 | 0.223 | 0.327 | 0.601 | 0.495 |
| COVER-Probe | 0.996 | 0.374 | 0.281 | 0.572 | 0.388 |

### Selection versus accuracy (paper Table 4)

COVER-Probe against LLM-only, pooled over five LLMs. Risk is the error rate among answered evaluations; LLM-only's risk at
its own coverage equals its expected risk after random abstention to the probe's coverage. The error difference compares
the two on the evaluations both answer. Differences are COVER-Probe minus LLM-only; intervals resample pairs.

| Regimes | COVER-Probe Cov | COVER-Probe Risk | LLM-only Risk | Risk difference [95% CI] | Cases both answer N | Error difference [95% CI] |
|---|---:|---:|---:|---|---:|---|
| All regimes | 0.476 | 0.158 | 0.282 | −0.124 [−0.143, −0.105] | 2,178 | −0.050 [−0.067, −0.033] |
| Pair-level | 0.626 | 0.004 | 0.164 | −0.160 [−0.193, −0.130] | 727 | −0.139 [−0.170, −0.110] |
| No direct record | 0.423 | 0.237 | 0.326 | −0.089 [−0.113, −0.066] | 1,451 | −0.005 [−0.024, +0.014] |
| Drug-level | 0.438 | 0.279 | 0.259 | +0.021 [−0.020, +0.062] | 574 | +0.005 [−0.034, +0.044] |
| Partial | 0.410 | 0.183 | 0.337 | −0.154 [−0.183, −0.124] | 664 | −0.011 [−0.030, +0.009] |
| Out-of-KG | 0.428 | 0.287 | 0.464 | −0.176 [−0.241, −0.113] | 213 | −0.014 [−0.062, +0.032] |

### Coverage-only label-prior control (paper appendix)

A rule that observes only the coverage regime is fitted on 465 randomly chosen pairs (seed 20260818) and evaluated, together
with always-`YES` and the model-based methods, on the same 466 held-out pairs, pooled over five LLMs. F1 and MCC use each
method's answered subset, so the rows are not matched-case rankings.

| Policy or method | Cov | F1_no_abst | MCC | F1_abst_err |
|---|---:|---:|---:|---:|
| Coverage-only rule | 1.000 | 0.864 | 0.543 | 0.864 |
| Always `YES` | 1.000 | 0.826 | – | 0.826 |
| LLM-only | 0.873 | 0.769 | 0.475 | 0.687 |
| Self-verify | 0.905 | 0.759 | 0.438 | 0.699 |
| TF-IDF RAG | 0.764 | 0.637 | 0.407 | 0.491 |
| RAG+CoT | 0.504 | 0.741 | 0.405 | 0.415 |
| MindMap | 0.909 | 0.636 | 0.403 | 0.581 |
| StructGPT | 0.848 | 0.801 | 0.560 | 0.697 |
| K-Paths | 0.938 | 0.746 | 0.447 | 0.707 |
| KG+RAG Hybrid | 0.761 | 0.746 | 0.521 | 0.578 |
| COVER-Probe | 0.483 | 0.876 | 0.637 | 0.490 |
| Merged-label KG | 0.457 | 0.916 | 0.656 | 0.515 |

## Figures

| File | Paper |
|---|---|
| `figures/fig_regime_prior.pdf` | Figure 2: answered-case F1 minus always-`YES` F1 on each method's own answered subset |
| `figures/fig_direct_record.pdf` | Figure 3: answered recall on Pair-level pairs and on the three regimes without a direct record |
| `figures/fig_direct_record_two_panel.pdf` | Figure 3, two-panel version |
| `figures/fig_selection.pdf` | Figure 4: COVER-Probe minus LLM-only, error on shared answered cases and risk at each method's own coverage |
| `figures/fig_risk_coverage.pdf` | Appendix: risk–coverage over the four nested evidence tiers |
