# Label manifests (certain-only labels)

One row per scored pair. These are the labels every result in `results/main/` is scored with.

| File | Rows | MD5 |
|---|---:|---|
| `labels_main.csv` | 931 | ecd007e8e47d5bbe1c395bc9d85a26ec |
| `labels_ext.csv` | 1,959 | d48938eb04db30c283500a61f6df530c |

`code/scoring_view.py` checks both MD5s before scoring.

## Counts
| | Pairs | Positive | Negative | Pair-level | Drug-level | Partial | Out-of-KG |
|---|---:|---:|---:|---|---|---|---|
| Main | 931 | 644 | 287 | 240 : 0 | 85 : 180 | 235 : 90 | 84 : 17 |
| Ext | 1,959 | 1,301 | 658 | 739 : 0 | 285 : 435 | 157 : 211 | 120 : 12 |

Regime cells give positive : negative pairs. The main set uses record-rule regimes. Ext uses the entity-index regimes it was
built and routed with; `scenario_record_rule` holds the record-rule regime (87 Ext pairs differ). In the main set the two
rules differ for 42 pairs, so the rule-consistent subset has 931 - 42 = 889 pairs. A condition run on every main pair with
the five main LLMs has 4,655 evaluations.

## Columns of `labels_main.csv`
`pair_id`, `drug_a`, `drug_b`, `ddinter_id_a`, `ddinter_id_b`; `scenario_record_rule`, `scenario_entity_rule`;
`original_label` (label before the audit); `discordant` (Pair-level pair whose original label was negative; 30 pairs);
`author_verdict` and `author_sources_original` (the author's verdict and recorded sources for those 30 pairs);
`orig_table_drugscom`, `orig_table_fda_names_pair` (evidence parsed from those sources); `supplement_drugscom_grade_not_used`
(not used); `ddinter_download_levels`, `ddinter_download_files`; `t1_main` (YES / NO), `include_main` (always True),
`reason_main`; `t2_grade`, `t2_source`, `t2_note`.

`reason_main`: `BENCHMARK_POSITIVE` (595), `PRESUMED_NEGATIVE` (287), and for the 49 pairs relabelled positive the evidence
behind the label (`DDINTER_GRADED_DOWNLOAD`, `DRUGSCOM_IN_ORIGINAL_TABLE`, `FDA_NAMES_PAIR_IN_ORIGINAL_TABLE`, or a
combination). Four positives that rest on Drugs.com evidence have no severity grade.

## Columns of `labels_ext.csv`
`pair_id`, `drug_a`, `drug_b`, `ddinter_id_a`, `ddinter_id_b`, `source_atc`; `scenario_entity_rule`, `scenario_record_rule`;
`original_label`; `ddinter_download_levels`, `ddinter_download_files`; `t1_main`, `include_main` (always True),
`reason_main` (`BENCHMARK_POSITIVE` 1,301, `PRESUMED_NEGATIVE` 658); `t2_grade`, `t2_source`, `t2_note`.
