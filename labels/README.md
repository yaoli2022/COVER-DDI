# Label manifests (certain-only labels)

One row per scored pair. These are the labels every result in `results/main/` is scored with.

| File | Rows | MD5 |
|---|---:|---|
| `labels_main.csv` | 931 | ecd007e8e47d5bbe1c395bc9d85a26ec |
| `labels_ext.csv` | 1,959 | d48938eb04db30c283500a61f6df530c |


## Counts
| | Pairs | Positive | Negative | Pair-level | Drug-level | Partial | Out-of-KG |
|---|---:|---:|---:|---|---|---|---|
| Main | 931 | 644 | 287 | 240 : 0 | 85 : 180 | 235 : 90 | 84 : 17 |
| Ext | 1,959 | 1,301 | 658 | 739 : 0 | 285 : 435 | 157 : 211 | 120 : 12 |

Regime cells give positive : negative pairs. The main set uses record-rule regimes. Ext uses the entity-index regimes it was
built and routed with; `scenario_record_rule` holds the record-rule regime (87 Ext pairs differ). In the main set the two
rules differ for 42 pairs, so the rule-consistent subset has 931 - 42 = 889 pairs. A condition run on every main pair with
the five main LLMs has 4,655 evaluations.
