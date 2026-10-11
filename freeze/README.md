# Frozen inputs

Created by `code/step0_freeze.py` and `code/step0_routing.py`. Every input listed here is read-only; no prediction file is
written by any script of this package.

| File | Content |
|---|---|
| `inputs_md5.csv` | 71 inputs with path, resolved path, symlink flag, size, modification time and MD5: the raw predictions of every batch the paper uses (52 files), the 14 frozen DDInter download files, the DrugBank KG databases and XML, and the two entity-resolution audit files. None is a symlink. |
| `batch_inventory.csv` | per batch, arm and model, over the scored pairs: rows, distinct pairs, duplicates (all 0), regime counts |
| `batch_case_sets.json` | per batch, arm and model: the scored pair identifiers present |
| `main_record_rule_scenarios.json` | the record-rule regime of each of the 931 main pairs |
| `routing_at_run.csv` | per batch, over the scored pairs: regime counts each pair was routed under at run time |
| `routing_mismatch_pairs.json` | pairs routed under a different regime than the record rule: the same 42 pairs in the frontier-model (E13) and snapshot (E16) runs; record rule Partial 28, Out-of-KG 14 |

Batches A, B, C, the wording and replication runs and the Drug-level variants route by the benchmark regime. Ext was built
and routed with the entity-index rule.

Re-check at any time: `python3 code/step0_freeze.py --check` recomputes every MD5.
