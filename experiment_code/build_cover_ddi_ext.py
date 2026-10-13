from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from ddi_kg import kg_lookup

NEW_ATC = ["A", "C", "D", "G", "H", "J", "L", "M", "N", "P", "R", "S"]
ALL_ATC = NEW_ATC + ["B", "V"]
ATC_NAMES = {
    "A": "Alimentary tract and metabolism", "C": "Cardiovascular",
    "D": "Dermatologicals", "G": "Genito-urinary and sex hormones",
    "H": "Systemic hormonal preparations", "J": "Anti-infectives (systemic)",
    "L": "Antineoplastic and immunomodulating", "M": "Musculo-skeletal",
    "N": "Nervous system", "P": "Antiparasitic", "R": "Respiratory",
    "S": "Sensory organs", "B": "Blood", "V": "Various",
}
DATA_DIR = Path("external/ddinter2")
SOURCE_C15 = "results_995_stratified_fixed.json"
SEED = 20260818
SEVERITY_MAP = {"Major": "MAJOR", "Moderate": "MODERATE", "Minor": "MINOR"}
COVERAGE_FLOOR = 120
POSITIVE_FRACTION = 0.598


def load_frozen_pairs() -> set[tuple[str, str]]:
    with open(SOURCE_C15) as fh:
        rows = json.load(fh)["results"]
    return {tuple(sorted((r["drug_a"].lower().strip(), r["drug_b"].lower().strip())))
            for r in rows}


def load_atc(codes) -> list[dict]:
    out = []
    for code in codes:
        path = DATA_DIR / f"ddinter_downloads_code_{code}.csv"
        with path.open() as fh:
            for r in csv.DictReader(fh):
                if r["Level"] not in SEVERITY_MAP:
                    continue
                out.append({"atc": code, "drug_a": r["Drug_A"].strip(),
                            "drug_b": r["Drug_B"].strip(),
                            "severity": SEVERITY_MAP[r["Level"]]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=1990, help="Total cases to build.")
    ap.add_argument("--output", default="test_cases_ext.py")
    ap.add_argument("--report", default="cover_ddi_ext_composition.md")
    args = ap.parse_args()

    rng = random.Random(SEED)
    frozen = load_frozen_pairs()
    print(f"Frozen benchmark pairs excluded : {len(frozen)}")

    records = load_atc(NEW_ATC)
    all_records = load_atc(ALL_ATC)
    all_positive_keys = {tuple(sorted((r["drug_a"].lower(), r["drug_b"].lower())))
                         for r in all_records}
    print(f"Candidate positive records      : {len(records):,} from {len(NEW_ATC)} classes")

    seen, candidates = set(), []
    for r in records:
        key = tuple(sorted((r["drug_a"].lower(), r["drug_b"].lower())))
        if key in seen or key in frozen:
            continue
        seen.add(key)
        candidates.append(r)
    print(f"Unique unseen candidate pairs   : {len(candidates):,}")

    probe = rng.sample(candidates, min(6000, len(candidates)))
    natural = Counter()
    for r in probe:
        natural[kg_lookup(r["drug_a"], r["drug_b"]).scenario] += 1
    n_probe = sum(natural.values())
    print("\nNatural coverage distribution (probe of "
          f"{n_probe} unseen positives):")
    for sc in "DCBA":
        print(f"  {sc}: {natural[sc]:>5}  {natural[sc]/n_probe*100:5.1f}%")

    n_pos_target = int(round(args.target * POSITIVE_FRACTION))
    n_neg_target = args.target - n_pos_target
    by_scen: dict[str, list[dict]] = defaultdict(list)
    rng.shuffle(candidates)
    need = {sc: max(COVERAGE_FLOOR, int(n_pos_target * natural[sc] / n_probe))
            for sc in "DCBA"}
    for r in candidates:
        if all(len(by_scen[sc]) >= need[sc] for sc in "DCBA"):
            break
        sc = kg_lookup(r["drug_a"], r["drug_b"]).scenario
        if len(by_scen[sc]) < need[sc]:
            r["kg_scenario"] = sc
            by_scen[sc].append(r)

    positives = [r for sc in "DCBA" for r in by_scen[sc]]
    print(f"\nPositives sampled: {len(positives)} "
          f"({ {sc: len(by_scen[sc]) for sc in 'DCBA'} })")

    pool = sorted({d for r in candidates for d in (r["drug_a"], r["drug_b"])})
    negatives, tries = [], 0
    while len(negatives) < n_neg_target and tries < n_neg_target * 400:
        tries += 1
        a, b = rng.sample(pool, 2)
        key = tuple(sorted((a.lower(), b.lower())))
        if key in all_positive_keys or key in frozen:
            continue
        if any(tuple(sorted((n["drug_a"].lower(), n["drug_b"].lower()))) == key
               for n in negatives[-50:]):
            continue
        negatives.append({"drug_a": a, "drug_b": b, "severity": "NONE",
                          "kg_scenario": kg_lookup(a, b).scenario, "atc": "MIXED"})
    print(f"Negatives sampled: {len(negatives)}")

    cases = []
    for i, r in enumerate(positives, 1):
        cases.append({"case_id": f"EXT2-P{i:04d}", "drug_a": r["drug_a"],
                      "drug_b": r["drug_b"], "ground_truth_interaction": "YES",
                      "ground_truth_severity": r["severity"],
                      "ground_truth_itype": "NONE", "ground_truth_mechanism": "NONE",
                      "kg_scenario": r["kg_scenario"], "source_atc": r["atc"]})
    for i, r in enumerate(negatives, 1):
        cases.append({"case_id": f"EXT2-N{i:04d}", "drug_a": r["drug_a"],
                      "drug_b": r["drug_b"], "ground_truth_interaction": "NO",
                      "ground_truth_severity": "NONE",
                      "ground_truth_itype": "NONE", "ground_truth_mechanism": "NONE",
                      "kg_scenario": r["kg_scenario"], "source_atc": r["atc"]})
    rng.shuffle(cases)

    header = (
        '"""\ntest_cases_ext.py  --  COVER-DDI-Ext\n'
        f'Built {len(cases)} cases from ATC classes {", ".join(NEW_ATC)}.\n'
        "Every pair in the frozen 995-case benchmark is excluded.\n\n"
        "No `kg_covered` field is emitted: in the frozen benchmark that flag was\n"
        "identical to the Pair-level ground-truth label and leaked into routing.\n"
        'Route from kg_lookup() alone.\n"""\n\n'
    )
    with open(args.output, "w") as fh:
        fh.write(header)
        fh.write("ALL_TEST_CASES = [\n")
        for c in cases:
            fh.write("    " + repr(c) + ",\n")
        fh.write("]\n\n")
        fh.write("POSITIVE_CASES = [c for c in ALL_TEST_CASES "
                 "if c['ground_truth_interaction'] == 'YES']\n")
        fh.write("NEGATIVE_CASES = [c for c in ALL_TEST_CASES "
                 "if c['ground_truth_interaction'] == 'NO']\n\n")
        fh.write("def get_test_cases(subset='all'):\n"
                 "    return {'all': ALL_TEST_CASES, 'positive': POSITIVE_CASES,\n"
                 "            'negative': NEGATIVE_CASES}[subset]\n")

    scen_all = Counter(c["kg_scenario"] for c in cases)
    scen_pos = Counter(c["kg_scenario"] for c in cases
                       if c["ground_truth_interaction"] == "YES")
    sev = Counter(c["ground_truth_severity"] for c in cases)
    atc = Counter(c["source_atc"] for c in cases if c["source_atc"] != "MIXED")

    L, a = [], None
    a = L.append
    a("# COVER-DDI-Ext composition")
    a("")
    a(f"{len(cases)} cases from twelve ATC classes the frozen benchmark never used. "
      f"Built with seed {SEED}; no API call was made.")
    a("")
    a("## Why this set exists")
    a("")
    a("Every drug in the frozen 995-case benchmark comes from ATC B and V, which is "
      "5.4% of DDInter by record count. Cardiovascular, nervous-system and "
      "anti-infective drugs -- where interactions matter most -- are absent.")
    a("")
    a("## Natural coverage distribution outside B/V")
    a("")
    a(f"Measured on a random probe of {n_probe} unseen positive pairs, before any "
      f"stratified sampling.")
    a("")
    a("| Coverage | Unseen classes | Frozen benchmark |")
    a("|---|---:|---:|")
    frozen_ref = {"D": 35.3, "C": 12.6, "B": 38.0, "A": 14.1}
    for sc, name in (("D", "Pair-level"), ("C", "Drug-level"),
                     ("B", "Partial"), ("A", "Out-of-KG")):
        a(f"| {name} | {natural[sc]/n_probe*100:.1f}% | {frozen_ref[sc]}% |")
    a("")
    a("Pair-level is far more common outside B/V and Out-of-KG nearly vanishes. "
      "**The sampled set below applies a floor per coverage state so every stratum "
      "supports a statistic; reweight to the natural column before making any claim "
      "about real-world prevalence.**")
    a("")
    a("## Sampled composition")
    a("")
    a("| Coverage | All cases | Positives |")
    a("|---|---:|---:|")
    for sc, name in (("D", "Pair-level"), ("C", "Drug-level"),
                     ("B", "Partial"), ("A", "Out-of-KG")):
        a(f"| {name} | {scen_all[sc]} | {scen_pos[sc]} |")
    a("")
    a(f"Labels: {sev['MAJOR']} MAJOR, {sev['MODERATE']} MODERATE, {sev['MINOR']} MINOR, "
      f"{sev['NONE']} negative.")
    a("")
    a("| Source ATC class | Positives |")
    a("|---|---:|")
    for code, n in sorted(atc.items(), key=lambda kv: -kv[1]):
        a(f"| {code} {ATC_NAMES[code]} | {n} |")
    a("")
    a("## Boundaries")
    a("")
    a("- Separate from the frozen 995; results must be reported as a separate panel.")
    a("- Negatives are presumed negatives under the original protocol, so the "
      "label-reliability caveat carries over unchanged.")
    a("- No `kg_covered` field is emitted, so the Pair-level routing leak cannot recur.")
    a("")
    Path(args.report).write_text("\n".join(L) + "\n")

    print(f"\nwrote {args.output} ({len(cases)} cases) and {args.report}")
    print("This script builds cases only. Nothing was run against a model.")


if __name__ == "__main__":
    main()
