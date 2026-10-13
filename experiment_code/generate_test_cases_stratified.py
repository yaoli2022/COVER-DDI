import csv
import sqlite3
import random
import os
from datetime import datetime
from collections import defaultdict

B_CSV_PATH  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ddinter_downloads_code_B.csv")
V_CSV_PATH  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ddinter_downloads_code_V.csv")
DB_PATH     = os.path.join(os.path.dirname(os.path.abspath(__file__)), "drugbank_kg.db")
OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_cases_stratified.py")

SCENARIO_TARGETS = {"D": 210, "C": 90, "B": 216, "A": 84}
TARGET_NEGATIVE  = 400
RANDOM_SEED      = 42


def load_ddinter():
    def _load(path):
        rows = []
        with open(path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                rows.append(row)
        return rows

    seen     = set()
    by_level = {"Major": [], "Moderate": [], "Minor": []}
    for row in _load(B_CSV_PATH) + _load(V_CSV_PATH):
        level = row["Level"].strip()
        if level not in by_level:
            continue
        key = frozenset([row["Drug_A"].strip().lower(),
                         row["Drug_B"].strip().lower()])
        if key in seen:
            continue
        seen.add(key)
        by_level[level].append({
            "drug_a": row["Drug_A"].strip(),
            "drug_b": row["Drug_B"].strip(),
            "level":  level,
            "key":    key,
        })

    total = sum(len(v) for v in by_level.values())
    print(f"  DDInter pairs loaded: {total:,} "
          f"(Major={len(by_level['Major']):,}, "
          f"Moderate={len(by_level['Moderate']):,}, "
          f"Minor={len(by_level['Minor']):,})")
    return by_level


def get_scenario(drug_a, drug_b, conn):
    na = drug_a.lower().strip()
    nb = drug_b.lower().strip()
    row = conn.execute(
        "SELECT d.rec_id FROM ddi d "
        "JOIN drugs da ON d.drug_a_id=da.drug_id "
        "JOIN drugs db ON d.drug_b_id=db.drug_id "
        "WHERE (da.name_lower=? AND db.name_lower=?) "
        "OR (da.name_lower=? AND db.name_lower=?) LIMIT 1",
        (na, nb, nb, na)
    ).fetchone()
    if row:
        return "D"
    a_in = conn.execute(
        "SELECT drug_id FROM drugs WHERE name_lower=?", (na,)
    ).fetchone() is not None
    b_in = conn.execute(
        "SELECT drug_id FROM drugs WHERE name_lower=?", (nb,)
    ).fetchone() is not None
    if a_in and b_in: return "C"
    if a_in or b_in:  return "B"
    return "A"


def classify_all_pairs(by_level, conn):
    print("  Classifying all pairs by KG scenario (2-3 min)...")
    by_scenario = {sc: {"Major": [], "Moderate": [], "Minor": []}
                   for sc in ["D", "C", "B", "A"]}
    total = sum(len(v) for v in by_level.values())
    done  = 0

    for level, pairs in by_level.items():
        for p in pairs:
            sc = get_scenario(p["drug_a"], p["drug_b"], conn)
            p["scenario"] = sc
            by_scenario[sc][level].append(p)
            done += 1
            if done % 2000 == 0:
                print(f"    {done}/{total} done...")

    print(f"  Classification complete.")
    for sc in ["D", "C", "B", "A"]:
        n = sum(len(v) for v in by_scenario[sc].values())
        print(f"    Scenario {sc}: {n:,} pairs available")
    return by_scenario


def sample_positives(by_scenario, targets):
    random.seed(RANDOM_SEED)
    selected = []
    seen     = set()

    for sc, target in targets.items():
        n_major    = round(target * 0.50)
        n_moderate = round(target * 0.40)
        n_minor    = target - n_major - n_moderate

        level_targets = {
            "Major":    n_major,
            "Moderate": n_moderate,
            "Minor":    n_minor,
        }

        sc_selected = []
        for level, n in level_targets.items():
            available = [p for p in by_scenario[sc][level]
                         if p["key"] not in seen]
            random.shuffle(available)
            chosen = available[:n]
            for p in chosen:
                seen.add(p["key"])
            sc_selected.extend(chosen)

            actual = len(chosen)
            if actual < n:
                print(f"  WARNING: Scenario {sc} {level}: "
                      f"needed {n}, got {actual}")

        print(f"  Scenario {sc}: sampled {len(sc_selected)}/{target}")
        selected.extend(sc_selected)

    return selected


def generate_negatives(by_level, positive_keys, n_neg):
    random.seed(RANDOM_SEED + 1)
    all_drugs = set()
    for pairs in by_level.values():
        for p in pairs:
            all_drugs.add(p["drug_a"])
            all_drugs.add(p["drug_b"])
    drug_list = sorted(all_drugs)
    print(f"  Drug pool: {len(drug_list):,} unique drugs")

    negatives = []
    seen_neg  = set()
    attempts  = 0

    while len(negatives) < n_neg and attempts < n_neg * 200:
        attempts += 1
        da = random.choice(drug_list)
        db = random.choice(drug_list)
        if da == db:
            continue
        key = frozenset([da.lower(), db.lower()])
        if key in positive_keys or key in seen_neg:
            continue
        seen_neg.add(key)
        negatives.append({"drug_a": da, "drug_b": db})

    print(f"  Generated {len(negatives)}/{n_neg} negative cases")
    return negatives


def build_case(case_id, drug_a, drug_b, interaction,
               severity, kg_covered):
    return {
        "case_id":                  case_id,
        "drug_a":                   drug_a,
        "drug_b":                   drug_b,
        "ground_truth_interaction": interaction,
        "ground_truth_severity":    severity,
        "ground_truth_itype":       "NONE",
        "ground_truth_mechanism":   "NONE",
        "kg_covered":               kg_covered,
    }


def write_output(all_cases, output_path):
    now  = datetime.now().strftime("%Y-%m-%d %H:%M")
    pos  = [c for c in all_cases if c["ground_truth_interaction"] == "YES"]
    neg  = [c for c in all_cases if c["ground_truth_interaction"] == "NO"]
    maj  = [c for c in pos if c["ground_truth_severity"] == "MAJOR"]
    mod  = [c for c in pos if c["ground_truth_severity"] == "MODERATE"]
    min_ = [c for c in pos if c["ground_truth_severity"] == "MINOR"]
    kg_d = [c for c in pos if c["kg_covered"]]

    print(f"\nWriting {len(all_cases)} cases to: {output_path}")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write('"""\n')
        f.write("test_cases_stratified.py  --  1000 DDInter Test Cases\n")
        f.write("=" * 56 + "\n")
        f.write(f"Generated  : {now}\n")
        f.write(f"Source     : DDInter 2.0 (code_V + code_B CSVs)\n")
        f.write(f"Total      : {len(all_cases)}\n")
        f.write(f"Positive   : {len(pos)} "
                f"(Major={len(maj)}, Moderate={len(mod)}, Minor={len(min_)})\n")
        f.write(f"Negative   : {len(neg)}\n")
        f.write(f"KG-D cases : {len(kg_d)} "
                f"({len(kg_d)/len(pos)*100:.1f}% of positive)\n")
        f.write(f"Sampling   : Stratified by KG scenario "
                f"(D=210, C=90, B=216, A=84)\n")
        f.write('"""\n\n')

        f.write("ALL_TEST_CASES: list[dict] = [\n")
        for c in all_cases:
            f.write("    {\n")
            f.write(f'        "case_id":                   "{c["case_id"]}",\n')
            f.write(f'        "drug_a":                    "{c["drug_a"]}",\n')
            f.write(f'        "drug_b":                    "{c["drug_b"]}",\n')
            f.write(f'        "ground_truth_interaction":  '
                    f'"{c["ground_truth_interaction"]}",\n')
            f.write(f'        "ground_truth_severity":     '
                    f'"{c["ground_truth_severity"]}",\n')
            f.write(f'        "ground_truth_itype":        '
                    f'"{c["ground_truth_itype"]}",\n')
            f.write(f'        "ground_truth_mechanism":    '
                    f'"{c["ground_truth_mechanism"]}",\n')
            f.write(f'        "kg_covered":                '
                    f'{c["kg_covered"]},\n')
            f.write("    },\n")
        f.write("]\n\n")

        f.write("POSITIVE_CASES         = [c for c in ALL_TEST_CASES\n")
        f.write("                           if c['ground_truth_interaction'] "
                "== 'YES']\n")
        f.write("NEGATIVE_CASES         = [c for c in ALL_TEST_CASES\n")
        f.write("                           if c['ground_truth_interaction'] "
                "== 'NO']\n")
        f.write("KG_COVERED_POSITIVES   = [c for c in POSITIVE_CASES\n")
        f.write("                           if c['kg_covered']]\n")
        f.write("KG_UNCOVERED_POSITIVES = [c for c in POSITIVE_CASES\n")
        f.write("                           if not c['kg_covered']]\n\n")

        f.write("def get_test_cases(subset: str = 'all') -> list[dict]:\n")
        f.write('    """Return subset: all | positive | negative."""\n')
        f.write("    if subset == 'positive': return POSITIVE_CASES\n")
        f.write("    if subset == 'negative': return NEGATIVE_CASES\n")
        f.write("    return ALL_TEST_CASES\n\n")

        f.write("def dataset_summary() -> dict:\n")
        f.write('    """Return summary statistics for the test dataset."""\n')
        f.write("    pos = POSITIVE_CASES\n")
        f.write("    neg = NEGATIVE_CASES\n")
        f.write("    kg  = KG_COVERED_POSITIVES\n")
        f.write("    return {\n")
        f.write("        'total':                  len(ALL_TEST_CASES),\n")
        f.write("        'positive':               len(pos),\n")
        f.write("        'negative':               len(neg),\n")
        f.write("        'kg_covered_positives':   len(kg),\n")
        f.write("        'kg_uncovered_positives': len(pos) - len(kg),\n")
        f.write("        'kg_coverage_rate':       "
                "f\"{len(kg)/len(pos)*100:.1f}%\" if pos else \"0%\",\n")
        f.write("    }\n")

    size_kb = os.path.getsize(output_path) // 1024
    print(f"  Done. File size: {size_kb} KB")


if __name__ == "__main__":
    print("=" * 60)
    print("  DDInter Stratified Test Case Generator")
    print("=" * 60)
    print(f"  Target: 600 positive + 400 negative = 1000 total")
    print(f"  Scenario targets: "
          f"D={SCENARIO_TARGETS['D']}, C={SCENARIO_TARGETS['C']}, "
          f"B={SCENARIO_TARGETS['B']}, A={SCENARIO_TARGETS['A']}")
    print()

    random.seed(RANDOM_SEED)

    print("[1/5] Loading DDInter CSVs...")
    by_level = load_ddinter()
    all_positive_keys = set(
        p["key"]
        for pairs in by_level.values()
        for p in pairs
    )

    print("\n[2/5] Classifying pairs by KG scenario...")
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA cache_size=-64000")
    by_scenario = classify_all_pairs(by_level, conn)
    conn.close()

    print("\n[3/5] Sampling positive cases (stratified by scenario)...")
    sampled_positives = sample_positives(by_scenario, SCENARIO_TARGETS)
    print(f"  Total positive sampled: {len(sampled_positives)}")

    print("\n[4/5] Generating negative cases...")
    sampled_negatives = generate_negatives(
        by_level, all_positive_keys, TARGET_NEGATIVE)

    print("\n[5/5] Building case list and checking KG coverage...")
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA cache_size=-64000")

    all_cases = []
    pos_counter = 1
    neg_counter = 1

    for p in sampled_positives:
        kg_covered = (p["scenario"] == "D")
        severity   = p["level"].upper()
        all_cases.append(build_case(
            case_id    = f"EXT{pos_counter:04d}",
            drug_a     = p["drug_a"],
            drug_b     = p["drug_b"],
            interaction= "YES",
            severity   = severity,
            kg_covered = kg_covered,
        ))
        pos_counter += 1

    for n in sampled_negatives:
        all_cases.append(build_case(
            case_id    = f"NEG{neg_counter:04d}",
            drug_a     = n["drug_a"],
            drug_b     = n["drug_b"],
            interaction= "NO",
            severity   = "NONE",
            kg_covered = False,
        ))
        neg_counter += 1

    conn.close()

    pos_all = [c for c in all_cases if c["ground_truth_interaction"] == "YES"]
    neg_all = [c for c in all_cases if c["ground_truth_interaction"] == "NO"]
    kg_d    = [c for c in pos_all if c["kg_covered"]]
    maj     = [c for c in pos_all if c["ground_truth_severity"] == "MAJOR"]
    mod     = [c for c in pos_all if c["ground_truth_severity"] == "MODERATE"]
    min_    = [c for c in pos_all if c["ground_truth_severity"] == "MINOR"]

    print(f"\n  Final dataset:")
    print(f"    Total    : {len(all_cases)}")
    print(f"    Positive : {len(pos_all)} "
          f"(Major={len(maj)}, Moderate={len(mod)}, Minor={len(min_)})")
    print(f"    Negative : {len(neg_all)}")
    print(f"    KG-D     : {len(kg_d)} "
          f"({len(kg_d)/len(pos_all)*100:.1f}% of positive)")

    write_output(all_cases, OUTPUT_PATH)

    print()
    print("=" * 60)
    print("DONE")
    print("=" * 60)
    print()
    print("Next steps:")
    print("  cp test_cases_v2.py test_cases_1000_backup.py")
    print("  cp test_cases_stratified.py test_cases_v2.py")
    print("  python run_experiment_parallel.py --dry-run --mini")
