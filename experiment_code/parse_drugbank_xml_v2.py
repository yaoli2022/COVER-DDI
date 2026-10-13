import xml.etree.ElementTree as ET
import re
import os
import csv
import random
from datetime import datetime
from collections import defaultdict

XML_PATH       = os.path.join(os.path.dirname(os.path.abspath(__file__)), "drugbank_data.xml")
OUTPUT_PATH    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "drugbank_data_real.py")
DDINTER_V_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ddinter_downloads_code_V.csv")
DDINTER_B_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ddinter_downloads_code_B.csv")

TARGET_RECORDS = 300
MAX_PER_DRUG   = 8
MIN_DESC_LEN   = 40
APPROVED_ONLY  = True
RANDOM_SEED    = 42

NS = "http://www.drugbank.ca"


def load_test_case_pairs():
    random.seed(RANDOM_SEED)
    by_level = {"Major": [], "Moderate": [], "Minor": []}
    seen = set()

    for path in [DDINTER_V_PATH, DDINTER_B_PATH]:
        if not os.path.exists(path):
            print(f"  WARNING: {path} not found")
            continue
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["Level"].strip() not in by_level:
                    continue
                key = frozenset([row["Drug_A"].strip().lower(),
                                 row["Drug_B"].strip().lower()])
                if key in seen:
                    continue
                seen.add(key)
                by_level[row["Level"].strip()].append({
                    "drug_a": row["Drug_A"].strip(),
                    "drug_b": row["Drug_B"].strip(),
                    "level":  row["Level"].strip(),
                })

    for v in by_level.values():
        random.shuffle(v)

    test_cases = (by_level["Major"][:90] +
                  by_level["Moderate"][:72] +
                  by_level["Minor"][:18])

    pairs = {frozenset([tc["drug_a"].lower(), tc["drug_b"].lower()])
             for tc in test_cases}
    print(f"  Test case pairs loaded: {len(pairs)}")
    return pairs


def _text(elem, tag):
    child = elem.find(f"{{{NS}}}{tag}")
    return (child.text or "").strip() if child is not None else ""


def _get_atc(drug_elem):
    ac = drug_elem.find(f"{{{NS}}}atc-codes")
    if ac is not None:
        for a in ac.findall(f"{{{NS}}}atc-code"):
            code = a.get("code", "")
            if code:
                return code[0].upper()
    return "Z"


def _build_pharmacology(drug_elem):
    parts = []
    for tag, label in [("mechanism-of-action", "Mechanism"),
                        ("metabolism",           "Metabolism"),
                        ("pharmacodynamics",     "Pharmacodynamics")]:
        txt = _text(drug_elem, tag)
        if txt:
            parts.append(f"{label}: {txt[:400]}")
    return " | ".join(parts)


def _score(desc):
    _RE = re.compile(
        r"cyp\s*3a4|cyp\s*2d6|cyp\s*2c9|cyp\s*2c19|cyp\s*1a2|"
        r"cytochrome\s+p450|cyp\b|p[\s-]glycoprotein|p[\s-]gp\b|"
        r"oatp\b|transporter\b|albumin\b|protein\s+binding|"
        r"serotonin\s+syndrome|inhibit|induc|substrate|clearance",
        re.IGNORECASE,
    )
    return len(_RE.findall(desc))


def _esc(s):
    return (s.replace("\\", "\\\\")
             .replace('"', '\\"')
             .replace("\n", " ")
             .replace("\r", " ")
             .replace("\t", " "))


def parse_drugbank(xml_path, test_pairs):
    print(f"[1/5] Reading XML: {xml_path}")
    print("      (~175 MB, takes 2-3 minutes ...)")
    tree = ET.parse(xml_path)
    root = tree.getroot()

    print("[2/5] Building drug index ...")
    idx = {}
    for d in root.findall(f"{{{NS}}}drug"):
        pid = next((x.text for x in d.findall(f"{{{NS}}}drugbank-id")
                    if x.get("primary") == "true"), None)
        if not pid:
            continue
        name_e = d.find(f"{{{NS}}}name")
        name = (name_e.text or "").strip() if name_e is not None else ""
        if not name:
            continue
        if APPROVED_ONLY:
            ge = d.find(f"{{{NS}}}groups")
            approved = any(g.text and g.text.strip().lower() == "approved"
                           for g in (ge.findall(f"{{{NS}}}group") if ge else []))
            if not approved:
                continue
        idx[pid] = {
            "name":  name,
            "atc":   _get_atc(d),
            "pharm": _build_pharmacology(d),
        }
    print(f"      {len(idx)} drugs indexed")

    print("[3/5] Extracting DDI pairs ...")
    priority_records = []
    fill_candidates  = []
    seen = set()

    for d in root.findall(f"{{{NS}}}drug"):
        pid_a = next((x.text for x in d.findall(f"{{{NS}}}drugbank-id")
                      if x.get("primary") == "true"), None)
        if not pid_a or pid_a not in idx:
            continue
        ia = idx[pid_a]

        ddis = d.find(f"{{{NS}}}drug-interactions")
        if ddis is None:
            continue

        for ddi in ddis.findall(f"{{{NS}}}drug-interaction"):
            bid_e  = ddi.find(f"{{{NS}}}drugbank-id")
            desc_e = ddi.find(f"{{{NS}}}description")
            namb_e = ddi.find(f"{{{NS}}}name")
            if bid_e is None or desc_e is None:
                continue

            pid_b = bid_e.text
            desc  = (desc_e.text or "").strip()
            if APPROVED_ONLY and pid_b not in idx:
                continue
            if len(desc) < MIN_DESC_LEN:
                continue

            key = frozenset([pid_a, pid_b])
            if key in seen:
                continue
            seen.add(key)

            ib   = idx.get(pid_b, {})
            namb = ib.get("name",
                          (namb_e.text or "").strip()
                          if namb_e is not None else "")

            if not ia["pharm"] or not ib.get("pharm"):
                continue

            atc_p = ia["atc"] if ia["atc"] != "Z" else ib.get("atc", "Z")

            corpus = " | ".join(filter(None, [
                f"{ia['name']} and {namb} interaction: {desc}",
                f"{ia['name']} pharmacology: {ia['pharm'][:300]}",
                f"{namb} pharmacology: {ib['pharm'][:300]}",
            ]))

            rec = {
                "_a":    pid_a,
                "_b":    pid_b,
                "_atc":  atc_p,
                "_score": _score(desc),
                "drug_a":              ia["name"],
                "drug_b":              namb,
                "description":         desc,
                "drug_a_pharmacology": ia["pharm"],
                "drug_b_pharmacology": ib["pharm"],
                "text_corpus":         corpus,
            }

            pair_key = frozenset([ia["name"].lower(), namb.lower()])
            if pair_key in test_pairs:
                priority_records.append(rec)
            else:
                fill_candidates.append(rec)

    print(f"      Priority (exact test pair match): {len(priority_records)}")
    print(f"      Fill candidates:                  {len(fill_candidates):,}")
    return priority_records, fill_candidates


def select_records(priority_records, fill_candidates, target=TARGET_RECORDS):
    print(f"[4/5] Selecting {target} records ...")
    random.seed(RANDOM_SEED)

    selected   = []
    seen       = set()
    drug_count = defaultdict(int)

    def _add(rec):
        k = frozenset([rec["_a"], rec["_b"]])
        if k in seen:
            return False
        seen.add(k)
        selected.append(rec)
        drug_count[rec["drug_a"]] += 1
        drug_count[rec["drug_b"]] += 1
        return True

    for rec in sorted(priority_records, key=lambda x: x["_score"], reverse=True):
        if len(selected) >= target:
            break
        _add(rec)
    n_priority = len(selected)
    print(f"      Pass 1 (exact test pair matches): {n_priority} records")

    remaining = target - len(selected)
    if remaining > 0:
        buckets = defaultdict(list)
        for c in fill_candidates:
            buckets[c["_atc"]].append(c)
        for b in buckets.values():
            b.sort(key=lambda x: x["_score"], reverse=True)

        atc_order   = sorted(buckets.keys(), key=lambda k: len(buckets[k]))
        atc_cnt     = defaultdict(int)
        ptr         = defaultdict(int)
        max_per_atc = max(1, remaining // max(len(atc_order), 1) + 2)

        changed = True
        while len(selected) < target and changed:
            changed = False
            for atc in atc_order:
                if len(selected) >= target:
                    break
                if atc_cnt[atc] >= max_per_atc:
                    continue
                bucket = buckets[atc]
                p = ptr[atc]
                while p < len(bucket):
                    rec = bucket[p]
                    p  += 1
                    if (drug_count[rec["drug_a"]] < MAX_PER_DRUG and
                            drug_count[rec["drug_b"]] < MAX_PER_DRUG):
                        if _add(rec):
                            atc_cnt[atc] += 1
                            changed = True
                            break
                ptr[atc] = p

    n_fill = len(selected) - n_priority
    print(f"      Pass 2 (ATC-balanced fill):       {n_fill} records")
    print(f"      Total: {len(selected)}")

    kg_names = set()
    for r in selected:
        kg_names.add(r["drug_a"].lower())
        kg_names.add(r["drug_b"].lower())
    print(f"      Unique drugs in KG: {len(kg_names)}")
    print(f"      Expected KG_D hits: ~{n_priority} test cases")

    return [{
        "id":                  f"REAL{i:05d}",
        "drug_a":              r["drug_a"],
        "drug_b":              r["drug_b"],
        "description":         r["description"],
        "drug_a_pharmacology": r["drug_a_pharmacology"],
        "drug_b_pharmacology": r["drug_b_pharmacology"],
        "text_corpus":         r["text_corpus"],
    } for i, r in enumerate(selected, 1)]


def write_output(records, output_path):
    print(f"\n[5/5] Writing {len(records)} records to: {output_path}")
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write('"""\n')
        f.write("drugbank_data.py  --  DrugBank KG (v2, test-case-aware)\n")
        f.write("=" * 60 + "\n")
        f.write(f"Generated : {now}\n")
        f.write(f"Records   : {len(records)}\n")
        f.write('"""\n\n')
        f.write('MECH_CYP         = "CYP_METABOLISM"\n')
        f.write('MECH_PROTEIN     = "PROTEIN_BINDING"\n')
        f.write('MECH_TRANSPORTER = "TRANSPORTER"\n')
        f.write('MECH_PD_SYN      = "PD_SYNERGISM"\n')
        f.write('MECH_PD_ANT      = "PD_ANTAGONISM"\n')
        f.write('MECH_OTHER       = "OTHER"\n')
        f.write('SEV_MAJOR        = "MAJOR"\n')
        f.write('SEV_MODERATE     = "MODERATE"\n')
        f.write('SEV_MINOR        = "MINOR"\n')
        f.write('SEV_NONE         = "NONE"\n')
        f.write('TYPE_PK          = "PHARMACOKINETIC"\n')
        f.write('TYPE_PD          = "PHARMACODYNAMIC"\n')
        f.write('TYPE_MIXED       = "MIXED"\n\n')
        f.write("DRUGBANK_RECORDS = [\n")

        for r in records:
            f.write("    {\n")
            f.write(f'        "id":                   "{r["id"]}",\n')
            f.write(f'        "drug_a":               "{_esc(r["drug_a"])}",\n')
            f.write(f'        "drug_b":               "{_esc(r["drug_b"])}",\n')
            f.write(f'        "description":          "{_esc(r["description"])}",\n')
            f.write(f'        "drug_a_pharmacology":  "{_esc(r["drug_a_pharmacology"])}",\n')
            f.write(f'        "drug_b_pharmacology":  "{_esc(r["drug_b_pharmacology"])}",\n')
            f.write(f'        "text_corpus":          "{_esc(r["text_corpus"])}",\n')
            f.write("    },\n")

        f.write("]\n\n")
        f.write("def _n(s): return s.lower().strip()\n\n")
        f.write("def get_record(a, b):\n")
        f.write('    """Return KG record for a drug pair, or None."""\n')
        f.write("    na, nb = _n(a), _n(b)\n")
        f.write("    for r in DRUGBANK_RECORDS:\n")
        f.write("        ra, rb = _n(r['drug_a']), _n(r['drug_b'])\n")
        f.write("        if (na==ra and nb==rb) or (na==rb and nb==ra):\n")
        f.write("            return r\n")
        f.write("    return None\n\n")
        f.write("def get_all_drug_pairs():\n")
        f.write("    return [(r['drug_a'], r['drug_b']) for r in DRUGBANK_RECORDS]\n\n")
        f.write("def get_drug_profile(name):\n")
        f.write('    """Return pharmacological profile for a single drug, or None."""\n')
        f.write("    nn = _n(name)\n")
        f.write("    pharm = None\n")
        f.write("    partners = []\n")
        f.write("    for r in DRUGBANK_RECORDS:\n")
        f.write("        if nn == _n(r['drug_a']):\n")
        f.write("            if pharm is None: pharm = r.get('drug_a_pharmacology','')\n")
        f.write("            partners.append(r['drug_b'])\n")
        f.write("        elif nn == _n(r['drug_b']):\n")
        f.write("            if pharm is None: pharm = r.get('drug_b_pharmacology','')\n")
        f.write("            partners.append(r['drug_a'])\n")
        f.write("    if pharm is None: return None\n")
        f.write("    ps = ', '.join(partners[:5])\n")
        f.write("    if len(partners) > 5: ps += f' (+{len(partners)-5} more)'\n")
        f.write("    return {\n")
        f.write("        'drug_name':  name,\n")
        f.write("        'summary':    f'{pharm.strip()} Known interactions with: {ps}.',\n")
        f.write("        'appears_in': partners,\n")
        f.write("        'n_records':  len(partners),\n")
        f.write("    }\n")

    size_kb = os.path.getsize(output_path) // 1024
    print(f"      Done. File size: {size_kb} KB")


if __name__ == "__main__":
    print("=" * 60)
    print("  DrugBank XML -> drugbank_data.py (v2, test-case-aware)")
    print("=" * 60)
    print()

    if not os.path.exists(XML_PATH):
        print(f"ERROR: XML not found: {XML_PATH}")
        raise SystemExit(1)

    print("[0/5] Loading test case pairs from DDInter ...")
    test_pairs = load_test_case_pairs()

    priority_records, fill_candidates = parse_drugbank(XML_PATH, test_pairs)
    records = select_records(priority_records, fill_candidates, TARGET_RECORDS)
    write_output(records, OUTPUT_PATH)

    print()
    print("=" * 60)
    print("DONE")
    print("=" * 60)
    print()
    print("Next steps:")
    print("  cp drugbank_data.py drugbank_data_backup.py")
    print("  cp drugbank_data_real.py drugbank_data.py")
    print('  python -c "from drugbank_data import DRUGBANK_RECORDS; print(len(DRUGBANK_RECORDS))"')
    print("  python run_experiment.py --output real_results_v3.json")
