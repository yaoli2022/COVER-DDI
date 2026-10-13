import xml.etree.ElementTree as ET
import sqlite3
import os
import time

XML_PATH  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "drugbank_data.xml")
DB_PATH   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "drugbank_kg.db")

import os as _os
DB_PATH        = _os.environ.get("KG_DB_PATH", DB_PATH)
APPROVED_ONLY  = _os.environ.get("KG_APPROVED_ONLY", "1") == "1"
MIN_DESC_LEN   = int(_os.environ.get("KG_MIN_DESC_LEN", "40"))
MAX_PHARM_LEN  = int(_os.environ.get("KG_MAX_PHARM_LEN", "400"))
BATCH_SIZE     = 5000

NS = "http://www.drugbank.ca"


def _text(elem, tag):
    child = elem.find(f"{{{NS}}}{tag}")
    return (child.text or "").strip() if child is not None else ""

def _is_approved(drug_elem):
    ge = drug_elem.find(f"{{{NS}}}groups")
    if ge is None:
        return False
    return any(g.text and g.text.strip().lower() == "approved"
               for g in ge.findall(f"{{{NS}}}group"))

def _get_primary_id(drug_elem):
    for id_elem in drug_elem.findall(f"{{{NS}}}drugbank-id"):
        if id_elem.get("primary") == "true":
            return id_elem.text
    return None

def _build_pharmacology(drug_elem):
    parts = []
    for tag, label in [("mechanism-of-action", "Mechanism"),
                        ("metabolism",          "Metabolism"),
                        ("pharmacodynamics",    "Pharmacodynamics")]:
        txt = _text(drug_elem, tag)
        if txt:
            parts.append(f"{label}: {txt[:MAX_PHARM_LEN]}")
    return " | ".join(parts)


def setup_db(db_path):
    if os.path.exists(db_path):
        os.remove(db_path)
        print(f"  Removed existing: {db_path}")

    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA cache_size=-64000")

    conn.execute("""
        CREATE TABLE drugs (
            drug_id      INTEGER PRIMARY KEY,
            name         TEXT NOT NULL,
            name_lower   TEXT NOT NULL,
            pharmacology TEXT NOT NULL
        )
    """)
    conn.execute("CREATE UNIQUE INDEX idx_drug_name ON drugs(name_lower)")

    conn.execute("""
        CREATE TABLE ddi (
            rec_id     INTEGER PRIMARY KEY,
            drug_a_id  INTEGER NOT NULL REFERENCES drugs(drug_id),
            drug_b_id  INTEGER NOT NULL REFERENCES drugs(drug_id),
            description TEXT NOT NULL
        )
    """)
    conn.execute("CREATE INDEX idx_pair     ON ddi(drug_a_id, drug_b_id)")
    conn.execute("CREATE INDEX idx_pair_rev ON ddi(drug_b_id, drug_a_id)")
    conn.execute("CREATE INDEX idx_a        ON ddi(drug_a_id)")
    conn.execute("CREATE INDEX idx_b        ON ddi(drug_b_id)")

    conn.commit()
    return conn


def build_and_insert_drugs(root, conn):
    print("[1/3] Building drug index and inserting into drugs table...")
    pid_to_drug_id = {}
    drug_id = 1
    total   = 0
    batch   = []

    for drug_elem in root.findall(f"{{{NS}}}drug"):
        total += 1
        pid = _get_primary_id(drug_elem)
        if not pid:
            continue
        if APPROVED_ONLY and not _is_approved(drug_elem):
            continue
        name_elem = drug_elem.find(f"{{{NS}}}name")
        name = (name_elem.text or "").strip() if name_elem is not None else ""
        if not name:
            continue
        pharm = _build_pharmacology(drug_elem)
        if not pharm:
            continue

        batch.append((drug_id, name, name.lower().strip(), pharm))
        pid_to_drug_id[pid] = drug_id
        drug_id += 1

        if len(batch) >= BATCH_SIZE:
            conn.executemany("INSERT INTO drugs VALUES (?,?,?,?)", batch)
            conn.commit()
            batch = []

    if batch:
        conn.executemany("INSERT INTO drugs VALUES (?,?,?,?)", batch)
        conn.commit()

    print(f"      Total drugs in XML  : {total:,}")
    print(f"      Approved + pharm    : {len(pid_to_drug_id):,}")
    return pid_to_drug_id


def extract_and_insert_ddi(root, pid_to_drug_id, conn):
    print("[2/3] Extracting DDI pairs and inserting into ddi table...")
    seen     = set()
    batch    = []
    rec_id   = 1
    inserted = 0

    for drug_elem in root.findall(f"{{{NS}}}drug"):
        pid_a = _get_primary_id(drug_elem)
        if not pid_a or pid_a not in pid_to_drug_id:
            continue
        drug_a_id = pid_to_drug_id[pid_a]
        ddis = drug_elem.find(f"{{{NS}}}drug-interactions")
        if ddis is None:
            continue

        for ddi in ddis.findall(f"{{{NS}}}drug-interaction"):
            bid_elem = ddi.find(f"{{{NS}}}drugbank-id")
            if bid_elem is None:
                continue
            pid_b = bid_elem.text
            if not pid_b or pid_b not in pid_to_drug_id:
                continue

            pair_key = frozenset([pid_a, pid_b])
            if pair_key in seen:
                continue
            seen.add(pair_key)

            desc_elem = ddi.find(f"{{{NS}}}description")
            desc = (desc_elem.text or "").strip() if desc_elem is not None else ""
            if len(desc) < MIN_DESC_LEN:
                continue

            drug_b_id = pid_to_drug_id[pid_b]
            batch.append((rec_id, drug_a_id, drug_b_id, desc))
            rec_id += 1

            if len(batch) >= BATCH_SIZE:
                conn.executemany("INSERT INTO ddi VALUES (?,?,?,?)", batch)
                conn.commit()
                inserted += len(batch)
                batch = []
                print(f"\r      Inserted: {inserted:,}", end="", flush=True)

    if batch:
        conn.executemany("INSERT INTO ddi VALUES (?,?,?,?)", batch)
        conn.commit()
        inserted += len(batch)

    print(f"\r      Total DDI pairs inserted: {inserted:,}")
    return inserted


if __name__ == "__main__":
    print("=" * 60)
    print("  DrugBank XML -> SQLite KG Database (normalised schema)")
    print("=" * 60)
    print(f"  Input  : {XML_PATH}")
    print(f"  Output : {DB_PATH}")
    print()

    if not os.path.exists(XML_PATH):
        print(f"ERROR: XML not found: {XML_PATH}")
        raise SystemExit(1)

    t0 = time.time()
    print("Parsing XML (1.8 GB, ~2 min)...")
    tree = ET.parse(XML_PATH)
    root = tree.getroot()
    t1 = time.time()
    print(f"  XML loaded in {t1-t0:.1f}s\n")

    conn       = setup_db(DB_PATH)
    pid_to_did = build_and_insert_drugs(root, conn)
    n_inserted = extract_and_insert_ddi(root, pid_to_did, conn)

    print("\n[3/3] Verifying...")
    n_ddi   = conn.execute("SELECT COUNT(*) FROM ddi").fetchone()[0]
    n_drugs = conn.execute("SELECT COUNT(*) FROM drugs").fetchone()[0]
    db_size = os.path.getsize(DB_PATH) / 1024**2
    conn.close()

    t2 = time.time()
    print(f"      DDI records  : {n_ddi:,}")
    print(f"      Unique drugs : {n_drugs:,}")
    print(f"      DB size      : {db_size:.1f} MB")
    print(f"      Total time   : {t2-t0:.1f}s")
    print()
    print("=" * 60)
    print("DONE")
    print("=" * 60)
