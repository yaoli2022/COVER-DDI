import sqlite3
import os
import threading

_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "drugbank_kg.db")
if not os.path.exists(_DB_PATH):
    _DB_PATH = "drugbank_kg.db"
if not os.path.exists(_DB_PATH):
    raise FileNotFoundError(
        f"drugbank_kg.db not found. Run build_kg_db.py first.\nExpected: {_DB_PATH}")

MECH_CYP         = "CYP_METABOLISM"
MECH_PROTEIN     = "PROTEIN_BINDING"
MECH_TRANSPORTER = "TRANSPORTER"
MECH_PD_SYN      = "PD_SYNERGISM"
MECH_PD_ANT      = "PD_ANTAGONISM"
MECH_OTHER       = "OTHER"
SEV_MAJOR        = "MAJOR"
SEV_MODERATE     = "MODERATE"
SEV_MINOR        = "MINOR"
SEV_NONE         = "NONE"
TYPE_PK          = "PHARMACOKINETIC"
TYPE_PD          = "PHARMACODYNAMIC"
TYPE_MIXED       = "MIXED"

_conn_lock = threading.Lock()
_conn      = sqlite3.connect(_DB_PATH, check_same_thread=False)
_conn.row_factory = sqlite3.Row
_conn.execute("PRAGMA cache_size=-64000")
_conn.execute("PRAGMA temp_store=MEMORY")
_conn.execute("PRAGMA journal_mode=WAL")

MAX_CORPUS_LEN = 300

def _row_to_dict(row) -> dict:
    desc    = row["description"]
    name_a  = row["name_a"]
    name_b  = row["name_b"]
    pharm_a = row["pharm_a"]
    pharm_b = row["pharm_b"]
    corpus  = " | ".join([
        f"{name_a} and {name_b} interaction: {desc}",
        f"{name_a} pharmacology: {pharm_a[:MAX_CORPUS_LEN]}",
        f"{name_b} pharmacology: {pharm_b[:MAX_CORPUS_LEN]}",
    ])
    return {
        "id":                  f"REAL{row['rec_id']:05d}",
        "drug_a":              name_a,
        "drug_b":              name_b,
        "description":         desc,
        "drug_a_pharmacology": pharm_a,
        "drug_b_pharmacology": pharm_b,
        "text_corpus":         corpus,
    }

_JOIN_SQL = """
    SELECT d.rec_id,
           da.name        AS name_a,
           db.name        AS name_b,
           da.pharmacology AS pharm_a,
           db.pharmacology AS pharm_b,
           d.description
    FROM ddi d
    JOIN drugs da ON d.drug_a_id = da.drug_id
    JOIN drugs db ON d.drug_b_id = db.drug_id
"""


def get_record(a: str, b: str) -> dict | None:
    na = a.lower().strip()
    nb = b.lower().strip()
    with _conn_lock:
        row = _conn.execute(
            _JOIN_SQL +
            "WHERE (da.name_lower=? AND db.name_lower=?)"
            "   OR (da.name_lower=? AND db.name_lower=?) LIMIT 1",
            (na, nb, nb, na)
        ).fetchone()
    return _row_to_dict(row) if row else None


def get_drug_profile(name: str) -> dict | None:
    nn = name.lower().strip()
    with _conn_lock:
        drug_row = _conn.execute(
            "SELECT drug_id, name, pharmacology FROM drugs WHERE name_lower=?",
            (nn,)
        ).fetchone()
        if drug_row is None:
            return None
        drug_id = drug_row["drug_id"]
        pharm   = drug_row["pharmacology"]
        partners_a = _conn.execute(
            "SELECT db.name FROM ddi d JOIN drugs db ON d.drug_b_id=db.drug_id "
            "WHERE d.drug_a_id=? LIMIT 200", (drug_id,)
        ).fetchall()
        partners_b = _conn.execute(
            "SELECT da.name FROM ddi d JOIN drugs da ON d.drug_a_id=da.drug_id "
            "WHERE d.drug_b_id=? LIMIT 200", (drug_id,)
        ).fetchall()

    partners = [r[0] for r in partners_a] + [r[0] for r in partners_b]
    n  = len(partners)
    ps = ", ".join(partners[:5])
    if n > 5:
        ps += f" (+{n-5} more)"

    return {
        "drug_name":  name,
        "summary":    f"{pharm.strip()} Known interactions with: {ps}.",
        "appears_in": partners,
        "n_records":  n,
    }


def get_all_drug_pairs() -> list[tuple]:
    with _conn_lock:
        rows = _conn.execute(
            "SELECT da.name, db.name FROM ddi d "
            "JOIN drugs da ON d.drug_a_id=da.drug_id "
            "JOIN drugs db ON d.drug_b_id=db.drug_id"
        ).fetchall()
    return [(r[0], r[1]) for r in rows]


class _LazyRecords:
    def __len__(self):
        with _conn_lock:
            return _conn.execute("SELECT COUNT(*) FROM ddi").fetchone()[0]

    def __iter__(self):
        with _conn_lock:
            rows = _conn.execute(_JOIN_SQL + " ORDER BY d.rec_id").fetchall()
        for row in rows:
            yield _row_to_dict(row)

    def __getitem__(self, idx):
        if isinstance(idx, int):
            with _conn_lock:
                row = _conn.execute(
                    _JOIN_SQL + " LIMIT 1 OFFSET ?", (idx,)
                ).fetchone()
            if row is None:
                raise IndexError(f"Index {idx} out of range")
            return _row_to_dict(row)
        raise TypeError("Use get_record() for named lookups")

    def __repr__(self):
        return f"<DrugBankRecords: {len(self):,} records>"


DRUGBANK_RECORDS = _LazyRecords()


if __name__ == "__main__":
    print(f"Database : {_DB_PATH}")
    print(f"Records  : {len(DRUGBANK_RECORDS):,}")
    r = get_record("Warfarin", "Aspirin")
    print(f"Warfarin+Aspirin : {'FOUND' if r else 'not in KG'}")
    p = get_drug_profile("Warfarin")
    if p:
        print(f"Warfarin profile : {p['n_records']} interactions")
