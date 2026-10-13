import sqlite3
import threading
from dataclasses import dataclass, field


@dataclass
class KGTriple:
    subject:   str
    relation:  str
    obj:       str
    description: str = ""

    def to_text(self) -> str:
        if self.description:
            return f"({self.subject}, interacts_with, {self.obj}): {self.description}"
        return f"({self.subject}, interacts_with, {self.obj})"


@dataclass
class StructGPTContext:
    drug_a:          str
    drug_b:          str
    direct_triples:  list[KGTriple] = field(default_factory=list)
    profile_a:       str = ""
    profile_b:       str = ""
    pair_found:      bool = False
    drug_a_found:    bool = False
    drug_b_found:    bool = False

    def to_linearised_text(self) -> str:
        lines = []

        lines.append("--- KNOWLEDGE GRAPH TRIPLES ---")
        if self.direct_triples:
            lines.append(
                f"Direct interaction records for "
                f"({self.drug_a}, {self.drug_b}):"
            )
            for triple in self.direct_triples:
                lines.append(f"  {triple.to_text()}")
        else:
            lines.append(
                f"No direct interaction record found for "
                f"({self.drug_a}, {self.drug_b}) in the knowledge base."
            )

        lines.append("")

        lines.append("--- INDIVIDUAL DRUG PROFILES ---")
        if self.profile_a:
            lines.append(f"{self.drug_a} pharmacology:")
            lines.append(f"  {self.profile_a}")
        else:
            lines.append(
                f"{self.drug_a}: not found in knowledge base.")

        lines.append("")

        if self.profile_b:
            lines.append(f"{self.drug_b} pharmacology:")
            lines.append(f"  {self.profile_b}")
        else:
            lines.append(
                f"{self.drug_b}: not found in knowledge base.")

        lines.append("--- END KNOWLEDGE GRAPH ---")
        return "\n".join(lines)


class StructGPTDB:

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._conn   = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock   = threading.Lock()
        print(f"  [StructGPTDB] Connected to: {db_path}")

    def get_direct_triples(self,
                            drug_a: str,
                            drug_b: str,
                            top_k: int = 3) -> list[KGTriple]:
        a = drug_a.lower().strip()
        b = drug_b.lower().strip()
        results = []

        with self._lock:
            cur = self._conn.cursor()

            for da, db_, subj, obj_ in [
                (a, b, drug_a, drug_b),
                (b, a, drug_b, drug_a)
            ]:
                cur.execute("""
                    SELECT d.description
                    FROM ddi d
                    JOIN drugs da ON d.drug_a_id = da.drug_id
                    JOIN drugs db ON d.drug_b_id = db.drug_id
                    WHERE LOWER(da.name) = ?
                      AND LOWER(db.name) = ?
                      AND LENGTH(d.description) >= 40
                    LIMIT ?
                """, (da, db_, top_k))
                for row in cur.fetchall():
                    results.append(KGTriple(
                        subject=subj,
                        relation="interacts_with",
                        obj=obj_,
                        description=row["description"]
                    ))
                if results:
                    break

            if not results:
                for da, db_, subj, obj_ in [
                    (a, b, drug_a, drug_b),
                    (b, a, drug_b, drug_a)
                ]:
                    cur.execute("""
                        SELECT d.description
                        FROM ddi d
                        JOIN drugs da ON d.drug_a_id = da.drug_id
                        JOIN drugs db ON d.drug_b_id = db.drug_id
                        WHERE LOWER(da.name) LIKE ?
                          AND LOWER(db.name) LIKE ?
                          AND LENGTH(d.description) >= 40
                        LIMIT ?
                    """, (f"%{da}%", f"%{db_}%", top_k))
                    for row in cur.fetchall():
                        results.append(KGTriple(
                            subject=subj,
                            relation="interacts_with",
                            obj=obj_,
                            description=row["description"]
                        ))
                    if results:
                        break

        return results[:top_k]

    def get_drug_profile(self, drug_name: str) -> str:
        name = drug_name.lower().strip()

        with self._lock:
            cur = self._conn.cursor()

            cur.execute("""
                SELECT pharmacology
                FROM drugs
                WHERE LOWER(name) = ?
                LIMIT 1
            """, (name,))
            row = cur.fetchone()
            if row and row["pharmacology"]:
                return row["pharmacology"][:500]

            cur.execute("""
                SELECT pharmacology
                FROM drugs
                WHERE LOWER(name) LIKE ?
                LIMIT 1
            """, (f"%{name}%",))
            row = cur.fetchone()
            if row and row["pharmacology"]:
                return row["pharmacology"][:500]

        return ""

    def build_context(self,
                       drug_a: str,
                       drug_b: str,
                       top_k: int = 3) -> StructGPTContext:
        direct    = self.get_direct_triples(drug_a, drug_b, top_k)
        profile_a = self.get_drug_profile(drug_a)
        profile_b = self.get_drug_profile(drug_b)

        return StructGPTContext(
            drug_a=drug_a,
            drug_b=drug_b,
            direct_triples=direct,
            profile_a=profile_a,
            profile_b=profile_b,
            pair_found=len(direct) > 0,
            drug_a_found=bool(profile_a),
            drug_b_found=bool(profile_b),
        )

    def close(self):
        self._conn.close()
