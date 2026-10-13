import sqlite3
import threading
from dataclasses import dataclass, field


@dataclass
class KGPath:
    nodes:      list[str]
    relations:  list[str]
    description: str = ""

    @property
    def hop(self) -> int:
        return len(self.relations)

    def to_natural_language(self) -> str:
        if self.hop == 1:
            desc = self.description if self.description else \
                f"{self.nodes[0]} directly interacts with {self.nodes[1]}."
            return f"[1-hop] {self.nodes[0]} → {self.nodes[1]}: {desc}"

        elif self.hop == 2:
            mid = self.nodes[1]
            desc_ab = self.description.split("||")[0] if "||" in \
                self.description else ""
            desc_bc = self.description.split("||")[1] if "||" in \
                self.description else ""
            path_str = (
                f"[2-hop] {self.nodes[0]} → {mid} → {self.nodes[2]}: "
                f"{self.nodes[0]} interacts with {mid}"
            )
            if desc_ab:
                path_str += f" ({desc_ab.strip()})"
            path_str += f", and {mid} interacts with {self.nodes[2]}"
            if desc_bc:
                path_str += f" ({desc_bc.strip()})"
            path_str += "."
            return path_str

        else:
            path_str = " → ".join(self.nodes)
            return f"[{self.hop}-hop] {path_str}"


@dataclass
class KPathsContext:
    drug_a:      str
    drug_b:      str
    paths:       list[KGPath] = field(default_factory=list)
    direct_found: bool = False

    @property
    def k(self) -> int:
        return len(self.paths)

    def to_path_text(self) -> str:
        if not self.paths:
            return (
                f"No reasoning paths found between {self.drug_a} "
                f"and {self.drug_b} in the knowledge base."
            )

        lines = [
            f"Reasoning paths from {self.drug_a} to {self.drug_b} "
            f"in the DrugBank knowledge graph ({self.k} paths):"
        ]
        for i, path in enumerate(self.paths, 1):
            lines.append(f"  Path {i}: {path.to_natural_language()}")

        return "\n".join(lines)


class KPathsDB:

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._conn   = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock   = threading.Lock()
        print(f"  [KPathsDB] Connected to: {db_path}")


    def _get_direct_paths(self,
                           drug_a: str,
                           drug_b: str) -> list[KGPath]:
        a = drug_a.lower().strip()
        b = drug_b.lower().strip()
        paths = []

        with self._lock:
            cur = self._conn.cursor()

            for da, db_, src, tgt in [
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
                    LIMIT 1
                """, (da, db_))
                row = cur.fetchone()
                if row:
                    paths.append(KGPath(
                        nodes=[src, tgt],
                        relations=["interacts_with"],
                        description=row["description"]
                    ))
                    break

            if not paths:
                for da, db_, src, tgt in [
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
                        LIMIT 1
                    """, (f"%{da}%", f"%{db_}%"))
                    row = cur.fetchone()
                    if row:
                        paths.append(KGPath(
                            nodes=[src, tgt],
                            relations=["interacts_with"],
                            description=row["description"]
                        ))
                        break

        return paths


    def _get_shared_partners(self,
                              drug_a: str,
                              drug_b: str,
                              top_k: int = 5) -> list[str]:
        a = drug_a.lower().strip()
        b = drug_b.lower().strip()

        with self._lock:
            cur = self._conn.cursor()

            cur.execute("""
                SELECT DISTINCT
                    CASE WHEN LOWER(da.name) LIKE ? THEN db.name
                         ELSE da.name END AS partner
                FROM ddi d
                JOIN drugs da ON d.drug_a_id = da.drug_id
                JOIN drugs db ON d.drug_b_id = db.drug_id
                WHERE (LOWER(da.name) LIKE ? OR LOWER(db.name) LIKE ?)
                  AND LENGTH(d.description) >= 40
                LIMIT 50
            """, (f"%{a}%", f"%{a}%", f"%{a}%"))
            partners_a = {row["partner"].lower()
                          for row in cur.fetchall()
                          if row["partner"]}

            cur.execute("""
                SELECT DISTINCT
                    CASE WHEN LOWER(da.name) LIKE ? THEN db.name
                         ELSE da.name END AS partner
                FROM ddi d
                JOIN drugs da ON d.drug_a_id = da.drug_id
                JOIN drugs db ON d.drug_b_id = db.drug_id
                WHERE (LOWER(da.name) LIKE ? OR LOWER(db.name) LIKE ?)
                  AND LENGTH(d.description) >= 40
                LIMIT 50
            """, (f"%{b}%", f"%{b}%", f"%{b}%"))
            partners_b = {row["partner"].lower()
                          for row in cur.fetchall()
                          if row["partner"]}

        shared = partners_a & partners_b
        shared.discard(a)
        shared.discard(b)

        return list(shared)[:top_k]

    def _get_description_for_pair(self,
                                   drug_x: str,
                                   drug_y: str) -> str:
        x = drug_x.lower().strip()
        y = drug_y.lower().strip()

        with self._lock:
            cur = self._conn.cursor()
            for da, db_ in [(x, y), (y, x)]:
                cur.execute("""
                    SELECT d.description
                    FROM ddi d
                    JOIN drugs da ON d.drug_a_id = da.drug_id
                    JOIN drugs db ON d.drug_b_id = db.drug_id
                    WHERE LOWER(da.name) LIKE ?
                      AND LOWER(db.name) LIKE ?
                      AND LENGTH(d.description) >= 40
                    LIMIT 1
                """, (f"%{da}%", f"%{db_}%"))
                row = cur.fetchone()
                if row:
                    return row["description"][:200]
        return ""

    def _get_twohop_paths(self,
                           drug_a: str,
                           drug_b: str,
                           top_k: int = 3) -> list[KGPath]:
        shared_partners = self._get_shared_partners(drug_a, drug_b,
                                                     top_k=top_k * 2)
        paths = []
        seen_intermediates = set()

        for partner in shared_partners:
            if partner in seen_intermediates:
                continue
            if len(paths) >= top_k:
                break

            desc_ab = self._get_description_for_pair(drug_a, partner)
            desc_bc = self._get_description_for_pair(partner, drug_b)

            if desc_ab or desc_bc:
                actual_partner = partner
                paths.append(KGPath(
                    nodes=[drug_a, actual_partner, drug_b],
                    relations=["interacts_with", "interacts_with"],
                    description=f"{desc_ab}||{desc_bc}"
                ))
                seen_intermediates.add(partner)

        return paths


    def extract_paths(self,
                       drug_a: str,
                       drug_b: str,
                       k: int = 3) -> KPathsContext:
        all_paths = []

        direct = self._get_direct_paths(drug_a, drug_b)
        all_paths.extend(direct)

        remaining = k - len(all_paths)
        if remaining > 0:
            twohop = self._get_twohop_paths(drug_a, drug_b,
                                             top_k=remaining)
            all_paths.extend(twohop)

        return KPathsContext(
            drug_a=drug_a,
            drug_b=drug_b,
            paths=all_paths[:k],
            direct_found=len(direct) > 0,
        )

    def close(self):
        self._conn.close()
