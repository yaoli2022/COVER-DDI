import sqlite3
import threading
from dataclasses import dataclass, field


@dataclass
class DrugInteraction:
    partner_drug: str
    description:  str


@dataclass
class MindMapSubgraph:
    drug_a:           str
    drug_b:           str
    interactions_a:   list[DrugInteraction] = field(default_factory=list)
    interactions_b:   list[DrugInteraction] = field(default_factory=list)
    drug_a_found:     bool = False
    drug_b_found:     bool = False

    def to_text(self) -> str:
        lines = []

        lines.append(f"Known interactions involving {self.drug_a}:")
        if self.interactions_a:
            for i, inter in enumerate(self.interactions_a, 1):
                lines.append(
                    f"  [{i}] {self.drug_a} + {inter.partner_drug}: "
                    f"{inter.description}"
                )
        else:
            lines.append(
                f"  No known interactions found for {self.drug_a} "
                f"in the knowledge base."
            )

        lines.append("")

        lines.append(f"Known interactions involving {self.drug_b}:")
        if self.interactions_b:
            for i, inter in enumerate(self.interactions_b, 1):
                lines.append(
                    f"  [{i}] {self.drug_b} + {inter.partner_drug}: "
                    f"{inter.description}"
                )
        else:
            lines.append(
                f"  No known interactions found for {self.drug_b} "
                f"in the knowledge base."
            )

        return "\n".join(lines)


class MindMapDB:

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._conn   = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock   = threading.Lock()
        print(f"  [MindMapDB] Connected to: {db_path}")

    def get_interactions_for_drug(self,
                                   drug_name: str,
                                   top_k: int = 5
                                   ) -> list[DrugInteraction]:
        name = drug_name.lower().strip()
        results = []

        with self._lock:
            cur = self._conn.cursor()

            cur.execute("""
                SELECT db_drug.name AS partner, d.description
                FROM ddi d
                JOIN drugs da ON d.drug_a_id = da.drug_id
                JOIN drugs db_drug ON d.drug_b_id = db_drug.drug_id
                WHERE LOWER(da.name) = ?
                  AND LENGTH(d.description) >= 40
                LIMIT ?
            """, (name, top_k))
            for row in cur.fetchall():
                results.append(DrugInteraction(
                    partner_drug=row["partner"],
                    description=row["description"]
                ))

            if len(results) < top_k:
                remaining = top_k - len(results)
                cur.execute("""
                    SELECT da_drug.name AS partner, d.description
                    FROM ddi d
                    JOIN drugs da_drug ON d.drug_a_id = da_drug.drug_id
                    JOIN drugs db ON d.drug_b_id = db.drug_id
                    WHERE LOWER(db.name) = ?
                      AND LENGTH(d.description) >= 40
                    LIMIT ?
                """, (name, remaining))
                for row in cur.fetchall():
                    results.append(DrugInteraction(
                        partner_drug=row["partner"],
                        description=row["description"]
                    ))

            if len(results) < top_k:
                remaining = top_k - len(results)
                cur.execute("""
                    SELECT db_drug.name AS partner, d.description
                    FROM ddi d
                    JOIN drugs da ON d.drug_a_id = da.drug_id
                    JOIN drugs db_drug ON d.drug_b_id = db_drug.drug_id
                    WHERE LOWER(da.name) LIKE ?
                      AND LENGTH(d.description) >= 40
                    LIMIT ?
                """, (f"%{name}%", remaining))
                for row in cur.fetchall():
                    descs = {r.description for r in results}
                    if row["description"] not in descs:
                        results.append(DrugInteraction(
                            partner_drug=row["partner"],
                            description=row["description"]
                        ))

        return results[:top_k]

    def build_subgraph(self,
                        drug_a: str,
                        drug_b: str,
                        top_k: int = 5
                        ) -> MindMapSubgraph:
        interactions_a = self.get_interactions_for_drug(drug_a, top_k)
        interactions_b = self.get_interactions_for_drug(drug_b, top_k)

        return MindMapSubgraph(
            drug_a=drug_a,
            drug_b=drug_b,
            interactions_a=interactions_a,
            interactions_b=interactions_b,
            drug_a_found=len(interactions_a) > 0,
            drug_b_found=len(interactions_b) > 0,
        )

    def close(self):
        self._conn.close()
