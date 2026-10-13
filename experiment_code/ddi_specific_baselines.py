from __future__ import annotations

import math
import re
import sqlite3
import threading
from collections import Counter
from functools import lru_cache

DB_PATH = "drugbank_kg.db"
DDI_TERMS = {
    "cyp", "cyp3a4", "cyp2d6", "cyp2c9", "cyp1a2", "cytochrome", "p450",
    "inhibitor", "inducer", "substrate", "metabolism", "metabolised", "metabolized",
    "transporter", "p-glycoprotein", "oatp", "bcrp", "efflux",
    "protein", "binding", "albumin", "plasma", "clearance", "excretion", "renal",
    "hepatic", "qt", "serotonin", "bleeding", "sedation", "additive", "synergistic",
    "antagonist", "agonist", "receptor", "concentration", "exposure", "half-life",
}
_TOKEN = re.compile(r"[a-z0-9][a-z0-9\-]+")


class _KGReader:

    def __init__(self, db_path: str = DB_PATH):
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA query_only=1")
        self._lock = threading.Lock()

    def query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def drug_id(self, name: str) -> int | None:
        rows = self.query("SELECT drug_id FROM drugs WHERE name_lower = ? LIMIT 1",
                          (name.lower().strip(),))
        return rows[0]["drug_id"] if rows else None

    def pharmacology(self, name: str) -> str:
        rows = self.query("SELECT pharmacology FROM drugs WHERE name_lower = ? LIMIT 1",
                          (name.lower().strip(),))
        return rows[0]["pharmacology"] if rows and rows[0]["pharmacology"] else ""

    def neighbours(self, name: str, limit: int = 200) -> list[tuple[str, str]]:
        did = self.drug_id(name)
        if did is None:
            return []
        rows = self.query(
            """
            SELECT partner, description FROM (
                SELECT p.name AS partner, d.description AS description
                FROM ddi d JOIN drugs p ON p.drug_id = d.drug_b_id
                WHERE d.drug_a_id = ?
                UNION ALL
                SELECT p.name AS partner, d.description AS description
                FROM ddi d JOIN drugs p ON p.drug_id = d.drug_a_id
                WHERE d.drug_b_id = ?
            ) ORDER BY partner LIMIT ?
            """, (did, did, limit))
        return [(r["partner"], r["description"]) for r in rows]

    def pair_description(self, a: str, b: str) -> str | None:
        ida, idb = self.drug_id(a), self.drug_id(b)
        if ida is None or idb is None:
            return None
        rows = self.query(
            "SELECT description FROM ddi WHERE (drug_a_id=? AND drug_b_id=?) "
            "OR (drug_a_id=? AND drug_b_id=?) LIMIT 1", (ida, idb, idb, ida))
        return rows[0]["description"] if rows else None


_READER: _KGReader | None = None


def reader() -> _KGReader:
    global _READER
    if _READER is None:
        _READER = _KGReader()
    return _READER


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.;])\s+|\s*\|\s*", text)
    return [p.strip() for p in parts if len(p.strip()) > 30]


def _sentence_score(sentence: str, other_tokens: set[str]) -> float:
    toks = set(_tokens(sentence))
    overlap = len(toks & other_tokens)
    ddi_hits = len(toks & DDI_TERMS)
    return 2.0 * ddi_hits + overlap / math.sqrt(max(len(toks), 1))


def textddi_context(drug_a: str, drug_b: str, budget_per_drug: int = 4) -> dict:
    kg = reader()
    pa, pb = kg.pharmacology(drug_a), kg.pharmacology(drug_b)
    ta, tb = set(_tokens(pa)), set(_tokens(pb))
    sel_a = sorted(_split_sentences(pa), key=lambda s: -_sentence_score(s, tb))[:budget_per_drug]
    sel_b = sorted(_split_sentences(pb), key=lambda s: -_sentence_score(s, ta))[:budget_per_drug]
    return {
        "drug_a_sentences": sel_a,
        "drug_b_sentences": sel_b,
        "drug_a_has_text": bool(pa),
        "drug_b_has_text": bool(pb),
    }


def ddigpt_context(drug_a: str, drug_b: str, top_k: int = 8) -> dict:
    kg = reader()
    na, nb = kg.neighbours(drug_a), kg.neighbours(drug_b)
    names_a = {p for p, _ in na}
    names_b = {p for p, _ in nb}
    shared = sorted(names_a & names_b)
    return {
        "triples_a": [(drug_a, "interacts_with", p, d) for p, d in na[:top_k]],
        "triples_b": [(drug_b, "interacts_with", p, d) for p, d in nb[:top_k]],
        "n_neighbours_a": len(names_a),
        "n_neighbours_b": len(names_b),
        "shared_partners": shared[:top_k],
        "n_shared": len(shared),
        "direct_pair_description": kg.pair_description(drug_a, drug_b),
    }


@lru_cache(maxsize=1)
def _drug_profile_index() -> tuple[list[str], dict[str, dict[str, float]]]:
    kg = reader()
    rows = kg.query("SELECT name, pharmacology FROM drugs "
                    "WHERE pharmacology IS NOT NULL AND pharmacology != ''")
    docs = {r["name"]: _tokens(r["pharmacology"]) for r in rows}
    n_docs = len(docs)
    df = Counter()
    for toks in docs.values():
        df.update(set(toks))
    vectors: dict[str, dict[str, float]] = {}
    for name, toks in docs.items():
        tf = Counter(toks)
        vec = {}
        for term, count in tf.items():
            if df[term] < 2:
                continue
            idf = math.log(n_docs / df[term])
            weight = (1.0 + math.log(count)) * idf
            if term in DDI_TERMS:
                weight *= 3.0
            vec[term] = weight
        norm = math.sqrt(sum(w * w for w in vec.values()))
        vectors[name] = {t: w / norm for t, w in vec.items()} if norm else {}
    return sorted(docs), vectors


@lru_cache(maxsize=4096)
def _similar_drugs(name: str, k: int = 5) -> list[str]:
    names, vectors = _drug_profile_index()
    target = vectors.get(name)
    if not target:
        return []
    scored = []
    for other in names:
        if other == name:
            continue
        vec = vectors[other]
        if not vec:
            continue
        short, long_ = (target, vec) if len(target) <= len(vec) else (vec, target)
        sim = sum(w * long_.get(t, 0.0) for t, w in short.items())
        if sim > 0:
            scored.append((sim, other))
    scored.sort(key=lambda sc: (-sc[0], sc[1]))
    return [n for _, n in scored[:k]]


def cbr_context(drug_a: str, drug_b: str, excluded_pairs: frozenset,
                k_cases: int = 3, k_neighbours: int = 5) -> dict:
    kg = reader()
    sim_a = _similar_drugs(drug_a, k_neighbours)
    sim_b = _similar_drugs(drug_b, k_neighbours)
    cases = []
    for a2 in sim_a:
        for b2 in sim_b:
            if a2 == b2:
                continue
            key = tuple(sorted((a2.lower(), b2.lower())))
            if key in excluded_pairs:
                continue
            desc = kg.pair_description(a2, b2)
            if desc:
                cases.append({"drug_a": a2, "drug_b": b2, "description": desc})
                if len(cases) >= k_cases:
                    return {"cases": cases, "similar_to_a": sim_a, "similar_to_b": sim_b,
                            "n_cases": len(cases)}
    return {"cases": cases, "similar_to_a": sim_a, "similar_to_b": sim_b,
            "n_cases": len(cases)}
