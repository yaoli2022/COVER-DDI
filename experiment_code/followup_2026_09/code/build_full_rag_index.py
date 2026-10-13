from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)

DB = os.path.join(ROOT, "drugbank_kg.db")
OUT = os.path.join(ROOT, "followup_2026_09", "index")
MAX_CORPUS_LEN = 300
TOP_K = 3
LOW_CONFIDENCE_THRESHOLD = 0.3


def tokenise(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return [t for t in text.split() if len(t) > 1]


def doc_text(name_a, name_b, desc, pharm_a, pharm_b):
    return " | ".join([
        f"{name_a} and {name_b} interaction: {desc}",
        f"{name_a} pharmacology: {(pharm_a or '')[:MAX_CORPUS_LEN]}",
        f"{name_b} pharmacology: {(pharm_b or '')[:MAX_CORPUS_LEN]}",
    ])


def stream(conn):
    q = ("SELECT d.rec_id, a.name, b.name, d.description, a.pharmacology, b.pharmacology "
         "FROM ddi d JOIN drugs a ON a.drug_id = d.drug_a_id JOIN drugs b ON b.drug_id = d.drug_b_id")
    for rec_id, na, nb, desc, pa, pb in conn.execute(q):
        yield rec_id, na, nb, doc_text(na, nb, desc, pa, pb)


def main():
    t0 = time.time()
    cases = json.load(open(os.path.join(ROOT, "rerun_2026_09", "results", "main_GPT-4o.json")))["results"]
    queries = [{"case_id": c["case_id"], "drug_a": c["drug_a"], "drug_b": c["drug_b"],
                "kg_scenario": c["kg_scenario"]} for c in cases]
    print(f"queries: {len(queries)}")

    conn = sqlite3.connect(DB)
    conn.execute("PRAGMA cache_size=-200000")

    print("pass 1/2  document frequency ...", flush=True)
    df, N = Counter(), 0
    for _, _, _, text in stream(conn):
        N += 1
        df.update(set(tokenise(text)))
        if N % 100000 == 0:
            print(f"    {N:,} docs  {time.time()-t0:.0f}s", flush=True)
    idf = {t: math.log((N + 1) / (c + 1)) + 1.0 for t, c in df.items()}
    print(f"    N = {N:,} docs, vocab = {len(idf):,}  ({time.time()-t0:.0f}s)", flush=True)

    qvecs, qnorm = [], []
    term_to_q = defaultdict(list)
    for qi, q in enumerate(queries):
        toks = tokenise(f"{q['drug_a']} {q['drug_b']}")
        tf, total = Counter(toks), max(len(toks), 1)
        v = {t: (c / total) * idf[t] for t, c in tf.items() if t in idf}
        qvecs.append(v)
        qnorm.append(math.sqrt(sum(x * x for x in v.values())) or 1e-10)
        for t in v:
            term_to_q[t].append(qi)
    print(f"    query terms with postings: {len(term_to_q):,}", flush=True)

    print("pass 2/2  scoring ...", flush=True)
    best = [[] for _ in queries]
    n = 0
    for rec_id, na, nb, text in stream(conn):
        n += 1
        toks = tokenise(text)
        hits = {t for t in toks if t in term_to_q}
        if not hits:
            continue
        tf, total = Counter(toks), max(len(toks), 1)
        dvec = {t: (c / total) * idf.get(t, 0.0) for t, c in tf.items()}
        dnorm = math.sqrt(sum(x * x for x in dvec.values())) or 1e-10
        touched = set()
        for t in hits:
            touched.update(term_to_q[t])
        for qi in touched:
            dot = sum(qvecs[qi].get(t, 0.0) * dvec.get(t, 0.0) for t in qvecs[qi])
            if dot <= 0:
                continue
            sim = dot / (qnorm[qi] * dnorm)
            b = best[qi]
            if len(b) < TOP_K:
                b.append((sim, rec_id)); b.sort(reverse=True)
            elif sim > b[-1][0]:
                b[-1] = (sim, rec_id); b.sort(reverse=True)
        if n % 100000 == 0:
            print(f"    {n:,} docs  {time.time()-t0:.0f}s", flush=True)

    txt = {}
    need = {rid for b in best for _, rid in b}
    for rec_id, na, nb, text in stream(conn):
        if rec_id in need:
            txt[rec_id] = (na, nb, text)
    out = {}
    for qi, q in enumerate(queries):
        ps = [{"rec_id": rid, "similarity": sim, "drug_a": txt[rid][0],
               "drug_b": txt[rid][1], "text": txt[rid][2]} for sim, rid in best[qi]]
        mx = ps[0]["similarity"] if ps else 0.0
        out[q["case_id"]] = {"drug_a": q["drug_a"], "drug_b": q["drug_b"],
                             "kg_scenario": q["kg_scenario"], "passages": ps,
                             "max_similarity": mx, "low_confidence": mx < LOW_CONFIDENCE_THRESHOLD}
    os.makedirs(OUT, exist_ok=True)
    json.dump({"metadata": {"n_docs": N, "vocab": len(idf), "top_k": TOP_K,
                            "threshold": LOW_CONFIDENCE_THRESHOLD, "db": "drugbank_kg.db",
                            "built_s": round(time.time() - t0, 1)}, "retrieval": out},
              open(os.path.join(OUT, "full_rag_top3.json"), "w"), indent=1)
    print(f"wrote full_rag_top3.json  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
