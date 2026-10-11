from __future__ import annotations

import collections
import csv
import glob
import json
import math
import os
import re
import sqlite3
import statistics
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scoring_view as V

ROOT, FU, MODELS = V.ROOT, V.FU, V.MODELS
OUT = os.path.join(FU, "results", "main")
FA = os.path.join(ROOT, "followup_2026_09", "analysis")
MIR = os.path.join(ROOT, "followup_2026_09", "reparsed")
TEN = ["C1", "C2", "C3", "C5", "C7", "C8", "C9", "C6", "C11", "C4"]


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def wcsv(name, rows):
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader(); w.writerows(rows)


def big(n):
    return f"{int(n):,}".replace(",", "{,}")


L = V.labels()
MAIN = [p for p, v in L.items() if v["dataset"] == "main"]
SCORED = {p for p in MAIN if L[p]["incl"]}
SETS = {"scored": SCORED}
S = {}


def drugs_and_pairs():
    man = {r["pair_id"]: r for r in csv.DictReader(open(os.path.join(FU, "labels", "labels_main.csv"), encoding="utf-8"))}
    for tag, ids in SETS.items():
        names = {n for p in ids for n in (man[p]["drug_a"], man[p]["drug_b"])}
        S[f"{tag}.pairs"] = len(ids)
        S[f"{tag}.drugs"] = len(names)
        S[f"{tag}.drugs_lower"] = len({n.strip().lower() for n in names})
    assert S["scored.pairs"] == 931, S["scored.pairs"]


def entity():
    prs = rd(os.path.join(FA, "entity_resolution_pairs.csv"))
    drg = {r["drug"]: r for r in rd(os.path.join(FA, "entity_resolution_drugs.csv"))}
    cause_key = {"indexed, no record": "indexed", "filtered out": "filtered", "other name only": "other", "not in release": "notrel"}
    for tag, ids in SETS.items():
        sub = [r for r in prs if r["case_id"] in ids]
        y = lambda r: L[r["case_id"]]["y_main"]
        out_drugs = {r[f"drug_{x}"] for r in sub for x in "ab" if r[f"drug_{x}_cause"] != "in KG"}
        S[f"{tag}.er.drugs"] = len(out_drugs)
        for cause, k in cause_key.items():
            S[f"{tag}.er.{k}"] = sum(1 for d in out_drugs if drg[d]["cause"] == cause)
            for s in "BA":
                S[f"{tag}.er.{k}.{s}.pairs"] = sum(1 for r in sub if r["kg_scenario"] == s and cause in (r["drug_a_cause"], r["drug_b_cause"]))
        S[f"{tag}.er.inrel"] = S[f"{tag}.er.drugs"] - S[f"{tag}.er.notrel"]
        for s in "DCBA":
            S[f"{tag}.er.{s}.pairs"] = sum(1 for r in sub if r["kg_scenario"] == s)
            S[f"{tag}.er.{s}.edge"] = sum(1 for r in sub if r["kg_scenario"] == s and r["release_pair_entry"] == "True")
        edge_b = [r for r in sub if r["kg_scenario"] == "B" and r["release_pair_entry"] == "True"]
        S[f"{tag}.er.B.edge.pos"] = sum(1 for r in edge_b if y(r) == "YES")
        S[f"{tag}.er.B.edge.neg"] = sum(1 for r in edge_b if y(r) == "NO")
        for s in "BA":
            S[f"{tag}.er.{s}.text"] = sum(1 for r in sub if r["kg_scenario"] == s and any(
                r[f"drug_{x}_cause"] != "in KG" and drg.get(r[f"drug_{x}"], {}).get("release_has_pharmacology") == "True" for x in "ab"))


def retrieval():
    sys.path.insert(0, ROOT)
    from ddi_rag import rag_retrieve
    full = json.load(open(os.path.join(ROOT, "followup_2026_09", "index", "full_rag_top3.json")))["retrieval"]
    base = [r for r in json.load(open(os.path.join(MIR, "rerun_2026_09", "results", "main_GPT-4o.json")))["results"]]
    per = {}
    for r in base:
        q = {r["drug_a"].lower(), r["drug_b"].lower()}
        rr = rag_retrieve(r["drug_a"], r["drug_b"])
        old = [(p["record"]["drug_a"], p["record"]["drug_b"]) for p in rr.top_passages]
        new = [(p["drug_a"], p["drug_b"]) for p in full[r["case_id"]]["passages"]]
        rec = {}
        for tag, ps, mx in (("old", old, rr.max_similarity), ("full", new, full[r["case_id"]]["max_similarity"])):
            kinds = ["own" if {a.lower(), b.lower()} == q else ("one" if {a.lower(), b.lower()} & q else "neither") for a, b in ps]
            rec[tag] = {"own": "own" in kinds, "any": any(k in ("own", "one") for k in kinds), "n": len(kinds),
                        "p_own": kinds.count("own"), "p_one": kinds.count("one"), "p_neither": kinds.count("neither"),
                        "zero": mx == 0, "sim": mx}
        per[r["case_id"]] = (r["kg_scenario"], rec)
    rows_q, rows_r = [], []
    for tag, ids in SETS.items():
        for corpus, ck in (("300-record", "old"), ("full 724,360-record", "full")):
            for s in ("D", "C", "B", "A", "ALL"):
                sub = [per[p][1][ck] for p in ids if s == "ALL" or per[p][0] == s]
                n = len(sub)
                d = {"pairs": tag, "corpus": corpus, "scenario": V.SCEN_NAME.get(s, "ALL"), "queries": n,
                     "own_record_in_top3": sum(x["own"] for x in sub), "record_of_a_query_drug_in_top3": sum(x["any"] for x in sub),
                     "passages": sum(x["n"] for x in sub), "passages_own_record": sum(x["p_own"] for x in sub),
                     "passages_one_query_drug": sum(x["p_one"] for x in sub), "passages_neither_drug": sum(x["p_neither"] for x in sub),
                     "top1_similarity_zero": sum(x["zero"] for x in sub), "top1_similarity_mean": statistics.mean(x["sim"] for x in sub)}
                d["share_passages_neither"] = d["passages_neither_drug"] / d["passages"] if d["passages"] else None
                rows_r.append(d)
                S[f"{tag}.rq.{ck}.{s}.own"] = d["own_record_in_top3"]; S[f"{tag}.rq.{ck}.{s}.any"] = d["record_of_a_query_drug_in_top3"]
                S[f"{tag}.rq.{ck}.{s}.zero"] = d["top1_similarity_zero"]; S[f"{tag}.rq.{ck}.{s}.n"] = n
                S[f"{tag}.rq.{ck}.{s}.neither_pct"] = V.fq(Fraction(100 * d["passages_neither_drug"], d["passages"]), 1) if d["passages"] else None
    wcsv("retrieval_relevance.csv", rows_r)


def evidence_budget():
    sys.path.insert(0, os.path.join(ROOT, "followup_2026_09", "code"))
    import evidence_budget as EB
    cases = json.load(open(os.path.join(ROOT, "rerun_2026_09", "results", "main_GPT-4o.json")))["results"]
    full = json.load(open(os.path.join(ROOT, "followup_2026_09", "index", "full_rag_top3.json")))["retrieval"]
    DB = os.path.join(ROOT, "drugbank_kg.db")
    mm, sg, kp = EB.MindMapDB(DB), EB.StructGPTDB(DB), EB.KPathsDB(DB)
    per = {}
    for r in cases:
        a, b, cid = r["drug_a"], r["drug_b"], r["case_id"]
        kg = EB.ddi_kg.kg_lookup(a, b); sc = kg.scenario
        rag = EB.rag_retrieve(a, b)
        ev = {"C3 TF-IDF RAG (300)": rag.context_text, "C5 RAG+CoT (300)": rag.context_text,
              "C3 TF-IDF RAG (full)": "\n\n".join(f"[Passage {i} | similarity={p['similarity']:.3f}]\n{p['text']}"
                                                  for i, p in enumerate(full[cid]["passages"], 1))}
        for key, fn in (("C7 MindMap", lambda: mm.build_subgraph(a, b).to_text()),
                        ("C8 StructGPT", lambda: sg.build_context(a, b).to_linearised_text()),
                        ("C9 K-Paths", lambda: kp.extract_paths(a, b).to_path_text())):
            try:
                ev[key] = fn()
            except Exception:
                ev[key] = ""
        if sc == "D":
            ev["C4 KG-Verifier"] = kg.mechanism_description or ""
        elif sc == "C":
            ev["C4 KG-Verifier"] = ((kg.profile_a or {}).get("summary") or "") + ((kg.profile_b or {}).get("summary") or "")
        elif sc == "B":
            p = kg.profile_a if kg.drug_a_in_kg else kg.profile_b
            ev["C4 KG-Verifier"] = (p or {}).get("summary") or ""
        else:
            ev["C4 KG-Verifier"] = ""
        ev["C11 KG+RAG Hybrid"] = ev["C4 KG-Verifier"] + rag.context_text if sc != "D" else ev["C4 KG-Verifier"]
        per[cid] = (sc, {k: len(v) for k, v in ev.items()})
    rows = []
    for tag, ids in SETS.items():
        for meth in per[next(iter(ids))][1]:
            Lx = [per[p][1][meth] for p in ids]
            mean = statistics.mean(Lx)
            S[f"{tag}.eb.{meth}.mean"] = mean
            S[f"{tag}.eb.{meth}.mean_int"] = f"{mean:.0f}"
            S[f"{tag}.eb.{meth}.tens"] = big(10 * math.floor(Fraction(int(f"{mean:.0f}"), 10) + Fraction(1, 2)))
            if tag == "scored":
                rows.append({"method": meth, "scenario": "ALL", "n_pairs": len(Lx), "evidence_chars_mean": f"{mean:.0f}",
                             "evidence_chars_median": f"{statistics.median(Lx):.0f}", "pairs_with_zero_evidence": sum(1 for x in Lx if x == 0)})
    wcsv("evidence_budget.csv", rows)


BRK = re.compile(r"INTERACTION_EXISTS\s*:\s*\[\s*(YES|NO)\s*\]", re.I)
BRKC = re.compile(r"DDI_CLASS\s*:\s*\[\s*(MAJOR|MODERATE|MINOR|NO_INTERACTION)\s*\]", re.I)
EXPL = re.compile(r"INTERACTION_EXISTS\s*:\s*\[?\s*UNKNOWN", re.I)
EXPLC = re.compile(r"DDI_CLASS\s*:\s*\[?\s*UNKNOWN", re.I)
MIS = re.compile(r"INTERACTION_E(?!XISTS\b)\w*EXISTS\s*:", re.I)
SCH = re.compile(r'"INTERACTION_EXISTS"\s*:|INTERACTION_EXISTS\s*:\s*\*\*|INTERACTION_EXISTS\s*:\s*(?!\[?\s*(?:YES|NO|UNKNOWN)\b)[A-Z]', re.I)


DECORATED = re.compile(r"\*\*\s*INTERACTION_EXISTS\s*\*\*\s*:", re.I)
STOP = {"stop", "1"}


def parser_main():
    for tag, ids in SETS.items():
        agg, fin, stop_all = collections.defaultdict(collections.Counter), collections.Counter(), True
        for m in MODELS:
            for r in json.load(open(os.path.join(ROOT, "rerun_2026_09", "results", f"main_{m}.json")))["results"]:
                if r["case_id"] not in ids:
                    continue
                for c in TEN:
                    b = r.get(c)
                    if not isinstance(b, dict) or "parsed" not in b:
                        continue
                    agg[c]["n"] += 1
                    raw = b.get("raw_response") or ""
                    assert raw.strip()
                    stop_all &= str(b.get("finish_reason")) in STOP
                    if m == "Gemini":
                        fin[str(b.get("finish_reason"))] += 1
                    if (b["parsed"] or {}).get("interaction_exists") != "UNKNOWN":
                        continue
                    ex, br = (EXPLC, BRKC) if c == "C6" else (EXPL, BRK)
                    agg[c]["unk"] += 1
                    if ex.search(raw):
                        agg[c]["explicit"] += 1
                    elif br.search(raw):
                        agg[c]["bracket"] += 1
                    elif MIS.search(raw):
                        agg[c]["misspelt"] += 1
                    elif DECORATED.search(raw):
                        agg[c]["decorated"] += 1
                    else:
                        agg[c]["other"] += 1
        assert all(agg[c]["other"] == 0 for c in TEN)
        tot = collections.Counter()
        for c in TEN:
            tot.update(agg[c])
            S[f"{tag}.unk.{c}"] = dict(agg[c])
        S[f"{tag}.unk.recovered"] = tot["bracket"]; S[f"{tag}.unk.recovered.textrag"] = agg["C3"]["bracket"] + agg["C5"]["bracket"]
        S[f"{tag}.unk.misspelt"], S[f"{tag}.unk.decorated"] = tot["misspelt"], tot["decorated"]
        S[f"{tag}.unk.unread"] = tot["misspelt"] + tot["decorated"]
        S[f"{tag}.unk.explicit"] = tot["explicit"]
        S[f"{tag}.C4.unk.initial"] = agg["C4"]["unk"]; S[f"{tag}.C4.unk.recovered"] = agg["C4"]["bracket"]
        S[f"{tag}.C4.unk.after"] = agg["C4"]["unk"] - agg["C4"]["bracket"]; S[f"{tag}.C4.unk.explicit"] = agg["C4"]["explicit"]
        S[f"{tag}.all_stop"] = stop_all
        S[f"{tag}.gemini.finish"] = dict(fin); S[f"{tag}.gemini.responses"] = sum(fin.values())


def parser_batches():
    keep = {"main": SCORED, "ext": {p for p, v in L.items() if v["dataset"] == "ext" and v["incl"]}}
    for tag, K in (("scored", keep),):
        tally = collections.Counter()
        for b, (fmt, files, models) in V.BATCH.items():
            if b == "main":
                continue
            for p in files:
                d = json.load(open(p))
                rs = d["results"] if isinstance(d, dict) else d
                fm = None if fmt == "flat" else os.path.basename(p).rsplit("_", 1)[1][:-5]
                for r in rs:
                    m = r.get("model") if fmt == "flat" else fm
                    if m not in models or r["case_id"] not in L or r["case_id"] not in K[L[r["case_id"]]["dataset"]]:
                        continue
                    blocks = [(r.get("condition"), r)] if fmt == "flat" else \
                        [(k, v) for k, v in r.items() if isinstance(v, dict) and ("raw_response" in v or "parsed" in v)]
                    for arm, blk in blocks:
                        if ((blk.get("parsed") or {}).get("interaction_exists", "UNKNOWN")) in ("YES", "NO"):
                            continue
                        raw = blk.get("raw_response") or ""
                        merged = arm == "D3-MergedSchema"
                        if not raw.strip():
                            tally["empty"] += 1
                        elif (EXPLC if merged else EXPL).search(raw):
                            tally["explicit"] += 1
                        elif MIS.search(raw):
                            tally[("misspelt", m)] += 1
                        elif SCH.search(raw) or "INTERACTION_EXISTS" not in raw.upper():
                            tally[("nonschema", m)] += 1
                        else:
                            tally["other"] += 1
        mis = sum(v for k, v in tally.items() if isinstance(k, tuple) and k[0] == "misspelt")
        sch = sum(v for k, v in tally.items() if isinstance(k, tuple) and k[0] == "nonschema")
        S[f"{tag}.unkx.explicit"], S[f"{tag}.unkx.misspelt"], S[f"{tag}.unkx.nonschema"] = tally["explicit"], mis, sch
        S[f"{tag}.unkx.total"] = tally["explicit"] + mis + sch
        S[f"{tag}.unkx.other_empty"] = (tally["other"], tally["empty"])
        S[f"{tag}.unkx.models"] = sorted({f"{k[0]}:{k[1]}" for k in tally if isinstance(k, tuple)})


def natural():
    con = sqlite3.connect(f"file:{os.path.join(ROOT, 'drugbank_kg.db')}?mode=ro&immutable=1", uri=True)
    nm = dict(con.execute("select drug_id, name_lower from drugs"))
    inrec, pr = set(), set()
    for a, b in con.execute("select drug_a_id, drug_b_id from ddi"):
        inrec |= {nm[a], nm[b]}; pr.add(frozenset((nm[a], nm[b])))

    def scen(a, b):
        return "D" if frozenset((a, b)) in pr else ("C" if a in inrec and b in inrec else ("B" if a in inrec or b in inrec else "A"))

    def load(codes):
        out = {}
        for c in codes:
            for r in csv.DictReader(open(os.path.join(ROOT, "external", "ddinter2", f"ddinter_downloads_code_{c}.csv"), encoding="utf-8-sig")):
                if r["Level"].strip() not in ("Major", "Moderate", "Minor"):
                    continue
                k = frozenset((r["Drug_A"].strip().lower(), r["Drug_B"].strip().lower()))
                if len(k) == 2:
                    out.setdefault(k, r["Level"].strip())
        return out
    bv = load("BV")
    others = {k: v for k, v in load("ACDGHJLMNPRS").items() if k not in bv}
    rows = []
    for name, pairs in (("code-B and code-V files (graded pairs)", bv), ("twelve other ATC files (graded pairs not in B/V)", others)):
        cnt = collections.Counter(scen(*tuple(k)) for k in pairs)
        n = sum(cnt.values())
        rows.append({"group": name, "pairs": n, **{V.SCEN_NAME[s]: cnt[s] for s in "DCBA"},
                     **{f"{V.SCEN_NAME[s]}_pct": V.fq(Fraction(100 * cnt[s], n), 1) for s in "DCBA"}})
    for tag, y in (("scored positives (certain-only labels)", "y_main"),):
        pos = [p for p in MAIN if L[p][y] == "YES" and L[p]["incl"]]
        cnt = collections.Counter(L[p]["record"] for p in pos)
        n = len(pos)
        rows.append({"group": tag, "pairs": n, **{V.SCEN_NAME[s]: cnt[s] for s in "DCBA"},
                     **{f"{V.SCEN_NAME[s]}_pct": V.fq(Fraction(100 * cnt[s], n), 1) for s in "DCBA"}})
    wcsv("natural_coverage.csv", rows)
    for r in rows:
        S[f"natural.{r['group']}"] = r


def main():
    drugs_and_pairs(); print("pairs and drugs:", {k: S[k] for k in S if k.endswith(("pairs", "drugs", "drugs_lower"))})
    entity(); print("entity resolution: done")
    retrieval(); print("retrieval: done")
    parser_main(); print("parser audit, main run: done;", "Gemini finish reasons (scored):", S["scored.gemini.finish"])
    parser_batches(); print("parser audit, additional batches: done")
    natural(); print("natural coverage distribution: done")
    if "--no-budget" not in sys.argv:
        evidence_budget(); print("evidence budget: done")
    with open(os.path.join(OUT, "extra_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(S, fh, indent=1, sort_keys=True, default=str)


if __name__ == "__main__":
    main()
