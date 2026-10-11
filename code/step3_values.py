from __future__ import annotations

import collections
import json
import os
from fractions import Fraction

from scoring_view import LV, YN, Cells, big, binom_two_sided, by_arm, cells, fq, index
from scoring_view import fm as _fm, fs as _fs


def fs(x, d=3):
    return "n/a" if x is None else _fs(x, d)


def fm(x, d=3):
    return "n/a" if x is None else _fm(x, d)


def dif(a, b):
    return None if a is None or b is None else a - b


def paper_values(ev, L):
    V = {}
    NINE = ["C1", "C2", "C3", "C5", "C7", "C8", "C9", "C11", "C4"]
    CONDS = NINE + ["C6"]
    ranks = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth"]
    O = L
    mb = by_arm(ev["main"])
    C = {c: cells(mb[c], O) for c in CONDS}
    for c in CONDS:
        x = C[c]
        V.update({f"{c}.recall": fq(x.recall()), f"{c}.f1": fq(x.f1()), f"{c}.fpr": fq(x.fpr()), f"{c}.mcc": fq(x.mcc()),
                  f"{c}.precision": fq(x.precision()), f"{c}.abst_pct": fq(100 * x.abst(), 1), f"{c}.cov_pct": fq(100 * x.cov(), 1),
                  f"{c}.coverage": fq(x.cov()), f"{c}.er": fq(x.er()), f"{c}.recall_all": fq(x.rall()),
                  f"{c}.f1_abst_as_error": fq(x.strict()),
                  f"{c}.nonpair": fq(cells(mb[c], O, lambda e: e.bench != "D").recall()),
                  f"{c}.pair": fq(cells(mb[c], O, lambda e: e.bench == "D").recall())})
        for s in ("D", "C", "B", "A", "ALL"):
            y = x if s == "ALL" else cells(mb[c], O, lambda e, s=s: e.bench == s)
            V.update({f"{c}.{s}.sensitivity": fq(y.recall()), f"{c}.{s}.specificity": fq(y.spec()),
                      f"{c}.{s}.f1_answered": fq(y.f1()), f"{c}.{s}.abst_pct": fq(100 * y.abst(), 1)})
    V["C4.C.sens"] = V["C4.C.sensitivity"]
    V["C4.abst3"], V["C4.risk"], V["C4.unk.after"] = fq(C["C4"].abst()), fq(C["C4"].risk()), big(C["C4"].up + C["C4"].un)
    V["C4.strict.rank"] = ranks[sorted(NINE, key=lambda c: -C[c].strict()).index("C4")]
    V["C4.recall_all.rank"] = ranks[sorted(NINE, key=lambda c: -C[c].rall()).index("C4")]
    NP = {c: cells(mb[c], O, lambda e: e.bench != "D") for c in ("C7", "C8", "C9")}
    V["graph.nonpair.min"] = fq(min(x.recall() for x in NP.values())); V["graph.nonpair.max"] = fq(max(x.recall() for x in NP.values()))
    hard = [e for e in mb["C4"] if e.bench != "D"] + mb["C4_hard"]
    H = cells(hard, O)
    V.update({"hard.f1": fq(H.f1()), "hard.fpr": fq(H.fpr()), "hard.mcc": fq(H.mcc()), "hard.abst": fq(H.abst()),
              "hard.dF1": fq(abs(H.f1() - C["C4"].f1())), "C6.dF1": fq(abs(C["C6"].f1() - C["C4"].f1()))})
    for s in ("D", "ALL"):
        y = cells(mb["C4_hard"], O, lambda e, s=s: s == "ALL" or e.bench == s)
        V.update({f"C4_hard.{s}.sensitivity": fq(y.recall()), f"C4_hard.{s}.specificity": fq(y.spec()),
                  f"C4_hard.{s}.f1_answered": fq(y.f1()), f"C4_hard.{s}.abst_pct": fq(100 * y.abst(), 1)})
    def sevacc(evs):
        ok = n = 0
        for e in evs:
            if e.y(L) == "YES" and e.pred == "YES" and e.sev_pred in LV and e.sev(L) in LV:
                n += 1; ok += e.sev_pred == e.sev(L)
        return ok, n
    sev = {c: sevacc(mb[c]) for c in NINE}
    for c in NINE:
        V[f"{c}.sevacc"] = fq(Fraction(*sev[c]))
    order = sorted(NINE, key=lambda c: -Fraction(*sev[c]))
    V["C4.sevacc.rank"], V["sevacc.best"] = ranks[order.index("C4")], fq(Fraction(*sev[order[0]]))
    npos = sum(1 for e in mb["C4"] if e.y(L) == "YES" and e.sev(L) in LV)
    V["C4.sev.neutral"], V["soft.sev"], V["hard.sev"] = fq(1 - Fraction(sev["C4"][1] - sev["C4"][0], npos)), fq(Fraction(*sev["C4"])), fq(Fraction(*sevacc(hard)))
    for c in ("C4", "C1", "C6"):
        for g in LV:
            x = cells(mb[c], O, lambda e, g=g: e.y(L) == "YES" and e.sev(L) == g)
            V[f"sevrec.{c}.{g}"] = fq(x.recall())
            if c == "C4":
                V[f"sevabst.C4.{g}"] = fq(Fraction(x.up, x.tp + x.fn + x.up))
    for c in ("C1", "C4", "C11"):
        pts = []
        for k in range(1, 5):
            acc = set("DCBA"[:k])
            x = cells(mb[c], O, lambda e: e.bench in acc)
            pts.append((Fraction(x.ans, len(mb[c])), 1 - Fraction(x.tp + x.tn, x.ans)))
        area = sum((pts[i + 1][0] - pts[i][0]) * (pts[i][1] + pts[i + 1][1]) / 2 for i in range(3))
        V[f"{c}.aurc"] = fq(area / (pts[-1][0] - pts[0][0]))
        for i, (cv, rk) in enumerate(pts, 1):
            V[f"tier.{c}.{i}.risk"], V[f"tier.{c}.{i}.cov"], V[f"tier.{c}.{i}.covpct"] = fq(rk), fq(cv), fq(100 * cv, 1)
    one = [e for e in mb["C1"] if e.model == "GPT-4o" and e.y(L) is not None]
    for s in ("A", "C"):
        P = Fraction(sum(1 for e in one if e.bench == s and e.y(L) == "YES"), sum(1 for e in one if e.bench == s))
        V[f"prior.{s}.pct"] = fq(100 * P, 1)
        if s == "A":
            V["prior.allyes.A"] = fq(2 * P / (1 + P))
    disc = lambda e: e.bench == "D" and e.y_orig == "NO"
    X = {c: cells(mb[c], O, lambda e: not disc(e)) for c in CONDS}
    xo = sorted(NINE, key=lambda c: -X[c].f1())
    V["x.2.f1"], V["x.3.f1"] = fq(X[xo[1]].f1()), fq(X[xo[2]].f1())
    V["x.C6.f1"], V["x.C6.mcc"] = fq(X["C6"].f1()), fq(X["C6"].mcc())
    V["x.gap.f1"], V["x.gap.mcc"] = fq(float(X["C6"].f1()) - float(X["C4"].f1())), fq(X["C6"].mcc() - X["C4"].mcc())
    V["x.gap.n"] = str(len({e.pair for e in mb["C4"] if e.y(L) is not None}) - len({e.pair for e in mb["C4"] if disc(e) and e.y(L) is not None}))
    PM = lambda m, c: cells([e for e in mb[c] if e.model == m], O)
    V["route.gemini"], V["route.grok"] = fq(PM("Gemini", "C4").f1() - PM("Gemini", "C1").f1()), fs(PM("Grok", "C4").f1() - PM("Grok", "C1").f1())
    V["gpt4o.C4.abst_pct"], V["grok.C4.abst_pct"], V["g.gemini.C4.abst_pct"] = (fq(100 * PM(m, "C4").abst(), 1) for m in ("GPT-4o", "Grok", "Gemini"))
    V["gpt4o.C1.abst_pct"], V["grok.C1.abst_pct"] = fq(100 * PM("GPT-4o", "C1").abst(), 1), fq(100 * PM("Grok", "C1").abst(), 1)
    V["g.gpt4o.C4.mcc"], V["g.grok.C4.mcc"], V["g.llama.C4.mcc"] = (fq(PM(m, "C4").mcc()) for m in ("GPT-4o", "Grok", "Llama"))
    V["g.grok.C6.f1"], V["g.grok.C6.mcc"], V["g.grok.C6.covpct"] = fq(PM("Grok", "C6").f1()), fq(PM("Grok", "C6").mcc()), fq(100 * PM("Grok", "C6").cov(), 1)
    V["g.grok.C4.recall"], V["g.grok.C1.recall"] = fq(PM("Grok", "C4").recall()), fq(PM("Grok", "C1").recall())
    for c in ("C1", "C2", "C3", "C7", "C8", "C9", "C11"):
        V[f"strict.{c}"] = fs(C["C4"].strict() - C[c].strict())
    i4 = index([e for e in mb["C4"] if e.y(L) is not None])
    for c in ("C1", "C2"):
        ic = index([e for e in mb[c] if e.y(L) is not None])
        both = [k for k in i4 if i4[k].pred in YN and ic[k].pred in YN]
        wk = sum(i4[k].pred != i4[k].y(L) for k in both); wm = sum(ic[k].pred != ic[k].y(L) for k in both)
        b_ = sum(1 for k in both if i4[k].pred != i4[k].y(L) and ic[k].pred == ic[k].y(L))
        c_ = sum(1 for k in both if i4[k].pred == i4[k].y(L) and ic[k].pred != ic[k].y(L))
        V[f"mc.{c}.n"], V[f"mc.{c}.kgv"], V[f"mc.{c}.m"] = big(len(both)), fq(Fraction(wk, len(both))), fq(Fraction(wm, len(both)))
        V[f"mc.{c}.p"] = fq(binom_two_sided(b_, c_), 2)

    A, B, Cb = by_arm(ev["A_threearm"]), by_arm(ev["B_evidence_only"]), by_arm(ev["C_ddi_specific"])
    fc = lambda g, arm, s=None, m=None: cells(g[arm], O, lambda e: (s is None or e.bench == s) and (m is None or e.model == m))
    a0, b0, b1, c0 = fc(A, "A0-Full"), fc(B, "C4-SoftControl"), fc(B, "C12-EvidenceOnly"), fc(Cb, "C4-SoftControl")
    V["app.ctrl.min"], V["app.ctrl.max"] = fq(min(a0.abst(), b0.abst(), c0.abst())), fq(max(a0.abst(), b0.abst(), c0.abst()))
    V["A1.C.dF1"] = fq(abs(fc(A, "A1-NoDisclosure", "C").f1() - fc(A, "A0-Full", "C").f1()))
    V["A1.D.dF1"] = fq(abs(fc(A, "A1-NoDisclosure", "D").f1() - fc(A, "A0-Full", "D").f1()))
    V["A1.B.gain"] = fq(fc(A, "A1-NoDisclosure", "B").f1() - fc(A, "A0-Full", "B").f1())
    V["B.ctrl.abst_pct"], V["B.evo.abst_pct"] = fq(100 * b0.abst(), 1), fq(100 * b1.abst(), 1)
    V["B.dF1"], V["B.dR"] = fq(abs(b1.f1() - b0.f1())), fq(abs(b1.recall() - b0.recall()))
    V["B.ctrl.strict"], V["B.evo.strict"] = fq(b0.strict()), fq(b1.strict())
    cc = {k: fc(Cb, k) for k in ("C1-Control", "C4-SoftControl", "DDI-GPT", "CBR-DDI", "TextDDI")}
    V["C.ddigpt.fpr"], V["C.textddi.recall"] = fq(cc["DDI-GPT"].fpr()), fq(cc["TextDDI"].recall())
    V["C.textddi.C.recall"], V["C.llm.C.recall"] = fq(fc(Cb, "TextDDI", "C").recall()), fq(fc(Cb, "C1-Control", "C").recall())
    V["C.ddigpt.C.fpr"], V["C.cbr.C.fpr"] = fq(fc(Cb, "DDI-GPT", "C").fpr()), fq(fc(Cb, "CBR-DDI", "C").fpr())
    for k, tag in (("C4-SoftControl", "kgv"), ("DDI-GPT", "ddigpt"), ("CBR-DDI", "cbr"), ("TextDDI", "textddi")):
        V[f"C.{tag}.f1"], V[f"C.{tag}.sf1"] = fq(cc[k].f1()), fq(cc[k].strict())
    E8 = by_arm(ev["DL-E_evidence"])
    e8 = {k: fc(E8, k) for k in ("DL-Base", "DL-2HOP", "DL-ANALOG")}
    V.update({"e8.base.f1": fq(e8["DL-Base"].f1()), "e8.hop.f1": fq(e8["DL-2HOP"].f1()), "e8.ana.f1": fq(e8["DL-ANALOG"].f1()),
              "e8.base.abst_pct": fq(100 * e8["DL-Base"].abst(), 1), "e8.hop.abst_pct": fq(100 * e8["DL-2HOP"].abst(), 1),
              "e8.base.mcc": fq(e8["DL-Base"].mcc()), "e8.hop.mcc": fq(e8["DL-2HOP"].mcc()),
              "e8.ana.recall": fq(e8["DL-ANALOG"].recall()), "e8.ana.fpr": fq(e8["DL-ANALOG"].fpr()),
              "e8.base.fpr": fq(e8["DL-Base"].fpr()), "e8.hop.fpr": fq(e8["DL-2HOP"].fpr()),
              "e8.ana.recall.base": fq(e8["DL-Base"].recall()), "e8.ana.abst_pct2": fq(100 * e8["DL-ANALOG"].abst(), 1)})
    DLP = by_arm(ev["DL-P_prompt"])
    for k, tag in (("DL-Base", "base"), ("DL-UA", "ua")):
        x = fc(DLP, k, "C")
        V[f"dl.{tag}.recall"], V[f"dl.{tag}.abst_pct"], V[f"dl.{tag}.sf1"] = fq(x.recall()), fq(100 * x.abst(), 1), fq(x.strict())
    E12, E6 = by_arm(ev["E12_wording"]), by_arm(ev["E6_replication"])
    V012 = ("V0-Original", "V1-Paraphrase", "V2-Paraphrase")
    spread = lambda vals: max(vals) - min(vals)
    V["wording.f1"] = fq(spread([float(fc(E12, k).f1()) for k in V012]))
    V["wording.mcc"] = fq(spread([fc(E12, k).mcc() for k in V012]))
    V["wording.C.f1"] = fq(spread([float(fc(E12, k, "C").f1()) for k in V012]))
    three = {"A": index(A["A0-Full"]), "P": index(E12["V0-Original"]), "I": index(E6["V0-Original"])}
    keys = set(three["A"]) & set(three["P"]) & set(three["I"])
    vals = collections.defaultdict(list)
    for lab in "API":
        x = cells([three[lab][k] for k in keys], O)
        vals["f1"].append(float(x.f1())); vals["rec"].append(float(x.recall())); vals["mcc"].append(x.mcc()); vals["abst"].append(float(x.abst()))
    for k in ("f1", "rec", "mcc", "abst"):
        V[f"rep.{k}"] = fq(spread(vals[k]))
    agree = collections.defaultdict(list)
    for a_, b_ in (("A", "P"), ("A", "I"), ("P", "I")):
        g = collections.defaultdict(lambda: [0, 0])
        for k in keys:
            same = three[a_][k].pred == three[b_][k].pred
            for grp in ("ALL", f"scenario:{three[a_][k].bench}", f"model:{k[1]}"):
                g[grp][0] += same; g[grp][1] += 1
        for grp, (s_, n_) in g.items():
            agree[grp].append(Fraction(100 * s_, n_))
    for grp, v in agree.items():
        V[f"agree.{grp}"] = f"{fq(min(v), 1)}--{fq(max(v), 1)}"
    def aqual(g, ctrl, cf, filt=lambda e: True):
        idx, cnt_ = index(g[cf]), collections.Counter()
        for e in g[ctrl]:
            if not filt(e):
                continue
            gt, p, pc = e.y(L), e.pred, idx[(e.pair, e.model)].pred
            if gt is None:
                continue
            if p != "UNKNOWN":
                cnt_["A" if p == gt else "C"] += 1
            elif pc == "UNKNOWN":
                cnt_["U"] += 1
            else:
                cnt_["B" if pc == gt else "D"] += 1
        return cnt_
    prec = lambda c_: fq(Fraction(c_["D"], c_["B"] + c_["D"]))
    rec = lambda c_: fq(Fraction(c_["D"], c_["C"] + c_["D"]))
    g_all = aqual(B, "C4-SoftControl", "C12-EvidenceOnly")
    V["aq.prec"], V["aq.rec"] = prec(g_all), rec(g_all)
    V["aq.D"], V["aq.B"], V["aq.U"], V["aq.abst"] = big(g_all["D"]), big(g_all["B"]), big(g_all["U"]), big(g_all["B"] + g_all["D"] + g_all["U"])
    V["aq.A.prec"] = prec(aqual(B, "C4-SoftControl", "C12-EvidenceOnly", lambda e: e.bench == "A"))
    V["aq.C.prec"] = prec(aqual(B, "C4-SoftControl", "C12-EvidenceOnly", lambda e: e.bench == "C"))
    for m, tag in (("Llama", "llama"), ("Grok", "grok"), ("GPT-4o", "gpt4o"), ("Gemini", "gemini")):
        g_ = aqual(B, "C4-SoftControl", "C12-EvidenceOnly", lambda e, m=m: e.model == m)
        V[f"aq.{tag}.prec"], V[f"aq.{tag}.rec"] = prec(g_), rec(g_)
        V[f"aq.{tag}.abst_pct"] = fq(Fraction(100 * (g_["B"] + g_["D"] + g_["U"]), sum(g_.values())), 1)
    gA = aqual(A, "A0-Full", "A1-NoDisclosure")
    V["aqA.U"], V["aqA.prec"], V["aqA.rec"] = big(gA["U"]), prec(gA), rec(gA)
    idx = index(B["C12-EvidenceOnly"])
    fbc, orc = Cells(), Cells()
    for e in B["C4-SoftControl"]:
        gt, p, pa = e.y(L), e.pred, idx[(e.pair, e.model)].pred
        if gt is None:
            continue
        fbc.add(p if p != "UNKNOWN" else pa, gt)
        orc.add(gt if (p == gt or pa == gt) else ("UNKNOWN" if p == pa == "UNKNOWN" else (p if p != "UNKNOWN" else pa)), gt)
    V.update({"fb.cov.from": fq(b0.cov()), "fb.cov.to": fq(fbc.cov()), "fb.er.from": fq(b0.er()), "fb.er.to": fq(fbc.er()),
              "fb.sf1.from": fq(b0.strict()), "fb.sf1.to": fq(fbc.strict()), "fb.f1.from": fq(b0.f1()), "fb.f1.to": fq(fbc.f1()),
              "orc.sf1": fq(orc.strict()), "orc.f1": fq(orc.f1())})

    EX = by_arm(ev["Ext"])
    V["ext.C.dF1"] = fs(fc(EX, "C4-soft", "C").f1() - fc(EX, "C1", "C").f1())
    rc = lambda arm: cells(EX[arm], O, lambda e: e.record == "C")
    V["ext.rec.C.dF1"] = fs(rc("C4-soft").f1() - rc("C1").f1())
    V["ext.rec.C.pairs"] = str(len({e.pair for e in EX["C1"] if e.record == "C" and e.y(L) is not None}))
    V["ext.rule.moved"] = str(len({e.pair for e in EX["C1"] if e.record != e.entity}))
    FR = by_arm(ev["E13_frontier"])
    c1, c4 = fc(FR, "C1", "C"), fc(FR, "C4-soft", "C")
    V["fr.C.f1.c1"], V["fr.C.f1.c4"], V["fr.C.sens.c1"], V["fr.C.sens.c4"] = fq(c1.f1()), fq(c4.f1()), fq(c1.recall()), fq(c4.recall())
    for b in ("E13_frontier", "E16_snapshots"):
        for m in sorted({e.model for e in ev[b]}):
            mv = collections.Counter((e.bench, e.run) for e in ev[b] if e.model == m and e.arm != "C1" and e.bench != e.run)
            got = (str(sum(mv.values())), str(mv[("B", "C")]), str(mv[("A", "B")]), str(mv[("A", "C")]))
            V.setdefault("rt.moved", got[0]); V.setdefault("rt.BC", got[1]); V.setdefault("rt.AB", got[2]); V.setdefault("rt.AC", got[3])
            assert got == (V["rt.moved"], V["rt.BC"], V["rt.AB"], V["rt.AC"]), (b, m, got)

    E17 = by_arm(ev["e17_fullrag"])
    for c in ("C3", "C5", "C11"):
        for s in "DCBA":
            sub = [e for e in E17.get(c, []) if e.bench == s]
            if sub:
                V[f"e17.{c}.{s}.full"] = fq(cells(sub, O).recall())
                V[f"e17.{c}.{s}.old"] = V[f"{c}.{s}.sensitivity"]
    for c, scope in (("C3", "all"), ("C5", "all"), ("C11", "np")):
        keep = (lambda e: True) if scope == "all" else (lambda e: e.bench != "D")
        for ctag, x in (("old", cells(mb[c], O, keep)), ("full", cells(E17[c], O, keep))):
            V[f"e17d.{c}.{scope}.recall.{ctag}"] = fq(x.recall()); V[f"e17d.{c}.{scope}.fpr.{ctag}"] = fq(x.fpr())
            V[f"e17d.{c}.{scope}.mcc.{ctag}"] = fm(x.mcc())

    D18, D19, D20 = by_arm(ev["e18_ablation"]), by_arm(ev["e19_schema"]), by_arm(ev["e20_evidence"])
    for tag, arm in (("d0", D18["D0-Control"]), ("d2", D18["D2-MaskedPair"])):
        x = cells(arm, O, lambda e: e.bench == "D")
        V.update({f"mask.{tag}.recall": fq(x.recall()), f"mask.{tag}.fpr": fq(x.fpr()), f"mask.{tag}.mcc": fq(x.mcc()),
                  f"mask.{tag}.cov": fq(x.cov()), f"mask.{tag}.f1": fq(x.f1())})
    def contrast(ctrl, arm, s=None):
        ci = index(ctrl)
        sel = [e for e in arm if (e.pair, e.model) in ci and (s is None or e.bench == s)]
        x, y = cells([ci[(e.pair, e.model)] for e in sel], O), cells(sel, O)
        return x, y
    D0, D1, D3, D4 = D18["D0-Control"], D18["D1-NoKGNote"], D19["D3-MergedSchema"], D20["D4-MergedEvidence"]
    A0, A1d, A2d = A["A0-Full"], A["A1-NoDisclosure"], A["A2-FreeConfidence"]
    for tag, ctrl, arm, s in (("kgn.all", D0, D1, None), ("conf.all", A0, A2d, None), ("sch.all", D0, D3, None), ("evi.C", D0, D4, "C"),
                              ("cov.all", A0, A1d, None), ("cov.D", A0, A1d, "D"), ("sch.D", D0, D3, "D"), ("sch.C", D0, D3, "C")):
        x, y = contrast(ctrl, arm, s)
        V[f"ff.{tag}.abst"] = fs(dif(y.abst(), x.abst()))
    for tag, s in (("all", None), ("C", "C"), ("B", "B")):
        x, y = contrast(A0, A1d, s)
        V[f"ff.cov.{tag}.mcc"] = fs(dif(y.mcc(), x.mcc()))
    E21 = by_arm(ev["e21_batchE"])
    for a, tag in (("E1-NoCoverageText", "e1"), ("E2-EvidenceLayout", "e2"), ("E3-NoKBOnlySystem", "e3")):
        for s in ("ALL", "D", "C", "B", "A"):
            x, y = contrast(E21["E0-Control"], E21[a], None if s == "ALL" else s)
            if not y.n:
                continue
            V[f"ff.{tag}.{s}.abst"], V[f"ff.{tag}.{s}.mcc"] = fs(dif(y.abst(), x.abst())), fs(dif(y.mcc(), x.mcc()))
            V[f"ff.{tag}.{s}.recall"], V[f"ff.{tag}.{s}.fpr"] = fs(dif(y.recall(), x.recall())), fs(dif(y.fpr(), x.fpr()))
            for ctag, c_ in (("e0", x), (tag, y)):
                V[f"bE.{tag}.{s}.abst_pct.{ctag}"] = fq(100 * c_.abst(), 1)
                V[f"bE.{tag}.{s}.recall.{ctag}"], V[f"bE.{tag}.{s}.fpr.{ctag}"] = fq(c_.recall()), fq(c_.fpr())
                V[f"bE.{tag}.{s}.mcc.{ctag}"] = fm(c_.mcc())
    return V


def run(ev, L, out, log):
    V = paper_values(ev, L)
    with open(os.path.join(out, f"values_{L}.json"), "w", encoding="utf-8") as fh:
        json.dump(V, fh, indent=1, sort_keys=True, ensure_ascii=False)
    log(f"  paper values: {len(V)} keys -> values_{L}.json")
