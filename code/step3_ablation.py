from __future__ import annotations

import collections
import os

import scoring_view as V
from step3_lib import (COND_NAMES, SCEN, SCEN_NAMES, YN, by, case6, metrics, paired_bootstrap, ratio_bootstrap, total6,
                       write_csv)
import step3_rescore as R

FF_METRICS = (("abstention", "abstention_rate"), ("recall", "ans_recall"), ("f1", "ans_f1"), ("fpr", "ans_fpr"),
              ("f1_abst_as_error", "strict_f1"), ("mcc", "mcc"))
SCEN_FULL = {"ALL": None, "Pair-level": "D", "Drug-level": "C", "Partial": "B", "Out-of-KG": "A"}


def ff_metrics(a):
    return {"abstention": a["abstention_rate"], "recall": a["ans_recall"], "f1": a["ans_f1"], "fpr": a["ans_fpr"],
            "f1_abst_as_error": a["f1_abst_as_error"], "mcc": a["mcc"]}


def contrast(name, ctrl, arm, note, scenario, L):
    s = SCEN_FULL[scenario]
    if s:
        ctrl = {k: v for k, v in ctrl.items() if v.bench == s}
        arm = {k: v for k, v in arm.items() if v.bench == s}
    keys = sorted(k for k in set(ctrl) & set(arm) if arm[k].y(L) is not None)
    if not keys:
        return None
    ce, ae = [ctrl[k] for k in keys], [arm[k] for k in keys]
    res, n = paired_bootstrap(case6(ae, L), case6(ce, L), keys=tuple(k for _, k in FF_METRICS), hi="ff")
    row = {"factor": name, "scenario": scenario, "contrast": note, "n_evaluations": len(keys), "n_cases": n}
    for m, k in FF_METRICS:
        v = res[k]
        row[f"d_{m}"], row[f"lo_{m}"], row[f"hi_{m}"] = v["delta"], v["lo"], v["hi"]
        row[f"sig_{m}"] = None if v["lo"] is None else ("yes" if v["lo"] * v["hi"] > 0 else "no")
        row[f"undef_draws_{m}"] = v["undefined_draws"]
    a_c, a_a = ff_metrics(metrics(total6(ce, L), "zero")), ff_metrics(metrics(total6(ae, L), "zero"))
    for m, _ in FF_METRICS:
        row[f"control_{m}"], row[f"arm_{m}"] = a_c[m], a_a[m]
    return row


def five_factor(ev, L, out):
    ix = lambda b, a: R.index_all(by(ev[b], lambda e: e.arm)[a])
    D0, D1, D3, D4 = ix("e18_ablation", "D0-Control"), ix("e18_ablation", "D1-NoKGNote"), ix("e19_schema", "D3-MergedSchema"), \
        ix("e20_evidence", "D4-MergedEvidence")
    A0, A1, A2 = ix("A_threearm", "A0-Full"), ix("A_threearm", "A1-NoDisclosure"), ix("A_threearm", "A2-FreeConfidence")
    E0, E1, E2, E3 = (ix("e21_batchE", a) for a in ("E0-Control", "E1-NoCoverageText", "E2-EvidenceLayout", "E3-NoKBOnlySystem"))
    sub = lambda d, keys: {k: d[k] for k in keys}
    specs = [("KG_NOTE", sub(D0, D1), D1, "D0 - D1, batch D, non-Pair-level"),
             ("output schema", D0, D3, "D0 - D3, batch D, all pairs"),
             ("evidence format", sub(D0, D4), D4, "D0 - D4, batch D, non-Pair-level"),
             ("coverage text + KG_NOTE", sub(A0, A1), A1, "A0 - A1, batch A"),
             ("confidence forcing", sub(A0, A2), A2, "A0 - A2, batch A"),
             ("coverage text", sub(E0, E1), E1, "E0 - E1, batch E, all pairs"),
             ("evidence layout", sub(E0, E2), E2, "E0 - E2, batch E, Drug-level and Partial"),
             ("KB-only system sentence", sub(E0, E3), E3, "E0 - E3, batch E, Pair-level and Drug-level")]
    rows = []
    for nm, c, a, note in specs:
        for sc in SCEN_FULL:
            r = contrast(nm, c, a, note, sc, L)
            if r:
                rows.append(r)
    write_csv(os.path.join(out, "five_factor.csv"), rows)


def acc_metrics(a):
    return {"class_absent": a["class_absent"], "N": a["N"], "n_answered": a["answered"], "coverage": a["coverage"], "precision": a["ans_precision"],
            "recall": a["ans_recall"], "recall_all": a["strict_recall"], "f1_answered": a["ans_f1"], "specificity": a["specificity"],
            "fpr": a["ans_fpr"], "abstention": a["abstention_rate"], "f1_abst_as_error": a["f1_abst_as_error"], "mcc": a["mcc"],
            **{k: a[k] for k in ("TP", "FP", "FN", "TN", "UNKp", "UNKn")}}


def collect(evs, conds, L):
    acc = collections.defaultdict(list)
    for e in evs:
        if e.arm not in conds:
            continue
        keys = [(e.arm, e.model, e.bench), (e.arm, e.model, "ALL"), (e.arm, "ALL", e.bench), (e.arm, "ALL", "ALL")]
        if e.bench != "D":
            keys += [(e.arm, e.model, "NONPAIR"), (e.arm, "ALL", "NONPAIR")]
        for k in keys:
            acc[k].append(e)
    return acc


SNAME = {"D": "Pair-level", "C": "Drug-level", "B": "Partial", "A": "Out-of-KG", "NONPAIR": "non-Pair-level (D0/D1 shared subset)",
         "ALL": "ALL"}


def batch_d(ev, L, out):
    DN = {"D0-Control": "KG-Verifier control", "D1-NoKGNote": "KG_NOTE removed only", "D2-MaskedPair": "Pair-level record withheld"}
    acc = collect(ev["e18_ablation"], DN, L)
    rows = []
    for (c, model, sc), evs in sorted(acc.items()):
        a = metrics(total6(evs, L), "zero")
        if a["N"]:
            rows.append({"condition": c, "arm": DN[c], "model": model, "scenario": SNAME[sc], **acc_metrics(a)})
    write_csv(os.path.join(out, "batchD_ablation.csv"), rows)
    A = by(ev["e18_ablation"], lambda e: e.arm)
    mk = []
    for model in ["ALL"] + V.MODELS:
        for c in ("D0-Control", "D2-MaskedPair"):
            evs = [e for e in A[c] if e.bench == "D" and (model == "ALL" or e.model == model)]
            a = metrics(total6(evs, L), "zero")
            mk.append({"model": model, "condition": c, "arm": DN[c], **acc_metrics(a)})
        w = lambda e, m=model: e.bench == "D" and (m == "ALL" or e.model == m)
        d0, d2 = case6(A["D0-Control"], L, w), case6(A["D2-MaskedPair"], L, w)
        res, n = paired_bootstrap(d2, d0)
        joint = {p: d2[p][:6] + d0[p][:6] for p in d0}
        r_lo, r_hi = ratio_bootstrap(joint, lambda S: S[:, 0] / (S[:, 0] + S[:, 2] + S[:, 4]) - S[:, 6] / (S[:, 6] + S[:, 8] + S[:, 10]))
        a2, a0 = metrics(total6([e for e in A["D2-MaskedPair"] if w(e)], L)), metrics(total6([e for e in A["D0-Control"] if w(e)], L))
        mk.append({"model": model, "condition": "D2 minus D0", "arm": "difference (paired bootstrap over pairs)", "N": n,
                   "recall": res["ans_recall"]["delta"], "recall_lo": res["ans_recall"]["lo"], "recall_hi": res["ans_recall"]["hi"],
                   "abstention": res["abstention_rate"]["delta"], "abstention_lo": res["abstention_rate"]["lo"],
                   "abstention_hi": res["abstention_rate"]["hi"], "recall_all": a2["strict_recall"] - a0["strict_recall"],
                   "recall_all_lo": r_lo, "recall_all_hi": r_hi, "fpr": res["ans_fpr"]["delta"], "mcc": res["mcc"]["delta"]})
    write_csv(os.path.join(out, "masking_pairlevel.csv"), mk,
              ["model", "condition", "arm", "N", "n_answered", "coverage", "abstention", "abstention_lo", "abstention_hi",
               "recall", "recall_lo", "recall_hi", "recall_all", "recall_all_lo", "recall_all_hi", "precision", "fpr", "mcc",
               "f1_answered", "TP", "FP", "FN", "TN", "UNKp", "UNKn"])


def batch_e(ev, L, out):
    ARMS = {"E0-Control": "DCBA", "E1-NoCoverageText": "DCBA", "E2-EvidenceLayout": "CB", "E3-NoKBOnlySystem": "DC"}
    A = by(ev["e21_batchE"], lambda e: e.arm)
    rows = []
    for arm, tiers in ARMS.items():
        for subset in ("arm pairs",) + tuple(tiers):
            keep = set(tiers) if subset == "arm pairs" else {subset}
            for cond in (("E0-Control", arm) if arm != "E0-Control" else ("E0-Control",)):
                for model in ["ALL"] + V.MODELS:
                    evs = [e for e in A[cond] if e.bench in keep and (model == "ALL" or e.model == model)]
                    a = metrics(total6(evs, L), "zero")
                    m = acc_metrics(a)
                    rows.append({"arm": arm, "condition": cond, "model": model,
                                 "scenario": "arm pairs" if subset == "arm pairs" else SCEN_NAMES[subset],
                                 **{k: m[k] for k in ("class_absent", "N", "n_answered", "coverage", "abstention", "precision", "recall",
                                                      "recall_all", "f1_answered", "fpr", "f1_abst_as_error", "mcc",
                                                      "TP", "FP", "FN", "TN", "UNKp", "UNKn")}})
    write_csv(os.path.join(out, "batchE_ablation.csv"), rows)


def e17(ev, L, out):
    NAME = {"C3": "TF-IDF RAG", "C5": "RAG+CoT", "C11": "KG+RAG Hybrid"}
    full = collect(ev["e17_fullrag"], NAME, L)
    old = collect(ev["main"], NAME, L)
    rows = []
    for (c, model, sc), evs in sorted(full.items()):
        a = metrics(total6(evs, L), "zero")
        o = metrics(total6(old.get((c, model, sc), []), L)) if sc != "NONPAIR" else None
        if a["N"]:
            rows.append({"condition": c, "method": NAME[c], "model": model, "scenario": SNAME[sc], "corpus": "full-724360",
                         **acc_metrics(a), "paper_300_coverage": o["coverage"] if o else None,
                         "paper_300_f1_answered": o["ans_f1"] if o else None, "paper_300_recall": o["ans_recall"] if o else None})
    write_csv(os.path.join(out, "e17_fullrag.csv"), rows)
    M = by(ev["main"], lambda e: e.arm)
    F = by(ev["e17_fullrag"], lambda e: e.arm)
    dis = []
    scopes = [("Pair-level", "D"), ("Drug-level", "C"), ("Partial", "B"), ("Out-of-KG", "A"), ("non-Pair-level", "CBA"), ("all", "DCBA")]
    for c, name in (("C1", "LLM-only"), ("C3", "TF-IDF RAG"), ("C5", "RAG+CoT"), ("C11", "KG+RAG Hybrid")):
        for label, tiers in scopes:
            if c == "C11" and tiers in ("D", "DCBA"):
                continue
            for corpus, src in (("300-record" if c != "C1" else "none", M), ("full 724,360-record", F)):
                if c == "C1" and corpus != "none":
                    continue
                a = metrics(total6(src[c], L, lambda e, t=tiers: e.bench in t), "nan")
                dis.append({"method": name, "scope": label, "corpus": corpus, "class_absent": a["class_absent"], "n": a["N"], "answered": a["answered"],
                            "coverage": a["coverage"], "abstention": a["abstention_rate"], "precision": a["ans_precision"],
                            "recall": a["ans_recall"], "f1": a["ans_f1"], "fpr": a["ans_fpr"], "specificity": a["specificity"],
                            "mcc": a["mcc"], "abst_as_error_f1": a["f1_abst_as_error"], "recall_all": a["strict_recall"], "risk": a["risk"],
                            **{k: a[k] for k in ("TP", "FP", "FN", "TN", "UNKp", "UNKn")}})
    write_csv(os.path.join(out, "e17_discrimination.csv"), dis)
    boot = []
    for c, name in (("C3", "TF-IDF RAG"), ("C5", "RAG+CoT"), ("C11", "KG+RAG Hybrid")):
        for label, tiers in (("all", "DCBA"), ("non-Pair-level", "CBA"), ("Pair-level", "D"), ("Drug-level", "C"), ("Partial", "B"),
                             ("Out-of-KG", "A")):
            if c == "C11" and tiers in ("DCBA", "D"):
                continue
            w = lambda e, t=tiers: e.bench in t
            res, n = paired_bootstrap(case6(F[c], L, w), case6(M[c], L, w))
            for k in ("ans_recall", "ans_fpr", "mcc", "abstention_rate"):
                v = res[k]
                boot.append({"method": name, "scope": label, "metric": k, "n_cases": n, "delta_full_minus_300": v["delta"],
                             "ci_low": v["lo"], "ci_high": v["hi"], "significant": v["significant"],
                             "undefined_draws": v["undefined_draws"]})
    write_csv(os.path.join(out, "e17_bootstrap.csv"), boot)


def run(ev, L, out, log):
    five_factor(ev, L, out)
    log("  five factors: done")
    batch_d(ev, L, out)
    batch_e(ev, L, out)
    log("  batches D, E, masking: done")
    e17(ev, L, out)
    log("  full-corpus retrieval: done")
