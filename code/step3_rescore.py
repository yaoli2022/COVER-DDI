from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import statistics
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scoring_view as V
from step3_lib import (BOOT_METRICS, COND_NAMES, COND_ORDER, COND_TYPE, DELTA_FIELDS, NINE, SCEN, SCEN_NAMES,
                       SEED, SEV, TEN, YN, boot_index, by, case6, delta_row, mcnemar, metrics, paired_bootstrap,
                       ratio_bootstrap, total6, write_csv)

ROOT, FU, MODELS = V.ROOT, V.FU, V.MODELS
POOLS = [("pooled", "ALL")] + [("per-model", m) for m in MODELS]


def in_model(model):
    return (lambda e: True) if model == "ALL" else (lambda e, m=model: e.model == m)


def scored(evs, L):
    return [e for e in evs if e.y(L) is not None]


def risk_coverage(evs, L):
    sc = scored(evs, L)
    pts = []
    for k in range(1, 5):
        acc = set(SCEN[:k])
        sub = [e for e in sc if e.bench in acc]
        m = metrics(total6(sub, L))
        ans = m["answered"]
        pts.append({"accepted_tiers": "+".join(SCEN[:k]), "n_in_tiers": len(sub), "answered": ans,
                    "coverage": ans / len(sc) if sc else 0.0,
                    "selective_risk": 1 - (m["correct"] / ans) if ans else 0.0,
                    "precision": m["ans_precision"], "recall": m["ans_recall"], "f1": m["ans_f1"], "fpr": m["ans_fpr"]})
    return pts


def aurc(points):
    pts = sorted(points, key=lambda d: d["coverage"])
    area = sum((b["coverage"] - a["coverage"]) * (a["selective_risk"] + b["selective_risk"]) / 2 for a, b in zip(pts, pts[1:]))
    span = pts[-1]["coverage"] - pts[0]["coverage"]
    return area / span if span > 0 else pts[-1]["selective_risk"]


def is_monotone(points):
    pts = sorted(points, key=lambda d: d["coverage"])
    return all(b["selective_risk"] >= a["selective_risk"] - 1e-12 for a, b in zip(pts, pts[1:]))


def sev_none_errors(evs, L):
    return sum(1 for e in evs if e.y(L) == "YES" and e.sev(L) in SEV and e.pred == "YES" and e.sev_pred == "NONE")


def sev_pairs(evs, L):
    out, graded, ungraded = [], 0, 0
    for e in evs:
        if e.y(L) != "YES":
            continue
        g = e.sev(L)
        if g not in SEV:
            ungraded += 1
            continue
        graded += 1
        if e.pred == "YES" and e.sev_pred in SEV:
            out.append((g, e.sev_pred))
    return out, graded, ungraded


def sev_scores(evs, L):
    pairs, graded, ungraded = sev_pairs(evs, L)
    ok = sum(g == p for g, p in pairs)
    none_err = sev_none_errors(evs, L)
    return {"n_graded_positive": graded, "n_ungraded_positive": ungraded, "n_scored": len(pairs), "correct": ok,
            "answered_yes_severity_none": none_err,
            "sev_acc": 1 - (len(pairs) - ok + none_err) / graded if graded else None,
            "acc_when_scored": ok / len(pairs) if pairs else None,
            "acc_over_graded": ok / graded if graded else None}


def index_all(evs):
    out = {}
    for e in evs:
        k = (e.pair, e.model)
        assert k not in out
        out[k] = e
    return out


STRATA = [("all", "DCBA"), ("Pair-level", "D"), ("no direct record", "CBA"), ("Drug-level", "C"), ("Partial", "B"),
          ("Out-of-KG", "A")]


def strata_rows(ref_evs, cmp, L, scen_attr="bench", ref_name="KG-Verifier", strata=STRATA):
    rows = []
    for sname, tiers in strata:
        k4 = {(e.pair, e.model): e for e in ref_evs if getattr(e, scen_attr) in tiers and e.y(L) is not None}
        if not k4:
            continue
        n_eval = len(k4)
        ref_ans = [k for k in k4 if k4[k].pred in YN]
        ref_wrong = sum(k4[k].pred != k4[k].y(L) for k in ref_ans)
        ref_cov, ref_risk = len(ref_ans) / n_eval, ref_wrong / len(ref_ans)
        pairs = sorted({k[0] for k in k4})
        for name, evs in cmp.items():
            kc = {(e.pair, e.model): e for e in evs if getattr(e, scen_attr) in tiers and e.y(L) is not None}
            assert set(kc) == set(k4), (sname, name)
            wr = lambda d, k: d[k].pred != d[k].y(L)
            both = [k for k in k4 if k4[k].pred in YN and kc[k].pred in YN]
            wk, wm = sum(wr(k4, k) for k in both), sum(wr(kc, k) for k in both)
            b_ = sum(1 for k in both if wr(k4, k) and not wr(kc, k))
            c_ = sum(1 for k in both if not wr(k4, k) and wr(kc, k))
            per = {p: [0, 0, 0] for p in pairs}
            per2 = {p: [0, 0, 0, 0] for p in pairs}
            for k in both:
                x = per[k[0]]; x[0] += 1; x[1] += wr(k4, k); x[2] += wr(kc, k)
            for k in k4:
                x = per2[k[0]]
                if k4[k].pred in YN:
                    x[0] += 1; x[1] += wr(k4, k)
                if kc[k].pred in YN:
                    x[2] += 1; x[3] += wr(kc, k)
            with np.errstate(divide="ignore", invalid="ignore"):
                s_lo, s_hi = ratio_bootstrap({p: tuple(v) for p, v in per.items()}, lambda S: (S[:, 1] - S[:, 2]) / S[:, 0])
                r_lo, r_hi = ratio_bootstrap({p: tuple(v) for p, v in per2.items()}, lambda S: S[:, 1] / S[:, 0] - S[:, 3] / S[:, 2])
            m_ans = [k for k in kc if kc[k].pred in YN]
            m_cov, m_risk = len(m_ans) / n_eval, sum(wr(kc, k) for k in m_ans) / len(m_ans)
            band = (None, None, None)
            if m_cov > ref_cov:
                rnd = random.Random(SEED)
                vals = [not wr(kc, k) for k in m_ans]
                take = int(round(ref_cov * n_eval))
                draws = sorted(1 - sum(rnd.sample(vals, take)) / take for _ in range(2000))
                band = (statistics.mean(draws), draws[int(0.025 * 2000)], draws[int(0.975 * 2000)])
            rows.append({"stratum": sname, "scenarios": tiers, "reference": ref_name, "method": COND_NAMES.get(name, name),
                         "condition": name, "n_evaluations": n_eval, "n_pairs": len(pairs), "ref_coverage": ref_cov,
                         "ref_risk": ref_risk, "method_coverage": m_cov, "method_risk": m_risk, "n_shared": len(both),
                         "ref_err_shared": wk / len(both) if both else None, "method_err_shared": wm / len(both) if both else None,
                         "diff_shared_ref_minus_method": (wk - wm) / len(both) if both else None,
                         "diff_shared_ci_low": s_lo, "diff_shared_ci_high": s_hi, "mcnemar_b_ref_wrong_only": b_,
                         "mcnemar_c_method_wrong_only": c_, "mcnemar_p": mcnemar(b_, c_),
                         "risk_diff_ref_minus_method": ref_risk - m_risk, "risk_diff_ci_low": r_lo, "risk_diff_ci_high": r_hi,
                         "random_abstention_to_ref_coverage_mean": band[0], "random_abstention_lo": band[1],
                         "random_abstention_hi": band[2]})
    return rows


def raw_blocks(batch, want):
    fmt, files, models = V.BATCH[batch]
    out = {}
    for p in files:
        d = json.load(open(p))
        rs = d["results"] if isinstance(d, dict) else d
        if fmt == "flat":
            for r in rs:
                if r.get("model") in models and want(r["case_id"], r["model"], r.get("condition")):
                    out[(r["case_id"], r["model"], r.get("condition"))] = (r.get("raw_response") or "", r.get("parsed") or {})
        else:
            m = os.path.basename(p).rsplit("_", 1)[1][:-5]
            for r in rs:
                for k, b in r.items():
                    if isinstance(b, dict) and ("raw_response" in b or "parsed" in b) and want(r["case_id"], m, k):
                        out[(r["case_id"], m, k)] = (b.get("raw_response") or "", b.get("parsed") or {})
    return out


def sec_main(ev, L, out, log):
    A = by(ev["main"], lambda e: e.arm)
    table, boots, rc_curve, rc_sum = [], [], [], []
    for scope, model in POOLS:
        sel = in_model(model)
        ref = case6(A["C4"], L, sel)
        for cond in COND_ORDER:
            evs = [e for e in A[cond] if sel(e)]
            a = metrics(total6(evs, L))
            pd_ = metrics(total6(evs, L, lambda e: e.bench == "D"))
            pn_ = metrics(total6(evs, L, lambda e: e.bench != "D"))
            pts = risk_coverage(evs, L)
            sv = sev_scores(evs, L)
            row = {"scope": scope, "model": model, "condition": cond, "method": COND_NAMES[cond], "type": COND_TYPE[cond],
                   "class_absent": a["class_absent"], "N": a["N"], "coverage": a["coverage"], "abstention": a["abstention_rate"], "precision": a["ans_precision"],
                   "recall": a["ans_recall"], "f1": a["ans_f1"], "fpr": a["ans_fpr"], "fnr": a["fnr"],
                   "specificity": a["specificity"], "accuracy_answered": a["accuracy_answered"], "mcc": a["mcc"],
                   "err_rate": a["err_rate"], "er": a["er"], "f1_abst_as_error": a["f1_abst_as_error"],
                   "strict_precision": a["strict_precision"], "strict_recall": a["strict_recall"], "aurc": aurc(pts),
                   "pair_level_rec": pd_["ans_recall"], "nonpair_rec": pn_["ans_recall"],
                   "sev_acc": sv["sev_acc"], "sev_n_scored": sv["n_scored"], "sev_acc_when_scored": sv["acc_when_scored"],
                   **{k: a[k] for k in ("TP", "FP", "FN", "TN", "UNKp", "UNKn")}}
            if cond != "C4":
                res, n = paired_bootstrap(ref, case6(evs, L))
                d = res["ans_f1"]
                row.update(delta_f1_vs_C4=-d["delta"], ci_lo_f1_vs_C4=-d["hi"], ci_hi_f1_vs_C4=-d["lo"], sig_f1_vs_C4=d["significant"])
                boots.append({"scope": scope, "model": model, "reference": "C4", "comparison": cond,
                              "method": COND_NAMES[cond], **delta_row(res, n)})
            table.append(row)
            for p in pts:
                rc_curve.append({"scope": scope, "model": model, "condition": cond, "method": COND_NAMES[cond], **p})
            rc_sum.append({"scope": scope, "model": model, "condition": cond, "method": COND_NAMES[cond], "AURC": aurc(pts),
                           "risk_monotone_in_coverage_tier": is_monotone(pts), "full_coverage": pts[-1]["coverage"],
                           "full_coverage_risk": pts[-1]["selective_risk"], "D_only_coverage": pts[0]["coverage"],
                           "D_only_risk": pts[0]["selective_risk"]})
        log(f"  main {scope} {model}: done")
    f = ["scope", "model", "condition", "method", "type", "class_absent", "N", "coverage", "abstention", "precision", "recall", "f1", "fpr",
         "fnr", "specificity", "accuracy_answered", "mcc", "err_rate", "er", "f1_abst_as_error", "strict_precision",
         "strict_recall", "aurc", "pair_level_rec", "nonpair_rec", "sev_acc", "sev_n_scored", "sev_acc_when_scored",
         "delta_f1_vs_C4", "ci_lo_f1_vs_C4", "ci_hi_f1_vs_C4", "sig_f1_vs_C4", "TP", "FP", "FN", "TN", "UNKp", "UNKn"]
    write_csv(os.path.join(out, "main_table.csv"), [t for t in table if t["scope"] == "pooled"], f)
    write_csv(os.path.join(out, "main_table_by_model.csv"), [t for t in table if t["scope"] == "per-model"], f)
    write_csv(os.path.join(out, "paired_bootstrap_vs_C4.csv"), boots, ["scope", "model", "reference", "comparison", "method"] + DELTA_FIELDS)
    rcf = ["scope", "model", "condition", "method", "accepted_tiers", "n_in_tiers", "answered", "coverage", "selective_risk",
           "precision", "recall", "f1", "fpr"]
    write_csv(os.path.join(out, "risk_coverage_curve.csv"), [p for p in rc_curve if p["scope"] == "pooled"], rcf)
    write_csv(os.path.join(out, "risk_coverage_curve_by_model.csv"), [p for p in rc_curve if p["scope"] == "per-model"], rcf)
    write_csv(os.path.join(out, "risk_coverage_summary.csv"), rc_sum)
    mm = []
    per = [t for t in table if t["scope"] == "per-model"]
    for cond in COND_ORDER:
        rows_ = [t for t in per if t["condition"] == cond]
        pooled = [t for t in table if t["scope"] == "pooled" and t["condition"] == cond][0]
        for k in ("coverage", "abstention", "precision", "recall", "f1", "fpr", "mcc", "er", "f1_abst_as_error", "strict_recall",
                  "pair_level_rec", "nonpair_rec"):
            vals = [(t[k], t["model"]) for t in rows_ if t[k] is not None]
            lo, hi = min(vals), max(vals)
            mm.append({"condition": cond, "method": COND_NAMES[cond], "metric": k, "pooled": pooled[k],
                       "min": lo[0], "model_min": lo[1], "max": hi[0], "model_max": hi[1], "models": len(vals)})
    write_csv(os.path.join(out, "main_minmax_by_model.csv"), mm)
    pooled = [t for t in table if t["scope"] == "pooled"]
    dap = []
    for t in pooled:
        npos = t["TP"] + t["FN"] + t["UNKp"]
        dap.append({"condition": t["condition"], "method": t["method"], "coverage": t["coverage"], "recall_answered": t["recall"],
                    "n_positive_evaluations": npos, "TP": t["TP"], "FN": t["FN"], "UNK_positive": t["UNKp"],
                    "recall_all_positives": t["TP"] / npos, "gap": t["recall"] - t["TP"] / npos})
    dap.sort(key=lambda x: -x["recall_all_positives"])
    write_csv(os.path.join(out, "detection_all_positives.csv"), dap)
    sc_ = []
    for cond in COND_ORDER:
        sv = sev_scores(A[cond], L)
        sc_.append({"condition": cond, "method": COND_NAMES[cond], "n_positive_evaluations": sv["n_graded_positive"],
                    "n_ungraded_positive_evaluations": sv["n_ungraded_positive"], "n_scored": sv["n_scored"],
                    "n_not_scored": sv["n_graded_positive"] - sv["n_scored"], "sevacc_all_positives": sv["sev_acc"],
                    "sevacc_on_scored": sv["acc_when_scored"], "sevacc_over_graded": sv["acc_over_graded"]})
    sc_.sort(key=lambda x: -x["sevacc_on_scored"])
    write_csv(os.path.join(out, "sevacc_conventions.csv"), sc_)
    return table


def sec_by_scenario(ev, L, out, log):
    A = by(ev["main"], lambda e: e.arm)
    rows, smcc = [], []
    for scope, model in POOLS:
        for cond in COND_ORDER + ["C4_hard"]:
            for sc in SCEN + ("ALL",):
                evs = [e for e in A[cond] if (model == "ALL" or e.model == model) and (sc == "ALL" or e.bench == sc)]
                a = metrics(total6(evs, L))
                if not a["N"]:
                    continue
                rows.append({"scope": scope, "model": model, "scenario": sc, "scenario_name": SCEN_NAMES.get(sc, "All"),
                             "condition": cond, "method": COND_NAMES[cond], "class_absent": a["class_absent"], "N": a["N"], "n_pos": a["n_pos"],
                             "answered": a["answered"], "correct": a["correct"], "abstain": a["UNKNOWN"], "wrong": a["wrong"],
                             "frac_correct": a["frac_correct"], "frac_abstain": a["frac_abstain"], "frac_wrong": a["frac_wrong"],
                             "sensitivity": a["ans_recall"], "specificity": a["specificity"], "abstention": a["abstention_rate"],
                             "f1_answered": a["ans_f1"], "precision": a["ans_precision"], "recall": a["ans_recall"],
                             "fpr": a["ans_fpr"], "fnr": a["fnr"], "acc_answered": a["accuracy_answered"], "mcc": a["mcc"],
                             "f1_abst_as_error": a["f1_abst_as_error"], "recall_all": a["strict_recall"],
                             **{k: a[k] for k in ("TP", "FP", "FN", "TN", "UNKp", "UNKn")}})
    write_csv(os.path.join(out, "by_scenario.csv"), [r for r in rows if r["scope"] == "pooled"])
    write_csv(os.path.join(out, "by_scenario_by_model.csv"), [r for r in rows if r["scope"] == "per-model"])
    for cond in TEN:
        for sc in SCEN:
            a = metrics(total6(A[cond], L, lambda e, sc=sc: e.bench == sc), "nan")
            smcc.append({"method": COND_NAMES[cond], "condition": cond, "scenario": SCEN_NAMES[sc], "class_absent": a["class_absent"], "n": a["N"],
                         "answered": a["answered"], "coverage": a["coverage"], "abstention": a["abstention_rate"],
                         "precision": a["ans_precision"], "recall": a["ans_recall"], "f1": a["ans_f1"], "fpr": a["ans_fpr"],
                         "specificity": a["specificity"], "mcc": a["mcc"], "abst_as_error_f1": a["f1_abst_as_error"],
                         "risk": a["risk"], **{k: a[k] for k in ("TP", "FP", "FN", "TN", "UNKp", "UNKn")}})
    write_csv(os.path.join(out, "scenario_mcc.csv"), smcc)
    boot = []
    for sc in SCEN:
        w = lambda e, sc=sc: e.bench == sc
        ref = case6(A["C4"], L, w)
        for cond in TEN:
            if cond == "C4":
                continue
            res, n = paired_bootstrap(ref, case6(A[cond], L, w))
            for k in ("mcc", "ans_f1", "ans_recall", "abstention_rate"):
                v = res[k]
                boot.append({"scenario": SCEN_NAMES[sc], "comparison": f"KG-Verifier minus {COND_NAMES[cond]}", "condition": cond,
                             "metric": k, "class_absent": res["__absent__"], "n_cases": n, "delta": v["delta"], "ci_low": v["lo"], "ci_high": v["hi"],
                             "significant": v["significant"], "undefined_draws": v["undefined_draws"]})
    write_csv(os.path.join(out, "scenario_mcc_bootstrap.csv"), boot)
    log("  by scenario, within-scenario MCC: done")


def sec_severity(ev, L, out, log):
    A = by(ev["main"], lambda e: e.arm)
    conf, rec, c4h = [], [], []
    for scope, model in POOLS:
        for cond in COND_ORDER + ["C4_hard"]:
            evs = [e for e in A[cond] if model == "ALL" or e.model == model]
            pairs, graded, ungraded = sev_pairs(evs, L)
            cnt = collections.Counter(pairs)
            for gt in SEV:
                for pr in SEV:
                    conf.append({"scope": scope, "model": model, "condition": cond, "method": COND_NAMES[cond], "gt": gt,
                                 "pred": pr, "count": cnt[(gt, pr)]})
            conf.append({"scope": scope, "model": model, "condition": cond, "method": COND_NAMES[cond], "gt": "ALL",
                         "pred": "not_scored", "count": graded - len(pairs)})
            conf.append({"scope": scope, "model": model, "condition": cond, "method": COND_NAMES[cond], "gt": "ALL",
                         "pred": "positive_without_grade", "count": ungraded})
            for s in SEV:
                sub = [e for e in evs if e.y(L) == "YES" and e.sev(L) == s]
                k = collections.Counter(e.pred for e in sub)
                n, tp, fn = len(sub), k["YES"], k["NO"]
                rec.append({"scope": scope, "model": model, "condition": cond, "method": COND_NAMES[cond], "severity": s,
                            "n_positive_rows": n, "TP": tp, "FN": fn, "UNK": n - tp - fn,
                            "recall_answered": tp / (tp + fn) if tp + fn else None,
                            "abstention_on_positives": (n - tp - fn) / n if n else None,
                            "recall_abst_as_error": tp / n if n else None})
    write_csv(os.path.join(out, "severity_confusion.csv"), conf)
    write_csv(os.path.join(out, "severity_recall.csv"), rec)
    for scope, model in POOLS:
        sel = in_model(model)
        soft = [e for e in A["C4"] if sel(e)]
        hard = [e for e in soft if e.bench != "D"] + [e for e in A["C4_hard"] if sel(e)]
        for variant, evs in (("soft-all", soft), ("hard-all", hard)):
            a, sv = metrics(total6(evs, L)), sev_scores(evs, L)
            c4h.append({"scope": scope, "model": model, "variant": variant, "subset": "all", "N": a["N"], "coverage": a["coverage"],
                        "abstention": a["abstention_rate"], "precision": a["ans_precision"], "recall": a["ans_recall"],
                        "f1": a["ans_f1"], "fpr": a["ans_fpr"], "mcc": a["mcc"], "err_rate": a["err_rate"],
                        "f1_abst_as_error": a["f1_abst_as_error"], "sev_acc": sv["sev_acc"],
                        **{k: a[k] for k in ("TP", "FP", "FN", "TN", "UNKp", "UNKn")}})
        for variant, evs in (("soft", [e for e in soft if e.bench == "D"]), ("hard", [e for e in A["C4_hard"] if sel(e)])):
            a, sv = metrics(total6(evs, L)), sev_scores(evs, L)
            c4h.append({"scope": scope, "model": model, "variant": variant, "subset": "Pair-level", "N": a["N"],
                        "coverage": a["coverage"], "abstention": a["abstention_rate"], "precision": a["ans_precision"],
                        "recall": a["ans_recall"], "f1": a["ans_f1"], "fpr": a["ans_fpr"], "mcc": a["mcc"],
                        "err_rate": a["err_rate"], "f1_abst_as_error": a["f1_abst_as_error"], "sev_acc": sv["sev_acc"],
                        **{k: a[k] for k in ("TP", "FP", "FN", "TN", "UNKp", "UNKn")}})
        if scope == "pooled":
            res, n = paired_bootstrap(case6(hard, L), case6(soft, L))
            c4h.append({"scope": scope, "model": model, "variant": "hard-all minus soft-all", "subset": "all", **delta_row(res, n)})
    f = ["scope", "model", "variant", "subset", "N", "coverage", "abstention", "precision", "recall", "f1", "fpr", "mcc",
         "err_rate", "f1_abst_as_error", "sev_acc", "TP", "FP", "FN", "TN", "UNKp", "UNKn"] + DELTA_FIELDS
    write_csv(os.path.join(out, "c4_hard_vs_soft.csv"), c4h, f)
    log("  severity, hard anchoring: done")


def sec_selection(ev, L, out, log):
    A = by(ev["main"], lambda e: e.arm)
    D = {c: [(e.pair, e.model, None if e.pred not in YN else e.pred == e.y(L)) for e in A[c] if e.y(L) is not None] for c in NINE}
    refd = {(p, m): v for p, m, v in D["C4"]}
    ref_ans = [v for v in refd.values() if v is not None]
    ref_risk, ref_cov = 1 - sum(ref_ans) / len(ref_ans), len(ref_ans) / len(refd)
    rnd, rows = random.Random(SEED), []
    for c in NINE:
        if c == "C4":
            continue
        cd = {(p, m): v for p, m, v in D[c]}
        both = [k for k in refd if refd[k] is not None and cd.get(k) is not None]
        r_err, c_err = sum(1 for k in both if not refd[k]), sum(1 for k in both if not cd[k])
        b_ = sum(1 for k in both if not refd[k] and cd[k]); c_ = sum(1 for k in both if refd[k] and not cd[k])
        ans = [v for _, _, v in D[c] if v is not None]
        cov, risk = len(ans) / len(D[c]), 1 - sum(ans) / len(ans)
        mean_ = lo = hi = None
        if cov > ref_cov:
            take = int(round(ref_cov * len(D[c])))
            draws = [1 - sum(rnd.sample(ans, take)) / take for _ in range(2000)]
            s_ = sorted(draws)
            mean_, lo, hi = statistics.mean(draws), s_[int(0.025 * 2000)], s_[int(0.975 * 2000)]
        rows.append({"method": COND_NAMES[c], "condition": c, "coverage": cov, "risk_at_own_coverage": risk,
                     "n_both_answered": len(both), "KG_Verifier_risk_on_shared": r_err / len(both),
                     "method_risk_on_shared": c_err / len(both), "shared_diff_KGV_minus_method": (r_err - c_err) / len(both),
                     "mcnemar_b": b_, "mcnemar_c": c_, "mcnemar_p": mcnemar(b_, c_), "kgv_coverage": ref_cov,
                     "random_abstention_mean": mean_, "random_abstention_lo": lo, "random_abstention_hi": hi})
    rows.append({"method": "KG-Verifier", "condition": "C4", "coverage": ref_cov, "risk_at_own_coverage": ref_risk,
                 "n_both_answered": len(ref_ans), "kgv_coverage": ref_cov})
    write_csv(os.path.join(out, "matched_coverage.csv"), rows)

    write_csv(os.path.join(out, "selection_strata.csv"), strata_rows(A["C4"], {c: A[c] for c in TEN if c != "C4"}, L))

    c4 = [e for e in A["C4"] if e.y(L) is not None]
    cases = sorted({e.pair for e in c4})
    ix = {c: i for i, c in enumerate(cases)}
    boot = boot_index(len(cases))
    kgv = np.zeros((len(cases), 2), dtype=np.int64)
    for e in c4:
        if e.pred in YN:
            kgv[ix[e.pair], 0] += 1; kgv[ix[e.pair], 1] += int(e.pred != e.y(L))
    n_eval = len(c4)
    k_ans, k_wrong = kgv.sum(axis=0)
    kb = np.concatenate([kgv[boot[s:s + 500]].sum(axis=1) for s in range(0, len(boot), 500)])
    pol = [{"method": "KG-Verifier", "policy": "coverage-aware routing (all scenarios)", "coverage": k_ans / n_eval,
            "answered": int(k_ans), "risk": k_wrong / k_ans}]
    for c in ("C1", "C2"):
        for pname, tiers in (("Pair-level only", "D"), ("Pair-level + Drug-level", "DC"),
                             ("Pair-level + Drug-level + Partial", "DCB"), ("all scenarios", "DCBA")):
            arr = np.zeros((len(cases), 2), dtype=np.int64)
            for e in A[c]:
                if e.y(L) is None or e.bench not in tiers:
                    continue
                if e.pred in YN:
                    arr[ix[e.pair], 0] += 1; arr[ix[e.pair], 1] += int(e.pred != e.y(L))
            a_ans, a_wrong = arr.sum(axis=0)
            pb = np.concatenate([arr[boot[s:s + 500]].sum(axis=1) for s in range(0, len(boot), 500)])
            d = np.sort(kb[:, 1] / kb[:, 0] - pb[:, 1] / pb[:, 0])
            lo, hi = float(d[int(0.025 * len(d))]), float(d[int(0.975 * len(d)) - 1])
            pol.append({"method": COND_NAMES[c], "policy": f"answer {pname}", "coverage": a_ans / n_eval, "answered": int(a_ans),
                        "risk": a_wrong / a_ans, "diff_kgv_minus_policy": k_wrong / k_ans - a_wrong / a_ans,
                        "ci_low": lo, "ci_high": hi, "significant": lo > 0 or hi < 0})
    write_csv(os.path.join(out, "refusal_policies_plain.csv"), pol)
    log("  selection: matched coverage, strata, refusal policies: done")


def sec_merged(ev, L, out, log):
    A = by(ev["main"], lambda e: e.arm)
    rows = []
    res, n = paired_bootstrap(case6(A["C6"], L), case6(A["C4"], L))
    for k in BOOT_METRICS:
        v = res[k]
        rows.append({"comparison": "Merged-label KG minus KG-Verifier", "scope": "all", "metric": k, "n_cases": n,
                     "delta": v["delta"], "ci_low": v["lo"], "ci_high": v["hi"], "significant": v["significant"],
                     "undefined_draws": v["undefined_draws"]})
    write_csv(os.path.join(out, "merged_vs_kgv.csv"), rows)
    dec = []
    for sname, tiers in (("all", "DCBA"), ("Pair-level", "D"), ("Drug-level", "C"), ("Partial", "B"), ("Out-of-KG", "A"),
                         ("no direct record", "CBA")):
        w = lambda e, t=tiers: e.bench in t
        for cond in ("C6", "C4"):
            a = metrics(total6(A[cond], L, w))
            dec.append({"scope": sname, "row": COND_NAMES[cond], "N": a["N"], "coverage": a["coverage"],
                        "abstention": a["abstention_rate"], "precision": a["ans_precision"], "recall": a["ans_recall"],
                        "fpr": a["ans_fpr"], "f1": a["ans_f1"], "mcc": a["mcc"], "recall_all": a["strict_recall"],
                        "f1_abst_as_error": a["f1_abst_as_error"], "abstention_on_positives": a["UNKp"] / a["n_pos"] if a["n_pos"] else None,
                        "abstention_on_negatives": a["UNKn"] / a["n_neg"] if a["n_neg"] else None,
                        **{k: a[k] for k in ("TP", "FP", "FN", "TN", "UNKp", "UNKn")}})
        res, n = paired_bootstrap(case6(A["C6"], L, w), case6(A["C4"], L, w))
        for k in ("ans_recall", "abstention_rate", "ans_precision", "ans_fpr", "ans_f1", "mcc", "strict_f1"):
            v = res[k]
            dec.append({"scope": sname, "row": f"delta {k} (Merged minus KG-Verifier)", "N": n, "delta": v["delta"],
                        "ci_low": v["lo"], "ci_high": v["hi"], "significant": v["significant"]})
    write_csv(os.path.join(out, "merged_decomposition.csv"), dec,
              ["scope", "row", "N", "coverage", "abstention", "precision", "recall", "fpr", "f1", "mcc", "recall_all",
               "f1_abst_as_error", "abstention_on_positives", "abstention_on_negatives", "TP", "FP", "FN", "TN", "UNKp", "UNKn",
               "delta", "ci_low", "ci_high", "significant"])
    log("  Merged-label KG: done")


def sec_druglevel_cases(ev, L, out, log, case_count=5, chars=420):
    A = by(ev["main"], lambda e: e.arm)
    lab = V.labels()
    pos = collections.defaultdict(list)
    for e in A["C4"]:
        if e.bench == "C" and e.y(L) == "YES":
            pos[e.pair].append(e)
    cands = []
    for pid, es in pos.items():
        cnt = collections.Counter(e.pred for e in es)
        if {e.model for e in es} == set(MODELS) and cnt["NO"]:
            cands.append({"case_id": pid, "C4_YES": cnt["YES"], "C4_NO": cnt["NO"], "C4_UNKNOWN": cnt["UNKNOWN"]})
    cands.sort(key=lambda c: (-c["C4_NO"], -c["C4_UNKNOWN"], c["case_id"]))
    sel = cands[:case_count]
    rule = f"Highest KG-Verifier NO count across {len(MODELS)} models; ties by UNKNOWN count then case_id"
    raw = raw_blocks("main", lambda p, m, a: p in {c["case_id"] for c in sel})
    rawp = raw_blocks("DL-P_prompt", lambda p, m, a: p in {c["case_id"] for c in sel})
    for c, rank in zip(sel, range(1, case_count + 1)):
        c.update(Selection_rank=rank, Selection_rule=rule, ground_truth_severity=lab[c["case_id"]]["t2"],
                 reason_main=lab[c["case_id"]]["reason"])
    detail = []
    for c in sel:
        for m in MODELS:
            r4, p4 = raw[(c["case_id"], m, "C4")]
            d = {"case_id": c["case_id"], "model": m}
            for cond in ("C1", "C4", "C6", "C11"):
                d[cond] = next(e.pred for e in A[cond] if e.pair == c["case_id"] and e.model == m)
            d.update(C4_severity=p4.get("severity"), C4_confidence_self=r4.split("CONFIDENCE:")[-1].split("\n")[0].strip()[:20],
                     C4_mechanism=(p4.get("mechanism_raw") or "")[:chars], C4_recommendation=(p4.get("clinical_recommendation") or "")[:chars])
            for cond in ("DL-Base", "DL-UA", "DL-UA-Struct"):
                x = rawp.get((c["case_id"], m, cond))
                v = x[1].get("interaction_exists", "UNKNOWN") if x else ""
                d[cond] = (v if v in YN else "UNKNOWN") if x else ""
            detail.append(d)
    write_csv(os.path.join(out, "druglevel_case_selection.csv"), sel,
              ["Selection_rank", "case_id", "ground_truth_severity", "reason_main", "C4_YES", "C4_NO", "C4_UNKNOWN", "Selection_rule"])
    write_csv(os.path.join(out, "druglevel_case_model_outputs.csv"), detail)
    log(f"  Drug-level cases: {[c['case_id'] for c in sel]} of {len(cands)} candidates")


def sec_t2(ev, L, out, log):
    A = by(ev["main"], lambda e: e.arm)
    rows = []
    for cond in COND_ORDER:
        for scope, w in [("all", lambda e: True)] + [(SCEN_NAMES[s], (lambda e, s=s: e.bench == s)) for s in SCEN] + \
                        [(f"model:{m}", (lambda e, m=m: e.model == m)) for m in MODELS]:
            evs = [e for e in A[cond] if w(e)]
            sv = sev_scores(evs, L)
            ans_yes = sum(1 for e in evs if e.y(L) == "YES" and e.sev(L) in SEV and e.pred == "YES")
            rows.append({"condition": cond, "method": COND_NAMES[cond], "scope": scope,
                         "graded_positive_evaluations": sv["n_graded_positive"], "ungraded_positive_evaluations": sv["n_ungraded_positive"],
                         "answered_yes": ans_yes, "scored_with_valid_grade": sv["n_scored"], "correct": sv["correct"],
                         "sevacc_conditional": sv["acc_when_scored"], "sevacc_over_graded_positives": sv["acc_over_graded"],
                         "sevacc_paper_convention": sv["sev_acc"]})
    write_csv(os.path.join(out, "t2_severity.csv"), rows)
    lab = V.labels()
    import csv as _csv
    man = {r["pair_id"]: r for r in _csv.DictReader(open(os.path.join(FU, "labels", "labels_main.csv"), encoding="utf-8"))}
    ung = [{"pair_id": p, "drug_a": man[p]["drug_a"], "drug_b": man[p]["drug_b"], "scenario": man[p]["scenario_record_rule"],
            "reason_main": man[p]["reason_main"], "orig_table_drugscom": man[p]["orig_table_drugscom"],
            "orig_table_fda_names_pair": man[p]["orig_table_fda_names_pair"]}
           for p, v in lab.items() if v["dataset"] == "main" and v["incl"] and v["y_main"] == "YES" and v["t2"] is None]
    write_csv(os.path.join(out, "t2_ungraded_positives.csv"), sorted(ung, key=lambda r: r["pair_id"]))
    log(f"  T2: done ({len(ung)} positives without a DDInter grade)")


def sec_counts(L, out, log):
    lab = V.labels()
    rows = []
    for ds in ("main", "ext"):
        for rule in ("bench", "record", "entity"):
            for s in SCEN + ("ALL",):
                sc = [x for x in lab.values() if x["dataset"] == ds and (s == "ALL" or x[rule] == s)]
                rows.append({"dataset": ds, "scenario_rule": rule, "scenario": SCEN_NAMES.get(s, "All"),
                             "scored": len(sc), "positive": sum(1 for x in sc if x["y_main"] == "YES"),
                             "negative": sum(1 for x in sc if x["y_main"] == "NO"),
                             "rule_consistent_scored": sum(1 for x in sc if x["rule_consistent"])})
    reasons = collections.Counter((x["dataset"], x["reason"]) for x in lab.values())
    for (ds, r), n in sorted(reasons.items()):
        rows.append({"dataset": ds, "scenario_rule": "reason", "scenario": r, "scored": n})
    write_csv(os.path.join(out, "label_counts.csv"), rows)
    log("  label counts: done")


def sec_unknown(ev, L, out, log):
    BR = re.compile(r"INTERACTION_EXISTS\s*:\s*\[\s*(YES|NO)\s*\]", re.I)
    EXPL = re.compile(r"INTERACTION_EXISTS\s*:\s*\[?\s*UNKNOWN", re.I)
    BR6 = re.compile(r"DDI_CLASS\s*:\s*\[\s*(MAJOR|MODERATE|MINOR|NO_INTERACTION)\s*\]", re.I)
    EXPL6 = re.compile(r"DDI_CLASS\s*:\s*\[?\s*UNKNOWN", re.I)
    keep = {(e.pair, e.model) for e in ev["main"] if e.y(L) is not None}
    raw = raw_blocks("main", lambda p, m, a: (p, m) in keep and a in TEN)
    agg = collections.defaultdict(collections.Counter)
    for (p, m, a), (rr, pp) in raw.items():
        agg[a]["n_evaluations"] += 1
        if pp.get("interaction_exists") != "UNKNOWN":
            continue
        agg[a]["unknown_total"] += 1
        expl, br = (EXPL6, BR6) if a == "C6" else (EXPL, BR)
        if expl.search(rr):
            agg[a]["explicit_abstention"] += 1
        elif br.search(rr):
            agg[a]["bracketed_answer_lost"] += 1
        elif not rr.strip():
            agg[a]["empty_response"] += 1
        else:
            agg[a]["parse_failure_other"] += 1
    rows = []
    for cond in TEN:
        c = agg[cond]
        u = c["unknown_total"] or 1
        rows.append({"condition": cond, "method": COND_NAMES[cond], "n_evaluations": c["n_evaluations"],
                     "unknown_total": c["unknown_total"], "explicit_abstention": c["explicit_abstention"],
                     "bracketed_answer_lost": c["bracketed_answer_lost"], "empty_response": c["empty_response"],
                     "parse_failure_other": c["parse_failure_other"], "explicit_share": c["explicit_abstention"] / u,
                     "lost_share_of_all_evaluations": c["bracketed_answer_lost"] / max(c["n_evaluations"], 1)})
    write_csv(os.path.join(out, "unknown_composition.csv"), rows)
    log("  UNKNOWN composition: done")


SECTIONS = ["main", "scenario", "severity", "selection", "merged", "druglevel", "t2", "counts", "unknown",
            "batches", "ablation", "values"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--sections", default="all")
    args = ap.parse_args()
    L = "main"
    out = os.path.abspath(args.out or os.path.join(FU, "results", "main"))
    assert out.startswith(os.path.realpath(FU) + os.sep), "outputs stay inside the package folder"
    os.makedirs(out, exist_ok=True)
    want = SECTIONS if args.sections == "all" else args.sections.split(",")
    lines = []

    def log(msg):
        print(msg, flush=True); lines.append(msg)
    t0 = time.time()
    log(f"Step 3 re-scoring, out={os.path.relpath(out, ROOT)}")
    ev = {b: V.load(b) for b in V.BATCH}
    log(f"  loaded {sum(len(v) for v in ev.values())} evaluations from {len(ev)} batches ({time.time() - t0:.0f}s)")
    import step3_batches as SB
    import step3_ablation as SA
    import step3_values as SV
    run = {"main": sec_main, "scenario": sec_by_scenario, "severity": sec_severity, "selection": sec_selection,
           "merged": sec_merged, "druglevel": sec_druglevel_cases, "t2": sec_t2,
           "unknown": sec_unknown, "batches": SB.run, "ablation": SA.run, "values": SV.run}
    for s in want:
        if s == "counts":
            sec_counts(L, out, log)
        else:
            run[s](ev, L, out, log)
        log(f"  [{s}] {time.time() - t0:.0f}s")
    os.makedirs(os.path.join(FU, "logs"), exist_ok=True)
    with open(os.path.join(FU, "logs", "step3_run.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
