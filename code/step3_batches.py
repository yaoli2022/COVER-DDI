from __future__ import annotations

import collections
import csv
import itertools
import os
import random
import re
import statistics

import numpy as np

import scoring_view as V
from step3_lib import (DELTA_FIELDS, SCEN, SCEN_NAMES, SEED, SEV, YN, boot_index, by, case6, delta_row, mcnemar, metrics,
                       paired_bootstrap, percentiles, total6, write_csv)
import step3_rescore as R

FLAT_FIELDS = ["scope", "model", "scenario", "condition", "class_absent", "N", "answered", "UNKNOWN", "coverage", "abstention_rate",
               "ans_precision", "ans_recall", "ans_f1", "ans_fpr", "mcc", "strict_precision", "strict_recall", "strict_f1",
               "strict_fpr", "er", "f1_abst_as_error", "balanced_accuracy", "always_yes_f1", "f1_over_always_yes",
               "severity_accuracy_when_answered", "severity_scored", "TP", "FP", "FN", "TN", "UNK_pos", "UNK_neg"]


def flat_metrics(evs, L):
    a = metrics(total6(evs, L))
    ok = n = 0
    for e in evs:
        g = e.sev(L)
        if e.y(L) == "YES" and e.pred == "YES" and g in SEV and e.sev_pred in SEV:
            n += 1; ok += e.sev_pred == g
    a.update(severity_accuracy_when_answered=ok / n if n else None, severity_scored=n, UNK_pos=a["UNKp"], UNK_neg=a["UNKn"],
             f1_abst_as_error=a["f1_abst_as_error"])
    return a


def model_order(evs):
    have = {e.model for e in evs}
    return [m for m in V.MODELS if m in have] + sorted(have - set(V.MODELS))


def flat_batch(evs, conditions, control, prefix, out, L, scen=lambda e: e.bench, extra=None, skip=None, models=None):
    models = models or model_order(evs)
    scopes = [("pooled", "ALL", "ALL", evs)] + [("per-model", m, "ALL", [e for e in evs if e.model == m]) for m in models]
    scopes += [("per-scenario", "ALL", s, [e for e in evs if scen(e) == s]) for s in SCEN] + (extra or [])
    table, deltas = [], []
    for scope, model, sc, pool in scopes:
        byc = by(pool, lambda e: e.arm)
        for cond in conditions:
            sub = byc.get(cond, [])
            if not R.scored(sub, L):
                continue
            m = flat_metrics(sub, L); m.update(scope=scope, model=model, scenario=sc, condition=cond); table.append(m)
        base = byc.get(control, [])
        if not R.scored(base, L):
            continue
        cb = case6(base, L)
        for cond in conditions:
            if cond == control or (skip and skip(cond, sc)) or not R.scored(byc.get(cond, []), L):
                continue
            res, n = paired_bootstrap(case6(byc[cond], L), cb)
            deltas.append({"scope": scope, "model": model, "scenario": sc, "reference": control, "comparison": cond,
                           **delta_row(res, n)})
    write_csv(os.path.join(out, f"{prefix}_metrics.csv"), table, FLAT_FIELDS)
    write_csv(os.path.join(out, f"{prefix}_deltas.csv"), deltas, ["scope", "model", "scenario", "reference", "comparison"] + DELTA_FIELDS)
    return table, deltas


def spreads(evs, conditions, prefix, out, L, scen=lambda e: e.bench):
    keys = ("ans_f1", "ans_recall", "ans_precision", "ans_fpr", "mcc", "strict_f1", "abstention_rate")
    scopes = [("pooled", "ALL", evs)] + [("per-model", m, [e for e in evs if e.model == m]) for m in model_order(evs)]
    scopes += [("per-scenario", s, [e for e in evs if scen(e) == s]) for s in SCEN]
    rows = []
    for scope, group, pool in scopes:
        byc = by(pool, lambda e: e.arm)
        vals = {c: flat_metrics(byc[c], L) for c in conditions if R.scored(byc.get(c, []), L)}
        if len(vals) < 2:
            continue
        row = {"scope": scope, "group": group, "n_conditions": len(vals), "conditions": "|".join(vals)}
        for k in keys:
            vs = [v[k] for v in vals.values()]
            ok = all(x is not None for x in vs)
            row[f"min_{k}"], row[f"max_{k}"] = (min(vs), max(vs)) if ok else (None, None)
            row[f"spread_{k}"] = max(vs) - min(vs) if ok else None
        rows.append(row)
    write_csv(os.path.join(out, f"{prefix}_spreads.csv"), rows,
              ["scope", "group", "n_conditions", "conditions"] + [f"{p}_{k}" for k in keys for p in ("min", "max", "spread")])


def replication(ev, L, out):
    A, P, I = (by(ev[b], lambda e: e.arm) for b in ("A_threearm", "E12_wording", "E6_replication"))
    batches = {"A0-Full (three-arm)": R.index_all(A["A0-Full"]), "V0 (prompt-sensitivity)": R.index_all(P["V0-Original"]),
               "V0 (independence rerun)": R.index_all(I["V0-Original"])}
    labels = list(batches)
    keys = sorted(set.intersection(*[set(b) for b in batches.values()]))
    sk = [k for k in keys if batches[labels[0]][k].y(L) is not None]
    agree, metr, spr = [], [], []
    for pairs_name, ks in (("scored", sk),):
        for a, b in itertools.combinations(labels, 2):
            g = collections.defaultdict(lambda: [0, 0])
            for k in ks:
                same = batches[a][k].pred == batches[b][k].pred
                for grp in ("ALL", f"scenario:{batches[a][k].bench}", f"model:{k[1]}"):
                    g[grp][0] += same; g[grp][1] += 1
            for grp, (s_, n_) in sorted(g.items()):
                agree.append({"pairs": pairs_name, "batch_a": a, "batch_b": b, "group": grp, "n": n_, "agree": s_, "agreement": s_ / n_})
    for grp, sub in [("ALL", sk)] + [(m, [k for k in sk if k[1] == m]) for m in V.MODELS]:
        vals = []
        for lab in labels:
            m = flat_metrics([batches[lab][k] for k in sub], L); m.update(group=grp, batch=lab); metr.append(m); vals.append(m)
        r = {"group": grp, "n_rows": len(sub)}
        for k in ("ans_f1", "ans_recall", "ans_precision", "ans_fpr", "mcc", "strict_f1", "abstention_rate"):
            vs = [v[k] for v in vals]
            r[f"spread_{k}"] = max(vs) - min(vs) if all(x is not None for x in vs) else None
        spr.append(r)
    write_csv(os.path.join(out, "replication_agreement.csv"), agree)
    write_csv(os.path.join(out, "replication_metrics_by_batch.csv"), metr, ["group", "batch"] + FLAT_FIELDS[4:])
    write_csv(os.path.join(out, "replication_spreads.csv"), spr)


def abstention_quality(ctrl, cf, label, L):
    idx = R.index_all(cf)
    groups = collections.defaultdict(collections.Counter)
    for e in ctrl:
        gt = e.y(L)
        c_ = idx.get((e.pair, e.model))
        if gt is None or c_ is None:
            continue
        p, pc = e.pred, c_.pred
        for g in ("ALL", f"model:{e.model}", f"scenario:{e.bench}"):
            c = groups[g]
            if p != "UNKNOWN":
                c["A" if p == gt else "C"] += 1
            elif pc == "UNKNOWN":
                c["U"] += 1
            elif pc == gt:
                c["B"] += 1
            else:
                c["D"] += 1
    rows = []
    for g, c in groups.items():
        A_, B_, C_, D_, U_ = c["A"], c["B"], c["C"], c["D"], c["U"]
        tot = A_ + B_ + C_ + D_ + U_
        rows.append({"comparison": label, "group": g, "N": tot, "A": A_, "B": B_, "C": C_, "D": D_, "unresolved": U_,
                     "abst_precision": D_ / (B_ + D_) if B_ + D_ else None, "abst_recall": D_ / (C_ + D_) if C_ + D_ else None,
                     "would_have_been_right": B_ / (B_ + D_) if B_ + D_ else None, "r_acc": A_ / (A_ + C_) if A_ + C_ else None,
                     "er": (A_ - C_) / tot if tot else None, "abstention_rate": (B_ + D_ + U_) / tot if tot else None})
    rows.sort(key=lambda d: ({"ALL": 0}.get(d["group"], 1), d["group"]))
    return rows


def oracle_bounds(ctrl, alt, L):
    idx = R.index_all(alt)
    acc = {k: collections.Counter() for k in ("ctl", "alt", "fb", "bo")}

    def add(c, pred, gt):
        if pred == "UNKNOWN":
            c["UNKp" if gt == "YES" else "UNKn"] += 1
        elif gt == "YES":
            c["TP" if pred == "YES" else "FN"] += 1
        else:
            c["FP" if pred == "YES" else "TN"] += 1
    for e in ctrl:
        gt, a = e.y(L), idx.get((e.pair, e.model))
        if gt is None or a is None:
            continue
        p, pa = e.pred, a.pred
        add(acc["ctl"], p, gt); add(acc["alt"], pa, gt); add(acc["fb"], p if p != "UNKNOWN" else pa, gt)
        if p == gt or pa == gt:
            add(acc["bo"], gt, gt)
        elif p == "UNKNOWN" and pa == "UNKNOWN":
            add(acc["bo"], "UNKNOWN", gt)
        else:
            add(acc["bo"], p if p != "UNKNOWN" else pa, gt)
    rows = []
    for name, k in (("control:C4-SoftControl", "ctl"), ("alt:C12-EvidenceOnly", "alt"), ("fallback(control->alt)", "fb"),
                    ("best-of(upper bound)", "bo")):
        c = acc[k]
        m = metrics((c["TP"], c["FP"], c["FN"], c["TN"], c["UNKp"], c["UNKn"]))
        m.update(policy=name, UNK_pos=m["UNKp"], UNK_neg=m["UNKn"], f1_abst_as_error=m["f1_abst_as_error"])
        rows.append(m)
    return rows


CONF_B = re.compile(r"CONFIDENCE\s*:\s*\[?\s*(HIGH|MEDIUM|LOW|VERY_LOW)", re.I)
CONF_A2 = re.compile(r"CONFIDENCE:\s*\[?\s*(HIGH|MEDIUM|LOW|VERY_LOW)", re.I)
TIERS = ("HIGH", "MEDIUM", "LOW", "VERY_LOW", "none")


def confidence_threshold(ev, L, out):
    B = by(ev["B_evidence_only"], lambda e: e.arm)
    raw = R.raw_blocks("B_evidence_only", lambda p, m, a: a == "C12-EvidenceOnly")
    kgv = collections.defaultdict(lambda: [0, 0])
    eo = collections.defaultdict(lambda: {t: [0, 0] for t in TIERS})
    n_eval = collections.defaultdict(int)
    for e in B["C4-SoftControl"]:
        if e.y(L) is None:
            continue
        n_eval[e.pair] += 1
        if e.pred in YN:
            kgv[e.pair][0] += 1; kgv[e.pair][1] += int(e.pred != e.y(L))
    for e in B["C12-EvidenceOnly"]:
        if e.y(L) is None or e.pred not in YN:
            continue
        m = CONF_B.search(raw[(e.pair, e.model, e.arm)][0])
        t = m.group(1).upper() if m else "none"
        eo[e.pair][t][0] += 1; eo[e.pair][t][1] += int(e.pred != e.y(L))
    cids = sorted(n_eval)
    N = sum(n_eval.values())
    K = np.array([kgv[c] for c in cids], dtype=np.int64)
    T = np.array([[eo[c][t] for t in TIERS] for c in cids], dtype=np.int64)

    def policy_risk(k, tiers):
        took = err = 0.0
        for i in range(len(TIERS)):
            n, e = tiers[i]
            if took + n <= k:
                took += n; err += e
            else:
                need = k - took
                if n:
                    err += need * e / n; took += need
                break
        assert abs(took - k) < 1e-9
        return err / k
    ka, ke = K.sum(axis=0)
    tt = T.sum(axis=0)
    r_kgv, r_pol = ke / ka, policy_risk(ka, tt)
    idx = boot_index(len(cids))
    diffs, pols, kgvs = [], [], []
    for b in range(len(idx)):
        s = idx[b]
        a_, e_ = K[s].sum(axis=0)
        rp = policy_risk(a_, T[s].sum(axis=0))
        diffs.append(e_ / a_ - rp); pols.append(rp); kgvs.append(e_ / a_)
    ci = lambda v: percentiles(np.array(v), len(idx), "ff")
    lo, hi = ci(diffs)
    eo_ans, eo_err = int(tt[:, 0].sum()), int(tt[:, 1].sum())
    rows = [{"policy": "KG-Verifier (batch B control)", "n_evaluations": N, "n_answered": int(ka), "coverage": ka / N,
             "risk": r_kgv, "ci_low": ci(kgvs)[0], "ci_high": ci(kgvs)[1]},
            {"policy": "Evidence-only, every answer", "n_evaluations": N, "n_answered": eo_ans, "coverage": eo_ans / N,
             "risk": eo_err / eo_ans},
            {"policy": "Evidence-only thresholded on stated CONFIDENCE at KG-Verifier's coverage", "n_evaluations": N,
             "n_answered": int(ka), "coverage": ka / N, "risk": r_pol, "ci_low": ci(pols)[0], "ci_high": ci(pols)[1]},
            {"policy": "difference: KG-Verifier minus thresholded Evidence-only", "n_evaluations": N, "n_answered": int(ka),
             "coverage": ka / N, "risk": r_kgv - r_pol, "ci_low": lo, "ci_high": hi, "significant": "yes" if lo * hi > 0 else "no"}]
    for i, t in enumerate(TIERS[:-1]):
        n_, e_ = int(tt[: i + 1, 0].sum()), int(tt[: i + 1, 1].sum())
        rows.append({"policy": f"Evidence-only answers with CONFIDENCE in {'+'.join(TIERS[: i + 1])}", "n_evaluations": N,
                     "n_answered": n_, "coverage": n_ / N, "risk": e_ / n_ if n_ else None})
    rows.append({"policy": "Evidence-only answers with no CONFIDENCE line", "n_evaluations": N, "n_answered": int(tt[4, 0]),
                 "coverage": tt[4, 0] / N, "risk": tt[4, 1] / tt[4, 0] if tt[4, 0] else None})
    write_csv(os.path.join(out, "confidence_threshold_control.csv"), rows,
              ["policy", "n_evaluations", "n_answered", "coverage", "risk", "ci_low", "ci_high", "significant"])


def risk_coverage_confidence(ev, L, out):
    A = by(ev["A_threearm"], lambda e: e.arm)
    raw = R.raw_blocks("A_threearm", lambda p, m, a: a == "A2-FreeConfidence")
    rows = []
    for e in A["A2-FreeConfidence"]:
        if e.y(L) is None:
            continue
        m = CONF_A2.search(raw[(e.pair, e.model, e.arm)][0])
        if m:
            rows.append((m.group(1).upper(), e.pred, e.y(L)))
    order, n, outr = ["HIGH", "MEDIUM", "LOW", "VERY_LOW"], len(rows), []
    for i in range(4):
        kept = [r for r in rows if r[0] in order[: i + 1]]
        ans = [r for r in kept if r[1] in YN]
        wrong = sum(1 for r in ans if r[1] != r[2])
        outr.append({"accepted_tiers": "+".join(order[: i + 1]), "n_total": n, "n_in_tiers": len(kept), "n_answered": len(ans),
                     "coverage": len(ans) / n, "selective_risk": wrong / len(ans) if ans else None})
    pts = [(r["coverage"], r["selective_risk"]) for r in outr if r["selective_risk"] is not None]
    au = sum((pts[i + 1][0] - pts[i][0]) * (pts[i + 1][1] + pts[i][1]) / 2 for i in range(len(pts) - 1)) / (pts[-1][0] - pts[0][0])
    for r in outr:
        r["AURC_over_span"] = au
    write_csv(os.path.join(out, "risk_coverage_confidence.csv"), outr)


def by_rule_druglevel(evs, L, out, name):
    rows = []
    for rule, attr in (("entity", "entity"), ("record", "record")):
        sub = [e for e in evs if getattr(e, attr) == "C"]
        A = by(sub, lambda e: e.arm)
        res, n = paired_bootstrap(case6(A["C4-soft"], L), case6(A["C1"], L))
        rows.append({"rule": rule, "scope": "Drug-level", "pairs": n, "delta_ans_f1": res["ans_f1"]["delta"],
                     "lo": res["ans_f1"]["lo"], "hi": res["ans_f1"]["hi"], "significant": res["ans_f1"]["significant"],
                     "delta_mcc": res["mcc"]["delta"], "mcc_lo": res["mcc"]["lo"], "mcc_hi": res["mcc"]["hi"],
                     "mcc_significant": res["mcc"]["significant"]})
    write_csv(os.path.join(out, name), rows)


def run(ev, L, out, log):
    flat_batch(ev["DL-P_prompt"], ["DL-Base", "DL-UA", "DL-UA-Struct"], "DL-Base", "dlprompt", out, L)
    A = ev["A_threearm"]
    flat_batch(A, ["A0-Full", "A1-NoDisclosure", "A2-FreeConfidence"], "A0-Full", "batchA_threearm", out, L,
               extra=[("pooled-no-D", "ALL", "C+B+A", [e for e in A if e.bench != "D"])],
               skip=lambda cond, sc: cond == "A2-FreeConfidence" and sc == "D")
    flat_batch(ev["B_evidence_only"], ["C4-SoftControl", "C12-EvidenceOnly"], "C4-SoftControl", "batchB_disclosure", out, L)
    flat_batch(ev["C_ddi_specific"], ["C1-Control", "C4-SoftControl", "TextDDI", "DDI-GPT", "CBR-DDI"], "C4-SoftControl",
               "batchC_ddispecific", out, L)
    V012 = ["V0-Original", "V1-Paraphrase", "V2-Paraphrase"]
    flat_batch(ev["E12_wording"], V012, "V0-Original", "E12_wording", out, L)
    spreads(ev["E12_wording"], V012, "E12_wording", out, L)
    replication(ev, L, out)
    flat_batch(ev["DL-E_evidence"], ["DL-Base", "DL-2HOP", "DL-ANALOG"], "DL-Base", "E8_dlevidence", out, L)
    log("  batches A, B, C, E12, E6, DL-P, E8: done")
    ext = ev["Ext"]
    atc = {r["pair_id"]: r["source_atc"] for r in csv.DictReader(open(os.path.join(V.FU, "labels", "labels_ext.csv"), encoding="utf-8"))}
    atcs = sorted(set(atc.values()))
    flat_batch(ext, ["C1", "C4-soft"], "C1", "ext", out, L,
               extra=[("per-atc", "ALL", a, [e for e in ext if atc[e.pair] == a]) for a in atcs])
    flat_batch(ext, ["C1", "C4-soft"], "C1", "ext_record_rule", out, L, scen=lambda e: e.record)
    by_rule_druglevel(ext, L, out, "ext_druglevel_by_rule.csv")
    EX = by(ext, lambda e: e.arm)
    st = []
    for rule in ("bench", "record"):
        st += [dict(r, scenario_rule="entity (as built)" if rule == "bench" else "record")
               for r in R.strata_rows(EX["C4-soft"], {"C1": EX["C1"]}, L, scen_attr=rule, ref_name="KG-Verifier")]
    write_csv(os.path.join(out, "ext_selection.csv"), st)
    log("  Ext: done")
    for b, prefix, order in (("E16_snapshots", "E16_snapshots", ["GPT-4o", "GPT-4o-Azure"]),
                             ("E13_frontier", "E13_frontier", ["Grok-4.6", "MiniMax-M3", "Qwen3.8-Flash"])):
        flat_batch(ev[b], ["C1", "C4-soft"], "C1", prefix, out, L, scen=lambda e: e.run, models=order)
        sub = [e for e in ev[b] if e.rule_consistent]
        flat_batch(sub, ["C1", "C4-soft"], "C1", prefix + "_consistent", out, L, models=order)
    rows = []
    for rule, attr in (("record", "bench"), ("entity", "run")):
        for e_m in ("Grok-4.6", "MiniMax-M3", "Qwen3.8-Flash", "ALL"):
            for cond in ("C1", "C4-soft"):
                sub = [e for e in ev["E13_frontier"] if (e_m == "ALL" or e.model == e_m) and e.arm == cond and getattr(e, attr) == "C"]
                a = metrics(total6(sub, L))
                rows.append({"rule": rule, "model": e_m, "condition": cond, "evaluations": a["N"],
                             "pairs": len({e.pair for e in sub if e.y(L) is not None}),
                             **{k: a[k] for k in ("TP", "FP", "FN", "TN", "UNKp", "UNKn")},
                             "f1_answered": a["ans_f1"], "sensitivity": a["ans_recall"], "abstention": a["abstention_rate"]})
    write_csv(os.path.join(out, "frontier_druglevel_by_rule.csv"), rows)
    log("  E16, E13: done")
    Bm = by(ev["B_evidence_only"], lambda e: e.arm)
    Am = by(A, lambda e: e.arm)
    aq = abstention_quality(Bm["C4-SoftControl"], Bm["C12-EvidenceOnly"], "C4-SoftControl vs C12-EvidenceOnly (batch B)", L) + \
        abstention_quality(Am["A0-Full"], Am["A1-NoDisclosure"], "A0-Full vs A1-NoDisclosure (batch A)", L)
    write_csv(os.path.join(out, "abstention_quality.csv"), aq)
    write_csv(os.path.join(out, "oracle_bounds.csv"), oracle_bounds(Bm["C4-SoftControl"], Bm["C12-EvidenceOnly"], L),
              ["policy"] + FLAT_FIELDS[4:])
    confidence_threshold(ev, L, out)
    risk_coverage_confidence(ev, L, out)
    log("  abstention quality, oracle, confidence controls: done")
