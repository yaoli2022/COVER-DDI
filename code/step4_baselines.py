from __future__ import annotations

import argparse
import json
import os
import random
import sys
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scoring_view as V
from step3_lib import (COND_NAMES, SCEN, SCEN_NAMES, SEED, TEN, boot_index, by, case6, metrics, percentiles,
                       total6, write_csv)

ROOT, FU, MODELS = V.ROOT, V.FU, V.MODELS
REGIMES = [("Pair-level", "D"), ("Drug-level", "C"), ("Partial", "B"), ("Out-of-KG", "A"), ("no direct record", "CBA"),
           ("all", "DCBA")]


def fa(a):
    return {"n": a["N"], "answered": a["answered"], "coverage": a["coverage"], "abstention": a["abstention_rate"],
            "precision": a["ans_precision"], "recall": a["ans_recall"], "f1": a["ans_f1"], "fpr": a["ans_fpr"],
            "specificity": a["specificity"], "mcc": a["mcc"], "abst_as_error_f1": a["f1_abst_as_error"], "risk": a["risk"],
            **{k: a[k] for k in ("TP", "FP", "FN", "TN", "UNKp", "UNKn")}}


def coverage_only(ev, L, out):
    A = by(ev["main"], lambda e: e.arm)
    first = [e for e in A["C1"] if e.model == "GPT-4o" and e.y(L) is not None]
    pairs = [{"pair": e.pair, "scenario": e.bench, "gt": e.y(L)} for e in first]
    rnd = random.Random(SEED)
    idx = list(range(len(pairs))); rnd.shuffle(idx)
    dev, test = set(idx[: len(idx) // 2]), set(idx[len(idx) // 2:])
    rule = {}
    for sc in SCEN:
        d = [pairs[i]["gt"] for i in dev if pairs[i]["scenario"] == sc]
        rule[sc] = "YES" if d.count("YES") >= d.count("NO") else "NO"
    rows = []
    for name, pol in (("coverage-only (per-scenario majority; fitted on dev)", rule), ("always-YES", {s: "YES" for s in SCEN}),
                      ("always-NO", {s: "NO" for s in SCEN})):
        for split, ids in (("dev", dev), ("test", test), ("all", set(idx))):
            sub = [pairs[i] for i in ids]
            tp = sum(1 for p in sub if pol[p["scenario"]] == "YES" and p["gt"] == "YES")
            fp = sum(1 for p in sub if pol[p["scenario"]] == "YES" and p["gt"] == "NO")
            fn = sum(1 for p in sub if pol[p["scenario"]] == "NO" and p["gt"] == "YES")
            tn = sum(1 for p in sub if pol[p["scenario"]] == "NO" and p["gt"] == "NO")
            a = metrics((tp, fp, fn, tn, 0, 0))
            rows.append({"policy": name, "split": split, "n": len(sub), "rule": "|".join(f"{s}:{pol[s]}" for s in SCEN),
                         "precision": a["ans_precision"], "recall": a["ans_recall"], "f1": a["ans_f1"],
                         "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                         "mcc": a["mcc"] if (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn) else None,
                         "class_absent": a["class_absent"]})
    for sc in SCEN:
        sub = [p for p in pairs if p["scenario"] == sc]
        pos = sum(1 for p in sub if p["gt"] == "YES")
        a = metrics((pos, len(sub) - pos, 0, 0, 0, 0))
        rows.append({"policy": f"always-YES within {SCEN_NAMES[sc]}", "split": "all", "n": len(sub), "rule": f"{sc}:YES",
                     "precision": a["ans_precision"], "recall": a["ans_recall"], "f1": a["ans_f1"],
                     "TP": pos, "FP": len(sub) - pos, "FN": 0, "TN": 0, "mcc": None, "class_absent": a["class_absent"]})
    for r in rows:
        if r["policy"] != "coverage-only (per-scenario majority; fitted on dev)":
            r["mcc"] = None
    write_csv(os.path.join(out, "coverage_only_baseline.csv"), rows,
              ["policy", "split", "n", "rule", "precision", "recall", "f1", "TP", "FP", "FN", "TN", "mcc", "class_absent"])
    test_ids = {pairs[i]["pair"] for i in test}
    res = []
    trow = [e for e in A["C1"] if e.pair in test_ids and e.y(L) is not None]
    for pname, pol in (("coverage-only rule (fitted on the other half)", rule), ("always YES", {s: "YES" for s in SCEN})):
        c = total6(trow, L, pred=lambda e, pol=pol: pol[e.bench])
        a = fa(metrics(c, "nan"))
        if pname == "always YES":
            a["mcc"] = None
        res.append({"policy": pname, "rule": "|".join(f"{s}:{pol[s]}" for s in SCEN), **a})
    for c in TEN:
        res.append({"policy": COND_NAMES[c], "rule": "", **fa(metrics(total6([e for e in A[c] if e.pair in test_ids], L), "nan"))})
    write_csv(os.path.join(out, "coverage_only_vs_methods.csv"), res)
    q = lambda a, b: Fraction(a, b)
    rr = {r["policy"] + "|" + r["split"]: r for r in rows}
    cr = rr["coverage-only (per-scenario majority; fitted on dev)|test"]
    vals = {"co.dev.n": str(len(dev)), "co.test.n": str(len(test)),
            "prior.covonly.test": V.fq(q(2 * cr["TP"], 2 * cr["TP"] + cr["FP"] + cr["FN"])), "co.test.mcc": V.fq(cr["mcc"]),
            "co.allyes.test.f1": V.fq(q(2 * rr["always-YES|test"]["TP"], 2 * rr["always-YES|test"]["TP"] + rr["always-YES|test"]["FP"]))}
    for c, tag in (("C4", "C4"), ("C1", "C1")):
        x = V.cells([e for e in A[c] if e.pair in test_ids], L)
        vals[f"ho.{tag}.f1"], vals[f"ho.{tag}.mcc"], vals[f"ho.{tag}.cov"] = V.fq(x.f1()), V.fq(x.mcc()), V.fq(x.cov())
    return rule, vals


def regime_baselines(lab, ds, regimes, y):
    rows = []
    for name, tiers in regimes:
        v = [x for x in lab.values() if x["dataset"] == ds and x["bench"] in tiers and y(x) is not None]
        pos = sum(1 for x in v if y(x) == "YES")
        n, neg = len(v), len(v) - sum(1 for x in v if y(x) == "YES")
        P = Fraction(pos, n)
        maj = "YES" if pos >= neg else "NO"
        rows.append({"dataset": ds, "regime": name, "pairs": n, "positives": pos, "negatives": neg, "positive_rate": float(P),
                     "always_yes_precision": float(P), "always_yes_recall": 1.0 if pos else None,
                     "always_yes_f1": float(2 * P / (1 + P)) if pos else 0.0, "always_yes_accuracy": float(P),
                     "always_no_accuracy": float(1 - P), "majority_class": maj, "majority_accuracy": float(max(P, 1 - P)),
                     "constant_mcc": "undefined", "class_absent": "negatives" if neg == 0 else ("positives" if pos == 0 else "")})
    return rows


def vs_baselines(evs_by_method, L, regimes, ds):
    rows = []
    for name, tiers in regimes:
        for c, evs in evs_by_method.items():
            per = case6(evs, L, lambda e, t=tiers: e.bench in t)
            cases = sorted(per)
            X = np.array([per[p] for p in cases], dtype=np.int64)
            a = metrics(X.sum(axis=0))
            row = {"dataset": ds, "regime": name, "condition": c, "method": COND_NAMES.get(c, c), "pairs": len(cases),
                   "evaluations": a["N"], "coverage": a["coverage"], "abstention": a["abstention_rate"], "recall": a["ans_recall"],
                   "recall_all": a["strict_recall"], "class_absent": a["class_absent"]}
            tp, fp, fn, tn, up, un = (int(x) for x in X.sum(axis=0))
            P, N = tp + fn + up, fp + tn + un
            if a["class_absent"]:
                rows.append(row)
                continue
            ay = 2 * P / (2 * P + N)
            ay_ans = 2 * (tp + fn) / (2 * (tp + fn) + fp + tn) if tp + fn else 0.0
            row.update(f1=a["ans_f1"], mcc=a["mcc"], f1_abst_as_error=a["f1_abst_as_error"], always_yes_f1=ay,
                       always_yes_f1_on_answered=ay_ans, d_f1_vs_always_yes=a["ans_f1"] - ay,
                       d_f1_vs_always_yes_on_answered=a["ans_f1"] - ay_ans,
                       d_f1ae_vs_always_yes=(a["f1_abst_as_error"] or 0.0) - ay)
            idx = boot_index(len(cases))
            draws = {k: np.empty(len(idx)) for k in ("f1", "ay", "ay_ans", "f1ae", "mcc")}
            for s in range(0, len(idx), 500):
                S = X[idx[s:s + 500]].sum(axis=1).astype(float)
                tp_, fp_, fn_, tn_, up_, un_ = (S[:, i] for i in range(6))
                P_, N_ = tp_ + fn_ + up_, fp_ + tn_ + un_
                with np.errstate(divide="ignore", invalid="ignore"):
                    draws["f1"][s:s + 500] = np.where(2 * tp_ + fp_ + fn_ > 0, 2 * tp_ / (2 * tp_ + fp_ + fn_), 0.0)
                    draws["ay"][s:s + 500] = 2 * P_ / (2 * P_ + N_)
                    draws["ay_ans"][s:s + 500] = np.where(tp_ + fn_ > 0, 2 * (tp_ + fn_) / (2 * (tp_ + fn_) + fp_ + tn_), 0.0)
                    draws["f1ae"][s:s + 500] = np.where(tp_ > 0, 2 * tp_ / (2 * tp_ + fp_ + fn_ + up_ + un_), 0.0)
                    den = np.sqrt((tp_ + fp_) * (tp_ + fn_) * (tn_ + fp_) * (tn_ + fn_))
                    draws["mcc"][s:s + 500] = np.where(den > 0, (tp_ * tn_ - fp_ * fn_) / den, 0.0)
            for k, v in (("d_f1_vs_always_yes", draws["f1"] - draws["ay"]),
                         ("d_f1_vs_always_yes_on_answered", draws["f1"] - draws["ay_ans"]),
                         ("d_f1ae_vs_always_yes", draws["f1ae"] - draws["ay"]), ("mcc", draws["mcc"])):
                lo, hi = percentiles(v, len(idx), "rerun")
                row[f"{k}_lo"], row[f"{k}_hi"] = lo, hi
            row["mcc_above_zero"] = row["mcc_lo"] > 0
            rows.append(row)
    return rows


def balanced(evs_by_method, L, lab, ds, n_draws=2000):
    regs = [("Drug-level", "C"), ("Partial", "B"), ("Out-of-KG", "A")]
    pid = sorted({e.pair for evs in evs_by_method.values() for e in evs if e.y(L) is not None and e.bench in "CBA"})
    pix = {p: i for i, p in enumerate(pid)}
    X = {}
    for c, evs in evs_by_method.items():
        per = case6(evs, L, lambda e: e.bench in "CBA")
        X[c] = np.array([per[p] for p in pid], dtype=np.int64)
    sel = {}
    info = {}
    for name, s in regs:
        pos = sorted(p for p in pid if lab[p]["bench"] == s and lab[p]["y_main"] == "YES")
        neg = sorted(p for p in pid if lab[p]["bench"] == s and lab[p]["y_main"] == "NO")
        small, large = (pos, neg) if len(pos) <= len(neg) else (neg, pos)
        rnd = random.Random(SEED)
        draws = np.array([[pix[p] for p in small] + [pix[p] for p in rnd.sample(large, len(small))] for _ in range(n_draws)],
                         dtype=np.int64)
        sel[name] = draws
        info[name] = (len(pos), len(neg), len(small))
    sel["no direct record (balanced within each regime)"] = np.concatenate([sel[n] for n, _ in regs], axis=1)
    info["no direct record (balanced within each regime)"] = tuple(sum(info[n][i] for n, _ in regs) for i in range(3))
    rows = []
    ref = "C4" if "C4" in X else "C4-soft"
    for scope, draws in sel.items():
        vals = {}
        for c in X:
            S = X[c][draws].sum(axis=1).astype(float)
            tp, fp, fn, tn, up, un = (S[:, i] for i in range(6))
            with np.errstate(divide="ignore", invalid="ignore"):
                f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
                den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
                mcc = np.where(den > 0, (tp * tn - fp * fn) / den, 0.0)
                rec = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
                spec = np.where(tn + fp > 0, tn / (tn + fp), 0.0)
                abst = (up + un) / S.sum(axis=1)
                f1ae = np.where(tp > 0, 2 * tp / (2 * tp + fp + fn + up + un), 0.0)
            vals[c] = {"f1": f1, "mcc": mcc, "recall": rec, "specificity": spec, "abstention": abst, "f1_abst_as_error": f1ae}
        npos, nneg, k = info[scope]
        for c in X:
            row = {"dataset": ds, "scope": scope, "condition": c, "method": COND_NAMES.get(c, c), "draws": n_draws,
                   "pairs_per_draw": 2 * k, "positive_pairs_in_regime": npos, "negative_pairs_in_regime": nneg}
            for m, v in vals[c].items():
                s = np.sort(v)
                row[f"{m}_mean"], row[f"{m}_p2.5"], row[f"{m}_p97.5"] = float(v.mean()), float(s[int(0.025 * n_draws)]), float(s[int(0.975 * n_draws) - 1])
            if c != ref:
                for m in ("f1", "mcc"):
                    d = vals[ref][m] - vals[c][m]
                    s = np.sort(d)
                    row[f"ref_minus_{m}_mean"] = float(d.mean())
                    row[f"ref_minus_{m}_p2.5"], row[f"ref_minus_{m}_p97.5"] = float(s[int(0.025 * n_draws)]), float(s[int(0.975 * n_draws) - 1])
                    row[f"ref_minus_{m}_share_positive"] = float((d > 0).mean())
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    L = "main"
    out = os.path.abspath(args.out or os.path.join(FU, "results", "main"))
    assert out.startswith(os.path.realpath(FU) + os.sep)
    os.makedirs(out, exist_ok=True)
    ev = {b: V.load(b) for b in ("main", "Ext")}
    lab = V.labels()
    y = lambda x: x["y_main"] if x["incl"] else None
    rule, vals = coverage_only(ev, L, out)
    print("coverage-only rule:", rule)
    base = regime_baselines(lab, "main", REGIMES, y) + regime_baselines(lab, "ext", REGIMES, y)
    write_csv(os.path.join(out, "baselines_by_regime.csv"), base)
    A = by(ev["main"], lambda e: e.arm)
    X = by(ev["Ext"], lambda e: e.arm)
    vs = vs_baselines({c: A[c] for c in TEN}, L, REGIMES, "main") + vs_baselines({"C1": X["C1"], "C4-soft": X["C4-soft"]}, L, REGIMES, "ext")
    write_csv(os.path.join(out, "methods_vs_baselines.csv"), vs)
    bal = balanced({c: A[c] for c in TEN}, L, lab, "main") + balanced({"C1": X["C1"], "C4-soft": X["C4-soft"]}, L, lab, "ext")
    write_csv(os.path.join(out, "balanced_subsample.csv"), bal)
    for r in base:
        if r["dataset"] == "main" and r["regime"] in ("Drug-level", "Out-of-KG"):
            tag = {"Drug-level": "C", "Out-of-KG": "A"}[r["regime"]]
            P = Fraction(r["positives"], r["pairs"])
            vals[f"prior.{tag}.pct"] = V.fq(100 * P, 1)
            if tag == "A":
                vals["prior.allyes.A"] = V.fq(2 * P / (1 + P))
    with open(os.path.join(out, f"baseline_values_{L}.json"), "w", encoding="utf-8") as fh:
        json.dump(vals, fh, indent=1, sort_keys=True)
    print(f"wrote coverage_only_baseline, coverage_only_vs_methods, baselines_by_regime, methods_vs_baselines, "
          f"balanced_subsample, baseline_values_{L}.json -> {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
