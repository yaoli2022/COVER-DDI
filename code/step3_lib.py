from __future__ import annotations

import csv
import math
import os
import random
from fractions import Fraction

import numpy as np

SEED, NBOOT = 20260818, 5000
SCEN = ("D", "C", "B", "A")
SCEN_NAMES = {"D": "Pair-level", "C": "Drug-level", "B": "Partial", "A": "Out-of-KG"}
COND_ORDER = ["C1", "C2", "C3", "C5", "C7", "C8", "C9", "C6", "C11", "C4"]
NINE = ["C1", "C2", "C3", "C5", "C7", "C8", "C9", "C11", "C4"]
TEN = ["C1", "C2", "C3", "C5", "C7", "C8", "C9", "C6", "C11", "C4"]
COND_NAMES = {"C1": "LLM-only", "C2": "Self-verify", "C3": "TF-IDF RAG", "C5": "RAG+CoT", "C7": "MindMap",
              "C8": "StructGPT", "C9": "K-Paths", "C6": "Merged-label KG", "C11": "KG+RAG Hybrid", "C4": "KG-Verifier",
              "C4_hard": "KG-Verifier (hard anchor)"}
COND_TYPE = {"C1": "Parametric", "C2": "Parametric", "C3": "Text retrieval", "C5": "Text retrieval",
             "C7": "Graph retrieval", "C8": "Graph retrieval", "C9": "Graph retrieval",
             "C6": "Coverage-aware", "C11": "Coverage-aware", "C4": "Coverage-aware"}
SEV = ("MAJOR", "MODERATE", "MINOR")
YN = ("YES", "NO")
BOOT_METRICS = ("ans_f1", "ans_recall", "ans_precision", "ans_fpr", "strict_f1", "abstention_rate", "mcc")


def cell6(p, gt):
    if p == "YES":
        return (int(gt == "YES"), int(gt == "NO"), 0, 0, 0, 0)
    if p == "NO":
        return (0, 0, int(gt == "YES"), int(gt == "NO"), 0, 0)
    return (0, 0, 0, 0, int(gt == "YES"), int(gt == "NO"))


def total6(evs, labels, where=None, pred=None):
    t = [0] * 6
    for e in evs:
        if where is not None and not where(e):
            continue
        y = e.y(labels)
        if y is None:
            continue
        c = cell6(e.pred if pred is None else pred(e), y)
        for i in range(6):
            t[i] += c[i]
    return tuple(t)


def case6(evs, labels, where=None, pred=None):
    out = {}
    for e in evs:
        if where is not None and not where(e):
            continue
        y = e.y(labels)
        if y is None:
            continue
        c = cell6(e.pred if pred is None else pred(e), y)
        o = out.get(e.pair, (0, 0, 0, 0, 0, 0))
        out[e.pair] = tuple(a + b for a, b in zip(o, c))
    return out


NEED_NEG = ("ans_fpr", "specificity", "mcc", "balanced_accuracy", "strict_fpr")
NEED_POS = ("ans_recall", "ans_precision", "ans_f1", "sensitivity", "fnr", "strict_precision", "strict_recall", "strict_f1",
            "f1_abst_as_error", "mcc", "balanced_accuracy", "always_yes_f1", "f1_over_always_yes")


def _r(a, b, zero):
    return float(Fraction(a, b)) if b else zero


def metrics(c, conv="agg6"):
    tp, fp, fn, tn, up, un = (int(x) for x in c)
    n, ans = tp + fp + fn + tn + up + un, tp + fp + fn + tn
    npos, nneg = tp + fn + up, fp + tn + un
    Z = None if conv == "nan" else 0.0
    if conv == "nan":
        f1 = _r(2 * tp, 2 * tp + fp + fn, None) if tp else (0.0 if tp + fp and tp + fn else None)
        f1ae = _r(2 * tp, 2 * tp + fp + fn + up + un, None)
    else:
        f1 = _r(2 * tp, 2 * tp + fp + fn, 0.0)
        f1ae = _r(2 * tp, 2 * tp + fp + fn + up + un, 0.0) if (tp or conv == "zero") else None
    den = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    yes_pr = (tp + fn) / ans if ans else 0.0
    yes_f1 = 2 * yes_pr / (yes_pr + 1) if yes_pr else 0.0
    out = {"N": n, "answered": ans, "UNKNOWN": up + un, "n_pos": npos, "n_neg": nneg,
           "coverage": _r(ans, n, 0.0), "abstention_rate": _r(up + un, n, 0.0),
           "ans_precision": _r(tp, tp + fp, Z), "ans_recall": _r(tp, tp + fn, Z), "ans_f1": f1, "ans_fpr": _r(fp, fp + tn, Z),
           "sensitivity": _r(tp, tp + fn, 0.0 if conv == "zero" else None),
           "specificity": _r(tn, tn + fp, 0.0 if conv == "zero" else None), "fnr": _r(fn, tp + fn, None),
           "accuracy_answered": _r(tp + tn, ans, None), "risk": _r(fp + fn, ans, None), "err_rate": _r(fp + fn, n, 0.0),
           "mcc": (tp * tn - fp * fn) / math.sqrt(den) if den else Z,
           "er": _r(tp + tn - fp - fn, n, None),
           "strict_precision": _r(tp, tp + fp + un, 0.0), "strict_recall": _r(tp, tp + fn + up, 0.0),
           "strict_f1": _r(2 * tp, 2 * tp + fp + fn + up + un, 0.0), "strict_fpr": _r(fp + un, fp + un + tn, 0.0),
           "f1_abst_as_error": f1ae,
           "balanced_accuracy": (_r(tp, tp + fn, 0.0) + _r(tn, tn + fp, 0.0)) / 2,
           "always_yes_f1": yes_f1, "f1_over_always_yes": (f1 - yes_f1) if f1 is not None else None,
           "frac_correct": _r(tp + tn, n, None), "frac_abstain": _r(up + un, n, None), "frac_wrong": _r(fp + fn, n, None),
           "correct": tp + tn, "wrong": fp + fn,
           "TP": tp, "FP": fp, "FN": fn, "TN": tn, "UNKp": up, "UNKn": un}
    if nneg == 0:
        for k in NEED_NEG:
            out[k] = None
    if npos == 0:
        for k in NEED_POS:
            out[k] = None
    out["class_absent"] = "negatives" if nneg == 0 else ("positives" if npos == 0 else "")
    return out


def vec_metrics(S):
    tp, fp, fn, tn, up, un = (S[:, i].astype(float) for i in range(6))
    n = S.sum(axis=1).astype(float)

    def prf(a, b, d, e):
        with np.errstate(divide="ignore", invalid="ignore"):
            pr = np.where(a + b > 0, a / (a + b), 0.0)
            rc = np.where(a + d > 0, a / (a + d), 0.0)
            f1 = np.where(pr + rc > 0, 2 * pr * rc / (pr + rc), 0.0)
            fpr = np.where(b + e > 0, b / (b + e), 0.0)
        return pr, rc, f1, fpr
    ap, ar, af1, afpr = prf(tp, fp, fn, tn)
    sp, sr, sf1, sfpr = prf(tp, fp + un, fn + up, tn)
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    with np.errstate(divide="ignore", invalid="ignore"):
        mcc = np.where(den > 0, (tp * tn - fp * fn) / den, 0.0)
        abst = np.where(n > 0, (up + un) / n, 0.0)
    val = {"ans_f1": af1, "ans_recall": ar, "ans_precision": ap, "ans_fpr": afpr,
           "strict_f1": sf1, "abstention_rate": abst, "mcc": mcc}
    und = {"ans_f1": 2 * tp + fp + fn == 0, "ans_recall": tp + fn == 0, "ans_precision": tp + fp == 0,
           "ans_fpr": fp + tn == 0, "strict_f1": 2 * tp + fp + fn + up + un == 0, "abstention_rate": n == 0,
           "mcc": den == 0}
    return val, und


_IDX = {}


def boot_index(n, n_boot=NBOOT, seed=SEED):
    key = (n, n_boot, seed)
    if key not in _IDX:
        rng = random.Random(seed)
        idx = np.empty((n_boot, n), dtype=np.int32)
        for b in range(n_boot):
            idx[b] = [rng.randrange(n) for _ in range(n)]
        _IDX[key] = idx
    return _IDX[key]


def percentiles(v, n_boot, hi):
    v = np.sort(v)
    return float(v[int(0.025 * n_boot)]), float(v[int(0.975 * n_boot) - (1 if hi == "rerun" else 0)])


def paired_bootstrap(ca, cb, keys=BOOT_METRICS, hi="rerun", n_boot=NBOOT, seed=SEED, same_cases=True):
    if same_cases:
        assert set(ca) == set(cb), "paired bootstrap over different pair sets"
    cases = sorted(set(ca) & set(cb))
    n = len(cases)
    if n == 0:
        return None, 0
    A = np.array([ca[c] for c in cases], dtype=np.int64)
    B = np.array([cb[c] for c in cases], dtype=np.int64)
    ma, mb = metrics(A.sum(axis=0)), metrics(B.sum(axis=0))
    idx = boot_index(n, n_boot, seed)
    draws = {k: np.empty(n_boot) for k in keys}
    und = {k: 0 for k in keys}
    for s in range(0, n_boot, 500):
        sl = idx[s:s + 500]
        (va, ua), (vb, ub) = vec_metrics(A[sl].sum(axis=1)), vec_metrics(B[sl].sum(axis=1))
        for k in keys:
            draws[k][s:s + 500] = va[k] - vb[k]
            und[k] += int(np.sum(ua[k] | ub[k]))
    out = {"__absent__": ma["class_absent"] or mb["class_absent"]}
    for k in keys:
        if ma[k] is None or mb[k] is None:
            out[k] = {"delta": None, "lo": None, "hi": None, "significant": None, "undefined_draws": und[k]}
            continue
        lo, hi_ = percentiles(draws[k], n_boot, hi)
        out[k] = {"delta": ma[k] - mb[k], "lo": lo, "hi": hi_, "significant": bool(lo > 0 or hi_ < 0),
                  "undefined_draws": und[k]}
    return out, n


def delta_row(res, n_cases, keys=BOOT_METRICS):
    row = {"n_cases": n_cases, "class_absent": (res or {}).get("__absent__", "")}
    for k in keys:
        v = res[k] if res else {"delta": None, "lo": None, "hi": None, "significant": None, "undefined_draws": None}
        row[f"delta_{k}"], row[f"lo_{k}"], row[f"hi_{k}"] = v["delta"], v["lo"], v["hi"]
        row[f"sig_{k}"], row[f"undef_draws_{k}"] = v["significant"], v["undefined_draws"]
    return row


DELTA_FIELDS = ["n_cases", "class_absent"] + [f"{p}{k}" for k in BOOT_METRICS for p in ("delta_", "lo_", "hi_", "sig_", "undef_draws_")]


def ratio_bootstrap(per_case, fn, n_boot=NBOOT, seed=SEED, hi="rerun"):
    cases = sorted(per_case)
    X = np.array([per_case[c] for c in cases], dtype=np.int64)
    idx = boot_index(len(cases), n_boot, seed)
    v = np.empty(n_boot)
    for s in range(0, n_boot, 500):
        v[s:s + 500] = fn(X[idx[s:s + 500]].sum(axis=1))
    return percentiles(v, n_boot, hi)


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def by(evs, key):
    out = {}
    for e in evs:
        out.setdefault(key(e), []).append(e)
    return out


def write_csv(path, rows, fields=None):
    if not rows:
        raise ValueError(f"no rows for {path}")
    if fields is None:
        fields = list(dict.fromkeys(k for r in rows for k in r))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="raise")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})
