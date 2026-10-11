import collections
import csv
import json
import os
import re
import sys
from decimal import Decimal, ROUND_HALF_UP, getcontext
from fractions import Fraction as Fr

getcontext().prec = 50
HERE = os.path.dirname(os.path.abspath(__file__))
FU = os.path.dirname(HERE)
A = os.path.join(FU, "results", "main")
sys.path.insert(0, HERE)
import scoring_view as V
import argparse

_AP = argparse.ArgumentParser()
_AP.add_argument("--paper", required=True)
_AP.add_argument("--dataset-table", default=None)
_AP.add_argument("--report", default=os.path.join(FU, "logs", "paper_table_check.txt"))
ARGS = _AP.parse_args()
TEX = open(ARGS.paper, encoding="utf-8").read()
ORDER = ["C1", "C2", "C3", "C5", "C7", "C8", "C9", "C11", "C4", "C6"]
NAME = {"C1": "LLM-only", "C2": "Self-verify", "C3": "TF-IDF RAG", "C5": "RAG+CoT", "C7": "MindMap", "C8": "StructGPT",
        "C9": "K-Paths", "C11": "KG+RAG Hybrid", "C4": "COVER-Probe", "C6": "Merged-label KG"}
MODELS = ["GPT-4o", "GPT-5.4", "Gemini", "Grok", "Llama"]
MNAME = {"GPT-4o": "GPT-4o", "GPT-5.4": "GPT-5.4", "Gemini": "Gemini 2.5 Flash", "Grok": "Grok 4.3", "Llama": "Llama 3.3 70B"}
SC = {"D": "Pair-level", "C": "Drug-level", "B": "Partial", "A": "Out-of-KG"}
REPORT = []
HEAD = []


def _group(s, i):
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return j + 1
    raise ValueError("unbalanced")


def _unwrap(s, cmd, nargs_skip=0, keep=True):
    out, i = "", 0
    pat = "\\" + cmd
    while True:
        k = s.find(pat, i)
        if k < 0 or (k + len(pat) < len(s) and s[k + len(pat)].isalpha()):
            if k < 0:
                return out + s[i:]
            out += s[i:k + len(pat)]
            i = k + len(pat)
            continue
        out += s[i:k]
        j = k + len(pat)
        while j < len(s) and s[j] in " *":
            j += 1
        while j < len(s) and s[j] in "[(":
            close = "]" if s[j] == "[" else ")"
            j = s.index(close, j) + 1
        groups = []
        while j < len(s) and s[j] == "{":
            e = _group(s, j)
            groups.append(s[j + 1:e - 1])
            j = e
            if len(groups) > nargs_skip:
                break
        out += (groups[-1] if (keep and groups) else "")
        i = j


def norm_cell(c):
    c = re.sub(r"(?<!\\)%.*", "", c)
    for cmd in ("citep", "cite", "citet", "cmidrule", "label"):
        c = _unwrap(c, cmd, keep=False)
    c = _unwrap(c, "multirow", nargs_skip=2)
    c = _unwrap(c, "multicolumn", nargs_skip=2)
    for cmd in ("textsc", "textbf", "textit", "texttt", "emph", "makecell"):
        c = _unwrap(c, cmd)
    c = c.replace("\\methodname", "COVER-Probe").replace("\\benchmarkname", "COVER-DDI")
    for a, b in (("$-$", "-"), ("$+$", "+"), ("$\\pm$", "±"), ("$<$", "<"), ("{,}", ","), ("\\%", "%"), ("\\_", "_"),
                 ("\\,", "")):
        c = c.replace(a, b)
    for tok in ("\\hspace{1em}", "\\quad", "\\scriptsize", "\\toprule", "\\midrule", "\\bottomrule", "~", "$"):
        c = c.replace(tok, " ")
    c = re.sub(r"\\addlinespace\[[^\]]*\]", " ", c)
    c = c.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", c).strip()


def table_rows(label, src=None):
    s = src or TEX
    k = s.index("\\label{" + label + "}")
    b = max(s.rfind("\\begin{table}", 0, k), s.rfind("\\begin{table*}", 0, k))
    e = s.find("\\end{table", k)
    body = s[b:e]
    out = []
    for m in re.finditer(r"\\begin\{tabular\}(?:\{(?:[^{}]|\{[^{}]*\})*\})(.*?)\\end\{tabular\}", body, re.S):
        t = m.group(1)
        while "\\makecell" in t:
            i = t.index("\\makecell")
            j = i + len("\\makecell")
            if t[j] == "[":
                j = t.index("]", j) + 1
            g = _group(t, j)
            t = t[:i] + "{" + t[j + 1:g - 1].replace("\\\\", " ") + "}" + t[g:]
        HEAD.append(t[:t.find("\\midrule")])
        t = t[t.find("\\midrule"):]
        for row in t.split("\\\\"):
            cells = [norm_cell(x) for x in _split_amp(row)]
            if len(cells) >= 2 and any(re.search(r"\d", x) for x in cells[1:]):
                out.append(cells)
    return out


def _split_amp(row):
    cells, depth, cur = [], 0, ""
    for ch in row:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        if ch == "&" and depth == 0:
            cells.append(cur)
            cur = ""
        else:
            cur += ch
    cells.append(cur)
    return cells


def dec(x):
    if isinstance(x, Fr):
        return Decimal(x.numerator) / Decimal(x.denominator)
    if isinstance(x, float):
        return Decimal(repr(x))
    return Decimal(str(x))


def f3(x, n=3):
    if x is None or x == "":
        return "--"
    q = dec(x).quantize(Decimal(1).scaleb(-n), ROUND_HALF_UP)
    return ("-" + str(abs(q))) if dec(x) < 0 else str(q)


def s3(x, n=3):
    q = abs(dec(x)).quantize(Decimal(1).scaleb(-n), ROUND_HALF_UP)
    return ("-" if dec(x) < 0 else "+") + str(q)


def p1(x):
    return str((dec(x) * 100).quantize(Decimal("0.1"), ROUND_HALF_UP))


def I(n):
    return f"{int(n):,}"


def par(s, significant):
    return s if significant else f"({s})"


def sig(lo, hi):
    return lo not in ("", None) and (float(lo) > 0 or float(hi) < 0)


def ci(d, lo, hi):
    return f"{s3(d)} [{s3(lo)}, {s3(hi)}]"


class Cnt:
    __slots__ = ("tp", "fp", "fn", "tn", "up", "un")

    def __init__(self):
        self.tp = self.fp = self.fn = self.tn = self.up = self.un = 0

    def add(self, pred, gt):
        if gt == "YES":
            if pred == "YES":
                self.tp += 1
            elif pred == "NO":
                self.fn += 1
            else:
                self.up += 1
        else:
            if pred == "YES":
                self.fp += 1
            elif pred == "NO":
                self.tn += 1
            else:
                self.un += 1

    @staticmethod
    def of(tp, fp, fn, tn, up=0, un=0):
        c = Cnt()
        c.tp, c.fp, c.fn, c.tn, c.up, c.un = (int(x) for x in (tp, fp, fn, tn, up, un))
        return c

    n = property(lambda s: s.tp + s.fp + s.fn + s.tn + s.up + s.un)
    ans = property(lambda s: s.tp + s.fp + s.fn + s.tn)

    def fr(self, a, b):
        return Fr(a, b) if b else None

    P = property(lambda s: s.fr(s.tp, s.tp + s.fp))
    R = property(lambda s: s.fr(s.tp, s.tp + s.fn))
    F1 = property(lambda s: s.fr(2 * s.tp, 2 * s.tp + s.fp + s.fn))
    FPR = property(lambda s: s.fr(s.fp, s.fp + s.tn))
    SPEC = property(lambda s: s.fr(s.tn, s.fp + s.tn))
    COV = property(lambda s: s.fr(s.ans, s.n))
    ABST = property(lambda s: s.fr(s.up + s.un, s.n))
    RALL = property(lambda s: s.fr(s.tp, s.tp + s.fn + s.up))
    ABF1 = property(lambda s: s.fr(2 * s.tp, 2 * s.tp + s.fp + s.fn + s.up + s.un))
    ER = property(lambda s: s.fr(s.tp + s.tn - s.fp - s.fn, s.n))
    RISK = property(lambda s: s.fr(s.fp + s.fn, s.ans))

    @property
    def MCC(self):
        den = (self.tp + self.fp) * (self.tp + self.fn) * (self.tn + self.fp) * (self.tn + self.fn)
        if den == 0:
            return None
        return Decimal(self.tp * self.tn - self.fp * self.fn) / Decimal(den).sqrt()


def counts(evs, where=lambda e: True, labels="main"):
    c = Cnt()
    for e in evs:
        y = e.y(labels)
        if y is not None and where(e):
            c.add(e.pred, y)
    return c


def rd(name):
    with open(os.path.join(A, name + ".csv"), encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def lab(name):
    with open(os.path.join(FU, "labels", name), encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def compare(label, expected, got, drop_first=0):
    got = [r[drop_first:] for r in got]
    ok = 0
    bad = []
    if len(expected) != len(got):
        bad.append(f"row count: expected {len(expected)}, table has {len(got)}")
    for i, (ex, gt) in enumerate(zip(expected, got)):
        ex = [norm_cell(x) for x in ex]
        if ex != gt:
            for j in range(max(len(ex), len(gt))):
                a = ex[j] if j < len(ex) else "<none>"
                b = gt[j] if j < len(gt) else "<none>"
                if a != b:
                    bad.append(f"row {i + 1} ({gt[0] if gt else '?'}), cell {j + 1}: expected {a!r}, table {b!r}")
                else:
                    ok += 1
        else:
            ok += len(ex)
    REPORT.append((label, ok, bad))


def main():
    L = {r["pair_id"]: r for r in lab("labels_main.csv")}
    LX = {r["pair_id"]: r for r in lab("labels_ext.csv")}
    main_ev = V.load("main")
    by = collections.defaultdict(list)
    for e in main_ev:
        by[e.arm].append(e)

    ds_src = open(ARGS.dataset_table or os.path.join(os.path.dirname(os.path.abspath(ARGS.paper)), "tables", "dataset_scenario.tex"), encoding="utf-8").read()
    exp = []
    rule_x = "scenario_entity_rule"
    for reg in ("Pair-level", "Drug-level", "Partial", "Out-of-KG", None):
        m = [r for r in L.values() if r["include_main"] == "True" and (reg is None or r["scenario_record_rule"] == reg)]
        x = [r for r in LX.values() if r["include_main"] == "True" and (reg is None or r[rule_x] == reg)]
        row = ["All" if reg is None else reg]
        for g in (m, x):
            pos = sum(r["t1_main"] == "YES" for r in g)
            row += [I(len(g)), I(pos), I(len(g) - pos), p1(Fr(pos, len(g)))]
        exp.append(row)
    compare("tab:dataset_scenario", exp, table_rows("tab:dataset_scenario", ds_src))

    exp = []
    for c in ORDER:
        k = counts(by[c])
        pm = [counts(by[c], lambda e, m=m: e.model == m) for m in MODELS]
        f1s, cvs = [x.F1 for x in pm], [x.COV for x in pm]
        exp.append([NAME[c], f3(k.P), f3(k.R), f3(k.F1), f3(k.MCC), f3(k.RALL), f3(k.ABF1), f3(k.COV),
                    f"{f3(min(f1s))}--{f3(max(f1s))}", f"{f3(min(cvs))}--{f3(max(cvs))}"])
    got = table_rows("tab:main_results")
    got = [r[1:] if r[0] in ("Parametric", "Text retrieval", "Graph retrieval", "Coverage- aware", "") else r for r in got]
    compare("tab:main_results", exp, got)
    assert all(counts(by[c]).n == 4655 for c in ORDER)

    exp = []
    for c in ORDER:
        d = counts(by[c], lambda e: e.bench == "D")
        exp.append([NAME[c], f3(d.R), f3(d.ABST)] + [f3(counts(by[c], lambda e, s=s: e.bench == s).MCC) for s in "CBA"])
    compare("tab:scenario_mcc", exp, table_rows("tab:scenario_mcc"))

    st = {(r["stratum"], r["condition"]): r for r in rd("selection_strata")}
    exp = []
    for key, scen in (("all", "DCBA"), ("Pair-level", "D"), ("no direct record", "CBA"), ("Drug-level", "C"), ("Partial", "B"), ("Out-of-KG", "A")):
        p = counts(by["C4"], lambda e: e.bench in scen)
        q = counts(by["C1"], lambda e: e.bench in scen)
        ia = {(e.pair, e.model): e for e in by["C4"] if e.y("main") is not None and e.bench in scen}
        ib = {(e.pair, e.model): e for e in by["C1"] if e.y("main") is not None and e.bench in scen}
        sh = [k for k in ia if ia[k].pred != "UNKNOWN" and ib[k].pred != "UNKNOWN"]
        ea = Fr(sum(ia[k].pred != ia[k].y("main") for k in sh), len(sh))
        eb = Fr(sum(ib[k].pred != ib[k].y("main") for k in sh), len(sh))
        r = st[(key, "C1")]
        assert abs(dec(p.RISK - q.RISK) - dec(r["risk_diff_ref_minus_method"])) < Decimal("1e-12"), key
        assert abs(dec(ea - eb) - dec(r["diff_shared_ref_minus_method"])) < Decimal("1e-12"), key
        label = {"all": "All regimes", "no direct record": "No direct record"}.get(key, key)
        exp.append([label, f3(p.COV), f3(p.RISK), f3(q.RISK),
                    f"{s3(p.RISK - q.RISK)} [{s3(r['risk_diff_ci_low'])}, {s3(r['risk_diff_ci_high'])}]",
                    I(len(sh)), f"{s3(ea - eb)} [{s3(r['diff_shared_ci_low'])}, {s3(r['diff_shared_ci_high'])}]"])
    compare("tab:selection", exp, table_rows("tab:selection"))

    LV = ("MAJOR", "MODERATE", "MINOR")
    exp_t2, exp_cf = [], []
    for c in ORDER:
        gp = [e for e in by[c] if e.y("main") == "YES" and e.t2]
        assert len(gp) == 3200
        sc = [e for e in gp if e.pred == "YES" and e.sev_pred in LV]
        cor = sum(e.sev_pred == e.t2.upper() for e in sc)
        exp_t2.append([NAME[c], I(len(sc)), I(cor), f3(Fr(cor, len(sc))), f3(Fr(cor, 3200))])
        cf = collections.Counter((e.t2.upper(), e.sev_pred) for e in sc)
        exp_cf.append([NAME[c]] + [str(cf[(g, p)]) for g in LV for p in LV] + [I(3200 - len(sc))])
    compare("tab:t2", exp_t2, table_rows("tab:t2"))
    compare("tab:severity_confusion", exp_cf, table_rows("tab:severity_confusion"))

    exp = []
    for c in ORDER:
        d = counts(by[c], lambda e: e.bench == "D")
        row = [NAME[c], f3(d.R), f3(d.ABST)]
        for s in "CBA":
            k = counts(by[c], lambda e, s=s: e.bench == s)
            row += [f3(k.R), f3(k.SPEC), f3(k.ABST), f3(k.F1)]
        exp.append(row)
    HEAD.clear()
    compare("tab:scenario_fpfnr", exp, table_rows("tab:scenario_fpfnr"))
    ns = [counts(by["C1"], lambda e, s=s: e.bench == s).n for s in "DCBA"]
    h = norm_cell(HEAD[0]).replace(" ", "")
    okn = all(f"n={I(n)}" in h for n in ns)
    REPORT.append(("tab:scenario_fpfnr header n", 4 if okn else 0, [] if okn else [f"header n: expected {ns}, got {h}"]))

    smb = {(r["scenario"], r["condition"]): r for r in rd("scenario_mcc_bootstrap") if r["metric"] == "mcc"}
    exp = []
    for c in ORDER:
        row = [NAME[c]]
        for s in "CBA":
            v = f3(counts(by[c], lambda e, s=s: e.bench == s).MCC)
            if c != "C4":
                b = smb[(SC[s], c)]
                assert (b["significant"] == "True") == sig(b["ci_low"], b["ci_high"]), (c, s)
                v = par(v, b["significant"] == "True")
            row.append(v)
        exp.append(row)
    compare("tab:rev_scenario_mcc", exp, table_rows("tab:rev_scenario_mcc"))

    exp = [["Full-regime always-YES F1"]]
    for s in "CBA":
        ps = [r for r in L.values() if r["include_main"] == "True" and r["scenario_record_rule"] == SC[s]]
        p = Fr(sum(r["t1_main"] == "YES" for r in ps), len(ps))
        exp[0].append(f3(2 * p / (1 + p)))
    for c in ORDER:
        row = [NAME[c]]
        for s in "CBA":
            k = counts(by[c], lambda e, s=s: e.bench == s)
            pos, neg = k.tp + k.fn, k.fp + k.tn
            row.append(s3(k.F1 - Fr(2 * pos, 2 * pos + neg)))
        exp.append(row)
    compare("tab:app_baselines", exp, table_rows("tab:app_baselines"))

    bal = {(r["scope"], r["condition"]): r for r in rd("balanced_subsample") if r["dataset"] == "main"}
    scopes = ("Drug-level", "Partial", "Out-of-KG", "no direct record (balanced within each regime)")
    exp = []
    for c in ORDER:
        exp.append([NAME[c]] + [f3(bal[(s, c)]["mcc_mean"]) for s in scopes])
        exp.append(["range"] + [f"{f3(bal[(s, c)]['mcc_p2.5'])}--{f3(bal[(s, c)]['mcc_p97.5'])}" for s in scopes])
    compare("tab:app_balanced", exp, table_rows("tab:app_balanced"))

    co = {r["policy"]: r for r in rd("coverage_only_vs_methods")}
    csvname = {c: NAME[c].replace("COVER-Probe", "KG-Verifier") for c in ORDER}
    exp = []
    for label, pol in (("Coverage-only rule", "coverage-only rule (fitted on the other half)"), ("Always YES", "always YES")):
        r = co[pol]
        k = Cnt.of(r["TP"], r["FP"], r["FN"], r["TN"], r["UNKp"], r["UNKn"])
        exp.append([label, f3(k.COV), f3(k.F1), f3(k.MCC) if pol != "always YES" else "--", f3(k.ABF1)])
    for c in ORDER:
        r = co[csvname[c]]
        k = Cnt.of(r["TP"], r["FP"], r["FN"], r["TN"], r["UNKp"], r["UNKn"])
        exp.append([NAME[c], f3(k.COV), f3(k.F1), f3(k.MCC), f3(k.ABF1)])
        assert k.n == 466 * 5
    compare("tab:rev_heldout", exp, table_rows("tab:rev_heldout"))

    ex = json.load(open(os.path.join(A, "extra_stats.json"), encoding="utf-8"))
    dis = {(r["method"], r["scope"], r["corpus"]): r for r in rd("e17_discrimination")}
    full = "full 724,360-record"

    def rec(m, scope):
        if (m, scope, "300-record") not in dis:
            return "-"
        a, b = dis[(m, scope, "300-record")], dis[(m, scope, full)]
        ka = Cnt.of(a["TP"], a["FP"], a["FN"], a["TN"], a["UNKp"], a["UNKn"])
        kb = Cnt.of(b["TP"], b["FP"], b["FN"], b["TN"], b["UNKp"], b["UNKn"])
        return f"{f3(ka.R)} / {f3(kb.R)}"
    exp = []
    for s, reg in (("D", "Pair-level"), ("C", "Drug-level"), ("B", "Partial"), ("A", "Out-of-KG"), ("ALL", "all")):
        n = ex[f"scored.rq.old.{s}.n"]
        label = f"{reg} ({n})" if s != "ALL" else f"All ({n})"
        hyb = "-" if s == "D" else (rec("KG+RAG Hybrid", "non-Pair-level") if s == "ALL" else rec("KG+RAG Hybrid", reg))
        exp.append([label] + [f"{ex[f'scored.rq.old.{s}.{k}']} / {ex[f'scored.rq.full.{s}.{k}']}" for k in ("own", "any", "zero")] +
                   [rec("TF-IDF RAG", reg), rec("RAG+CoT", reg), hyb])
    compare("tab:rev_retrieval", exp, table_rows("tab:rev_retrieval"))
    for s, reg in (("D", "Pair-level"), ("C", "Drug-level"), ("B", "Partial"), ("A", "Out-of-KG")):
        assert ex[f"scored.rq.old.{s}.n"] == sum(1 for r in L.values() if r["include_main"] == "True" and r["scenario_record_rule"] == reg)

    bt = {(r["method"], r["scope"], r["metric"]): r for r in rd("e17_bootstrap")}
    exp = []
    for m in ("TF-IDF RAG", "RAG+CoT", "KG+RAG Hybrid"):
        for sc_, label in (("Pair-level", "Pair-level"), ("Drug-level", "Drug-level"), ("Partial", "Partial"), ("Out-of-KG", "Out-of-KG"),
                           ("non-Pair-level", "Three non-Pair-level regimes"), ("all", "All regimes")):
            if (m, sc_, "300-record") not in dis:
                continue
            a, b = dis[(m, sc_, "300-record")], dis[(m, sc_, full)]
            ka = Cnt.of(a["TP"], a["FP"], a["FN"], a["TN"], a["UNKp"], a["UNKn"])
            kb = Cnt.of(b["TP"], b["FP"], b["FN"], b["TN"], b["UNKp"], b["UNKn"])
            cells = [label]
            for metric, va, vb in (("ans_recall", ka.R, kb.R), ("ans_fpr", ka.FPR, kb.FPR), ("mcc", ka.MCC, kb.MCC), ("abstention_rate", ka.ABST, kb.ABST)):
                if va is None:
                    cells.append("--")
                    continue
                bb = bt.get((m, sc_, metric))
                new = f3(vb)
                if bb is not None:
                    assert (bb["significant"] == "True") == sig(bb["ci_low"], bb["ci_high"])
                    if bb["significant"] == "False":
                        new = f"({new})"
                cells.append(f"{f3(va)} / {new}")
            exp.append(cells)
    compare("tab:rev_fullrag", exp, table_rows("tab:rev_fullrag"))

    cev = V.load("C_ddi_specific")
    cby = collections.defaultdict(list)
    for e in cev:
        cby[e.arm].append(e)
    cd = {(r["scope"], r["model"], r["comparison"]): r for r in rd("batchC_ddispecific_deltas") if r["scenario"] == "ALL"}
    arms = (("C4-SoftControl", "COVER-Probe (control)"), ("C1-Control", "LLM-only (control)"), ("DDI-GPT", "DDI-GPT (adapted)"),
            ("CBR-DDI", "CBR-DDI (adapted)"), ("TextDDI", "TextDDI (adapted)"))

    def crow(arm, label, mod=None):
        k = counts(cby[arm], (lambda e: True) if mod is None else (lambda e: e.model == mod))
        if arm == "C4-SoftControl":
            df = "--"
        else:
            x = cd[("pooled" if mod is None else "per-model", "ALL" if mod is None else mod, arm)]
            assert (x["sig_ans_f1"] == "True") == sig(x["lo_ans_f1"], x["hi_ans_f1"])
            ref = counts(cby["C4-SoftControl"], (lambda e: True) if mod is None else (lambda e: e.model == mod))
            assert abs(dec(k.F1 - ref.F1) - dec(x["delta_ans_f1"])) < Decimal("1e-12"), (arm, mod)
            df = par(s3(k.F1 - ref.F1), x["sig_ans_f1"] == "True")
        return [label, f3(k.ABST), f3(k.P), f3(k.R), f3(k.F1), f3(k.FPR), f3(k.ABF1), f3(k.MCC), df]
    compare("tab:batchC_pooled", [crow(a, l) for a, l in arms], table_rows("tab:batchC_pooled"))
    compare("tab:app_batchC", [crow(a, l, m) for m in MODELS for a, l in arms], table_rows("tab:app_batchC"))

    exp = []
    for c in ORDER:
        if c == "C4":
            continue
        row = [NAME[c]]
        for key, scen in (("all", "DCBA"), ("no direct record", "CBA")):
            k = counts(by[c], lambda e: e.bench in scen)
            ia = {(e.pair, e.model): e for e in by["C4"] if e.y("main") is not None and e.bench in scen}
            ib = {(e.pair, e.model): e for e in by[c] if e.y("main") is not None and e.bench in scen}
            sh = [x for x in ia if ia[x].pred != "UNKNOWN" and ib[x].pred != "UNKNOWN"]
            d = Fr(sum(ia[x].pred != ia[x].y("main") for x in sh) - sum(ib[x].pred != ib[x].y("main") for x in sh), len(sh))
            r = st[(key, c)]
            assert abs(dec(d) - dec(r["diff_shared_ref_minus_method"])) < Decimal("1e-12"), (c, key)
            band = (f"{f3(r['random_abstention_to_ref_coverage_mean'])} [{f3(r['random_abstention_lo'])}, {f3(r['random_abstention_hi'])}]"
                    if r["random_abstention_lo"] else "--")
            row += [f3(k.COV), I(len(sh)), par(s3(d), sig(r["diff_shared_ci_low"], r["diff_shared_ci_high"])), band]
        exp.append(row)
    compare("tab:rev_matched", exp, table_rows("tab:rev_matched"))

    rp = {(r["method"], r["policy"]): r for r in rd("refusal_policies_plain")}
    mc = {r["condition"]: r for r in rd("matched_coverage")}
    ct = {r["policy"]: r for r in rd("confidence_threshold_control")}
    tot = counts(by["C4"]).n

    def policy(c, scen):
        k = counts(by[c], lambda e: e.bench in scen)
        return Fr(k.ans, tot), k.RISK
    pc, pr = counts(by["C4"]).COV, counts(by["C4"]).RISK
    exp = [["COVER-Probe, coverage-aware routing", f3(pc), f3(pr)],
           ["LLM-only, abstaining at random to that coverage", f3(pc),
            f"{f3(mc['C1']['random_abstention_mean'])} [{f3(mc['C1']['random_abstention_lo'])}, {f3(mc['C1']['random_abstention_hi'])}]"]]
    pols = (("C1", "D", "LLM-only", "answer Pair-level only", "LLM-only, answering Pair-level pairs only"),
            ("C1", "DC", "LLM-only", "answer Pair-level + Drug-level", "LLM-only, answering Pair-level and Drug-level pairs only"),
            ("C2", "DC", "Self-verify", "answer Pair-level + Drug-level", "Self-verify, answering Pair-level and Drug-level pairs only"))
    for c, scen, meth, pol, label in pols:
        cv, rk = policy(c, scen)
        assert abs(dec(pr - rk) - dec(rp[(meth, pol)]["diff_kgv_minus_policy"])) < Decimal("1e-12")
        exp.append([label, f3(cv), f3(rk)])
    for (c, scen, meth, pol, _), label in zip(pols, ("COVER-Probe minus LLM-only answering Pair-level pairs only",
                                                     "COVER-Probe minus LLM-only answering Pair-level and Drug-level pairs",
                                                     "COVER-Probe minus Self-verify answering Pair-level and Drug-level pairs")):
        r = rp[(meth, pol)]
        exp.append([f"Difference, {label}", "", par(ci(r["diff_kgv_minus_policy"], r["ci_low"], r["ci_high"]), sig(r["ci_low"], r["ci_high"]))])
    kb, eo = ct["KG-Verifier (batch B control)"], ct["Evidence-only, every answer"]
    th = ct["Evidence-only thresholded on stated CONFIDENCE at KG-Verifier's coverage"]
    df = ct["difference: KG-Verifier minus thresholded Evidence-only"]
    exp += [["COVER-Probe, coverage-aware routing", f3(kb["coverage"]), f"{f3(kb['risk'])} [{f3(kb['ci_low'])}, {f3(kb['ci_high'])}]"],
            ["Evidence-only, every answer", f3(eo["coverage"]), f3(eo["risk"])],
            ["Evidence-only, highest stated CONFIDENCE first", f3(th["coverage"]), f"{f3(th['risk'])} [{f3(th['ci_low'])}, {f3(th['ci_high'])}]"],
            ["Difference, COVER-Probe minus threshold", "", par(ci(df["risk"], df["ci_low"], df["ci_high"]), df["significant"] == "yes")]]
    bev = V.load("B_evidence_only")
    kbc = counts([e for e in bev if e.arm == "C4-SoftControl"])
    keo = counts([e for e in bev if e.arm == "C12-EvidenceOnly"])
    assert f3(kbc.COV) == f3(kb["coverage"]) and f3(kbc.RISK) == f3(kb["risk"]) and f3(keo.COV) == f3(eo["coverage"]) and f3(keo.RISK) == f3(eo["risk"])
    compare("tab:rev_refusal", exp, table_rows("tab:rev_refusal"))

    exp = []
    for scope, scen in (("All regimes", "DCBA"), ("Pair-level", "D"), ("Drug-level", "C"), ("Partial", "B"), ("Out-of-KG", "A"), ("No direct record", "CBA")):
        for j, c in enumerate(("C6", "C4")):
            k = counts(by[c], lambda e: e.bench in scen)
            row = ([scope] if j == 0 else [""]) + [NAME[c], f3(k.COV), f3(k.P), f3(k.R), f3(k.FPR), f3(k.MCC)]
            exp.append(row)
    got = table_rows("tab:app_merged")
    compare("tab:app_merged", exp, got)

    pc_ = {(e.pair, e.model): e for e in bev if e.arm == "C4-SoftControl" and e.y("main") is not None}
    eo_ = {(e.pair, e.model): e for e in bev if e.arm == "C12-EvidenceOnly" and e.y("main") is not None}
    groups = [("All", lambda e: True)] + [(MNAME[m], lambda e, m=m: e.model == m) for m in MODELS] + \
             [(SC[s], lambda e, s=s: e.bench == s) for s in "ABCD"]
    exp = []
    for label, f in groups:
        cat = collections.Counter()
        for k_, e in pc_.items():
            if not f(e):
                continue
            o = eo_[k_]
            y = e.y("main")
            if e.pred != "UNKNOWN":
                cat["A" if e.pred == y else "C"] += 1
            elif o.pred == "UNKNOWN":
                cat["U"] += 1
            else:
                cat["B" if o.pred == y else "D"] += 1
        n = sum(cat.values())
        exp.append([label, I(n), I(cat["A"]), I(cat["B"]), I(cat["C"]), I(cat["D"]), I(cat["U"]),
                    f"{f3(Fr(cat['D'], cat['B'] + cat['D']))} / {f3(Fr(cat['D'], cat['C'] + cat['D']))}"])
    compare("tab:app_abstention_quality", exp, table_rows("tab:app_abstention_quality"))

    exp = []
    for batch, ctrl, arms_, dname in (("DL-P_prompt", "DL-Base", (("DL-UA", "+ uncertainty instruction"), ("DL-UA-Struct", "+ uncertainty, structured")), "dlprompt_deltas"),
                                      ("DL-E_evidence", "DL-Base", (("DL-2HOP", "+ shared interaction partners"), ("DL-ANALOG", "+ analogous documented pairs")), "E8_dlevidence_deltas")):
        ev = V.load(batch)
        dd = {r["comparison"]: r for r in rd(dname) if r["scope"] == "pooled"}
        k = counts([e for e in ev if e.arm == ctrl])
        assert k.n == 1325
        exp.append(["Drug-level prompt (used)", f3(k.ABST), f3(k.P), f3(k.R), f3(k.F1), f3(k.FPR), f3(k.ABF1), f3(k.MCC), "--"])
        for a, lbl in arms_:
            ka = counts([e for e in ev if e.arm == a])
            x = dd[a]
            assert abs(dec(ka.MCC - k.MCC) - dec(x["delta_mcc"])) < Decimal("1e-9"), a
            assert (x["sig_mcc"] == "True") == sig(x["lo_mcc"], x["hi_mcc"])
            exp.append([lbl, f3(ka.ABST), f3(ka.P), f3(ka.R), f3(ka.F1), f3(ka.FPR), f3(ka.ABF1), f3(ka.MCC),
                        par(s3(ka.MCC - k.MCC), x["sig_mcc"] == "True")])
    compare("tab:app_dlvariants", exp, table_rows("tab:app_dlvariants"))

    ff = {(r["factor"], r["scenario"]): r for r in rd("five_factor")}
    rows_ = [("- coverage text (E1)", "coverage text"), ("- KG_NOTE (D1)", "KG_NOTE"), ("- dictated CONFIDENCE (A2)", "confidence forcing"),
             ("Evidence layout only (E2)", "evidence layout"), ("Output lines merged (D3)", "output schema"),
             ("- coverage disclosure (A1)", "coverage text + KG_NOTE"), ("Merged-label evidence block (D4)", "evidence format"),
             ("- knowledge-base-only instruction (E3)", "KB-only system sentence")]
    exp = []
    for metric in ("abstention", "mcc"):
        for label, f in rows_:
            cells = [label]
            for s in ("ALL", "Pair-level", "Drug-level", "Partial", "Out-of-KG"):
                r = ff.get((f, s))
                if r is None or r[f"d_{metric}"] == "" or (f, s) in {("KG_NOTE", "Pair-level"), ("evidence format", "Pair-level"),
                                                                    ("evidence layout", "Pair-level"), ("evidence layout", "Out-of-KG"),
                                                                    ("KB-only system sentence", "Partial"), ("KB-only system sentence", "Out-of-KG")}:
                    cells.append("-")
                    continue
                assert (r[f"sig_{metric}"] == "yes") == sig(r[f"lo_{metric}"], r[f"hi_{metric}"]), (f, s, metric)
                assert abs(dec(r[f"arm_{metric}"]) - dec(r[f"control_{metric}"]) - dec(r[f"d_{metric}"])) < Decimal("1e-9"), (f, s, metric)
                cells.append(par(s3(r[f"d_{metric}"]), r[f"sig_{metric}"] == "yes"))
            exp.append(cells)
    compare("tab:rev_factors", exp, table_rows("tab:rev_factors"))

    Ad = {(r["scope"], r["model"], r["scenario"], r["comparison"]): r for r in rd("batchA_threearm_deltas")}
    Bd = {(r["scope"], r["model"], r["scenario"], r["comparison"]): r for r in rd("batchB_disclosure_deltas")}
    exp = []
    for label, k in [("All", ("pooled", "ALL", "ALL"))] + [(MNAME[m], ("per-model", m, "ALL")) for m in MODELS] + \
                    [(SC[s], ("per-scenario", "ALL", s)) for s in "DCBA"]:
        cells = [label]
        for src, arm in ((Ad, "A1-NoDisclosure"), (Ad, "A2-FreeConfidence"), (Bd, "C12-EvidenceOnly")):
            r = src.get(k + (arm,))
            if r is None:
                cells.append("--")
            else:
                assert (r["sig_ans_f1"] == "True") == sig(r["lo_ans_f1"], r["hi_ans_f1"])
                cells.append(par(s3(r["delta_ans_f1"]), r["sig_ans_f1"] == "True"))
        exp.append(cells)
    compare("tab:app_batch_effects", exp, table_rows("tab:app_batch_effects"))
    aev = V.load("A_threearm")
    ka0, ka1 = counts([e for e in aev if e.arm == "A0-Full"]), counts([e for e in aev if e.arm == "A1-NoDisclosure"])
    assert abs(dec(ka1.F1 - ka0.F1) - dec(Ad[("pooled", "ALL", "ALL", "A1-NoDisclosure")]["delta_ans_f1"])) < Decimal("1e-12")
    assert abs(dec(keo.F1 - kbc.F1) - dec(Bd[("pooled", "ALL", "ALL", "C12-EvidenceOnly")]["delta_ans_f1"])) < Decimal("1e-12")

    wev = V.load("E12_wording")
    wby = collections.defaultdict(list)
    for e in wev:
        wby[e.arm].append(e)
    exp = []
    for label, f in [("All", lambda e: True)] + [(MNAME[m], lambda e, m=m: e.model == m) for m in MODELS] + \
                    [(SC[s], lambda e, s=s: e.bench == s) for s in "DCBA"]:
        ks = [counts(wby[a], f) for a in ("V0-Original", "V1-Paraphrase", "V2-Paraphrase")]
        cells = [label]
        for g in (lambda k: k.F1, lambda k: k.R, lambda k: k.P, lambda k: k.MCC, lambda k: k.ABF1, lambda k: k.ABST):
            vs = [g(k) for k in ks]
            cells.append("--" if any(v is None for v in vs) else f3(dec(max(vs, key=dec)) - dec(min(vs, key=dec))))
        exp.append(cells)
    compare("tab:app_wording", exp, table_rows("tab:app_wording"))

    def absval(x):
        q = dec(x).quantize(Decimal("0.001"), ROUND_HALF_UP)
        s = str(abs(q)).lstrip("0") if abs(q) < 1 else str(abs(q))
        return ("-" + s) if q < 0 else s

    def delta(x):
        q = dec(x).quantize(Decimal("0.001"), ROUND_HALF_UP)
        if q == 0:
            return "±.000"
        s = str(abs(q)).lstrip("0") if abs(q) < 1 else str(abs(q))
        return ("-" + s) if q < 0 else ("+" + s)
    exp = []
    for block in (("COV", "P", "R", "F1"), ("ER", "ABF1", "MCC", "RALL")):
        for c in ORDER:
            ks = {m: counts(by[c], lambda e, m=m: e.model == m) for m in MODELS}
            cells = [NAME[c]] + [absval(getattr(ks["GPT-4o"], k)) for k in block]
            for m in MODELS[1:]:
                cells += [delta(dec(getattr(ks[m], k)) - dec(getattr(ks["GPT-4o"], k))) for k in block]
            exp.append(cells)
    compare("tab:per_model_results", exp, table_rows("tab:per_model_results"))

    exp = []
    for batch, dname, mods in (("E16_snapshots", "E16_snapshots", (("GPT-4o", "GPT-4o"), ("GPT-4o-Azure", "GPT-4o (2024-11-20)"))),
                               ("E13_frontier", "E13_frontier", (("Grok-4.6", "Grok-4.6"), ("MiniMax-M3", "MiniMax-M3"), ("Qwen3.8-Flash", "Qwen3.8-Flash")))):
        ev = [e for e in V.load(batch) if e.y("main") is not None]
        d1 = {r["model"]: r for r in rd(f"{dname}_deltas") if r["scope"] == "per-model"}
        d2 = {r["model"]: r for r in rd(f"{dname}_consistent_deltas") if r["scope"] == "per-model"}
        for mod, label in mods:
            for j, (arm, cl) in enumerate((("C1", "LLM-only"), ("C4-soft", "COVER-Probe"))):
                k = counts([e for e in ev if e.model == mod and e.arm == arm])
                assert k.n == 931
                if arm == "C1":
                    a = b = "-"
                else:
                    k0 = counts([e for e in ev if e.model == mod and e.arm == "C1"])
                    kc = counts([e for e in ev if e.model == mod and e.arm == "C4-soft" and e.rule_consistent])
                    kc0 = counts([e for e in ev if e.model == mod and e.arm == "C1" and e.rule_consistent])
                    x, y = d1[mod], d2[mod]
                    assert abs(dec(k.F1 - k0.F1) - dec(x["delta_ans_f1"])) < Decimal("1e-12") and abs(dec(kc.F1 - kc0.F1) - dec(y["delta_ans_f1"])) < Decimal("1e-12")
                    a = par(f"{s3(k.F1 - k0.F1)} [{s3(x['lo_ans_f1'])}, {s3(x['hi_ans_f1'])}]", sig(x["lo_ans_f1"], x["hi_ans_f1"]))
                    b = par(f"{s3(kc.F1 - kc0.F1)} [{s3(y['lo_ans_f1'])}, {s3(y['hi_ans_f1'])}]", sig(y["lo_ans_f1"], y["hi_ans_f1"]))
                exp.append(([label] if j == 0 else [""]) + [cl, f3(k.ABST), f3(k.P), f3(k.R), f3(k.F1), f3(k.FPR), f3(k.ABF1), f3(k.MCC), a, b])
    compare("tab:app_model_robustness", exp, table_rows("tab:app_model_robustness"))

    xev = [e for e in V.load("Ext") if e.y("main") is not None]
    xd = {(r["scope"], r["model"], r["scenario"]): r for r in rd("ext_deltas") if r["comparison"] == "C4-soft"}

    def xrow(label, pairs, f, key, has_pos=True, has_neg=True):
        k1 = counts([e for e in xev if e.arm == "C1" and f(e)])
        k4 = counts([e for e in xev if e.arm == "C4-soft" and f(e)])
        r = xd[key]
        cells = [label, pairs]
        if has_pos:
            assert abs(dec(k4.F1 - k1.F1) - dec(r["delta_ans_f1"])) < Decimal("1e-12"), key
            cells += [par(f"{s3(k4.F1 - k1.F1)} [{s3(r['lo_ans_f1'])}, {s3(r['hi_ans_f1'])}]", sig(r["lo_ans_f1"], r["hi_ans_f1"])),
                      par(s3(k4.R - k1.R), sig(r["lo_ans_recall"], r["hi_ans_recall"]))]
        else:
            cells += ["-", "-"]
        cells.append(par(s3(k4.FPR - k1.FPR), sig(r["lo_ans_fpr"], r["hi_ans_fpr"])) if has_neg else "-")
        cells.append(par(s3(k4.ABST - k1.ABST), sig(r["lo_abstention_rate"], r["hi_abstention_rate"])))
        return cells
    sx = [r for r in LX.values() if r["include_main"] == "True"]
    exp = [xrow("All scored pairs", I(len(sx)), lambda e: True, ("pooled", "ALL", "ALL"))]
    exp += [xrow(MNAME[m], I(len(sx)), lambda e, m=m: e.model == m, ("per-model", m, "ALL")) for m in MODELS]
    for s in "DCBA":
        n = sum(1 for r in sx if r["scenario_entity_rule"] == SC[s])
        exp.append(xrow(SC[s], I(n), lambda e, s=s: e.bench == s, ("per-scenario", "ALL", s), has_neg=(s != "D")))
    atc = collections.Counter(r["source_atc"] for r in sx if r["t1_main"] == "YES")
    pair_atc = {p: r["source_atc"] for p, r in LX.items()}
    for a in sorted(atc):
        exp.append(xrow(f"ATC {a}", I(atc[a]), lambda e, a=a: LX[e.pair]["t1_main"] == "YES" and pair_atc[e.pair] == a, ("per-atc", "ALL", a), has_neg=False))
    exp.append(xrow("Presumed negatives (mixed classes)", I(sum(r["t1_main"] == "NO" for r in sx)), lambda e: LX[e.pair]["t1_main"] == "NO",
                    ("per-atc", "ALL", "MIXED"), has_pos=False))
    compare("tab:app_ext", exp, table_rows("tab:app_ext"))

    names = {(r["drug_a"].lower(), r["drug_b"].lower()): p for p, r in L.items()}
    exp = []
    tot = collections.Counter()
    for a_, b_ in (("Digoxin Immune Fab (Ovine)", "Amiodarone"), ("Physostigmine", "Bupropion"), ("Deferasirox", "Lutetium Lu 177 dotatate"),
                   ("Ioxilan", "Moxetumomab Pasudotox"), ("Pomalidomide", "Conestat alfa")):
        p = names.get((a_.lower(), b_.lower())) or names.get((b_.lower(), a_.lower()))
        grade = L[p]["t2_grade"]
        cells = [f"{a_} + {b_}", grade]
        for c in ("C4", "C1"):
            n = collections.Counter(e.pred for e in by[c] if e.pair == p)
            cells += [str(n["YES"]), str(n["NO"]), str(n["UNKNOWN"])]
            tot.update({(c, k): v for k, v in n.items()})
        exp.append(cells)
    exp.append(["Total", ""] + [str(tot[(c, k)]) for c in ("C4", "C1") for k in ("YES", "NO", "UNKNOWN")])
    compare("tab:app_druglevel_cases", exp, table_rows("tab:app_druglevel_cases"))

    lines = []
    tot_ok = tot_bad = 0
    for label, ok, bad in REPORT:
        tot_ok += ok
        tot_bad += len(bad)
        lines.append(f"{'OK  ' if not bad else 'DIFF'} {label}: {ok} cells match" + ("" if not bad else f", {len(bad)} differ"))
        lines += ["      " + b for b in bad]
    lines.append(f"TOTAL: {tot_ok} cells match, {tot_bad} differences, {len(REPORT)} tables")
    open(ARGS.report, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
