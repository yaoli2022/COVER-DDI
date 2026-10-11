from __future__ import annotations

import collections
import csv
import hashlib
import json
import math
import os
import sys
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FU = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import step0_freeze as F

MODELS = F.MODELS
BATCH = {name: (fmt, files, tuple(models)) for name, fmt, files, models in F.BATCHES}
LETTER = {"Pair-level": "D", "Drug-level": "C", "Partial": "B", "Out-of-KG": "A"}
SCEN_NAME = {v: k for k, v in LETTER.items()}
LV = ("MAJOR", "MODERATE", "MINOR")
YN = ("YES", "NO")
MANIFEST_MD5 = {"labels_main.csv": "ecd007e8e47d5bbe1c395bc9d85a26ec", "labels_ext.csv": "d48938eb04db30c283500a61f6df530c"}
RAW_PRED = collections.Counter()


def _md5(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sev_norm(s):
    s = str(s or "").upper()
    return "MAJOR" if s == "CONTRAINDICATED" else s


_LAB = None


def labels():
    global _LAB
    if _LAB is not None:
        return _LAB
    for f, h in MANIFEST_MD5.items():
        assert _md5(os.path.join(FU, "labels", f)) == h, f"{f} is not the frozen manifest"
    mism = json.load(open(os.path.join(FU, "freeze", "routing_mismatch_pairs.json")))
    moved = set(mism["E13_frontier"])
    assert moved == set(mism["E16_snapshots"]) and len(moved) == 42
    lab = {}
    for f, ds in (("labels_main.csv", "main"), ("labels_ext.csv", "ext")):
        for r in csv.DictReader(open(os.path.join(FU, "labels", f), encoding="utf-8")):
            rec, ent = LETTER[r["scenario_record_rule"]], LETTER[r["scenario_entity_rule"]]
            incl = {"True": True, "False": False}[r["include_main"]]
            y = r["t1_main"] or None
            assert (y in YN) == incl and r["original_label"] in YN and r["pair_id"] not in lab, r["pair_id"]
            lab[r["pair_id"]] = {"dataset": ds, "y_orig": r["original_label"], "y_main": y, "incl": incl,
                                 "t2": r["t2_grade"].upper() or None, "record": rec, "entity": ent,
                                 "bench": rec if ds == "main" else ent,
                                 "rule_consistent": (r["pair_id"] not in moved) if ds == "main" else rec == ent,
                                 "reason": r["reason_main"]}
    main = [v for v in lab.values() if v["dataset"] == "main"]
    ext = [v for v in lab.values() if v["dataset"] == "ext"]
    assert {k for k, v in lab.items() if v["dataset"] == "main" and v["record"] != v["entity"]} == moved
    assert all(lab[k]["incl"] for k in moved)
    cnt = lambda rows, y: sum(1 for v in rows if v["incl"] and v["y_main"] == y)
    assert all(v["incl"] for v in lab.values())
    assert (len(main), cnt(main, "YES"), cnt(main, "NO")) == (931, 644, 287)
    assert (len(ext), cnt(ext, "YES"), cnt(ext, "NO")) == (1959, 1301, 658)
    assert sum(1 for v in main if v["rule_consistent"] and v["incl"]) == 889
    _LAB = lab
    return lab


class Ev:
    __slots__ = ("batch", "arm", "model", "pair", "dataset", "pred", "sev_pred", "sev_gt", "y_orig", "y_main", "incl",
                 "t2", "bench", "run", "record", "entity", "rule_consistent", "block")

    def y(self, labels):
        if labels == "main":
            return self.y_main if self.incl else None
        raise ValueError(labels)

    def sev(self, labels):
        if self.y(labels) != "YES":
            return None
        return self.t2


def _ev(batch, arm, model, row, block, keep_block):
    L = labels()
    pid = row["case_id"]
    if pid not in L:
        return None
    lab = L[pid]
    p = block.get("parsed") or {}
    raw = p.get("interaction_exists", "UNKNOWN")
    RAW_PRED[(batch, raw)] += 1
    gt = row["ground_truth"]
    build = row.get("kg_scenario_at_build") or row.get("kg_scenario")
    run = row.get("kg_scenario_at_run") or row.get("kg_scenario")
    assert gt["interaction"] == lab["y_orig"], (batch, arm, model, pid, "label")
    assert build == lab["bench"], (batch, arm, model, pid, "benchmark scenario")
    assert run == (lab["entity"] if batch in ("E13_frontier", "E16_snapshots", "Ext") else lab["bench"]), (batch, pid, "run scenario")
    sg = sev_norm(gt.get("severity"))
    if gt["interaction"] == "YES":
        assert sg in LV, (batch, pid, "severity")
        if lab["reason"] == "BENCHMARK_POSITIVE":
            assert sg == lab["t2"], (batch, pid, "T2 of a benchmark positive")
    e = Ev()
    e.batch, e.arm, e.model, e.pair, e.dataset = batch, str(arm), model, pid, lab["dataset"]
    e.pred = raw if raw in YN else "UNKNOWN"
    e.sev_pred = sev_norm(p.get("severity"))
    e.sev_gt = sg if gt["interaction"] == "YES" else None
    e.y_orig, e.y_main, e.incl, e.t2 = lab["y_orig"], lab["y_main"], lab["incl"], lab["t2"]
    e.bench, e.run, e.record, e.entity, e.rule_consistent = lab["bench"], run, lab["record"], lab["entity"], lab["rule_consistent"]
    e.block = block if keep_block else None
    return e


_SETS = None


def _case_sets():
    global _SETS
    if _SETS is None:
        _SETS = json.load(open(os.path.join(FU, "freeze", "batch_case_sets.json")))
    return _SETS


def load(batch, keep_block=False):
    fmt, files, models = BATCH[batch]
    out = []
    for p in files:
        d = json.load(open(p))
        rs = d["results"] if isinstance(d, dict) else d
        if fmt == "flat":
            for r in rs:
                if r.get("model") in models:
                    out.append(_ev(batch, r.get("condition"), r["model"], r, r, keep_block))
        else:
            m = os.path.basename(p).rsplit("_", 1)[1][:-5]
            assert m in models
            for r in rs:
                for k, b in r.items():
                    if isinstance(b, dict) and ("raw_response" in b or "parsed" in b):
                        out.append(_ev(batch, k, m, r, b, keep_block))
    out = [e for e in out if e is not None]
    _check_structure(batch, out)
    return out


def _check_structure(batch, evs):
    sets, L = _case_sets()[batch], labels()
    got = collections.defaultdict(list)
    for e in evs:
        got[(e.arm, e.model)].append(e.pair)
    assert set(got) == {(a, m) for a, d in sets.items() for m in d}, (batch, "arms x models differ from the freeze")
    ds = {e.dataset for e in evs}
    assert len(ds) == 1, (batch, ds)
    ds = ds.pop()
    for (a, m), ids in got.items():
        assert len(ids) == len(set(ids)), (batch, a, m, "duplicate pair")
        assert sorted(ids) == sets[a][m], (batch, a, m, "pair set differs from the freeze")
        scen = {L[p]["bench"] for p in ids}
        whole = sorted(p for p, v in L.items() if v["dataset"] == ds and v["bench"] in scen)
        assert sorted(ids) == whole, (batch, a, m, "arm does not cover whole benchmark scenarios")


def index(evs):
    out = {}
    for e in evs:
        k = (e.pair, e.model)
        assert k not in out
        out[k] = e
    return out


def by_arm(evs):
    out = collections.defaultdict(list)
    for e in evs:
        out[e.arm].append(e)
    return out


class Cells:

    def __init__(self):
        self.tp = self.fp = self.fn = self.tn = self.up = self.un = 0

    def add(self, pred, gt):
        if pred == "YES":
            if gt == "YES": self.tp += 1
            else: self.fp += 1
        elif pred == "NO":
            if gt == "YES": self.fn += 1
            else: self.tn += 1
        else:
            if gt == "YES": self.up += 1
            else: self.un += 1
        return self

    def counts(self): return (self.tp, self.fp, self.fn, self.tn, self.up, self.un)
    @property
    def n(self): return self.tp + self.fp + self.fn + self.tn + self.up + self.un
    @property
    def ans(self): return self.tp + self.fp + self.fn + self.tn
    @property
    def pos(self): return self.tp + self.fn + self.up
    @property
    def neg(self): return self.fp + self.tn + self.un

    @staticmethod
    def _fr(a, b): return Fraction(a, b) if b else None
    def recall(self): return self._fr(self.tp, self.tp + self.fn)
    def precision(self): return self._fr(self.tp, self.tp + self.fp)
    def fpr(self): return self._fr(self.fp, self.fp + self.tn)
    def spec(self): return self._fr(self.tn, self.fp + self.tn)
    def f1(self): return self._fr(2 * self.tp, 2 * self.tp + self.fp + self.fn)
    def strict(self): return self._fr(2 * self.tp, 2 * self.tp + self.fp + self.fn + self.up + self.un)
    def abst(self): return self._fr(self.up + self.un, self.n)
    def cov(self): return self._fr(self.ans, self.n)
    def er(self): return self._fr(self.tp + self.tn - self.fp - self.fn, self.n)
    def rall(self): return self._fr(self.tp, self.tp + self.fn + self.up)
    def risk(self): return self._fr(self.fp + self.fn, self.ans)
    def abst_pos(self): return self._fr(self.up, self.pos)
    def abst_neg(self): return self._fr(self.un, self.neg)

    def mcc(self):
        den = (self.tp + self.fp) * (self.tp + self.fn) * (self.tn + self.fp) * (self.tn + self.fn)
        return (self.tp * self.tn - self.fp * self.fn) / math.sqrt(den) if den else None


def cells(evs, labels="main", where=None, pred=None):
    c = Cells()
    for e in evs:
        if where is not None and not where(e):
            continue
        y = e.y(labels)
        if y is None:
            continue
        c.add(e.pred if pred is None else pred(e), y)
    return c


def fq(x, d=3):
    if x is None:
        return "n/a"
    if isinstance(x, (Fraction, int)):
        fr = Fraction(x)
        num = abs(fr) * 10 ** d
        r = math.floor(num + Fraction(1, 2))
        s = f"{r // 10 ** d}.{r % 10 ** d:0{d}d}" if d else f"{r}"
        return ("-" + s) if fr < 0 and r != 0 else s
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP))


def fs(x, d=3):
    s = fq(x, d)
    return ("$-$" + s[1:]) if s.startswith("-") else ("$+$" + s)


def fm(x, d=3):
    s = fq(x, d)
    return ("$-$" + s[1:]) if s.startswith("-") else s


def big(n):
    return f"{int(n):,}".replace(",", "{,}")


def binom_two_sided(b, c):
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def selftest():
    import subprocess
    lines, fails = [], []
    say = lambda s="": (print(s), lines.append(s))
    L = labels()
    say("STEP 2 -- scoring view self-test")
    say(f"manifests: main {sum(1 for v in L.values() if v['dataset'] == 'main')} pairs, Ext {sum(1 for v in L.values() if v['dataset'] == 'ext')} pairs (MD5 as frozen)")
    say()
    say("1  STRUCTURE (pair sets equal the freeze, whole scenarios, no duplicates, row labels/scenarios = manifests)")
    ev = {}
    say(f"   {'batch':16s} {'arm':20s} {'models':>6s} {'pairs':>6s} {'scored':>6s}  scored YES:NO by benchmark scenario (main labels)")
    for name in BATCH:
        ev[name] = load(name)
        g = collections.defaultdict(list)
        for e in ev[name]:
            g[(e.arm, e.model)].append(e)
        arms = sorted({a for a, _ in g})
        for a in arms:
            ms = sorted(m for aa, m in g if aa == a)
            per = {m: (len(g[(a, m)]), sum(e.incl for e in g[(a, m)])) for m in ms}
            assert len(set(per.values())) == 1, (name, a, per)
            n, k = per[ms[0]]
            sc = collections.Counter((e.bench, e.y_main) for e in g[(a, ms[0])] if e.incl)
            comp = "  ".join(f"{s}:{sc[(s, 'YES')]}:{sc[(s, 'NO')]}" for s in "DCBA" if sc[(s, "YES")] + sc[(s, "NO")])
            say(f"   {name:16s} {a:20s} {len(ms):>6d} {n:>6d} {k:>6d}  {comp}")
    bad_raw = {k: v for k, v in RAW_PRED.items() if k[1] not in ("YES", "NO", "UNKNOWN")}
    say(f"   raw parsed values outside YES/NO/UNKNOWN: {bad_raw if bad_raw else 'none'}")
    if bad_raw:
        fails.append("raw values")
    full = [(n, a) for n in ("main",) for a in ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C11")]
    for n, a in full:
        k = sum(1 for e in ev[n] if e.arm == a and e.incl)
        if k != 4655:
            fails.append(f"{n}/{a}: {k} scored evaluations, expected 4,655")
    say(f"   every main method: 4,655 scored evaluations under the main labels: {'yes' if not fails else fails}")
    say()
    say("2  FROZEN inputs")
    r = subprocess.run([sys.executable, os.path.join(HERE, "step0_freeze.py"), "--check"], capture_output=True, text=True)
    say("   " + r.stdout.strip())
    if r.returncode:
        fails.append("frozen inputs changed")
    say()
    say("RESULT: " + ("PASS" if not fails else f"FAIL ({len(fails)})"))
    os.makedirs(os.path.join(FU, "logs"), exist_ok=True)
    with open(os.path.join(FU, "logs", "step2_selftest.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return not fails


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    print("usage: python3 code/scoring_view.py --selftest")
