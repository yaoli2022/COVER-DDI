from __future__ import annotations
import csv, glob, hashlib, json, os, sys, time, collections

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MIR = os.path.join(ROOT, "followup_2026_09", "reparsed")
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(PKG, "freeze")
MODELS = ["GPT-4o", "GPT-5.4", "Gemini", "Grok", "Llama"]

def md5(p, bs=1 << 20):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(bs), b""):
            h.update(b)
    return h.hexdigest()

def flat_pair(root_file, prefix):
    return [os.path.join(MIR, root_file), os.path.join(MIR, "rerun_2026_09", "results", f"{prefix}_GPT-5.4.json")]
BATCHES = [
    ("main", "nested", [os.path.join(MIR, "rerun_2026_09", "results", f"main_{m}.json") for m in MODELS], MODELS),
    ("A_threearm", "flat", flat_pair("results_threearm_ablation.json", "threearm"), MODELS),
    ("B_evidence_only", "flat", flat_pair("results_coverage_disclosure_ablation.json", "cda"), MODELS),
    ("C_ddi_specific", "flat", flat_pair("results_ddi_specific_baselines.json", "ddispec"), MODELS),
    ("DL-E_evidence", "flat", flat_pair("results_druglevel_evidence_ablation.json", "dlevidence"), MODELS),
    ("DL-P_prompt", "flat", [os.path.join(MIR, "rerun_2026_09", "results", f"dlprompt_{m}.json") for m in MODELS], MODELS),
    ("E12_wording", "flat", flat_pair("results_prompt_sensitivity.json", "promptsens"), MODELS),
    ("E6_replication", "flat", flat_pair("results_c10_independence.json", "replication"), MODELS),
    ("E16_snapshots", "flat", [os.path.join(MIR, "results_gpt4o_snapshot_comparison.json")], ("GPT-4o", "GPT-4o-Azure")),
    ("E13_frontier", "flat", [os.path.join(MIR, "results_frontier_grok46.json"), os.path.join(MIR, "results_frontier_2026.json")], ("Grok-4.6", "MiniMax-M3", "Qwen3.8-Flash")),
    ("Ext", "flat", flat_pair("results_cover_ddi_ext.json", "ext"), MODELS),
] + [(e, "nested_arms", [os.path.join(MIR, "followup_2026_09", "results", f"{e}_{m}.json") for m in MODELS], MODELS)
     for e in ("e17_fullrag", "e18_ablation", "e19_schema", "e20_evidence", "e21_batchE")]

def other_inputs():
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "external", "ddinter2", "ddinter_downloads_code_*.csv"))):
        out.append((f, "DDInter frozen download (T1 reference)"))
    for f in ("drugbank_kg.db", "drugbank_kg_relaxed.db", "drugbank_data.xml"):
        p = os.path.join(ROOT, f)
        if os.path.exists(p): out.append((p, "DrugBank"))
    for f in ("entity_resolution_drugs.csv", "entity_resolution_pairs.csv"):
        out.append((os.path.join(ROOT, "followup_2026_09", "analysis", f), "existing analysis CSV (follow-up)"))
    return out

def scored_pairs():
    out = set()
    for f in ("labels_main.csv", "labels_ext.csv"):
        out |= {r["pair_id"] for r in csv.DictReader(open(os.path.join(PKG, "labels", f), encoding="utf-8"))}
    return out

def file_rows(paths, role):
    rows = []
    for p in paths:
        st = os.stat(p)
        rows.append({"path": os.path.relpath(p, ROOT) if p.startswith(ROOT) else p,
                     "resolved": os.path.relpath(os.path.realpath(p), ROOT) if os.path.realpath(p).startswith(ROOT) else os.path.realpath(p),
                     "is_symlink": os.path.islink(p), "bytes": st.st_size,
                     "mtime_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st.st_mtime)),
                     "md5": md5(p), "role": role})
    return rows

def inventory():
    inv, sets = [], collections.defaultdict(lambda: collections.defaultdict(dict))
    main_scen = {}
    keep = scored_pairs()
    for name, fmt, files, models in BATCHES:
        cells = collections.defaultdict(list)
        for p in files:
            d = json.load(open(p))
            rs = d["results"] if isinstance(d, dict) else d
            file_model = None
            if fmt in ("nested", "nested_arms"):
                file_model = os.path.basename(p).rsplit("_", 1)[1][:-5]
            for r in rs:
                if r["case_id"] not in keep: continue
                if fmt == "flat":
                    m = r.get("model")
                    if m not in models: continue
                    scen = r.get("kg_scenario") or r.get("kg_scenario_at_build") or r.get("kg_scenario_at_run")
                    cells[(r.get("condition"), m)].append((r["case_id"], scen))
                else:
                    m = file_model
                    scen = r.get("kg_scenario")
                    if name == "main": main_scen[r["case_id"]] = scen
                    for k, v in r.items():
                        if isinstance(v, dict) and ("raw_response" in v or "parsed" in v):
                            cells[(k, m)].append((r["case_id"], scen))
        for (arm, m), lst in sorted(cells.items(), key=lambda t: (str(t[0][0]), str(t[0][1]))):
            ids = [c for c, _ in lst]
            uniq = sorted(set(ids))
            sc = collections.Counter(s for _, s in {c: s for c, s in lst}.items())
            inv.append({"batch": name, "arm": arm, "model": m, "rows": len(ids), "pairs": len(uniq),
                        "duplicates": len(ids) - len(uniq),
                        "scen_D": sc.get("D", 0), "scen_C": sc.get("C", 0), "scen_B": sc.get("B", 0), "scen_A": sc.get("A", 0),
                        "files": "|".join(os.path.relpath(f, ROOT) for f in files)})
            sets[name][str(arm)][m] = uniq
    return inv, sets, main_scen

def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

def main():
    assert os.path.realpath(OUT).startswith(os.path.realpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "output must stay inside the package folder"
    files = []
    for name, fmt, paths, models in BATCHES:
        files += file_rows(paths, f"raw predictions: {name}")
    for p, role in other_inputs():
        files += file_rows([p], role)
    write_csv(os.path.join(OUT, "inputs_md5.csv"), files)
    inv, sets, main_scen = inventory()
    write_csv(os.path.join(OUT, "batch_inventory.csv"), inv)
    json.dump(sets, open(os.path.join(OUT, "batch_case_sets.json"), "w"), indent=0, sort_keys=True)
    json.dump(main_scen, open(os.path.join(OUT, "main_record_rule_scenarios.json"), "w"), indent=0, sort_keys=True)
    print(f"inputs frozen: {len(files)} files ({sum(1 for f in files if f['is_symlink'])} symlinks resolved)")
    print(f"inventory rows: {len(inv)} (batch x arm x model)")
    return files, inv

def check():
    bad = []
    for r in csv.DictReader(open(os.path.join(OUT, "inputs_md5.csv"), encoding="utf-8")):
        p = r["path"] if os.path.isabs(r["path"]) else os.path.join(ROOT, r["path"])
        if not os.path.exists(p) or md5(p) != r["md5"]:
            bad.append(r["path"])
    print("frozen inputs changed or missing:", bad if bad else "none")
    return not bad

if __name__ == "__main__":
    sys.exit(0 if check() else 1) if "--check" in sys.argv else main()
