import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(HERE, "..", "results", "main")
OUT = os.path.join(HERE, "..", "figures")
os.makedirs(OUT, exist_ok=True)
rd = lambda n: list(csv.DictReader(open(os.path.join(A, n + ".csv"), encoding="utf-8")))

ORDER = ["C1", "C2", "C3", "C5", "C7", "C8", "C9", "C11", "C4", "C6"]
NAME = {"C1": "LLM-only", "C2": "Self-verify", "C3": "TF-IDF RAG", "C5": "RAG+CoT", "C7": "MindMap", "C8": "StructGPT",
        "C9": "K-Paths", "C11": "KG+RAG Hybrid", "C4": "COVER-Probe", "C6": "Merged-label KG"}
COLOR = {"C1": "#4C72B0", "C2": "#6A8FCB", "C3": "#55A868", "C5": "#8BC79A", "C7": "#C44E52", "C8": "#DD8452",
         "C9": "#E6A57E", "C11": "#8172B3", "C4": "#222222", "C6": "#937860"}
MARK = {"C1": "o", "C2": "o", "C3": "s", "C5": "s", "C7": "^", "C8": "^", "C9": "^", "C11": "D", "C4": "*", "C6": "P"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})

bs = {(r["condition"], r["scenario"]): r for r in rd("by_scenario")}
width = 0.8 / len(ORDER)

mvb = {(r["regime"], r["condition"]): r for r in rd("methods_vs_baselines") if r["dataset"] == "main"}
regs3 = ["Drug-level", "Partial", "Out-of-KG"]
fig, ax = plt.subplots(figsize=(3.3, 2.75))
for i, nm in enumerate(regs3):
    for j, c in enumerate(ORDER):
        r = mvb[(nm, c)]
        x = i - 0.4 + width * (j + 0.5)
        v, lo, hi = float(r["d_f1_vs_always_yes_on_answered"]), float(r["d_f1_vs_always_yes_on_answered_lo"]), float(r["d_f1_vs_always_yes_on_answered_hi"])
        ax.plot([x, x], [lo, hi], color=COLOR[c], lw=0.8, zorder=2)
        ax.scatter(x, v, s=14 if c != "C4" else 34, marker=MARK[c], color=COLOR[c], zorder=3,
                   label=NAME[c] if i == 0 else None, edgecolors="none")
ax.axhline(0, color="#888888", lw=1.0, zorder=1)
ax.set_xticks(range(len(regs3)))
ax.set_xticklabels(regs3)
ax.set_xlim(-0.5, len(regs3) - 0.5)
ax.set_ylabel("Answered F1 minus always-YES F1\n(same answered subset)")
fig.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False, handletextpad=0.2,
           columnspacing=0.7, fontsize=6)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.82))
fig.savefig(os.path.join(OUT, "fig_regime_prior.pdf"))
plt.close(fig)

mt = {r["condition"]: r for r in rd("main_table")}
fig, ax = plt.subplots(figsize=(3.3, 2.35))
for j, c in enumerate(ORDER):
    d, n = float(bs[(c, "D")]["recall"]), float(mt[c]["nonpair_rec"])
    ax.plot([j, j], [n, d], color="#bbbbbb", lw=1.2, zorder=1)
    ax.scatter(j, d, marker="o", color="#222222", s=16, zorder=3, label="Pair-level" if j == 0 else None)
    ax.scatter(j, n, marker="o", facecolors="white", edgecolors="#222222", s=16, zorder=3,
               label="No direct record" if j == 0 else None)
ax.axhline(float(mt["C1"]["nonpair_rec"]), color="#4C72B0", lw=0.8, ls="--", zorder=0)
ax.set_xticks(range(len(ORDER)))
ax.set_xticklabels([NAME[c] for c in ORDER], rotation=45, ha="right")
ax.set_ylabel("Answered recall")
ax.set_ylim(0.2, 1.05)
fig.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.9))
fig.savefig(os.path.join(OUT, "fig_direct_record.pdf"))
plt.close(fig)

mk = {r["condition"]: r for r in rd("masking_pairlevel") if r["model"] == "ALL"}
e17b = {(r["method"], r["scope"], r["metric"]): r for r in rd("e17_bootstrap")}
e17d = {(r["method"], r["scope"], r["corpus"]): r for r in rd("e17_discrimination")}
FULL = "full 724,360-record"
fig, (axa, axb) = plt.subplots(1, 2, figsize=(3.3, 2.4), gridspec_kw={"width_ratios": [3.0, 1.15], "wspace": 0.1})
for j, c in enumerate(ORDER):
    d, n = float(bs[(c, "D")]["recall"]), float(mt[c]["nonpair_rec"])
    axa.plot([j, j], [n, d], color="#bbbbbb", lw=1.2, zorder=1)
    axa.scatter(j, d, marker="o", color="#222222", s=16, zorder=3, label="Pair-level" if j == 0 else None)
    axa.scatter(j, n, marker="o", facecolors="white", edgecolors="#222222", s=16, zorder=3,
                label="No direct record" if j == 0 else None)
axa.axhline(float(mt["C1"]["nonpair_rec"]), color="#4C72B0", lw=0.8, ls="--", zorder=0, label="LLM-only, no direct record")
axa.set_xticks(range(len(ORDER)))
axa.set_xticklabels([NAME[c] for c in ORDER], rotation=45, ha="right")
axa.set_ylabel("Answered recall")
axa.set_ylim(0.2, 1.05)
axa.set_xlim(-0.6, len(ORDER) - 0.4)
axa.spines[["top", "right"]].set_visible(False)
axa.set_title("(a) By coverage regime", fontsize=7, loc="left", pad=3)
iv = [("COVER-Probe", mk["D2 minus D0"]["recall"], mk["D2 minus D0"]["recall_lo"], mk["D2 minus D0"]["recall_hi"],
       float(mk["D2-MaskedPair"]["recall"]) - float(mk["D0-Control"]["recall"])),
      ("TF-IDF RAG",) + tuple(e17b[("TF-IDF RAG", "Pair-level", "ans_recall")][k] for k in ("delta_full_minus_300", "ci_low", "ci_high")) +
      (float(e17d[("TF-IDF RAG", "Pair-level", FULL)]["recall"]) - float(e17d[("TF-IDF RAG", "Pair-level", "300-record")]["recall"]),),
      ("RAG+CoT",) + tuple(e17b[("RAG+CoT", "Pair-level", "ans_recall")][k] for k in ("delta_full_minus_300", "ci_low", "ci_high")) +
      (float(e17d[("RAG+CoT", "Pair-level", FULL)]["recall"]) - float(e17d[("RAG+CoT", "Pair-level", "300-record")]["recall"]),)]
for i, (lab, dlt, lo, hi, check) in enumerate(iv):
    dlt, lo, hi = float(dlt), float(lo), float(hi)
    assert abs(dlt - check) < 1e-9, lab
    col = "#222222"
    axb.plot([i, i], [lo, hi], color=col, lw=1.2, zorder=2)
    axb.scatter(i, dlt, marker="s", color=col, s=16, zorder=3)
axb.axhline(0, color="#888888", lw=0.8, zorder=1)
axb.set_xticks(range(len(iv)))
axb.set_xticklabels([x[0] for x in iv], rotation=45, ha="right")
axb.set_xlim(-0.6, len(iv) - 0.4)
axb.set_ylim(-0.45, 0.5)
axb.annotate("record\nmasked", (0, float(iv[0][3])), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=5.5)
axb.annotate("full corpus", (1.5, max(float(iv[1][3]), float(iv[2][3]))), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=5.5)
axb.yaxis.tick_right()
axb.yaxis.set_label_position("right")
axb.set_ylabel("Change in answered recall")
axb.spines[["top", "left"]].set_visible(False)
axb.set_title("(b) Same pairs", fontsize=7, loc="left", pad=3)
fig.legend(*axa.get_legend_handles_labels(), ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False,
           handletextpad=0.3, columnspacing=0.8, fontsize=6)
fig.subplots_adjust(left=0.13, right=0.83, bottom=0.35, top=0.85)
fig.savefig(os.path.join(OUT, "fig_direct_record_two_panel.pdf"))
plt.close(fig)

st = {r["stratum"]: r for r in rd("selection_strata") if r["condition"] == "C1"}
groups = [("all", "All regimes"), ("Pair-level", "Pair-level"), ("no direct record", "No direct record"),
          ("Drug-level", "  Drug-level"), ("Partial", "  Partial"), ("Out-of-KG", "  Out-of-KG")]
fig, ax = plt.subplots(figsize=(3.3, 2.45))
for i, (k, lab) in enumerate(groups):
    r = st[k]
    y = len(groups) - 1 - i
    for off, (dc, lo, hi), col, mk, nm in ((0.13, ("diff_shared_ref_minus_method", "diff_shared_ci_low", "diff_shared_ci_high"), "#222222", "o",
                                            "Error on cases both answer"),
                                           (-0.13, ("risk_diff_ref_minus_method", "risk_diff_ci_low", "risk_diff_ci_high"), "#C44E52", "s",
                                            "Risk vs. random abstention")):
        v, l, h = float(r[dc]), float(r[lo]), float(r[hi])
        ax.plot([l, h], [y + off, y + off], color=col, lw=1.2)
        ax.scatter(v, y + off, color=col, marker=mk, s=14, zorder=3, label=nm if i == 0 else None)
ax.axvline(0, color="#888888", lw=0.8)
ax.set_yticks(range(len(groups)))
ax.set_yticklabels([lab for _, lab in reversed(groups)])
ax.set_xlabel("COVER-Probe minus LLM-only")
fig.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False, handletextpad=0.3, columnspacing=1.0)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.9))
fig.savefig(os.path.join(OUT, "fig_selection.pdf"))
plt.close(fig)

AUTHOR_ORDER = ["C1", "C2", "C3", "C5", "C7", "C8", "C9", "C11", "C4"]
AUTHOR_NAME = dict(NAME)

TIERS = ["D", "D+C", "D+C+B", "D+C+B+A"]
TIER_LABEL = {"D": "Pair-level", "D+C": "+Drug-level", "D+C+B": "+Partial", "D+C+B+A": "+Out-of-KG"}
HIGHLIGHT = {"C4": ("#c44e52", 5), "C11": ("#55a868", 4), "C1": ("#4c72b0", 4)}
GREY = "#b0b0b0"
RC_ORDER = ["C1", "C2", "C3", "C5", "C7", "C8", "C9", "C11", "C4"]
LABEL_OFFSET = {
    "C2": (3, -1, "left", "top"), "C8": (3, -2, "left", "top"), "C3": (-3, 3, "right", "bottom"),
    "C7": (2, 2, "left", "bottom"), "C9": (3, 1, "left", "bottom"), "C5": (-3, 3, "right", "bottom"),
}
TIER_OFFSET = {"D": (-3, 4, "right", "bottom"), "D+C": (-3, 4, "right", "bottom"),
               "D+C+B": (0, -6, "center", "top"), "D+C+B+A": (3, -3, "left", "top")}
curves = {}
for r in rd("risk_coverage_curve"):
    if r["scope"] == "pooled":
        curves.setdefault(r["condition"], {})[r["accepted_tiers"]] = (float(r["coverage"]), float(r["selective_risk"]))
with plt.rc_context({"font.family": "serif", "font.size": 7, "pdf.fonttype": 3}):
    fig, ax = plt.subplots(figsize=(3.2, 3.2 * 0.78))
    for c in RC_ORDER:
        px, py = zip(*[curves[c][t] for t in TIERS])
        if c in HIGHLIGHT:
            col, z = HIGHLIGHT[c]
            ax.plot(px, py, "-o", color=col, lw=1.4, ms=3, zorder=z, label=AUTHOR_NAME[c])
        else:
            ax.plot(px, py, "-o", color=GREY, lw=0.8, ms=2, zorder=2, alpha=0.9)
            dx, dy, ha, va = LABEL_OFFSET[c]
            ax.annotate(AUTHOR_NAME[c], (px[-1], py[-1]), fontsize=5.2, color="#666666", xytext=(dx, dy),
                        textcoords="offset points", ha=ha, va=va)
    for t in TIERS:
        x, y = curves["C4"][t]
        dx, dy, ha, va = TIER_OFFSET[t]
        ax.annotate(TIER_LABEL[t], (x, y), fontsize=5.2, color=HIGHLIGHT["C4"][0], xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va=va)
    ax.set_xlabel("Coverage (answered fraction)", fontsize=7)
    ax.set_ylabel("Selective risk (error rate on answered pairs)", fontsize=7)
    ax.tick_params(labelsize=6, length=2, pad=1)
    ax.set_axisbelow(True)
    ax.grid(color="#e5e5e5", linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=6, frameon=False, loc="lower right", handlelength=1.6)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(OUT, "fig_risk_coverage.pdf"))
    plt.close(fig)
print("figures written:", sorted(os.listdir(OUT)))
