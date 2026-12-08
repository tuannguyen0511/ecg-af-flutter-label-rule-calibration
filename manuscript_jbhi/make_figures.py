"""Figures for the JBHI manuscript, drawn only from frozen outputs (no new analysis).

Run from the project root:  python manuscript_jbhi/make_figures.py
Sources: outputs/T12B/summary_all_models.csv, outputs/T12A/h3_result.csv,
outputs/T14/pooled_leave_one_out.csv, outputs/T06/a4_audit_batch_table.csv,
reports/NCHU_5090_A03-T13_REPORT.md and reports/NCHU_5090_A03-T13_DIRECTOR_ASSESSMENT.md (values copied below).
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "manuscript_jbhi", "figures")
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6})


def rows(path):
    with open(os.path.join(ROOT, path), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------- Fig. 1: excess penalty E by cohort and model, pooled M3 ----------------
summary = rows("outputs/T12B/summary_all_models.csv")
h3 = {r["model"]: r for r in rows("outputs/T12A/h3_result.csv")}
pooled = {r["analysis"]: r for r in rows("outputs/T14/pooled_leave_one_out.csv") if r["model"] == "M3"}

models = [("M3", "o", "black", "M3 (primary)"), ("M4", "s", "0.45", "M4"),
          ("M5", "^", "0.45", "M5"), ("M3-CPSC", "D", "0.45", "M3-CPSC")]
cohorts = [("LSAS", "LSAS"), ("SPH", "SPH"), ("GEORGIA", "Georgia"), ("MIMIC", "MIMIC-IV-ECG$^{*}$")]


def est(cohort, model):
    for r in summary:
        if r["cohort"] == cohort and r["model"] == model:
            return float(r["E"]), float(r["CI_low_95"]), float(r["CI_high_95"])
    if cohort == "MIMIC" and model in h3:
        r = h3[model]
        return float(r["E_test"]), float(r["E_test_CI_low_95"]), float(r["E_test_CI_high_95"])
    return None


fig, ax = plt.subplots(figsize=(3.45, 3.2))
ylabels, y = [], 0.0
ypos = []
for c_key, c_name in cohorts:
    for j, (m, mk, col, lab) in enumerate(models):
        e = est(c_key, m)
        if e is None:
            continue
        yy = y - 0.17 * j
        ax.errorbar(e[0] * 1e3, yy, xerr=[[(e[0] - e[1]) * 1e3], [(e[2] - e[0]) * 1e3]], fmt=mk,
                    color=col, mfc=col if m == "M3" else "white", ms=3.5, lw=0.8, capsize=0,
                    label=lab if c_key == "LSAS" else None)
    ypos.append(y - 0.25)
    ylabels.append(c_name)
    y -= 1.0
for key, name in [("WITHOUT_MIMIC", "Pooled, LSAS+SPH+Georgia"), ("ALL", "Pooled, four cohorts$^{\\dagger}$"),
                  ("WITHOUT_LSAS", "Pooled, without LSAS$^{\\dagger}$")]:
    r = pooled[key]
    e, lo, hi = float(r["pooled_E"]), float(r["ci_low_95"]), float(r["ci_high_95"])
    ax.errorbar(e * 1e3, y, xerr=[[(e - lo) * 1e3], [(hi - e) * 1e3]], fmt="D", color="black", ms=4,
                lw=1.0, capsize=0)
    ypos.append(y)
    ylabels.append(name)
    y -= 0.75
ax.axvline(0, color="0.5", lw=0.6, ls="--")
ax.set_yticks(ypos)
ax.set_yticklabels(ylabels)
ax.set_xlabel("Excess penalty $E$ ($\\times 10^{-3}$)")
ax.legend(loc="lower right", fontsize=6.5, frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_excess_penalty.png"), dpi=600)
plt.close(fig)

# ---------------- Fig. 2: LSAS code use by batch and Path B signal proxy ----------------
batch = rows("outputs/T06/a4_audit_batch_table.csv")
b = [r["batch_1"] for r in batch]
n = [int(r["n"]) for r in batch]
af = [int(r["n_164889003"]) / int(r["n"]) * 100 for r in batch]
fl = [int(r["n_164890007"]) / int(r["n"]) * 100 for r in batch]

# T13 (frozen; Wilson CI for PTB-XL rows from Director assessment, bootstrap CI for LSAS rows from T13 report)
groups = [("PTB-XL AFIB$^{\\ddagger}$", 97.0, 96.0, 97.8), ("PTB-XL AFLT$^{\\ddagger}$", 21.6, 12.5, 34.6),
          ("LSAS AF code, 01-10", 98.30, 97.39, 99.09), ("LSAS AFL code, 01-10", 54.75, 47.96, 61.09),
          ("LSAS AFL code, 13-18", 95.19, 94.66, 95.74), ("LSAS AFL code, 19-21", 57.60, 55.26, 60.00),
          ("LSAS neither code", 16.26, 15.15, 17.47)]

fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.45, 4.1), gridspec_kw={"height_ratios": [1.0, 1.1]})
x = range(len(b))
a1.bar([i - 0.2 for i in x], af, width=0.4, color="black", label="AF code")
a1.bar([i + 0.2 for i in x], fl, width=0.4, color="0.65", label="AFL code")
a1.set_xticks(list(x))
a1.set_xticklabels([str(int(v)) if i % 2 == 0 else "" for i, v in enumerate(b)], fontsize=6.5)
a1.set_xlabel("LSAS source batch")
a1.set_ylabel("Records with code (%)")
a1.legend(fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.8))
a1.set_title("(a)", loc="left", fontsize=8)
for i, g in enumerate(groups):
    a2.errorbar(g[1], -i, xerr=[[g[1] - g[2]], [g[3] - g[1]]], fmt="o", color="black", ms=3.5, lw=0.8)
a2.set_yticks([-i for i in range(len(groups))])
a2.set_yticklabels([g[0] for g in groups])
a2.set_xlim(0, 100)
a2.set_xlabel("AF-like by the signal rule (%)")
a2.set_title("(b)", loc="left", fontsize=8)
for ax_ in (a1, a2):
    for s in ("top", "right"):
        ax_.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_lsas_code_audit.png"), dpi=600)
plt.close(fig)
print("figures written:", sorted(os.listdir(OUT)))
