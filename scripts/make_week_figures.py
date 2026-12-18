#!/usr/bin/env python3
"""Figures for the 14-18 Dec work. Reads committed artifacts and the daemon matrix output; writes figures/week_14_18/."""
import csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import simulation.reference.noise_model.coset_oracle as co
import simulation.reference.noise_model.dataset_labels as dl
from run_calibration_daemon_matrix import theta as dtheta, SCEN
import ml_ambiguity_experiment as ml

OUT = ROOT / "figures" / "week_14_18"; OUT.mkdir(parents=True, exist_ok=True)
ART = ROOT / "tests" / "unit" / "artifacts"
DAEMON = ROOT / "results" / "calibration_daemon"
C = {"static": "#7f7f7f", "off": "#bcbd22", "veto": "#d62728", "hybrid_a": "#ff7f0e", "hybrid_ab": "#1f77b4"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.tight_layout(); fig.savefig(OUT / name, dpi=200); plt.close(fig); print("wrote", name)


def rows(p):
    return list(csv.DictReader(open(p)))


# 1. ambiguity per syndrome (Mon: aliases, Wed: label tiers)
def fig_ambiguity():
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    tiers = {"confident": "#2ca02c", "moderate": "#ffbb78", "ambiguous": "#d62728"}
    for a, nm, ttl in zip(ax, ("S2", "S3"), ("S2: Z4Z5 pair burst", "S3: Z3 single burst")):
        tab = dl.label_table(co.scenario_theta(nm))
        a.bar(range(16), [r["p_l0"] for r in tab], color=[tiers[r["ambiguity"]] for r in tab], edgecolor="k", lw=.4)
        for r in tab:
            if r["structurally_aliased"]:
                a.text(r["syndrome"], 1.02, "alias", ha="center", fontsize=7, color="#444")
        a.axhline(.5, color="k", ls=":", lw=.8)
        a.set_xticks(range(16)); a.set_xticklabels([f"0x{s:x}" for s in range(16)], rotation=90)
        a.set_title(ttl); a.set_xlabel("syndrome"); a.set_ylim(0, 1.1)
    ax[0].set_ylabel("P(logical class = 0 | syndrome)")
    ax[1].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in tiers.values()],
                 labels=["confident (minor class <5%)", "moderate (5-10%)", "ambiguous (>=10%)"], fontsize=7, loc="upper center", bbox_to_anchor=(-.1, -.28), ncol=3)
    fig.suptitle("Same syndrome histogram, different labels: the best decision differs at 8 syndromes (0x4 and 0x7 strongly, the rest near 50/50)")
    save(fig, "fig_w_ambiguity_per_syndrome.png")


# 2. daemon rule comparison (Tue)
def fig_daemon_rules():
    R = rows(DAEMON / "summary.csv")
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2))
    scs = ["alias_single_hot_matched", "heldout_alias_single_08", "correlated_noise", "heldout_multi_pair_12_67"]
    for i, ctl in enumerate(("joint_dp_proj", "avid_r2d2")):
        for j, sc in enumerate(scs):
            ax = axes[i, j]; sub = [r for r in R if r["scenario"] == sc and r["controller"] == ctl]
            st, fl = float(sub[0]["static"]), float(sub[0]["floor"])
            off = float([r for r in sub if r["rule"] == "off"][0]["ler"])
            for k, rule in enumerate(("veto", "hybrid_a", "hybrid_ab")):
                for m, flip in enumerate(("0.0", "0.03")):
                    r = [x for x in sub if x["rule"] == rule and x["labels"] == "512" and x["flip"] == flip][0]
                    ax.bar(k + (m - .5) * .38, float(r["ler"]), .36, color=C[rule], alpha=1 if m == 0 else .45,
                           hatch="" if m == 0 else "//", edgecolor="k", lw=.4)
            ax.bar(3.1, off, .5, color=C["off"], edgecolor="k", lw=.4)
            ax.axhline(st, color=C["static"], ls="--", lw=1.2); ax.axhline(fl, color="k", ls=":", lw=1)
            ax.set_xticks([0, 1, 2, 3.1]); ax.set_xticklabels(["veto", "hybrid_a", "hybrid_ab", "no labels"], rotation=20, fontsize=7)
            ax.set_title(f"{sc}\n({ctl})", fontsize=8)
            ax.set_ylim(0, max(max(float(x["ler"]) for x in sub), st) * 1.12)
            if j == 0: ax.set_ylabel("logical error rate (%)")
    h = [plt.Line2D([], [], color=C["static"], ls="--"), plt.Line2D([], [], color="k", ls=":"),
         plt.Rectangle((0, 0), 1, 1, fc="w", ec="k"), plt.Rectangle((0, 0), 1, 1, fc="w", ec="k", hatch="//")]
    fig.legend(h, ["static decoder", "exact Bayes floor", "clean labels", "3% labels flipped"], ncol=4, loc="lower center", fontsize=8)
    fig.suptitle("Calibration rules inside the daemon + Verilator RTL, 512 labels, 30 paired seeds (6000-6029), window 256")
    fig.tight_layout(rect=(0, .04, 1, .96)); fig.savefig(OUT / "fig_w_daemon_rules.png", dpi=200); plt.close(fig); print("wrote fig_w_daemon_rules.png")


# 3. daemon labels vs oracle (Tue)
def fig_labels_vs_oracle():
    fig, ax = plt.subplots(figsize=(5.2, 5))
    for sc, mk in zip(SCEN, "osD^"):
        c = np.zeros((16, 2))
        for seed in range(6000, 6030):
            f = DAEMON / "raw" / f"{sc}_joint_dp_proj_veto_512_0.0_{seed}.json"
            c += np.array(json.loads(f.read_text())["calibration"]["labels"]["counts_sl"])
        P = np.asarray(co.oracle_report(ml.daemon_theta(sc), "X")["joint"]).reshape(16, 2)
        ax.scatter(P.ravel(), (c / c.sum()).ravel(), s=22, marker=mk, label=sc, alpha=.8)
    lim = [1e-5, 1]; ax.plot(lim, lim, "k-", lw=.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("oracle P(s, l)"); ax.set_ylabel("daemon labeled-shot frequency (15,360 shots)")
    ax.set_title("Labels written by the daemon match the oracle"); ax.legend(fontsize=7)
    save(fig, "fig_w_daemon_labels_vs_oracle.png")


# 4. clean vs noisy labels, harness (Mon/Tue)
def fig_clean_vs_noisy():
    def tally(p, rules, ns):
        R = rows(p); out = {}
        for rule in rules:
            for n in ns:
                sel = [r for r in R if r["rule"] == rule and r["N"] == str(n) and r["has_penalty"] == "True"]
                out[(rule, n)] = sum(float(r["wilson_hi"]) <= .10 for r in sel)
        return out
    rules, ns = ["A_hybrid", "B_veto", "repo16"], [256, 512, 1024]
    full = ART / "rule_comparison_full.csv"
    if not full.exists():
        print("skip fig_w_clean_vs_noisy_labels: rule_comparison_full.csv not found (run the full comparison first)")
        return
    clean, noisy = tally(full, rules, ns), tally(ART / "rule_comparison_noisy.csv", rules, ns)
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for a, d, t in zip(ax, (clean, noisy), ("clean labels", "3% of labels flipped, q not told to the rules")):
        for k, rule in enumerate(rules):
            a.bar(np.arange(3) + (k - 1) * .26, [d[(rule, n)] for n in ns], .25, label={"A_hybrid": "rule A", "B_veto": "veto (Python analogue)", "repo16": "repo 16-bin"}[rule])
        a.set_xticks(range(3)); a.set_xticklabels([f"N={n}" for n in ns]); a.set_title(t, fontsize=9); a.set_ylim(0, 17)
        a.axhline(16, color="k", ls=":", lw=.8)
    ax[0].set_ylabel("fixtures within 10% wrong-alias\n(Wilson upper bound, of 16)"); ax[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Harness (exact RTL grading, 100 repeats): noisy labels hurt rule A on pairs; the veto analogue is more robust (the real daemon veto still leaves singles worse than static)")
    save(fig, "fig_w_clean_vs_noisy_labels.png")


# 5. floors and mixtures (Thu)
def fig_mixture():
    sc = ml.scenarios()
    mixes = [(["S2", "S3"], [.7, .3]), (["S2", "S3"], [.5, .5]), (["correlated_noise", "alias_single_hot_matched"], [.5, .5])]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    for a, (names, w) in zip(ax, mixes):
        m = ml.mixture(sc, names, w); x = np.arange(len(names))
        a.bar(x - .18, [p[1] for p in m["per_regime"]], .35, color="#2ca02c", label="Bayes floor of that regime")
        a.bar(x + .18, [p[2] for p in m["per_regime"]], .35, color="#d62728", label="classifier trained on the mix")
        a.set_xticks(x); a.set_xticklabels([f"{n}\n(weight {wi:g})" for n, wi in zip(names, w)], fontsize=8)
        a.set_ylabel("logical error rate (%)"); a.set_title("mix: " + " + ".join(names), fontsize=8)
    ax[0].legend(fontsize=7)
    fig.suptitle("A classifier that sees only syndromes cannot reach both regimes' floors; the 50/50 mix is a coin flip at 0x4")
    save(fig, "fig_w_mixture_excess.png")


# 6. hard vs soft labels (Thu)
def fig_hard_soft():
    R = rows(ART / "ml_ambiguity_labels.csv"); mixes = list(dict.fromkeys(r["mix"] for r in R))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True)
    for a, mx in zip(ax, mixes):
        for kind, col in (("hard", "#d62728"), ("soft", "#1f77b4")):
            s = [r for r in R if r["mix"] == mx and r["labels"] == kind]
            n = [int(r["N"]) for r in s]
            a.plot(n, [max(float(r["mean_excess_pp"]), 1e-4) for r in s], "o-", color=col, label=f"{kind} labels, mean")
            a.plot(n, [max(float(r["p95_excess_pp"]), 1e-4) for r in s], "--", color=col, alpha=.5, label=f"{kind} labels, 95th pct")
        a.set_xscale("log"); a.set_yscale("log"); a.set_title(mx.replace("+", " + "), fontsize=8); a.set_xlabel("training records")
    ax[0].set_ylabel("excess LER over the best possible\nclassifier for the mix (pp)"); ax[0].legend(fontsize=7)
    fig.suptitle("Soft (probability) labels need roughly 3x fewer records for the same excess; both aim at the same mixture decision")
    save(fig, "fig_w_hard_vs_soft_labels.png")


if __name__ == "__main__":
    for f in (fig_ambiguity, fig_daemon_rules, fig_labels_vs_oracle, fig_clean_vs_noisy, fig_mixture, fig_hard_soft):
        f()
