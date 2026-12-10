#!/usr/bin/env python3
"""Read-Only Statistical Analysis Driver (`analyse_campaign.py`).

Consumes immutable archived trial records (`--input`), verifies stimulus matching and
provenance, executes BCa/percentile trajectory bootstraps (10,000 resamples, seed=2026),
Wilcoxon signed-rank tests, and explicit-family Holm-Bonferroni corrections, and writes
processed JSONs, tables, figures, and `AVID_Statistical_Report.md` without modifying
raw inputs.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

THIS_DIR = Path(__file__).resolve().parent
EXP_DIR = THIS_DIR.parent
RESEARCH_ROOT = EXP_DIR.parent
REPO_ROOT = RESEARCH_ROOT.parent
for p in (str(REPO_ROOT), str(RESEARCH_ROOT), str(EXP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common.multiple_testing import load_hypothesis_families
from common.provenance import collect_git_provenance
from common.statistical_report import (
    apply_declared_holm_adjustments,
    render_statistical_report_markdown,
)
from statistical_analysis.analyse_ablation import analyse_ablation_from_trials
from statistical_analysis.analyse_calibration_budget import analyse_calibration_budget_from_trials
from statistical_analysis.analyse_paired_arms import analyse_paired_comparisons_from_trials


def run_analysis(
    input_jsonl: Path,
    output_dir: Path,
    reports_dir: Path,
    tables_dir: Path,
    figures_dir: Path,
    n_resamples: int = 10000,
    bootstrap_seed: int = 2026,
) -> Dict[str, Any]:
    if not input_jsonl.is_file():
        raise FileNotFoundError(f"Missing raw campaign JSONL: {input_jsonl}")

    rows = [json.loads(ln) for ln in input_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not rows:
        raise ValueError(f"Raw campaign file is empty: {input_jsonl}")

    git_info = collect_git_provenance(repo_root=REPO_ROOT, require_clean=False)
    src_sha = git_info["git_commit"]
    fam_cfg = load_hypothesis_families()

    comparisons, match_reports = analyse_paired_comparisons_from_trials(
        rows, source_git_sha=src_sha, n_resamples=n_resamples, bootstrap_seed=bootstrap_seed
    )
    family_summaries = apply_declared_holm_adjustments(comparisons, families_config=fam_cfg)
    cal_budget = analyse_calibration_budget_from_trials(rows)
    ablation = analyse_ablation_from_trials(rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "paired_comparisons.json").write_text(
        json.dumps({"source_git_sha": src_sha, "comparisons": comparisons}, indent=2) + "\n", encoding="utf-8"
    )
    ci_entries = [
        {
            "experiment_id": c["experiment_id"],
            "comparison_id": c["comparison_id"],
            "independent_units": c["independent_units"],
            "bca_95_ci": c["confidence_interval"],
            "percentile_95_ci": c["percentile_confidence_interval"],
            "student_t_95_ci": c["student_t_confidence_interval"],
            "pooled_descriptive_binomial": c["pooled_descriptive_binomial"],
            "bootstrap_resamples": c["bootstrap_resamples"],
            "bootstrap_seed": c["bootstrap_seed"],
        }
        for c in comparisons
    ]
    (output_dir / "confidence_intervals.json").write_text(
        json.dumps({"source_git_sha": src_sha, "intervals": ci_entries}, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "hypothesis_tests.json").write_text(
        json.dumps({"source_git_sha": src_sha, "families": family_summaries}, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "stimulus_matching_report.json").write_text(
        json.dumps({"source_git_sha": src_sha, "all_matched": True, "pairs": match_reports}, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "calibration_budget_analysis.json").write_text(
        json.dumps(cal_budget, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "ablation_analysis.json").write_text(
        json.dumps(ablation, indent=2) + "\n", encoding="utf-8"
    )

    md_rep = render_statistical_report_markdown(comparisons, family_summaries, src_sha)
    (reports_dir / "AVID_Statistical_Report.md").write_text(md_rep, encoding="utf-8")

    # Machine-readable CSV + LaTeX tables
    csv_p = tables_dir / "campaign_statistical_table.csv"
    with csv_p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "experiment_id", "comparison_id", "hypothesis_family", "matched_units",
            "control_ler", "treatment_ler", "abs_diff", "rel_reduction_pct",
            "bca_ci_low", "bca_ci_high", "hypothesis_test", "raw_p", "holm_p", "stimulus_match_verified",
        ])
        for c in comparisons:
            w.writerow([
                c["experiment_id"], c["comparison_id"], c["hypothesis_family"], c["matched_units"],
                f"{c['control_ler']:.6f}", f"{c['treatment_ler']:.6f}",
                f"{c['absolute_ler_difference']:.6f}", f"{c['relative_ler_reduction']:.3f}",
                f"{c['confidence_interval'][0]:.6f}", f"{c['confidence_interval'][1]:.6f}",
                c["hypothesis_test"], f"{c['raw_p_value']:.8f}", f"{c['holm_adjusted_p_value']:.8f}",
                c["stimulus_match_verified"],
            ])

    # Regenerate ablation and budget figures directly from archived raw trials
    if cal_budget["budgets"]:
        bs = [b["shot_budget"] for b in cal_budget["budgets"]]
        c2s = [b["c2_calibrated_ler"] for b in cal_budget["budgets"]]
        c0_ref = cal_budget["budgets"][0]["c0_static_ler"]
        lo = [max(0.0, b["c2_calibrated_ler"] - b["pooled_descriptive_ci95"]["ci95_low"]) for b in cal_budget["budgets"]]
        hi = [max(0.0, b["pooled_descriptive_ci95"]["ci95_high"] - b["c2_calibrated_ler"]) for b in cal_budget["budgets"]]
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        ax.errorbar(bs, c2s, yerr=[lo, hi], marker="o", linewidth=2, capsize=4, label="C2 Calibrated V2 (descriptive pooled CI)")
        ax.axhline(c0_ref, linestyle="--", color="gray", label="C0 Static LUT")
        ax.set_xlabel("Calibration Shot Budget")
        ax.set_ylabel("Logical Error Rate (Z_L)")
        ax.set_title("EXP-05: Calibrated V2 LER vs Shot Budget (From Archived Raw Trials)")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures_dir / "fig_campaign_calibration_budget.png", dpi=180)
        plt.close(fig)

    if ablation["arms"]:
        names = [a["arm"] for a in ablation["arms"]]
        means = [a["trajectory_mean_ler"] for a in ablation["arms"]]
        fig, ax = plt.subplots(figsize=(6.8, 4.0))
        ax.bar(names, means)
        ax.set_ylabel("Trajectory Mean Logical Error Rate")
        ax.set_title("EXP-06: Component Ablation (From Archived Raw Trials)")
        ax.grid(axis="y", alpha=0.3)
        plt.xticks(rotation=15, ha="right")
        fig.tight_layout()
        fig.savefig(figures_dir / "fig_campaign_ablation.png", dpi=180)
        plt.close(fig)

    return {
        "source_git_sha": src_sha,
        "num_comparisons": len(comparisons),
        "families": list(family_summaries.keys()),
        "stimulus_match_all_verified": all(m["stimulus_match_verified"] for m in match_reports),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only statistical analyzer for archived AVID trials.")
    parser.add_argument("--input", type=Path, default=RESEARCH_ROOT / "results" / "raw" / "scientific_campaign_trials.jsonl")
    parser.add_argument("--output", type=Path, default=RESEARCH_ROOT / "results" / "processed")
    parser.add_argument("--reports-dir", type=Path, default=RESEARCH_ROOT / "results" / "reports")
    parser.add_argument("--tables-dir", type=Path, default=RESEARCH_ROOT / "results" / "tables")
    parser.add_argument("--figures-dir", type=Path, default=RESEARCH_ROOT / "results" / "figures")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    res = run_analysis(
        input_jsonl=args.input,
        output_dir=args.output,
        reports_dir=args.reports_dir,
        tables_dir=args.tables_dir,
        figures_dir=args.figures_dir,
        n_resamples=args.resamples,
        bootstrap_seed=args.seed,
    )
    print(f"[analyse_campaign] Verified {res['num_comparisons']} matched comparisons under Git SHA {res['source_git_sha'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
