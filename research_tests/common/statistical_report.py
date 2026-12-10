"""Common Statistical Comparison & Markdown Report Builders (`statistical_report.py`)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from common.cluster_bootstrap import (
    paired_bca_bootstrap_ci,
    paired_percentile_bootstrap_ci,
)
from common.confidence_intervals import paired_mean_ci, pooled_binomial_descriptive_ci
from common.multiple_testing import holm_bonferroni
from common.stats_utils import (
    calculate_effect_size,
    paired_ler_differences,
    paired_wilcoxon,
)


def build_statistical_comparison(
    *,
    experiment_id: str,
    comparison_id: str,
    aligned_ctrl: Sequence[Dict[str, Any]],
    aligned_treat: Sequence[Dict[str, Any]],
    hypothesis_family: str,
    source_git_sha: str,
    stimulus_match_verified: bool,
    n_resamples: int = 10000,
    bootstrap_seed: int = 2026,
    confidence_level: float = 0.95,
    is_exploratory: bool = False,
) -> Dict[str, Any]:
    """Produce a complete statistical comparison object from matched trajectory records."""
    c_lers = [float(r["ler"]) for r in aligned_ctrl]
    t_lers = [float(r["ler"]) for r in aligned_treat]
    n_units = len(c_lers)

    diffs_t_minus_c = paired_ler_differences(c_lers, t_lers)
    eff = calculate_effect_size(c_lers, t_lers)
    bca = paired_bca_bootstrap_ci(
        diffs_t_minus_c, confidence=confidence_level, n_resamples=n_resamples, seed=bootstrap_seed
    )
    pct = paired_percentile_bootstrap_ci(
        diffs_t_minus_c, confidence=confidence_level, n_resamples=n_resamples, seed=bootstrap_seed
    )
    t_ci = paired_mean_ci(diffs_t_minus_c, confidence=confidence_level)
    w_res = paired_wilcoxon(diffs_t_minus_c)

    c_shots = sum(int(r["shot_count"]) for r in aligned_ctrl)
    c_fails = sum(int(r["logical_failures"]) for r in aligned_ctrl)
    t_shots = sum(int(r["shot_count"]) for r in aligned_treat)
    t_fails = sum(int(r["logical_failures"]) for r in aligned_treat)

    return {
        "experiment_id": experiment_id,
        "comparison_id": comparison_id,
        "independent_units": n_units,
        "matched_units": n_units,
        "control_ler": eff["control_ler"],
        "treatment_ler": eff["treatment_ler"],
        "absolute_ler_difference": eff["absolute_ler_difference"],
        "absolute_ler_reduction": eff["absolute_ler_reduction"],
        "relative_ler_reduction": eff["relative_ler_reduction_pct"],
        "cohen_dz": eff["cohen_dz"],
        "confidence_level": float(confidence_level),
        "confidence_interval_method": "paired_trajectory_bca_bootstrap",
        "confidence_interval": list(bca["confidence_interval"]),
        "bca_detail": bca,
        "percentile_confidence_interval": list(pct["confidence_interval"]),
        "student_t_confidence_interval": list(t_ci["confidence_interval"]),
        "pooled_descriptive_binomial": {
            "control": pooled_binomial_descriptive_ci(c_fails, c_shots, confidence=confidence_level),
            "treatment": pooled_binomial_descriptive_ci(t_fails, t_shots, confidence=confidence_level),
        },
        "hypothesis_test": w_res["hypothesis_test"],
        "hypothesis_test_status": w_res["status"],
        "hypothesis_test_fallback_used": bool(w_res["fallback_used"]),
        "wilcoxon_has_ties": bool(w_res.get("has_ties", False)),
        "wilcoxon_tie_aware_exact": bool(w_res.get("tie_aware_exact", False)),
        "wilcoxon_statistic": float(w_res["statistic"]),
        "raw_p_value": float(w_res["p_value"]),
        "holm_adjusted_p_value": None,
        "hypothesis_family": str(hypothesis_family),
        "is_exploratory": bool(is_exploratory),
        "bootstrap_seed": int(bootstrap_seed),
        "bootstrap_resamples": int(n_resamples),
        "stimulus_match_verified": bool(stimulus_match_verified),
        "source_git_sha": str(source_git_sha),
    }


def apply_declared_holm_adjustments(
    comparisons: Sequence[Dict[str, Any]],
    families_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Group comparisons by declared `hypothesis_family` and apply Holm-Bonferroni per family."""
    by_family: Dict[str, List[Dict[str, Any]]] = {}
    for cmp_obj in comparisons:
        by_family.setdefault(cmp_obj["hypothesis_family"], []).append(cmp_obj)

    family_summaries: Dict[str, Any] = {}
    for fam_name, items in by_family.items():
        p_map = {f"{it['experiment_id']}_{it['comparison_id']}": float(it["raw_p_value"]) for it in items}
        is_exp = any(bool(it.get("is_exploratory", False)) for it in items) or fam_name == "secondary_comparisons"
        adj = holm_bonferroni(
            p_map,
            family_name=fam_name,
            is_exploratory=is_exp,
            families_config=families_config,
            require_declared_family=True,
        )
        for it in items:
            key = f"{it['experiment_id']}_{it['comparison_id']}"
            it["holm_adjusted_p_value"] = float(adj["adjusted_p_values"][key])
        family_summaries[fam_name] = adj
    return family_summaries


def render_statistical_report_markdown(
    comparisons: Sequence[Dict[str, Any]],
    family_summaries: Dict[str, Any],
    source_git_sha: str,
) -> str:
    """Render clean Markdown audit report for statistical validation and tables."""
    lines = [
        "# AVID Statistical Analysis Report",
        "",
        f"- **Source Git SHA:** `{source_git_sha}`",
        "- **Inferential Unit:** Independent simulated trajectories (`matched_units == independent_units`), never individual shots.",
        "- **Primary Inferential CI:** Trajectory-level BCa bootstrap (`10,000` resamples, `seed=2026`).",
        "- **Paired Hypothesis Test:** Two-sided Wilcoxon signed-rank test (no silent substitution by Student-t).",
        "- **Descriptive Pooled Interval:** Shot-level Clopper-Pearson binomial CI (explicitly labeled as descriptive under independence).",
        "",
        "## Comparison Table",
        "",
        "| Experiment | Comparison | Family | N (Matched) | Ctrl LER | Treat LER | Diff (T-C) | Rel Red (%) | BCa 95% CI (T-C) | Test | Raw p | Holm p |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | ---: | ---: |",
    ]
    for c in comparisons:
        lo, hi = c["confidence_interval"]
        hp = "exploratory" if c.get("is_exploratory") else f"{c['holm_adjusted_p_value']:.6f}"
        lines.append(
            f"| {c['experiment_id']} | {c['comparison_id']} | {c['hypothesis_family']} | "
            f"{c['matched_units']} | {c['control_ler']:.5f} | {c['treatment_ler']:.5f} | "
            f"{c['absolute_ler_difference']:+.5f} | {c['relative_ler_reduction']:+.2f}% | "
            f"[{lo:+.5f}, {hi:+.5f}] | {c['hypothesis_test']} ({c['hypothesis_test_status']}) | "
            f"{c['raw_p_value']:.6f} | {hp} |"
        )

    lines.extend(["", "## Hypothesis Families", ""])
    for fname, fobj in family_summaries.items():
        lines.append(
            f"- **`{fname}`**: method=`{fobj['method']}`, m=`{fobj['m_hypotheses']}`, exploratory=`{fobj['is_exploratory']}`"
        )
    lines.append("")
    return "\n".join(lines)
