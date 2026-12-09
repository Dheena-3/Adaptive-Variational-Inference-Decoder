"""Explicit Hypothesis-Family Multiple Testing Control (`multiple_testing.py`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence
import yaml

from common.paths import RESEARCH_ROOT


def load_hypothesis_families(
    cfg_path: Optional[Path] = None,
) -> Dict[str, Any]:
    path = cfg_path or (RESEARCH_ROOT / "configs" / "hypothesis_families.yaml")
    if not path.is_file():
        return {"families": {}}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {"families": {}}


def holm_bonferroni(
    p_values: Sequence[float] | Mapping[str, float],
    family_name: str,
    is_exploratory: bool = False,
    families_config: Optional[Dict[str, Any]] = None,
    require_declared_family: bool = True,
) -> Dict[str, Any]:
    """Apply Holm-Bonferroni step-down adjustment within a single declared hypothesis family."""
    if not family_name:
        raise ValueError("family_name must be non-empty")

    cfg = families_config if families_config is not None else load_hypothesis_families()
    families = cfg.get("families", {})
    if require_declared_family and families and family_name not in families:
        raise ValueError(f"Undeclared hypothesis family '{family_name}'")

    fam_spec = families.get(family_name, {})
    if isinstance(p_values, Mapping):
        keys = list(p_values.keys())
        raw = [float(p_values[k]) for k in keys]
        declared = fam_spec.get("hypotheses")
        if declared and not is_exploratory:
            missing = set(declared) - set(keys)
            extra = set(keys) - set(declared)
            if missing or extra:
                raise ValueError(
                    f"Family '{family_name}' mismatch: missing={sorted(missing)}, extra={sorted(extra)}"
                )
    else:
        keys = [f"h_{i}" for i in range(len(p_values))]
        raw = [float(p) for p in p_values]

    m = len(raw)
    if m == 0:
        return {
            "family_name": family_name,
            "method": "holm_bonferroni",
            "is_exploratory": bool(is_exploratory),
            "m_hypotheses": 0,
            "raw_p_values": {},
            "adjusted_p_values": {},
            "adjusted_list": [],
        }

    for p in raw:
        if p < 0.0 or p > 1.0:
            raise ValueError(f"Invalid p-value {p}; expected [0, 1]")

    indexed = sorted(enumerate(raw), key=lambda kv: kv[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        scaled = min(1.0, p_val * float(m - rank))
        running_max = max(running_max, scaled)
        adj[orig_idx] = running_max

    return {
        "family_name": family_name,
        "method": "holm_bonferroni" if not is_exploratory else "exploratory_unadjusted_or_secondary",
        "is_exploratory": bool(is_exploratory),
        "m_hypotheses": m,
        "raw_p_values": {k: r for k, r in zip(keys, raw)},
        "adjusted_p_values": {k: a for k, a in zip(keys, adj)},
        "adjusted_list": adj,
    }
