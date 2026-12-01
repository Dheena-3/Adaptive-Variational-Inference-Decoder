"""Unified layer/repo path resolver for `research_tests/` (`paths.py`).

Supports both unified-repository execution (on `AVID_EPJ_Patches` where all 5 layers reside
in `REPO_ROOT`) and optional multi-worktree execution when `AVID_LAYERS_ROOT/layer{1..5}` exists.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

RESEARCH_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = RESEARCH_ROOT.parent


def resolve_layers_root() -> Path:
    env_root = os.environ.get("AVID_LAYERS_ROOT")
    if env_root:
        cand = Path(env_root).resolve()
        if cand.is_dir():
            return cand
    return REPO_ROOT


def layer_root(layer_name: str) -> Path:
    """Return directory holding `layer_name` (falls back cleanly to unified `REPO_ROOT`)."""
    base = resolve_layers_root()
    cand = base / layer_name
    markers: Dict[str, str] = {
        "layer1": "simulation/stimulus/noise_generator.py",
        "layer2": "checkpoints/v2/r2d2_v2_trained.bin",
        "layer3": "layer3/inference/posterior_estimator.py",
        "layer4": "emulator/bridge/src/cosim_bridge_main.cpp",
        "layer5": "firmware/rtl/top/aa_qec_top.sv",
    }
    marker = markers.get(layer_name, "")
    if cand.is_dir() and (not marker or (cand / marker).exists()):
        return cand
    return REPO_ROOT
