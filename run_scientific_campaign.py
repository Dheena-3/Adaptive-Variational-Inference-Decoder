#!/usr/bin/env python3
"""Repository-root entry point delegating to `research_tests/09_scientific_experiments/run_scientific_campaign.py`."""

from __future__ import annotations

from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
TARGET = ROOT / "research_tests" / "09_scientific_experiments" / "run_scientific_campaign.py"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
runpy.run_path(str(TARGET), run_name="__main__")
