"""Performance Breakdown: Simulated RTL Core, AXI Overhead, Commit Latency & Non-Blocking (`11_performance_and_resources`)."""

from __future__ import annotations

import json
import pytest

from common.paths import RESEARCH_ROOT


@pytest.mark.scientific
@pytest.mark.publication
def test_decoder_simulation_cycles_and_commit_latency_separated() -> None:
    """Verify performance summaries separate RTL core cycles, AXI overhead, and slow-loop commit latency."""
    rtl_rep = RESEARCH_ROOT / "results" / "json" / "group_e_rtl_correctness.json"
    camp_rep = RESEARCH_ROOT / "results" / "json" / "scientific_campaign_summary.json"
    assert rtl_rep.is_file(), f"Missing {rtl_rep}"
    assert camp_rep.is_file(), f"Missing {camp_rep}"

    re = json.loads(rtl_rep.read_text(encoding="utf-8"))
    # Simulation timings only — explicitly distinguished from unmeasured physical FPGA silicon
    assert float(re["clock_period_ns"]) == 4.0
    e10 = re["gates"]["E10_cycle_budget_latency_law"]
    k3_idx = e10["k_list"].index(3)
    assert int(e10["core_cycles"][k3_idx]) == 17
    assert int(e10["axis_cycles"][k3_idx]) > int(e10["core_cycles"][k3_idx])
    assert int(re["gates"]["E11_weight_update_interference"]["max_abs_delta_cycles"]) == 0

    e7 = json.loads(camp_rep.read_text(encoding="utf-8"))["experiments"]["EXP-07"]
    for sub_k in ("nominal_stream", "burst_stress"):
        sub = e7[sub_k]
        assert float(sub["bp_core_cycles_mean"]) < float(sub["axis_total_cycles_mean"])
        assert float(sub["slow_loop_cpu_utilization_10ms_pct"]) < 50.0
        assert sub["commit_cycles_p50"] > 0.0 and sub["commit_cycles_max"] >= sub["commit_cycles_p95"]
        assert sub["epoch_commit_reconciled"] is True
        assert sub["dropped_events"] == 0
