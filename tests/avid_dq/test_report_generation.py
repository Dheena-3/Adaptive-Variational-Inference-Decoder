"""Integration test verifying all 4 consolidated AVID-DQ reports and per-WP reports."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test

REPORT_FILES = (
    "AVID_DQ_FINAL_CONSOLIDATED_REPORT.md",
    "AVID_DQ_EXECUTIVE_SUMMARY.md",
    "AVID_DQ_PROTOCOL_AND_CORRECTIONS.md",
    "AVID_DQ_STATISTICAL_EVIDENCE_MATRIX.md",
)


def test_consolidated_reports_and_hygiene() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    ds_root = ctx["dataset_root"]

    for fname in REPORT_FILES:
        rp = ds_root / "reports" / fname
        assert rp.is_file(), f"Missing consolidated report: {fname}"
        txt = rp.read_text(encoding="utf-8")
        assert len(txt.strip()) > 200
        assert "file:///home/" not in txt
        # Validate no ASCII control chars (<32 except newline)
        assert not any(ord(ch) < 32 and ch != "\n" for ch in txt), f"Control character found in {fname}"

    wp4_summary = ds_root / "wp4_google_external_validation" / "results" / "wp4_validation_summary.json"
    if wp4_summary.is_file():
        final_txt = (ds_root / "reports" / "AVID_DQ_FINAL_CONSOLIDATED_REPORT.md").read_text(encoding="utf-8")
        exec_txt = (ds_root / "reports" / "AVID_DQ_EXECUTIVE_SUMMARY.md").read_text(encoding="utf-8")
        assert "## 4. WP4" in final_txt
        assert "WP4 External Validation" in exec_txt

    wp5_summary = ds_root / "wp5_six_model_ablation" / "results" / "wp5_ablation_summary.json"
    if wp5_summary.is_file():
        final_txt = (ds_root / "reports" / "AVID_DQ_FINAL_CONSOLIDATED_REPORT.md").read_text(encoding="utf-8")
        exec_txt = (ds_root / "reports" / "AVID_DQ_EXECUTIVE_SUMMARY.md").read_text(encoding="utf-8")
        assert "## 5. WP5" in final_txt
        assert "WP5 Six-Model Ablation" in exec_txt

    for wp_dir_key, rp_name in (("wp1_dir", "WP1_REPORT.md"), ("wp2_dir", "WP2_REPORT.md"), ("wp3_dir", "WP3_REPORT.md")):
        wp_rp = ctx[wp_dir_key] / rp_name
        assert wp_rp.is_file()
        assert "file:///home/" not in wp_rp.read_text(encoding="utf-8")
