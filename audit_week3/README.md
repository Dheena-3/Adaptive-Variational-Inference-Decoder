Run from repo root:
python3 audit_week3/verify_avid_dq_export.py --root . --out /tmp/check
python3 audit_week3/verify_ambiguity_fields.py --root . --ids audit_week3/task1_sample_record_ids.csv --out /tmp/check
Note: the earlier reading of ref_corr as a decoder output is wrong; it is matched to the true label.
