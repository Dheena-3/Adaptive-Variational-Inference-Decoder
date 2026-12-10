# Baseline of the current stack on the five tests

Run on 9 Dec 2026 with `adapter_daemon.py` on branch commit e29f383 (daemon 3e75ef7 plus the analysis options, merged with upstream 7899c4e), on the public dry-run seeds from 7000, C++ mirror backend (T5 also on the native Verilator bridge). Each block is the unedited output of the checker.

```
$ python3 t1_matched_alias_trap.py check --results results/t1.results.jsonl
T1: matched alias trap
  [PASS        ] C1 same histogram: exact model: max |dP(s)| = 2.2e-16 (limit 1e-9)
  [PASS        ] C2 truth scoring: scoring sources ['generator_truth']
  [PASS        ] C3 static LER correlated_noise: measured 8.844% vs exact 8.828% (z = +0.2, limit 4)
  [PASS        ] C3 static LER alias_single_hot_matched: measured 3.177% vs exact 3.273% (z = -1.9, limit 4)
  [PASS        ] C4 pair gain joint_dp_proj: -49.7% [-51.2, -48.0], rule: upper CI < -30%, n = 30
  [PASS        ] C4 pair gain avid_r2d2: -50.3% [-51.6, -48.9], rule: upper CI < -30%, n = 30
  [PASS        ] C5 single harm joint_dp_proj: +206.6% [+198.2, +214.2], rule: lower CI > +100%, n = 30
  [PASS        ] C5 single harm avid_r2d2: +210.4% [+201.4, +219.2], rule: lower CI > +100%, n = 30
  => PASS
(exit code 0)
```

```
$ python3 t2_commit_delay_edge.py check --expect stock --results results/t2.results.jsonl
T2: commit delay vs window (expect stock)
  [PASS        ] W=256 D=0 commits normal: commits 39-42 of 43 epochs (need >= 22)
  [PASS        ] W=256 D=256 commits normal: commits 38-41 of 43 epochs (need >= 22)
  [PASS        ] W=256 D=769 boot-only (documents defect): commits 1-1, adaptive==static in all seeds: True
  [PASS        ] W=256 D=1500 boot-only (documents defect): commits 1-1, adaptive==static in all seeds: True
  [PASS        ] W=256 D=5000 boot-only (documents defect): commits 1-1, adaptive==static in all seeds: True
  [PASS        ] W=1024 D=0 commits normal: commits 11-11 of 10 epochs (need >= 5)
  [PASS        ] W=1024 D=1024 commits normal: commits 10-10 of 10 epochs (need >= 5)
  [PASS        ] W=1024 D=3073 boot-only (documents defect): commits 1-1, adaptive==static in all seeds: True
  [PASS        ] W=1024 D=5000 boot-only (documents defect): commits 1-1, adaptive==static in all seeds: True
  => PASS
(exit code 0)
```

```
$ python3 t2_commit_delay_edge.py check --expect fixed --results results/t2.results.jsonl
T2: commit delay vs window (expect fixed)
  [PASS        ] W=256 D=0 commits normal: commits 39-42 of 43 epochs (need >= 22)
  [PASS        ] W=256 D=256 commits normal: commits 38-41 of 43 epochs (need >= 22)
  [FAIL        ] W=256 D=257 commits land (fixed): commits 3-6 (need >= 39), adaptive differs from static: True
  [FAIL        ] W=256 D=512 commits land (fixed): commits 3-6 (need >= 39), adaptive differs from static: True
  [FAIL        ] W=256 D=769 commits land (fixed): commits 1-1 (need >= 37), adaptive differs from static: False
  [FAIL        ] W=256 D=1500 commits land (fixed): commits 1-1 (need >= 35), adaptive differs from static: False
  [FAIL        ] W=256 D=5000 commits land (fixed): commits 1-1 (need >= 21), adaptive differs from static: False
  [PASS        ] W=1024 D=0 commits normal: commits 11-11 of 10 epochs (need >= 5)
  [PASS        ] W=1024 D=1024 commits normal: commits 10-10 of 10 epochs (need >= 5)
  [FAIL        ] W=1024 D=1025 commits land (fixed): commits 1-1 (need >= 6), adaptive differs from static: False
  [FAIL        ] W=1024 D=1500 commits land (fixed): commits 1-1 (need >= 6), adaptive differs from static: False
  [FAIL        ] W=1024 D=2048 commits land (fixed): commits 1-1 (need >= 6), adaptive differs from static: False
  [FAIL        ] W=1024 D=3073 commits land (fixed): commits 1-1 (need >= 4), adaptive differs from static: False
  [FAIL        ] W=1024 D=5000 commits land (fixed): commits 1-1 (need >= 3), adaptive differs from static: False
  => FAIL
(exit code 1)
```

```
$ python3 t3_label_veto_heldout.py check --results results/t3.results.jsonl
T3: label veto on held-out aliases (G3)
  [PASS        ] C1 truth scoring: scoring sources ['generator_truth']
  [PASS        ] C2 calibration seeds disjoint: recorded and different from every evaluation seed
  [PASS        ] C3 static LER heldout_alias_single_08: measured 4.426% vs exact 4.527% (z = -2.2, limit 4)
  [PASS        ] C3 static LER heldout_multi_pair_12_67: measured 15.396% vs exact 15.455% (z = -0.7, limit 4)
  [PASS        ] C4 heldout_alias_single_08 joint_dp_proj: -65.8% [-68.2, -62.5] (98.75% interval), rule upper < 0, n = 50
  [PASS        ] C4 heldout_alias_single_08 avid_r2d2: -40.9% [-43.3, -38.5] (98.75% interval), rule upper < 0, n = 50
  [PASS        ] C4 heldout_multi_pair_12_67 joint_dp_proj: -8.7% [-11.9, -5.9] (98.75% interval), rule upper < +2%, n = 50
  [PASS        ] C4 heldout_multi_pair_12_67 avid_r2d2: -6.0% [-8.1, -4.0] (98.75% interval), rule upper < +2%, n = 50
  => PASS
(exit code 0)
```

```
$ python3 t4_truth_scoring.py check --results results/t4.results.jsonl
T4: truth scoring in replay
  [PASS        ] C1 replayed the intended file: every record carries the file hash (compare with the jobs list)
  [FAIL        ] C2 sidecar scoring: scoring sources ['static_output'], expected only 'sidecar'
  [FAIL        ] C3 zeros refused: 60 of 60 runs reported a result with scoring_source in ['static_output']
  [FAIL        ] C3 seqno refused: 60 of 60 runs reported a result with scoring_source in ['seqno_bits']
  => FAIL
(exit code 1)
```

```
$ python3 t5_commit_invariants_rtl.py check --results results/t5.results.jsonl
T5: commit invariants, health check, RTL equivalence
  [PASS        ] I1 hw_epoch monotone, +1 max: 0 of 40 traced runs violate it
  [PASS        ] I2 checksum chain: 0 unaccounted weight changes (checksum changed with no epoch advance); 382 changes are explained by a commit landing between epochs, which the trace does not record
  [PASS        ] I3 landed commits counted: 0 of 40 traced runs: final hw_epoch != weight_bank_commits
  [FAIL        ] I4 silent failure flagged: 20 of 20 runs that never committed after boot did not raise health_flag
  [PASS        ] I5 RTL equals reference: 0 of 20 paired runs differ
  [PASS        ] I6 core cycles K=3: values [17.0]
  => FAIL
(exit code 1)
```
