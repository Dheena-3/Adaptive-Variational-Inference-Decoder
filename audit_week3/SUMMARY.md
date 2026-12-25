# Week 3: dataset audit and calibration trace (audited code: a832073)
Open: logical_z/logical_x use swapped qubit sets (owner decision pending).
Bayes fields pass with per-round rates. Trace patch is logging-only.
ref_corr is matched to the true label; it is not a decoder output.

## task1_verification_log.txt

```
== PINS ==
repo HEAD            : a8320734a57eb6d979ef089e8a1979dca318c69e
dataset_version      : avid-dq-v1.0.0
manifest git_commit  : 861a84881c3115a3256c075b4849d86b733557cf
manifest artifacts   : 152
python               : 3.12.3   sample seed=20261220 per_cell=100
trajectories.csv git_commit values: ['082cf42eb2cafc660a2248134601e8080e39916f']
[PASS] pin: dataset_version is avid-dq-v1.0.0
[WARN] pin: manifest commit equals trajectories.csv commit :: manifest=861a8488 trajectories.csv=['082cf42e'] (may be two different generator revisions; ask Tirtha which is authoritative)
[PASS] hash: 152 manifest files re-hashed :: mismatch=[] missing=[]
[PASS] leakage: no truth-only column in inputs file :: found=[]
inputs rows read: 393216, trajectories: 96
[PASS] order: rounds contiguous from 0 in every trajectory (all rows) :: bad=[] n=0
[PASS] order: s_x_prev/s_z_prev equal previous round's syndrome (all rows) :: bad=[] n=0
[PASS] split: each trajectory lies in exactly one partition :: bad=[]
trajectory counts per partition: {'train': 48, 'val': 16, 'test': 32}
[PASS] split: trajectories.csv partitions agree with inputs file
[PASS] split: matches split_manifest.json :: counts={'train': 48, 'val': 16, 'test': 32}

== SAMPLE CELLS (partition, regime): available -> sampled ==
('test', 'burst'): 32768 -> 100
('test', 'correlated'): 32768 -> 100
('test', 'drifting'): 32768 -> 100
('test', 'stationary'): 32768 -> 100
('train', 'burst'): 49152 -> 100
('train', 'correlated'): 49152 -> 100
('train', 'drifting'): 49152 -> 100
('train', 'stationary'): 49152 -> 100
('val', 'burst'): 16384 -> 100
('val', 'correlated'): 16384 -> 100
('val', 'drifting'): 16384 -> 100
('val', 'stationary'): 16384 -> 100
sampled 1200 records; found in inputs 1200, in truth 1200
[PASS] join: every sampled record_id exists in both files
[PASS] join: metadata agrees between inputs and truth files :: bad=[]
syndrome s_x: valid rows 1191, invalid(dropout) rows 9, model scores {'direct': 1184, 'direct^readout_flip': 1191, 'swapped': 905, 'swapped^readout_flip': 912}
[WARN] dropout rows (valid_x=0) carry s_x=0 :: nonzero=['T_CORR_12_R2162'] n=1 of 9
[PASS] syndrome s_x: recomputed from err masks (model=direct^readout_flip) :: matched 1191/1191; fails=[]
syndrome s_z: valid rows 1186, invalid(dropout) rows 14, model scores {'direct': 1175, 'direct^readout_flip': 1186, 'swapped': 900, 'swapped^readout_flip': 908}
[PASS] dropout rows (valid_z=0) carry s_z=0 :: nonzero=[] n=0 of 14
[PASS] syndrome s_z: recomputed from err masks (model=direct^readout_flip) :: matched 1186/1186; fails=[]
logical_z: parity of ez over set -> matches {'{0,3,6}': 1090, '{2,5,8}': 1096, '{0,1,2}': 1200, '{6,7,8}': 1054} of 1200
[FAIL] logical_z: equals parity of ez on a valid logical operator :: 100% matches only for ['{0,1,2}'] (set is not a logical operator for this error type: X/Z convention mismatch)
logical_x: parity of ex over set -> matches {'{0,3,6}': 1200, '{2,5,8}': 1159, '{0,1,2}': 1166, '{6,7,8}': 1179} of 1200
[FAIL] logical_x: equals parity of ex on a valid logical operator :: 100% matches only for ['{0,3,6}'] (set is not a logical operator for this error type: X/Z convention mismatch)
[FAIL] logical_z uses the AVID daemon convention (parity on qubits 0,3,6)
[PASS] joint_logical_class is a deterministic function of logical_z, logical_x :: encoding=['lz+2*lx']
[PASS] physical_weight_{z,x} equals popcount of error masks :: bad=[] n=0
[PASS] ref_corr_z: cancels the OBSERVED syndrome s_x (validity of a reference correction) :: bad=[] n=0
   info: ref_corr_z is minimum-weight in its coset for 1198/1200 records
   info: ref_corr_z is a decoder output, not the true error: among 1193 records where it cancels the true syndrome, logical failures = 51 (correct convention) vs 0 (parity set the dataset labels use)
[PASS] ref_corr_x: cancels the OBSERVED syndrome s_z (validity of a reference correction) :: bad=[] n=0
   info: ref_corr_x is minimum-weight in its coset for 1199/1200 records
   info: ref_corr_x is a decoder output, not the true error: among 1189 records where it cancels the true syndrome, logical failures = 17 (correct convention) vs 0 (parity set the dataset labels use)

== SUMMARY ==
PASS=17  FAIL=3  WARN=2
OVERALL: FAIL
```

## task1_bayes_per_round_log.txt

```
stationary  same data 98304/98304  floor epochs 384/384  posteriors 298/298
correlated  same data 98304/98304  floor epochs 384/384  posteriors 296/296
burst       same data 98304/98304  floor epochs 384/384  posteriors 298/298
drifting    same data 98304/98304  floor epochs 384/384  posteriors 299/299
OVERALL: PASS
```

## trace_single_r2d2.txt

```
CALIBRATION-TO-CORRECTION TRACE   scenario=alias_single_hot_matched  controller=avid_r2d2  seed=6000
Path: daemon-internal record lab_sl[16][2] (NOT the Python CalibrationRecord).  Calibration-mode=off => trace field calibration_id='cal_none' is expected;
      the labelled path is controlled by --calibration-labels/--calibration-rule.

== 1. LABELLED COUNTS n(s,l) ==
[PASS] counts sum to labels requested: 512 vs 512
  s   n(l=0) n(l=1)  P(l=1|s)  majority
  0x00    393      0    0.000    0
  0x01      3      5    0.625    1
  0x02      9      2    0.182    0
  0x03     12      0    0.000    0
  0x04      4     38    0.905    1
  0x05      5      0    0.000    0
  0x06     23      1    0.042    0
  0x07      1      2    0.667    1
  0x08      2      1    0.333    0
  0x0a      1      0    0.000    0
  0x0c      8      1    0.111    0
  0x0d      1      0    0.000    0

== 2. SELECTED RULE ==
  rule=hybrid_ab  use_hybrid_fit=True  label_flip=0.0  calibration_seed=100006000
  veto mask raw=0x107c effective in estimator=0x107c

== 3. ESTIMATOR WEIGHTS -> RTL WEIGHT UPDATE (per epoch; Q7.8 = raw/256) ==
  epoch hw_epoch acked cycles  q78_z[0..8]
      0        2 True      40  [1190, 819, 1097, 639, 564, 1138, 660, 1076, 1283]
      1        3 True      40  [1186, 918, 1151, 796, 359, 636, 846, 1022, 1146]
      2        4 True      40  [1237, 827, 1035, 589, 593, 1033, 611, 793, 1225]
      3        5 True      40  [1207, 834, 1013, 622, 593, 1032, 643, 1142, 1280]
      4        6 True      40  [1256, 861, 1037, 619, 576, 1053, 639, 834, 1293]
      5        7 True      40  [1225, 813, 1008, 631, 583, 1034, 640, 1151, 1252]
  ... 17 epochs in total
[PASS] weights log and trace have the same epoch count: 17 vs 17
[PASS] checksum_after(epoch k) == checksum_before(epoch k+1)
[PASS] on acknowledged commits, checksum changes exactly when the Q7.8 weights change
  commits acknowledged: 17/17; commit cycles seen: [40]

== 4. FINAL CORRECTION (RTL output) vs LABELLED MAJORITY ==
  per syndrome: class of the RTL's Z correction = parity of cz on qubits {0,3,6}
  s   rounds  RTL class1 frac  static class1 frac  label majority
  0x00   3137      0.000           0.000            0
  0x01     60      1.000           1.000            1
  0x02    132      0.000           0.000            0
  0x03     48      0.000           0.000            0
  0x04    333      1.000           1.000            1
  0x05     28      0.000           0.000            0
  0x06    210      0.000           0.000            0
  0x08     48      0.000           0.000            0
  0x0a     36      0.000           0.000            0
  0x0c     40      0.000           0.000            0
  first rounds at syndrome 0x4 (Z3 single vs Z4Z5 pair alias):
    round 7: true err_z=000001000 RTL cz=000001000 static=000001000 z_fail=0 hw_epoch=1
    round 11: true err_z=110000000 RTL cz=000001000 static=000001000 z_fail=1 hw_epoch=1
    round 16: true err_z=000001000 RTL cz=000001000 static=000001000 z_fail=0 hw_epoch=1
    round 21: true err_z=000001000 RTL cz=000001000 static=000001000 z_fail=0 hw_epoch=1
    round 26: true err_z=001000000 RTL cz=000001000 static=000001000 z_fail=0 hw_epoch=1

  decision at 0x4 by hardware weight epoch (hw_epoch 1 = boot weights, >=2 = after a labelled-fit commit):
  hw_epoch  rounds@0x4  RTL class1 frac  z_fail
         1         12        1.000      1
         2         13        1.000      3
         3         22        1.000      0
         4         19        1.000      1
         5         22        1.000      1
         6         21        1.000      2
         7         21        1.000      4
         8         25        1.000      1

  rounds logged 4096; with truth 4096; RTL z_fail rate 3.1006%; static-decoder fail rate 3.1006% (parity-set test, informational)
  last trace line: cum_static_fail=127 cum_avid_fail=127 rounds=4096
[PASS] rounds-log RTL failures (127) == trace cum_avid_fail (127)
[PASS] rounds-log static failures by parity test (127) == trace cum_static_fail (127)

OVERALL: PASS (internal consistency)
```

## trace_pair_r2d2.txt

```
CALIBRATION-TO-CORRECTION TRACE   scenario=correlated_noise  controller=avid_r2d2  seed=6000
Path: daemon-internal record lab_sl[16][2] (NOT the Python CalibrationRecord).  Calibration-mode=off => trace field calibration_id='cal_none' is expected;
      the labelled path is controlled by --calibration-labels/--calibration-rule.

== 1. LABELLED COUNTS n(s,l) ==
[PASS] counts sum to labels requested: 512 vs 512
  s   n(l=0) n(l=1)  P(l=1|s)  majority
  0x00    390      2    0.005    0
  0x01      3      5    0.625    1
  0x02     10      0    0.000    0
  0x03     12      0    0.000    0
  0x04     34      9    0.209    0
  0x05      5      0    0.000    0
  0x06     25      0    0.000    0
  0x07      2      1    0.333    0
  0x08      2      0    0.000    0
  0x0a      1      0    0.000    0
  0x0c      9      1    0.100    0
  0x0d      1      0    0.000    0

== 2. SELECTED RULE ==
  rule=hybrid_ab  use_hybrid_fit=True  label_flip=0.0  calibration_seed=100006000
  veto mask raw=0x106c effective in estimator=0x106c

== 3. ESTIMATOR WEIGHTS -> RTL WEIGHT UPDATE (per epoch; Q7.8 = raw/256) ==
  epoch hw_epoch acked cycles  q78_z[0..8]
      0        2 True      40  [1228, 824, 1144, 1114, 248, 259, 1181, 614, 684]
      1        3 True      40  [1279, 851, 1156, 1125, 245, 256, 1184, 614, 673]
      2        4 True      40  [1260, 879, 1139, 1096, 248, 259, 1179, 608, 652]
      3        5 True      40  [1246, 951, 1070, 932, 216, 226, 978, 702, 774]
      4        6 True      40  [1271, 900, 1034, 1087, 221, 231, 1151, 715, 1160]
      5        6 False      0  [1271, 900, 1034, 1087, 221, 231, 1151, 715, 1160]
  ... 17 epochs in total
[PASS] weights log and trace have the same epoch count: 17 vs 17
[PASS] checksum_after(epoch k) == checksum_before(epoch k+1)
[PASS] on acknowledged commits, checksum changes exactly when the Q7.8 weights change
  commits acknowledged: 14/17; commit cycles seen: [0, 40]

== 4. FINAL CORRECTION (RTL output) vs LABELLED MAJORITY ==
  per syndrome: class of the RTL's Z correction = parity of cz on qubits {0,3,6}
  s   rounds  RTL class1 frac  static class1 frac  label majority
  0x00   3122      0.000           0.000            0
  0x01     60      1.000           1.000            1
  0x02    138      0.000           0.000            0
  0x03     51      0.000           0.000            0
  0x04    348      0.040           1.000            0
  0x05     28      0.000           0.000            0
  0x06    204      0.000           0.000            0
  0x08     51      0.000           0.000            0
  0x0a     36      0.000           0.000            0
  0x0c     37      0.000           0.000            0
  first rounds at syndrome 0x4 (Z3 single vs Z4Z5 pair alias):
    round 6: true err_z=000110000 RTL cz=000001000 static=000001000 z_fail=1 hw_epoch=1
    round 7: true err_z=000001000 RTL cz=000001000 static=000001000 z_fail=0 hw_epoch=1
    round 11: true err_z=110000000 RTL cz=000001000 static=000001000 z_fail=1 hw_epoch=1
    round 16: true err_z=000001000 RTL cz=000001000 static=000001000 z_fail=0 hw_epoch=1
    round 26: true err_z=001000000 RTL cz=000001000 static=000001000 z_fail=0 hw_epoch=1

  decision at 0x4 by hardware weight epoch (hw_epoch 1 = boot weights, >=2 = after a labelled-fit commit):
  hw_epoch  rounds@0x4  RTL class1 frac  z_fail
         1         14        1.000      8
         2          5        0.000      3
         3         19        0.000      6
         4         27        0.000      4
         5         12        0.000      3
         6         42        0.000      5
         7         23        0.000      5
         8         79        0.000      19

  rounds logged 4096; with truth 4096; RTL z_fail rate 3.8574%; static-decoder fail rate 8.5449% (parity-set test, informational)
  last trace line: cum_static_fail=350 cum_avid_fail=158 rounds=4096
[PASS] rounds-log RTL failures (158) == trace cum_avid_fail (158)
[PASS] rounds-log static failures by parity test (350) == trace cum_static_fail (350)

OVERALL: PASS (internal consistency)
```

## Task 17
Calibrated runs used labels from alias_single_hot_matched for every trajectory.
With matched labels: test 5.70% -> 3.87%, held-out 10.85% -> 5.49%.

## Reproduce (from repo root)
    python3 audit_week3/verify_avid_dq_export.py --root . --out /tmp/check
    python3 audit_week3/verify_bayes_per_round.py --audit audit_week3 --ids audit_week3/task1_sample_record_ids.csv
    bash audit_week3/task17_label_check.sh
    bash calibration_to_correction_trace/check_trace.sh
