#!/usr/bin/env bash
# Reproduces Task 17 and repeats the calibrated arm with matched labels. About 2 builds + 64 short runs.
set -e
git clone https://github.com/Rajni4746/Adaptive-Variational-Inference-Decoder.git ~/task17_repo
cd ~/task17_repo && git checkout origin/task18-final-handover
cmake -S software -B /tmp/bd -DCMAKE_BUILD_TYPE=Release && cmake --build /tmp/bd --target avid_daemon -j4
cmake -S emulator/bridge -B /tmp/bb -DCMAKE_BUILD_TYPE=Release && cmake --build /tmp/bb --target avid_cosim_bridge -j4
cat > /tmp/t17.py <<'PY'
import csv,hashlib,json,subprocess,sys,os,time,collections
from pathlib import Path
sys.path.insert(0,'.')
from simulation.stimulus.canonical_stream import generate_canonical_stimulus,export_stimulus_bundle
P=Path('research_manuscript/10_integration_sprint/2026-12-17')
MATCH={'stationary':'stationary_noise','hot_pair':'correlated_noise','heldout_pair_12_67':'heldout_multi_pair_12_67',
 'gradual_drift':'slowly_drifting_noise','abrupt_switch':'abrupt_drift'}
ALIAS='alias_single_hot_matched'
arms=[('r2d2','avid_r2d2','veto',0,ALIAS),('r2d2_scen','avid_r2d2','veto',0,None),('cal_orig','avid_r2d2','hybrid_ab',256,ALIAS),('cal_matched','avid_r2d2','hybrid_ab',256,None)]
F=collections.Counter(); N=collections.Counter(); hashok=0
for p in csv.DictReader(open(P/'provenance/benchmark_stimulus_register.csv')):
    tid,fam,seed=p['trajectory_id'],p['noise_family'],int(p['seed'])
    b=generate_canonical_stimulus(tid,seed=seed,num_rounds=4096,noise_family=fam,readout_flip_prob=0.0,dropout_prob=0.0)
    x=export_stimulus_bundle(b,Path('/tmp/stim')/tid)
    hashok+=all(hashlib.sha256(Path(x[k]).read_bytes()).hexdigest()==p[h] for k,h in(('bin','stimulus_sha256'),('truth_u16','truth_sha256')))
    for name,mode,rule,lab,sc in arms:
        sock=f'/tmp/t17.sock'; 
        if os.path.exists(sock): os.remove(sock)
        br=subprocess.Popen(['/tmp/bb/avid_cosim_bridge','--socket',sock,'--max-clients','1'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        for _ in range(200):
            if os.path.exists(sock): break
            time.sleep(0.02)
        m='/tmp/t17.json'
        subprocess.run(['/tmp/bd/avid_daemon','--backend','sim','--socket',sock,'--scenario',sc or MATCH[fam],'--controller-mode',mode,'--controller-model-version','2',
          '--calibration-mode','off','--calibration-labels',str(lab),'--calibration-rule',rule,'--calibration-seed',str(100000000+seed),'--rounds','4096','--window','256','--seed',str(seed),
          '--stim-bin',str(x['bin']),'--truth-bin',str(x['truth_u16']),'--metrics-out',m],check=True,capture_output=True)
        br.kill(); br.wait()
        d=json.load(open(m)); k=(p['partition'],name); F[k]+=d['raw_avid_z_failures']; N[k]+=4096
        F[p['partition'],fam,name]+=d['raw_avid_z_failures']; N[p['partition'],fam,name]+=4096
print('stimulus hashes matching the register:',hashok,'/ 16')
for k in sorted(F): print(*k,F[k],f'{100*F[k]/N[k]:.3f}%')
PY
python3 /tmp/t17.py | tee ~/task17_label_check.log
