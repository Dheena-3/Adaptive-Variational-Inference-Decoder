import sys,os,json,subprocess,time,tempfile,numpy as np
sys.path.insert(0,'/w/frozen/verification/sachin/roadmap/pipeline_tests'); import exact_model as em
os.chdir('/w/frozen')
def wait_for_socket(br, sock, deadline_s=30.0):
    end = time.monotonic() + deadline_s
    while not os.path.exists(sock):
        rc = br.poll()
        if rc is not None:
            err = (br.stderr.read() if br.stderr else '').strip()
            raise RuntimeError(f'bridge exited with code {rc} before creating {sock}: {err}')
        if time.monotonic() >= end:
            br.kill()
            br.wait()
            err = (br.stderr.read() if br.stderr else '').strip()
            raise TimeoutError(f'bridge did not create {sock} within {deadline_s}s: {err}')
        time.sleep(0.05)
def run(sc,stim,truth,mode,seed,extra,tag):
    with tempfile.TemporaryDirectory(prefix=f'avid_scramble_{tag}_') as run_dir:
        sock=os.path.join(run_dir,'bridge.sock')
        m=os.path.join(run_dir,f'{tag}.json')
        t=os.path.join(run_dir,f'{tag}.trace')
        br=subprocess.Popen(['emulator/bridge/build/avid_cosim_bridge','--socket',sock],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True)
        try:
            wait_for_socket(br, sock)
            r=subprocess.run(['software/build_native/avid_daemon','--backend','sim','--socket',sock,'--scenario',sc,'--controller-mode',mode,'--rounds','4096','--window','256','--seed',str(seed),'--stim-bin',stim,'--truth-bin',truth,'--metrics-out',m,'--trace-out',t]+extra,capture_output=True,text=True,timeout=900)
        finally:
            if br.poll() is None:
                br.kill()
                br.wait()
            if os.path.exists(sock):
                os.remove(sock)
        assert r.returncode==0,r.stderr[-500:]
        d=json.load(open(m))
        keep=('epoch','commit_requested','commit_acked','hw_epoch','checksum_before','checksum_after')
        tr=[{k:e.get(k) for k in keep} for e in map(json.loads,open(t))]
        return d,tr
with tempfile.TemporaryDirectory(prefix='avid_scramble_stim_') as D:
    for SC in ('correlated_noise','alias_single_hot_matched'):
        meta=em.write_stimulus(SC,4096,90001,D,kinds=('sidecar',))
        stim=f"{D}/{meta['files']['sidecar']['path']}"; real=f"{D}/{meta['files']['sidecar']['truth']['path']}"
        fake=os.path.join(D,'fake.u16'); np.random.default_rng(7).permutation(np.fromfile(real,'<u2')).tofile(fake)
        for mode in ('static','joint_dp_proj','avid_r2d2'):
            for label,extra in (('no-cal',[]),('cal256',['--calibration-mode','off','--calibration-labels','256','--calibration-seed','5'])):
                a,ta=run(SC,stim,real,mode,90001,extra,'a'); b,tb=run(SC,stim,fake,mode,90001,extra,'b')
                f=lambda d:(d.get('raw_avid_z_failures'),d.get('raw_static_b0_failures'))
                print(SC,mode,label,'weights_identical=',ta==tb,'epochs=',len(ta),'weight_updates=',len({e['checksum_after'] for e in ta}),'failures real',f(a),'scrambled',f(b),a.get('scoring_source'))
