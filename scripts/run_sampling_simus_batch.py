"""Run the two GPU stages, saving durable status and separate logs.

Uses existing public mouse43 subsets and an existing SIMUS RF file. It does not
modify the original project, data caches or installed environment.
"""
from __future__ import annotations
import argparse,json,os,subprocess,sys,time
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def wait_for_gpu(args,status,save):
    """Conservative load/memory gate; an explicit PID is the reliable job barrier.

    Low utilization alone does not establish that another job has finished: it
    could be in a CPU phase. --wait-pid also waits for that WSL process to exit.
    """
    idle_since=None
    while True:
        if args.not_before and time.time()<datetime.fromisoformat(args.not_before).timestamp():
            status['gpu_gate']={'state':'waiting_for_not_before','not_before':args.not_before};save()
            print('GPU work is held until '+args.not_before,flush=True)
            time.sleep(30)
            continue
        alive=False
        if args.wait_pid:
            try:os.kill(args.wait_pid,0);alive=True
            except ProcessLookupError:pass
            except PermissionError:alive=True
        result=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True)
        if result.returncode:raise RuntimeError('Cannot verify GPU availability: '+result.stderr.strip())
        line=result.stdout.strip().splitlines()[0].split(',')
        util,free=float(line[0]),float(line[1]);now=time.monotonic()
        idle=(not alive and util<=5 and free>=args.min_free_mb)
        idle_since=now if idle and idle_since is None else idle_since if idle else None
        ready=idle_since is not None and now-idle_since>=args.idle_seconds
        status['gpu_gate']={'state':'ready' if ready else 'waiting','utilization_percent':util,'free_memory_mib':free,'wait_pid_alive':alive,'required_idle_seconds':args.idle_seconds};save()
        if ready:return
        print(f'Waiting for GPU: {util:g}% load, {free:g} MiB free; prior PID active={alive}',flush=True)
        time.sleep(15)

def find_mouse43():
    import h5py
    import numpy as np
    candidates=[]
    for pattern in ('*.h5','*.hdf5'):
        for path in (Path.home()/'data').rglob(pattern):
            try:
                with h5py.File(path,'r') as f:
                    if 'raw_data' not in f or 'scan' not in f:continue
                    if int(f.attrs.get('first_frame',-1))!=60000:continue
                    if 'mouse_43' not in str(f.attrs.get('source','')) or f['raw_data'].shape[0]<1200:continue
                    if int(f.attrs.get('frames_downloaded',f['raw_data'].shape[0]))<1200:continue
                    angles=np.degrees(f['scan/polar_angles'][()])
                    if not all(np.any(np.isclose(angles,v,atol=.03)) for v in (-11,0,11)):continue
                    candidates.append((f['raw_data'].shape[1],f['raw_data'].shape[0],path))
            except (OSError,KeyError,ValueError):continue
    if not candidates:raise FileNotFoundError('No existing mouse43 subset beginning at frame 60000 with >=1200 frames and +/-11,0 transmits was found under ~/data')
    return min(candidates,key=lambda v:(v[0],v[1]))[2]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--rf-mouse43',type=Path)
    p.add_argument('--wait-pid',type=int,help='Wait for this existing WSL job process to exit before GPU work')
    p.add_argument('--idle-seconds',type=float,default=120,help='Required continuous low GPU load before each stage')
    p.add_argument('--min-free-mb',type=float,default=12000)
    p.add_argument('--not-before',help='Earliest GPU start as an ISO timestamp with time zone')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);logs=a.out/'gpu_logs';logs.mkdir(exist_ok=True)
    queue_path=a.out/'gpu_queue.json'
    if queue_path.exists() and not a.not_before:
        a.not_before=json.loads(queue_path.read_text()).get('not_before')
    if a.not_before and datetime.fromisoformat(a.not_before).tzinfo is None:
        raise ValueError('--not-before must include its time zone')
    status={'state':'running','stages':{},'started_epoch':time.time()}
    status_path=a.out/'gpu_batch_status.json'
    def save():status_path.write_text(json.dumps(status,indent=2)+'\n')
    save()
    stages=[]
    try:
        rf=a.rf_mouse43 or find_mouse43()
        stages.append(('mouse43_roi',[sys.executable,'-u',str(ROOT/'scripts/run_sampling_roi.py'),'--rf',str(rf),'--reference',str(a.results/'ulm43_1200/arrays.npz'),'--saved-wide',str(a.results/'ulm43_pair_11_iqplain/arrays.npz'),'--out',str(a.out/'mouse43_roi')]))
    except Exception as e:
        status['stages']['mouse43_roi']={'state':'failed','error':str(e)};save()
    stages.append(('simus_sign',[sys.executable,'-u',str(ROOT/'scripts/diagnose_synthetic_sign.py'),'--rf',str(a.out/'simus_scene/rf.npy'),'--mach','required','--out',str(a.out/'simus_sign')]))
    for name,command in stages:
        status['state']='waiting_for_gpu';save()
        wait_for_gpu(a,status,save)
        status['state']='running';save()
        print('Running '+name,flush=True);status['stages'][name]={'state':'running'};save()
        with (logs/f'{name}.log').open('a',buffering=1) as stream:
            result=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT)
        status['stages'][name]={'state':'complete' if result.returncode==0 else 'failed','returncode':result.returncode};save()
        print(name+': '+status['stages'][name]['state'],flush=True)
    status['state']='complete' if all(v['state']=='complete' for v in status['stages'].values()) else 'partial'
    status['elapsed_s']=time.time()-status['started_epoch'];save();print(json.dumps(status,indent=2),flush=True)
    if status['state']!='complete':raise SystemExit(1)

if __name__=='__main__':main()
