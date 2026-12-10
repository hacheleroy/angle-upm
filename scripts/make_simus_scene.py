"""Generate the four moving targets and static clutter with PyMUST SIMUS.

No target positions or thresholds are selected from the reconstructed outputs.
The tissue realization matches the legacy fixture; RF is independently simulated.
"""
from __future__ import annotations
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from angle_upm.beamform import Acquisition
from angle_upm.simus import simulate_points


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=0)
    a=p.parse_args();a.out.parent.mkdir(parents=True,exist_ok=True)
    targets=[dict(x0=x*1e-3,z0=z*1e-3,vx=0.,vz=v*1e-3,amp=1.) for x,z,v in [(-.8,10.85,8),(.4,11.15,-6),(1.2,10.9,6),(1.32,10.9,6)]]
    rng=np.random.default_rng(a.seed)
    xx=rng.uniform(-.003,.003,150);zz=rng.uniform(.008,.014,150);aa=20*rng.standard_normal(150)
    tissue=[dict(x0=float(x),z0=float(z),vx=0.,vz=0.,amp=float(amp)) for x,z,amp in zip(xx,zz,aa)]
    protocol={'targets':targets,'static_scatterers':tissue,'frames':40,'frame_rate_hz':1000.,'seed':a.seed,
              'noise_relative_to_isolated_A_RF_peak':.02,'tx_error_ns':0,
              'solver':'PyMUST SIMUS','bandwidth_percent':75.,'transmit_cycles':1.5,'element_width_m':80e-6,
              'note':'Fixed scene; no reconstruction-dependent selection. Additive real RF noise uses an explicit isolated-target peak reference.'}
    protocol_path=a.out.with_name(a.out.stem+'_protocol.json')
    old=json.loads(protocol_path.read_text()) if protocol_path.exists() else None
    if old is not None and old!=protocol:raise RuntimeError('Existing simulation cache has a different protocol')
    protocol_path.write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf8')
    started=time.perf_counter();acq=Acquisition()
    # Generate the complete scene directly at every frame: no approximated mixing
    # of RF with differing automatically chosen SIMUS frequency grids.
    noiseless_path=a.out.with_name(a.out.stem+'_noiseless.npy')
    if noiseless_path.exists():
        rf=np.load(noiseless_path)
        metadata=json.loads(a.out.with_name(a.out.stem+'_simulator.json').read_text())
    else:
        rf,metadata=simulate_points(acq,tissue+targets,40,1000.,progress=lambda f,n:print(f'SIMUS scene frame {f}/{n}',flush=True))
        np.save(noiseless_path,rf)
        a.out.with_name(a.out.stem+'_simulator.json').write_text(json.dumps(metadata,indent=2)+'\n')
    reference,_=simulate_points(acq,[targets[0]],1,1000.)
    reference_peak=float(np.max(abs(reference)));noise_sd=.02*reference_peak
    for frame in range(40):rf[...,frame]+=noise_sd*rng.standard_normal(rf.shape[:-1]).astype(np.float32)
    np.save(a.out,rf)
    truth={'targets':targets,'frame_rate_hz':1000.,'frames':40,'tx_error_ns':0,'shape':list(rf.shape),
           'solver':'PyMUST SIMUS','simulation_metadata':metadata,'noise_sd':noise_sd,'noise_reference_RF_peak':reference_peak,
           'static_scatterers':150,'static_reflectivity_sd':20.,'protocol_sha256':hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
           'RF_sha256':hashlib.sha256(a.out.read_bytes()).hexdigest(),'elapsed_s':time.perf_counter()-started}
    a.out.with_suffix('.json').write_text(json.dumps(truth,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in truth.items() if k not in ['targets','simulation_metadata']},indent=2),flush=True)

if __name__=='__main__':main()
