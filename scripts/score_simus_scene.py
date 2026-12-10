"""Truth-match the fixed SIMUS direction scene, without tuning detector rules."""
from __future__ import annotations
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from angle_upm.validation import score_target_profile

def write_analysis(arrays,truth_path,out):
    from types import SimpleNamespace
    a=SimpleNamespace(arrays=arrays,truth=truth_path,out=out)
    a.out.mkdir(parents=True,exist_ok=True)
    truth=json.loads(a.truth.read_text());assert truth['solver']=='PyMUST SIMUS'
    rows=[]
    with np.load(a.arrays) as d:
        x=d['profile_x_mm'];pairs=int(d['n_pairs']);pd=d['profile_pd'].mean(axis=1)
        power_reference=np.mean([pd[(x>=lo)&(x<=hi)].max() for lo,hi in [(-1.05,-.55),(.15,.65)]])
        saved={'x_mm':x,'pd':pd/power_reference,'n_pairs':np.asarray(pairs)}
        for method,key in [('pd','profile_pd'),('rx','profile_upm_rx_0.32'),('ang','profile_upm_ang_0.0526'),('angcal','profile_upm_angcal_0.0526')]:
            y=d[key].mean(axis=1)/(power_reference if method=='pd' else 2*np.pi*pairs);saved[method]=y
            for region,lo,hi,indices in [('isolated_A',-1.05,-.55,[0]),('isolated_B',.15,.65,[1]),('pair_120',.95,1.57,[2,3])]:
                targets=[truth['targets'][i] for i in indices];sign=np.sign(targets[0]['vz']);mask=(x>=lo)&(x<=hi)
                result=score_target_profile(x[mask]*1e3,y[mask]*(1 if method=='pd' else sign),np.array([t['x0'] for t in targets])*1e6,height=.20 if method=='pd' else .10,prominence=.10 if method=='pd' else .05)
                rows.append(dict(method=method,region=region,**result))
        z=d['profile_z_mm']
    np.savez_compressed(a.out/'profile_inputs.npz',**saved)
    with (a.out/'scores.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    report={'source_arrays_sha256':hashlib.sha256(a.arrays.read_bytes()).hexdigest(),'truth':truth,'profile_z_mm':z.tolist(),'receive_c':.32,'angle_c':.0526,'primary':rows,'note':'Independent SIMUS RF; detector rules fixed to those used for the earlier direction scene.'}
    (a.out/'summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(rows,indent=2))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--arrays',type=Path,required=True);p.add_argument('--truth',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    write_analysis(a.arrays,a.truth,a.out)

if __name__=='__main__':main()
