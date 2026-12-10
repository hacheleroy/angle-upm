"""Check lateral sampling phases and cell integration on saved mouse profiles."""
from __future__ import annotations
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from angle_upm.sampling import sampling_rows

RUNS=('ulm43_1200','ulm43_pair_2.8','ulm43_pair_11_iqplain')

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def collect(results,out):
    source=results/'ulm43_1200/arrays.npz'
    with np.load(source) as a:
        rx,rz=a['map_x_mm'],a['map_z_mm']
        pd=a['map_pd'];db=10*np.log10(np.maximum(pd/pd.max(),1e-30))
        flow,bg,phase=db>-20,db<-35,np.sign(a['map_phase'])
    inputs={};metadata=[]
    for index,name in enumerate(RUNS):
        path=results/name/'arrays.npz';meta_path=path.with_name('summary.json')
        if not path.exists():continue
        meta=json.loads(meta_path.read_text());ca=round(.32*meta['angle_c_per_receive_c'],4)
        with np.load(path) as a:
            x,z=a['profile_x_mm'],a['profile_z_mm']
            zi=[int(np.argmin(abs(rz-p))) for p in z]
            np.testing.assert_allclose(rz[zi],z,atol=1e-8)
            prefix=f'r{index}__'
            inputs.update({prefix+'fine_x_mm':x,prefix+'coarse_x_mm':rx,prefix+'z_mm':z,
                           prefix+'flow':flow[:,zi],prefix+'background':bg[:,zi],prefix+'direction':phase[:,zi]})
            for method,c in [('rx',.32),('ang',ca),('angcal',ca)]:
                inputs[prefix+method]=-a[f'profile_upm_{method}_{c:g}'].astype(float)/(2*np.pi*float(a['n_pairs']))
            # Verify the original native-coordinate points against the independently reconstructed map.
            xi=np.rint((rx-x[0])/.002).astype(int)
            shared={}
            for method,c in [('rx',.32),('ang',ca),('angcal',ca)]:
                map_values=-a[f'map_upm_{method}_{c:g}'][:,zi].astype(float)/(2*np.pi*float(a['n_pairs']))
                shared[method]=float(np.max(abs(inputs[prefix+method][xi]-map_values)))
            metadata.append(dict(index=index,run=name,angle_c=ca,z_mm=z.tolist(),source_sha256=sha(path),
                                 maximum_shared_coordinate_difference=shared))
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'profile_inputs.npz',**inputs)
    protocol={'runs':metadata,'reference_sha256':sha(source),'reference':'fixed full-angle PD masks and Kasai direction',
              'flow_db':-20,'background_db':-35,'receive_c':.32,'native_step_um':2,
              'point_steps_um':[2,4,10,20],'cells':'fixed 20-um cells; edge cells excluded',
              'integration':'trapezoidal signed mean across each cell before abs/AUC; reported separately from point sampling',
              'inference':'descriptive checks on correlated subpixels, not independent trials or vessel truth'}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf8')

def analyze(inputs,protocol,out):
    rows=[]
    for run in protocol['runs']:
        p=f"r{run['index']}__"
        for method in ('rx','ang','angcal'):
            scores=sampling_rows(inputs[p+method],inputs[p+'fine_x_mm'],inputs[p+'coarse_x_mm'],inputs[p+'flow'],
                                 inputs[p+'background'],inputs[p+'direction'],[.002,.004,.010,.020])
            rows.extend(dict(run=run['run'],method=method,**row) for row in scores)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'scores.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    summary=[]
    for run in protocol['runs']:
        for method in ('rx','ang','angcal'):
            rr=[r for r in rows if r['run']==run['run'] and r['method']==method]
            points=[r for r in rr if r['kind']=='point' and r['step_um']==20]
            avg=[r for r in rr if r['kind']=='signed_cell_average' and r['step_um']==2][0]
            summary.append(dict(run=run['run'],method=method,
                                coarse_phase_auc_range=[min(r['auc'] for r in points),max(r['auc'] for r in points)] if points[0]['auc'] is not None else None,
                                native_2um_auc=next(r['auc'] for r in rr if r['kind']=='point' and r['step_um']==2),
                                signed_cell_average_auc=avg['auc'],signed_cell_average_cnr=avg['signed_cnr'],
                                flow_cells=avg['flow_pixels'],background_cells=avg['background_pixels']))
    (out/'summary.json').write_text(json.dumps({'summary':summary,'score_rows':len(rows),'protocol':protocol},indent=2)+'\n',encoding='utf8')
    plot(rows,protocol,out)
    print(json.dumps(summary,indent=2))

def plot(rows,protocol,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':8,'pdf.fonttype':42})
    fig,axes=plt.subplots(2,len(protocol['runs']),figsize=(8,4.4),squeeze=False,layout='constrained')
    for col,run in enumerate(protocol['runs']):
        for method,color in [('rx','#454D55'),('ang','#24597D'),('angcal','#A34336')]:
            for ax,key in zip(axes[:,col],('auc','signed_cnr')):
                rr=[r for r in rows if r['run']==run['run'] and r['method']==method and r['kind']=='point']
                for step in [2,4,10,20]:
                    yy=[r[key] for r in rr if r['step_um']==step and r[key] is not None]
                    if yy:ax.plot([step,step],[min(yy),max(yy)],color=color,lw=2);ax.plot(step,np.mean(yy),'o',color=color,ms=3)
                avg=[r for r in rows if r['run']==run['run'] and r['method']==method and r['kind']=='signed_cell_average' and r['step_um']==2][0]
                if avg[key] is not None:ax.plot(23,avg[key],'s',color=color,ms=4,label={'rx':'Receive UPM','ang':'Angle-UPM','angcal':'Calibrated Angle-UPM'}[method])
                ax.set_xticks([2,4,10,20,23],['2','4','10','20','cell\nmean'])
                ax.set_xlabel('Point spacing (µm)\ncell = signed 20-µm mean')
        axes[0,col].axhline(.5,color='.6',ls='--',lw=.7)
        axes[0,col].set_title({'ulm43_1200':'Mouse 43, nine transmits','ulm43_pair_2.8':'Mouse 43, ±2.8°','ulm43_pair_11_iqplain':'Mouse 43, ±11°'}[run['run']],fontsize=9)
    axes[0,0].set_ylabel('AUC of |UPM|');axes[1,0].set_ylabel('Signed CNR')
    axes[0,-1].legend(frameon=False,fontsize=7)
    for ext in ['pdf','png']:
        kwargs={'metadata':{'CreationDate':None,'ModDate':None}} if ext=='pdf' else {}
        fig.savefig(out/f'fig_profile_sampling.{ext}',dpi=180,**kwargs)
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path);p.add_argument('--reference',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.results:collect(a.results,a.out)
    ref=a.reference or a.out
    protocol=json.loads((ref/'protocol.json').read_text())
    with np.load(ref/'profile_inputs.npz') as data:analyze(data,protocol,a.out)
