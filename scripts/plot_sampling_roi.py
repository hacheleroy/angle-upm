"""Rebuild the ROI sampling figure from compact derived maps and score rows."""
from __future__ import annotations
import argparse,csv,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from angle_upm.sampling import cell_centres,cell_average

def make_figure(reference,out):
    from types import SimpleNamespace
    a=SimpleNamespace(reference=reference,out=out);a.out.mkdir(parents=True,exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with np.load(a.reference/'roi_inputs.npz') as d:
        x,cx,z=d['fine_x_mm'],d['coarse_x_mm'],d['z_mm'];v=d['ang']
        ci,fi,dx,half=cell_centres(x,cx,.02)
        images=[v[::20],v,cell_average(v,fi,half)]
        coordinates=[cx,x,cx[ci]]
    with (a.reference/'scores.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    plt.rcParams.update({'font.size':8,'pdf.fonttype':42})
    fig,axes=plt.subplots(2,3,figsize=(8,4.5),layout='constrained')
    for ax,img,xx,title in zip(axes[0],images,coordinates,['(a) Original 20-µm centres','(b) Native 1-µm samples','(c) Signed mean in 20-µm cells']):
        hx=float(np.median(np.diff(xx)))/2;hz=float(np.median(np.diff(z)))/2
        im=ax.imshow(img.T,extent=[xx[0]-hx,xx[-1]+hx,z[-1]+hz,z[0]-hz],aspect='auto',cmap='RdBu_r',vmin=-.03,vmax=.03,interpolation='nearest')
        ax.set_title(title,fontsize=8);ax.set_xlabel('Lateral position (mm)')
    axes[0,0].set_ylabel('Depth (mm)')
    fig.colorbar(im,ax=axes[0].tolist(),fraction=.025,label='Signed gated fraction')
    for method,color in [('rx','#454D55'),('ang','#24597D'),('angcal','#A34336')]:
        for ax,key in zip(axes[1,:2],['auc','signed_cnr']):
            for step in [1,2,4,5,10,20]:
                yy=[float(r[key]) for r in rows if r['method']==method and r['kind']=='point' and float(r['step_um'])==step and r[key]]
                if yy:ax.plot([step,step],[min(yy),max(yy)],color=color,lw=1.5);ax.plot(step,np.mean(yy),'o',color=color,ms=3)
            ax.set_xlabel('Point spacing (µm)');ax.set_xticks([1,5,10,20])
        rr=[r for r in rows if r['method']==method and r['kind']=='signed_cell_average']
        axes[1,2].plot([float(r['step_um']) for r in rr],[float(r['auc']) for r in rr],'-o',ms=3,color=color,label={'rx':'Receive UPM','ang':'Angle-UPM','angcal':'Calibrated Angle-UPM'}[method])
    axes[1,0].set_title('(d) AUC across grid phases');axes[1,0].set_ylabel('AUC of |UPM|');axes[1,0].axhline(.5,color='.6',ls='--',lw=.7)
    axes[1,1].set_title('(e) Signed CNR across grid phases');axes[1,1].set_ylabel('Signed CNR')
    axes[1,2].set_title('(f) Signed cell integration');axes[1,2].set_ylabel('AUC of |cell mean|');axes[1,2].set_xlabel('Integration step (µm)');axes[1,2].legend(frameon=False,fontsize=7)
    for ext in ['pdf','png']:
        kw={'metadata':{'CreationDate':None,'ModDate':None}} if ext=='pdf' else {}
        fig.savefig(a.out/f'fig_roi_sampling.{ext}',dpi=300,**kw)
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    make_figure(a.reference,a.out)
