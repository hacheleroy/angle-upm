"""Plot known-coordinate SIMUS validation from saved derived profiles and scores."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prepare_submission_figures import read_csv,save,COLORS

ROOT=Path(__file__).resolve().parents[1]


def make_figure(reference,out):
    reference,out=Path(reference),Path(out)
    rows=read_csv(reference/'separation_summary.csv')
    raw=read_csv(reference/'pair_scores.csv')
    methods=[('pd','#4B7858','Doppler power'),('rx',COLORS['rx'],'Receive UPM'),('ang',COLORS['ang'],'Angle-UPM')]
    with np.load(reference/'figure_inputs.npz') as f:
        data={key:f[key] for key in f.files}
    sensitivity=reference.parent/'simus_sensitivity'
    threshold_rows=read_csv(sensitivity/'threshold_summary.csv')
    with np.load(sensitivity/'profile_inputs.npz') as f:
        example={key:f[key] for key in f.files if key.startswith('example_80_')}
    fig,axes=plt.subplots(2,3,figsize=(7.2,5.1))
    for name,color,label in methods:
        axes[0,0].plot(data['x_um'],np.abs(data['single_'+name]),color=color,lw=1.15,label=label)
        axes[0,1].plot(data['x_um'],np.abs(example['example_80_'+name]),color=color,lw=1.15)
        axes[0,2].plot(data['x_um'],np.abs(data['pair_120_'+name]),color=color,lw=1.15)
        selected=sorted([r for r in rows if r['method']==name and float(r['amplitude_ratio'])==1.0
                         and float(r['noise_fraction'])==.02],key=lambda r:float(r['separation_um']))
        axes[1,0].plot([float(r['separation_um']) for r in selected],
                       [float(r['correct_pair_fraction']) for r in selected],color=color,marker='o',ms=3,lw=1.1)
        axes[1,1].plot([float(r['separation_um']) for r in selected],
                       [float(r['mean_false_peaks']) for r in selected],color=color,marker='o',ms=3,lw=1.1)
        selected=sorted([r for r in threshold_rows if r['method']==name and float(r['separation_um'])==80],
                        key=lambda r:float(r['threshold_factor']))
        axes[1,2].plot([float(r['threshold_factor']) for r in selected],
                      [int(r['correct_pairs'])/int(r['conditions']) for r in selected],color=color,marker='o',ms=3,lw=1.1)
    axes[0,0].axvline(0,color='.5',lw=.8,ls=':')
    for position in (-40,40):axes[0,1].axvline(position,color='.5',lw=.8,ls=':')
    for position in (-60,60):axes[0,2].axvline(position,color='.5',lw=.8,ls=':')
    axes[0,0].set(xlim=(-80,80),xlabel=r'Lateral offset ($\mu$m)',ylabel='Response magnitude',ylim=(-.05,1.35))
    axes[0,1].set(xlim=(-140,140),xlabel=r'Lateral offset ($\mu$m)')
    axes[0,2].set(xlim=(-160,160),xlabel=r'Lateral offset ($\mu$m)')
    axes[1,0].set(xlim=(20,660),ylim=(-.04,1.04),xlabel=r'Target separation ($\mu$m)',ylabel='Correct-pair fraction')
    axes[1,1].set(xlim=(20,660),ylim=(-.12,4.0),xlabel=r'Target separation ($\mu$m)',ylabel='Mean unmatched peaks')
    axes[1,2].set(xlim=(.43,2.07),ylim=(-.04,1.04),xlabel='Threshold multiplier',ylabel='Correct-pair fraction')
    axes[1,2].axvline(1,color='.5',lw=.8,ls=':')
    axes[1,2].set_xticks((.5,1,1.5,2))
    axes[0,0].set_xticks((-80,-40,0,40,80));axes[0,1].set_xticks((-120,-40,40,120));axes[0,2].set_xticks((-120,-60,0,60,120))
    for ax,title in zip(axes.ravel(),('(a) Isolated target',r'(b) 80 $\mu$m; $\Delta z=11.85$ $\mu$m',
                                      r'(c) 120 $\mu$m; $\Delta z=0$', '(d) Complete pair detections',
                                      '(e) Unmatched peaks','(f) Threshold sensitivity')):
        ax.set_title(title,loc='left',fontsize=7.5,fontweight='bold')
        ax.tick_params(labelsize=7)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(color='.91',lw=.5)
    for ax in axes[1,:2]:ax.set_xticks((40,160,320,480,640))
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.53,1.015),ncol=3,frameon=False,fontsize=8)
    fig.subplots_adjust(left=.075,right=.99,bottom=.10,top=.89,hspace=.53,wspace=.50)
    save(fig,out,'fig_simus_validation')
    checks={}
    for separation in (80,120,240):
        checks[str(separation)]={}
        for name,_,_ in methods:
            selected=[r for r in raw if r['method']==name and float(r['separation_um'])==separation
                      and float(r['amplitude_ratio'])==1. and float(r['noise_fraction'])==.02]
            checks[str(separation)][name]={'conditions':len(selected),
                'correct_pairs':sum(r['correctly_separated']=='True' for r in selected),
                'both_positions_recovered':sum(int(r['matched_targets'])==2 for r in selected),
                'mean_false_peaks':float(np.mean([int(r['false_peaks']) for r in selected]))}
            expected=next(r for r in rows if r['method']==name and float(r['separation_um'])==separation
                          and float(r['amplitude_ratio'])==1. and float(r['noise_fraction'])==.02)
            np.testing.assert_allclose(checks[str(separation)][name]['correct_pairs']/len(selected),
                                       float(expected['correct_pair_fraction']),rtol=0,atol=1e-15)
    return checks


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,default=ROOT/'reference_results/simus_validation')
    parser.add_argument('--out',type=Path,default=ROOT/'results/paper_figures')
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42})
    print(make_figure(args.reference,args.out))
