"""Combine the saved point-target gate and matched-width noise sweep for the Note."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import prepare_submission_figures as plots

ROOT=Path(__file__).resolve().parents[1]

def make_figure(theory_dir: Path, noise_csv: Path, out: Path):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,
                         'pdf.fonttype':42,'ps.fonttype':42})
    summary=json.loads((theory_dir/'model_summary.json').read_text())
    data=np.genfromtxt(theory_dir/'fig_taneps.dat',names=True)
    rows=plots.read_csv(noise_csv)
    fig=plt.figure(figsize=(7.2,5.0))
    grid=fig.add_gridspec(2,6,hspace=.82,wspace=1.08)
    axes=[fig.add_subplot(grid[0,:3]),fig.add_subplot(grid[0,3:])]
    axes += [fig.add_subplot(grid[1,2*j:2*j+2]) for j in range(3)]
    theory_colors={'a18':'#C0504D','rx':'#1F4E79'}
    theory_labels={'a18':r'$\pm18^\circ$, 9 angles','rx':'Receive, F#1'}
    for key,ls in (('a18','-'),('rx','--')):
        axes[0].plot(data['x'],data[key],ls,color=theory_colors[key],lw=1.2,label=theory_labels[key])
    widths={}
    for velocity in (1,2,3):
        threshold=summary['thresholds'][str(velocity)]['a18']
        axes[0].axhline(threshold,color='.6',ls=':',lw=.6)
        axes[0].text(14.7,threshold+.012,f'{velocity} mm/s',color='.45',ha='right',fontsize=7)
        for key,shift in (('a18',.08),('rx',-.08)):
            width=summary[f'gate_{key}_{velocity}'][0]
            widths[f'{key}_{velocity}']=width
            axes[1].plot([-width/2,width/2],[velocity+shift]*2,color=theory_colors[key],lw=3)
    axes[0].set(xlabel=r'$\Delta x$ ($\mu$m)',ylabel=r'$\tan\varepsilon=|Z|/(c|U|)$',xlim=(-15,15),ylim=(0,1.2))
    axes[1].set(xlabel=r'$\Delta x$ ($\mu$m)',ylabel=r'$v_z$ (mm/s)',xlim=(-8,8),ylim=(.4,4.3),yticks=(1,2,3))
    axes[0].set_title('(a) Phase parameter',loc='left',fontsize=9)
    axes[1].set_title(r'(b) Nonzero response region, $p=-2\pi$',loc='left',fontsize=9)
    axes[0].legend(fontsize=7,frameon=False,loc='upper center')
    axes[1].legend(handles=[Line2D([],[],color=theory_colors[k],lw=3,label=theory_labels[k]) for k in ('a18','rx')],
                   fontsize=7,frameon=False,loc='upper right')

    domains=('Receive','Angle +/-4 deg','Angle +/-11 deg','Angle +/-18 deg')
    colors=(plots.COLORS['rx'],plots.COLORS['ang'],plots.COLORS['angcal'],'#3E775E')
    labels=('Receive UPM',r'Angle-UPM $\pm4^\circ$',r'Angle-UPM $\pm11^\circ$',r'Angle-UPM $\pm18^\circ$')
    keys=('center_correct','off_gate_any','width_at_p_correct_half_um')
    at_30={}
    for domain,color,label in zip(domains,colors,labels):
        subset=sorted((row for row in rows if row['domain']==domain),key=lambda row:float(row['compound_reference_snr_db']))
        assert len(subset)==12
        snr=np.array([float(row['compound_reference_snr_db']) for row in subset])
        for ax,key in zip(axes[2:],keys):
            values=np.array([float(row[key]) if row[key] else np.nan for row in subset])
            ax.plot(snr,values,'o-',color=color,lw=1,ms=2.6,label=label)
        row=next(row for row in subset if float(row['compound_reference_snr_db'])==30)
        at_30[domain]={key:float(row[key]) if row[key] else None for key in keys}
    for ax,title,ylabel in zip(axes[2:],('(c) Correct response near target','(d) Response outside target region','(e) Width above 50% correct'),
                              ('Correct-direction\nresponse probability','Probability of\nnonzero response',r'Width at $P(\mathrm{correct})>0.5$ ($\mu$m)')):
        ax.set(xlabel='Reference SNR (dB)',ylabel=ylabel,xlim=(0,60),xticks=(0,20,40,60))
        ax.set_title(title,loc='left',fontsize=8)
        ax.axvline(30,color='.6',lw=.6,ls=':')
        ax.grid(color='.88',lw=.45)
    axes[2].set_ylim(-.025,1.025)
    axes[2].axhline(.5,color='.4',lw=.7,ls='--')
    axes[3].set_ylim(-.002,.085)
    axes[4].set_ylim(4.45,6.3)
    fig.legend(*axes[2].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.53,.505),
               ncol=4,frameon=False,fontsize=7,handlelength=1.5,columnspacing=1.2)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(labelsize=7)
    fig.subplots_adjust(left=.09,right=.985,bottom=.105,top=.94)
    plots.save(fig,out,'fig_gate_noise')
    np.testing.assert_allclose([at_30[d]['center_correct'] for d in domains],
                               [.821,.476,.808,.826],rtol=0,atol=.0006)
    return {'source':'unchanged narrowband-model tables and saved matched-width noise sweep',
            'nominal_noiseless_noise_sweep_width_um':6.16,'noise_realizations_per_condition':8192,
            'noise_at_30_db':at_30,'gate_widths_um':widths}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'results/gate_noise')
    parser.add_argument('--theory',type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    theory_dir=args.theory or args.out/'theory_data'
    if args.theory is None:
        subprocess.run([sys.executable,str(ROOT/'paper/make_fig_data.py'),'--out',str(theory_dir)],check=True)
    result=make_figure(theory_dir,ROOT/'reference_results/angle_upm_noise/noise_sweep.csv',args.out)
    (args.out/'gate_noise_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
