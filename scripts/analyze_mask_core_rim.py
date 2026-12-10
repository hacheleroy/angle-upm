"""Stratify the existing mouse AUC by eroded PD-mask cores and their rims.

This is an internally referenced sensitivity analysis, not a test of vessel
truth. Background pixels stay fixed. No beamforming or threshold fitting occurs.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from angle_upm.analysis import auc, to_db
from angle_upm.mask_sensitivity import core_mask, twice_u_counts, auc_from_counts

CONFIG={43:(60000,(30000,90000,120000),('2.8','11')),45:(54108,(26892,81000,108216),('3.7','11'))}
EROSIONS=[('pixels',x) for x in (1,2,3)]+[('physical_um',x) for x in (20,40,80,120,160)]
METHODS=('rx','ang','angcal')


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda:stream.read(8*1024*1024),b''): h.update(data)
    return h.hexdigest()


def paths(results,mouse,start):
    initial,_,angles=CONFIG[mouse]
    if start!=initial:
        base=results/'ulm_window_replication'/f'mouse{mouse}_s{start}'
        return base/'reference',{a:base/f'pair_{a}' for a in angles}
    if mouse==43:
        return results/'ulm43_1200',{a:results/f"ulm43_pair_{a}{'_iqplain' if a=='11' else ''}" for a in angles}
    base=results/'ulm45_replication'
    return base/'reference',{a:base/f'pair_{a}' for a in angles}


def prepare(results,out):
    arrays,windows,sources={},{},{}
    numerical_checks=[]
    table=list(csv.DictReader((ROOT/'reference_results/ulm_window_replication/fixed_mask_scores.csv').open()))
    for mouse,(initial,starts,angles) in CONFIG.items():
        for start in sorted((initial,*starts)):
            key=f'm{mouse}_s{start}'
            reference,pairs=paths(results,mouse,start)
            source=reference/'arrays.npz'
            sources[str(source.relative_to(results))]=sha256(source)
            with np.load(source) as data:
                x,z=data['map_x_mm'],data['map_z_mm']
                db=to_db(np.sqrt(data['map_pd']))
            flow,bg=db>-20,db<-35
            spacing=[float(np.median(np.diff(q))*1000) for q in (x,z)]
            arrays[key+'_flow']=flow; arrays[key+'_background']=bg
            record={'mouse':mouse,'start_frame':start,'angles_deg':list(angles),'shape':list(flow.shape),
                    'spacing_um':spacing,'flow_pixels':int(flow.sum()),'background_pixels':int(bg.sum()),'conditions':[]}
            for angle,folder in pairs.items():
                source=folder/'arrays.npz'; sources[str(source.relative_to(results))]=sha256(source)
                summary=json.loads((folder/'summary.json').read_text())
                match=next(q for q in summary['matched_pairs'] if q['receive_c']==.32)
                with np.load(source) as data:
                    np.testing.assert_array_equal(data['map_x_mm'],x)
                    np.testing.assert_array_equal(data['map_z_mm'],z)
                    for method,gate in [('rx',.32),('ang',match['angle_c']),('angcal',match['angle_c'])]:
                        scores=abs(data[f'map_upm_{method}_{gate:g}'])
                        name=f'{key}_a{angle}_{method}'
                        counts=twice_u_counts(scores[flow],scores[bg])
                        arrays[name]=counts
                        condition={'angle_deg':float(angle),'method':method,'receive_c':.32,
                                   'angle_c':match['angle_c'],'array_key':name}
                        record['conditions'].append(condition)
                        expected=next(r for r in table if int(r['mouse'])==mouse and int(r['start_frame'])==start
                                      and float(r['angle_deg'])==float(angle) and float(r['receive_c'])==.32)
                        assert int(expected['flow_pixels'])==flow.sum()
                        assert int(expected['background_pixels'])==bg.sum()
                        baseline=auc_from_counts(counts,int(bg.sum()))
                        value=expected[f'{method}_auc']
                        if value:
                            legacy=auc(scores[flow],scores[bg])
                            assert abs(legacy-float(value))<1e-7,(name,legacy,value)
                            direct=auc(scores[flow].astype(np.float64),scores[bg].astype(np.float64))
                            assert abs(baseline-direct)<1e-12,(name,baseline,direct,int(bg.sum()),int(counts.max()))
                        else: assert baseline is None
                        # Verify each stratified score independently against the rank-based scorer.
                        if bg.any():
                            for kind,level in EROSIONS:
                                core=core_mask(flow,pixels=level) if kind=='pixels' else core_mask(flow,radius_um=level,spacing_um=spacing)
                                for selected in (core,flow&~core):
                                    if selected.any():
                                        a=auc_from_counts(counts[selected[flow]],int(bg.sum()))
                                        assert abs(a-auc(scores[selected].astype(np.float64),scores[bg].astype(np.float64)))<1e-12
                        numerical_checks.append({'condition':name,'saved_auc':float(value) if value else None,
                                                 'exact_auc':baseline,'difference':baseline-float(value) if value else None})
            windows[key]=record
            print(f'{key}: {flow.sum()} flow, {bg.sum()} background; spacings {spacing}',flush=True)
    np.savez_compressed(out/'core_rim_inputs.npz',**arrays)
    metadata={'flow_db':-20,'background_db':-35,'receive_c':.32,'windows':windows,'source_sha256':sources,
              'primary_comparison':'two iterations of 3x3-square pixel erosion at the widest steering pair',
              'sensitivity_erosions':EROSIONS,'all_48_baseline_scores_checked':len(numerical_checks)==48,
              'baseline_checks':numerical_checks,
              'precision_note':'Saved baseline tables used float32 rank sums. This analysis uses exact integer pair counts and independently checks float64 ranks; small numerical differences are retained in baseline_checks.',
              'all_nonempty_strata_checked_against_independent_rankdata_auc':True,
              'integer_encoding':'For each flow pixel: number of lower background scores plus number of lower-or-equal background scores. Divide the subset mean by twice the background count.',
              'interpretation':'Descriptive PD-mask sensitivity only. Cores are geometric interiors of PD masks, not independently identified vessel centres. Same recordings and background; windows within each animal are repeated observations.'}
    (out/'protocol.json').write_text(json.dumps(metadata,indent=2)+'\n')


def analyze(reference,out):
    metadata=json.loads((reference/'protocol.json').read_text())
    rows=[]
    with np.load(reference/'core_rim_inputs.npz') as data:
        for key,window in metadata['windows'].items():
            flow,bg=data[key+'_flow'],data[key+'_background']
            assert int(flow.sum())==window['flow_pixels'] and int(bg.sum())==window['background_pixels']
            partitions=[('none',0,'whole',flow)]
            for kind,level in EROSIONS:
                core=core_mask(flow,pixels=level) if kind=='pixels' else core_mask(flow,radius_um=level,spacing_um=window['spacing_um'])
                rim=flow&~core
                assert not (core&rim).any() and np.array_equal(core|rim,flow)
                partitions.extend([(kind,level,'core',core),(kind,level,'rim',rim)])
            for condition in window['conditions']:
                counts=data[condition['array_key']]
                assert len(counts)==flow.sum()
                base=auc_from_counts(counts,int(bg.sum()))
                current=[]
                for kind,level,region,mask in partitions:
                    value=auc_from_counts(counts[mask[flow]],int(bg.sum()))
                    row={k:window[k] for k in ('mouse','start_frame')}
                    row.update({k:condition[k] for k in ('angle_deg','method','receive_c','angle_c')})
                    row.update(erosion_kind=kind,erosion_level=level,region=region,region_pixels=int(mask.sum()),
                               total_flow_pixels=int(flow.sum()),background_pixels=int(bg.sum()),
                               flow_fraction=float(mask.sum()/flow.sum()),auc=value,whole_mask_auc=base,
                               lateral_spacing_um=window['spacing_um'][0],depth_spacing_um=window['spacing_um'][1])
                    rows.append(row);current.append(row)
                for kind,level in EROSIONS:
                    pair=[r for r in current if r['erosion_kind']==kind and r['erosion_level']==level]
                    if base is not None:
                        weighted=sum(r['region_pixels']*(r['auc'] if r['auc'] is not None else 0) for r in pair)/flow.sum()
                        assert abs(weighted-base)<1e-12
    with (out/'core_rim_scores.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    selected=[r for r in rows if r['angle_deg']==11 and r['erosion_kind']=='pixels' and r['erosion_level']==2]
    primary={}
    for method in METHODS:
        cores=[r for r in selected if r['method']==method and r['region']=='core' and r['auc'] is not None]
        rims=[r for r in selected if r['method']==method and r['region']=='rim' and r['auc'] is not None]
        delta=[a['auc']-b['auc'] for a,b in zip(cores,rims)]
        primary[method]={'scoreable_windows':len(cores),'core_auc':[r['auc'] for r in cores],
                         'rim_auc':[r['auc'] for r in rims],'core_auc_range':[min(r['auc'] for r in cores),max(r['auc'] for r in cores)],
                         'core_above_half':sum(r['auc']>.5 for r in cores),'core_greater_than_rim':sum(v>0 for v in delta),
                         'core_minus_rim':delta,'retained_flow_fraction':[r['flow_fraction'] for r in cores]}
    report={'primary_two_pixel_erosion_wide_pair':primary,'row_count':len(rows),
            'weighted_core_rim_auc_equals_whole_auc':True,'baseline_and_strata_verified':metadata.get('all_nonempty_strata_checked_against_independent_rankdata_auc',False),
            'units':'AUC of absolute UPM, fixed full-angle PD masks; no independence or vessel-truth claim'}
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    plot(rows,out)
    print(json.dumps(report,indent=2),flush=True)


def plot(rows,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':8,'pdf.fonttype':42})
    fig,axes=plt.subplots(2,3,figsize=(10,6),layout='constrained')
    for column,method in enumerate(METHODS):
        relevant=[r for r in rows if r['method']==method and r['angle_deg']==11 and r['auc'] is not None]
        keys=sorted({(r['mouse'],r['start_frame']) for r in relevant})
        for i,key in enumerate(keys):
            color='#1f4e79' if key[0]==43 else '#a3523d'
            pair=[next(r for r in relevant if (r['mouse'],r['start_frame'])==key and r['erosion_kind']=='pixels'
                       and r['erosion_level']==2 and r['region']==region) for region in ('core','rim')]
            axes[0,column].plot([0,1],[r['auc'] for r in pair],'-o',lw=.8,ms=3,color=color,alpha=.8)
            for region,style in [('core','-'),('rim',':')]:
                points=sorted([r for r in relevant if (r['mouse'],r['start_frame'])==key
                               and r['erosion_kind']=='physical_um' and r['region']==region],key=lambda r:r['erosion_level'])
                axes[1,column].plot([r['erosion_level'] for r in points],[r['auc'] for r in points],style,lw=.8,color=color,alpha=.65)
        axes[0,column].set(xticks=[0,1],xticklabels=['Core','Rim'],ylabel='AUC',title={'rx':'Receive UPM','ang':'Angle-UPM','angcal':'Calibrated Angle-UPM'}[method])
        axes[1,column].set(xlabel='Erosion radius (um)',ylabel='AUC')
    for ax in axes.flat:
        ax.axhline(.5,color='.4',ls='--',lw=.7);ax.set_ylim(.2,.7);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Fixed PD-mask sensitivity at ±11 degrees; receive c = 0.32\nTop: two 3x3-square erosions. Bottom: core (solid), rim (dotted). Blue: mouse 43; red: mouse 45.')
    fig.savefig(out/'fig_mask_core_rim.pdf',metadata={'CreationDate':None,'ModDate':None});fig.savefig(out/'fig_mask_core_rim.png',dpi=180);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,help='Saved original results directory; prepares compact derived inputs')
    parser.add_argument('--reference',type=Path,default=ROOT/'reference_results/mask_core_rim')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args();out=args.out or args.reference;out.mkdir(parents=True,exist_ok=True)
    if args.results: prepare(args.results,out)
    analyze(out if args.results else args.reference,out)


if __name__=='__main__': main()
