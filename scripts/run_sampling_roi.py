"""Reconstruct a predeclared mouse43 strip on a 1-um lateral grid.

The full original 100-um filter-design grid, frame blocks, eight-mode cutoff,
stored IQ convention and calibration estimator are unchanged. Every sampling
comparison uses the same frozen projectors and calibration, and fixed full-angle
20-um PD masks. No UPM output selects the ROI or its thresholds.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,sys,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from angle_upm.beamform import beamform_fields
from angle_upm.core import svd_temporal_projector,lr_correlation
from angle_upm.zea_io import load_zea_subset
from angle_upm.sampling import sampling_rows,cell_centres,cell_average
from run_mbtrace import select_angles,make_blocks,smooth_complex,complex_interpolator,stream_products,rf_to_device

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rf',type=Path,required=True);p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--saved-wide',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cpu',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.cpu:xp=np
    else:
        import cupy as xp
        xp.cuda.Device().synchronize()
    with np.load(a.reference) as r:
        coarse_x=r['map_x_mm'];full_z=r['map_z_mm'];power=r['map_pd'];phase=r['map_phase']
        db=10*np.log10(np.maximum(power/power.max(),1e-30));flow=db>-20;background=db<-35
    # Fixed a priori: whole lateral field, 9.1-9.9 mm depth. It includes the
    # cached 9.4-9.6 mm profiles and preserves flow and background sampling.
    iz=np.flatnonzero((full_z>=9.1-1e-7)&(full_z<=9.9+1e-7));roi_z=full_z[iz]
    native_x=np.linspace(coarse_x[0],coarse_x[-1],18001)
    native_x[::20]=coarse_x
    protocol={'mouse':43,'first_frame':60000,'frames':1200,'angles_deg':[-11,0,11],
              'roi_x_mm':[float(coarse_x[0]),float(coarse_x[-1])],'roi_z_mm':roi_z.tolist(),
              'native_dx_um':1,'sampling_steps_um':[1,2,4,5,10,20],
              'filter_design_grid':[181,91],'filter_zero_based_interval':[8,300],
              'frame_blocks':[[0,300],[300,600],[600,900],[900,1200]],'iq_conjugated':False,
              'receive_c':.32,'angle_c':.1725,'calibration_smoothing_mm':1.,
              'masks':'unchanged full-angle PD masks, >-20 and <-35 dB',
              'selection':'ROI and thresholds fixed before inspecting reconstructed UPM',
              'reference_sha256':hashlib.sha256(a.reference.read_bytes()).hexdigest(),
              'saved_wide_sha256':hashlib.sha256(a.saved_wide.read_bytes()).hexdigest()}
    pp=a.out/'protocol.json'
    if pp.exists() and json.loads(pp.read_text())!=protocol:raise RuntimeError('Protocol differs from existing run')
    pp.write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf8')
    blocks=make_blocks(1200,300);keys=[('rx',.32),('ang',.1725),('angcal',.1725)]
    rf,acq,metadata=load_zea_subset(a.rf,1200,q_delay='on',f_number=1.)
    if metadata['first_frame']!=60000 or 'mouse_43' not in metadata['source']:raise ValueError('Wrong acquisition/window')
    rf,acq=select_angles(rf,acq,'0,11',1200);acq.conj_iq=False
    rf,_=rf_to_device(rf,1200,xp,'auto')
    cache=a.out/'filtering.npz'
    if cache.exists():
        with np.load(cache) as f:Ps=[xp.asarray(f[f'P{i}']) for i in range(4)];cal=f['calibration']
    else:
        gx=np.linspace(-.009,.009,181);gz=np.linspace(.0027,.0117,91)
        Ps=[];lr=np.zeros(181*91,complex)
        for i,(first,last) in enumerate(blocks):
            fields=beamform_fields(rf[...,first:last],gx,gz,acq,xp=xp,block_voxels=8192)
            P=svd_temporal_projector(xp.asarray(fields['U']),8,300);Ps.append(P)
            u=xp.asarray(fields['U'])@P;z=xp.asarray(fields['Z_ang'])@P;b=xp.asarray(fields['B0'])@P
            term=lr_correlation(u,z,b);lr+=term.get() if hasattr(term,'get') else term
            del fields,u,z,b
            print(f'Frozen projector {i+1}/4',flush=True)
        cal=smooth_complex(lr.reshape(181,91),gx,gz,1.)
        np.savez_compressed(cache,calibration=cal,**{f'P{i}':v.get() if hasattr(v,'get') else v for i,v in enumerate(Ps)})
    cal_at={'ang':complex_interpolator(cal,np.linspace(-.009,.009,181),np.linspace(.0027,.0117,91))}
    args=SimpleNamespace(chunk_voxels=8192,block_voxels=8192,accumulation_stops=[],out=a.out)
    for label,x in [('coarse',coarse_x),('native',native_x)]:
        path=a.out/f'{label}_maps.npz'
        if path.exists():continue
        res=stream_products(rf,x*1e-3,roi_z*1e-3,acq,xp,Ps,blocks,keys,args,None,label,cal_at)
        np.savez_compressed(path,x_mm=x,z_mm=roi_z,**{k:v.reshape(len(x),len(roi_z)) for k,v in res.items()})
    del rf
    rows=[];summary={};inputs={'fine_x_mm':native_x,'coarse_x_mm':coarse_x,'z_mm':roi_z,
                             'flow':flow[:,iz],'background':background[:,iz],'direction':np.sign(phase[:,iz])}
    n_pairs=4*299
    with np.load(a.out/'native_maps.npz') as fine,np.load(a.out/'coarse_maps.npz') as coarse,np.load(a.saved_wide) as old:
        for method,c in [('rx',.32),('ang',.1725),('angcal',.1725)]:
            key=f'upm_{method}_{c:g}';v=-fine[key].astype(float)/(2*np.pi*n_pairs);inputs[method]=v
            rr=sampling_rows(v,native_x,coarse_x,flow[:,iz],background[:,iz],np.sign(phase[:,iz]),[.001,.002,.004,.005,.010,.020])
            rows.extend(dict(method=method,**r) for r in rr)
            direct=-coarse[key].astype(float)/(2*np.pi*n_pairs)
            archived=-old['map_'+key][:,iz].astype(float)/(2*np.pi*n_pairs)
            pts=[r for r in rr if r['kind']=='point' and r['step_um']==20]
            avg=next(r for r in rr if r['kind']=='signed_cell_average' and r['step_um']==1)
            summary[method]={'coarse_shared_max_abs_difference':float(np.max(abs(v[::20]-direct))),
                             'archived_coarse_map_correlation':float(np.corrcoef(archived.ravel(),direct.ravel())[0,1]),
                             'archived_coarse_max_abs_difference':float(np.max(abs(archived-direct))),
                             'native_1um_auc':next(r['auc'] for r in rr if r['kind']=='point' and r['step_um']==1),
                             'coarse_phase_auc_range':[min(r['auc'] for r in pts),max(r['auc'] for r in pts)],
                             'signed_cell_average_1um':avg,
                             'signed_cell_average_2um':next(r for r in rr if r['kind']=='signed_cell_average' and r['step_um']==2)}
        inputs['pd']=fine['pd'];inputs['phase']=fine['phase']
    np.savez_compressed(a.out/'roi_inputs.npz',**inputs)
    with (a.out/'scores.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    (a.out/'summary.json').write_text(json.dumps({'status':'complete','protocol':protocol,'data':metadata,'summary':summary},indent=2)+'\n',encoding='utf8')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
