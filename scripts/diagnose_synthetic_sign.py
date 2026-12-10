"""Audit SIMUS or legacy synthetic signs on coarse and refined lateral grids.

No RF is synthesized. Depths and the coarse-grid DAS clutter projector are held
fixed. The refined grid contains the original lateral points and a 2 um lattice
around each target group. Both UPM product conventions are scored. A missing
fresh mach reconstruction is reported as incomplete, never as a passing test.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from angle_upm.beamform import Acquisition, beamform_fields
from angle_upm.core import angle_fields, kasai, svd_temporal_projector, upm_phase_sums, upm_rs_convention
from validate_mach_angle_upm import mach_per_angle, synthetic_groups, synthetic_direction_failures


def sha256(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def evaluate(fields, projector, c, convention):
    u, z = fields['U'] @ projector, fields['Z_ang'] @ projector
    phase, power = kasai(u)
    raw = upm_phase_sums(u, z, c)['UPM'] if convention == 'arxiv' else upm_rs_convention(u, z, c)
    return phase, power, -raw / (2*np.pi*(u.shape[1]-1))


def group_rows(x, z, maps, meta, n_frames, method, grid, convention, c, filtering):
    rows = synthetic_groups(x, z, maps, meta, n_frames)
    for i, row in enumerate(rows):
        row.update(method=method, grid=grid, convention=convention, c=c, filtering=filtering,
                   group='isolated_A' if i == 0 else 'isolated_B' if i == 1 else 'coherent_pair',
                   lateral_error_um=min(abs(row['upm_peak_x_mm']-px)*1000 for px in row['target_x_mm']))
    return rows


def plot(out, arrays, historical):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x, z = arrays['fine_x_m']*1e3, arrays['z_m']*1e3
    coarse_x = arrays['coarse_x_m']*1e3
    fine = arrays['das_fine_arxiv_0.1'].reshape(len(x), len(z))
    coarse = arrays['das_coarse_arxiv_0.1'].reshape(len(coarse_x), len(z))
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout='constrained')
    for ax, target_x, depth, name in zip(axes, [-.8, .4], [10.9, 11.1], ['A, away from probe', 'B, toward probe']):
        iz = int(np.argmin(abs(z-depth)))
        m, mc = abs(x-target_x) <= .2, abs(coarse_x-target_x) <= .2
        ax.plot(x[m], fine[m, iz], color='#1f4e79', label='DAS, refined lateral grid')
        ax.plot(coarse_x[mc], coarse[mc, iz], 'o', color='#b24a33', ms=5, label='DAS, original grid')
        if historical is not None:
            values = historical['mach_upm'].reshape(len(coarse_x), len(z))
            ax.plot(coarse_x[mc], values[mc, iz], 'D', color='#7a5195', ms=4, label='mach, saved original grid')
        elif 'mach_coarse_arxiv_0.1' in arrays:
            values=arrays['mach_coarse_arxiv_0.1'].reshape(len(coarse_x),len(z))
            ax.plot(coarse_x[mc],values[mc,iz],'D',color='#7a5195',ms=4,label='mach, fresh original grid')
        if 'mach_fine_arxiv_0.1' in arrays:
            values = arrays['mach_fine_arxiv_0.1'].reshape(len(x), len(z))
            ax.plot(x[m], values[m, iz], '--', color='#7a5195', label='mach, fresh refined grid')
        ax.axvline(target_x, color='.3', ls=':', lw=1, label='Known target x')
        ax.axhline(0, color='.65', lw=.6)
        ax.set(xlabel='Lateral position (mm)', ylabel='Signed gated fraction (toward positive)',
               title=f'{name}; depth {z[iz]:.1f} mm', xlim=(target_x-.2,target_x+.2), ylim=(-.8,.8))
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(fontsize=7, loc='lower left')
    fig.savefig(out/'fig_synthetic_sign_diagnostic.pdf',metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(out/'fig_synthetic_sign_diagnostic.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rf', type=Path)
    parser.add_argument('--replot', type=Path, help='Rebuild the diagnostic figure on CPU from compact saved maps')
    parser.add_argument('--saved-comparison', type=Path, help='Original mach_synthetic/arrays.npz')
    parser.add_argument('--out', type=Path, default=ROOT/'results/synthetic_sign_diagnostic')
    parser.add_argument('--mach', choices=['auto','required','skip'], default='required')
    parser.add_argument('--dx-um', type=float, default=2.)
    parser.add_argument('--frame-chunk', type=int, default=12)
    args = parser.parse_args()
    if args.replot:
        args.out.mkdir(parents=True,exist_ok=True)
        with np.load(args.replot/'diagnostic_maps.npz') as data:
            arrays={k:data[k] for k in data.files}
        historical_path=args.replot/'historical_coarse_maps.npz'
        historical=None
        if historical_path.exists():
            with np.load(historical_path) as data:
                historical={k:data[k] for k in data.files}
        plot(args.out,arrays,historical)
        print(f'Rebuilt the saved diagnostic figure in {args.out}')
        return
    if args.rf is None:
        parser.error('Supply --rf for reconstruction or --replot for the saved-map CPU rebuild')
    if args.dx_um <= 0 or args.dx_um > 10 or args.frame_chunk < 1:
        parser.error('Use a positive lateral step <=10 um and positive frame chunks')
    args.out.mkdir(parents=True, exist_ok=True)
    meta = json.loads(args.rf.with_suffix('.json').read_text())
    rf = np.load(args.rf, mmap_mode='r')
    n_frames = min(40, rf.shape[-1])
    if n_frames != 40 or len(meta['targets']) != 4 or any(t['vx'] != 0 for t in meta['targets']):
        parser.error('This diagnostic requires the specified 40-frame, four-target geometry')
    np.testing.assert_allclose([t['x0'] for t in meta['targets']],[-.8e-3,.4e-3,1.2e-3,1.32e-3],rtol=0,atol=1e-12)
    if meta['frame_rate_hz'] != 1000 or meta.get('tx_error_ns',0) != 0:
        parser.error('Use the original 1000 Hz acquisition without added transmit-delay errors')
    if meta.get('solver')=='PyMUST SIMUS' and args.saved_comparison:
        parser.error('Do not mix a new SIMUS acquisition with the historical legacy comparison')
    rf = rf[..., :n_frames]
    acq = Acquisition()
    if rf.shape[1:3] != (128,9):
        parser.error('RF acquisition dimensions do not match the legacy example')

    cp, mach = None, None
    mach_error = None
    if args.mach != 'skip':
        try:
            import cupy as cp
            import mach
            cp.cuda.Device().synchronize()
            if version('mach-beamform') != '0.1.3':
                raise RuntimeError('Reproduce this audit with mach-beamform 0.1.3')
        except Exception as exc:
            cp, mach = None, None
            mach_error = f'{type(exc).__name__}: {exc}'
    xp = cp if mach is not None else np
    coarse_x, depths = np.linspace(-2,2,40)*1e-3, np.linspace(9,13,41)*1e-3
    centers = [-.8e-3,.4e-3,1.26e-3]
    fine_x = np.unique(np.concatenate([coarse_x]+[
        np.arange(t-.25e-3,t+.25e-3+1e-12,args.dx_um*1e-6) for t in centers]))
    protocol = {'rf_sha256':sha256(args.rf), 'truth_sha256':sha256(args.rf.with_suffix('.json')),
                'acoustic_source':meta.get('solver','legacy in-house fixture'),
                'frames':n_frames, 'dx_um':args.dx_um, 'das_backend':'cupy' if xp is not np else 'numpy',
                'coarse_grid':[40,41], 'fine_grid':[len(fine_x),len(depths)],
                'filter':[1,40], 'filter_reference':'coarse DAS U, held fixed on refined grid',
                'fine_x_sha256':hashlib.sha256(fine_x.tobytes()).hexdigest(),
                'beamform_py_sha256':sha256(ROOT/'src/angle_upm/beamform.py'),
                'core_py_sha256':sha256(ROOT/'src/angle_upm/core.py')}
    protocol_path = args.out/'protocol.json'
    old = json.loads(protocol_path.read_text()) if protocol_path.exists() else None
    reusable = old == protocol
    fields = {}
    for grid,x in [('coarse',coarse_x),('fine',fine_x)]:
        path = args.out/f'das_{grid}_fields.npz'
        if reusable and path.exists():
            with np.load(path) as data:
                fields[grid] = {key:data[key] for key in data.files}
        else:
            fields[grid] = beamform_fields(rf,x,depths,acq,xp=xp,verbose=True)
            np.savez_compressed(path,**fields[grid])
    protocol_path.write_text(json.dumps(protocol,indent=2)+'\n')
    P = svd_temporal_projector(fields['coarse']['U'],1,40)
    indices = np.concatenate([np.arange(np.argmin(abs(fine_x-x))*len(depths),
                        (np.argmin(abs(fine_x-x))+1)*len(depths)) for x in coarse_x])
    shared_errors = {key:float(np.linalg.norm(fields['fine'][key][indices]-fields['coarse'][key])/
                               np.linalg.norm(fields['coarse'][key])) for key in fields['coarse']}
    if max(shared_errors.values()) > 2e-5:
        raise RuntimeError(f'Refinement changed shared-point fields unexpectedly: {shared_errors}')
    rows, checks = [], {}
    arrays = {'coarse_x_m':coarse_x, 'fine_x_m':fine_x, 'z_m':depths}
    for grid,x in [('coarse',coarse_x),('fine',fine_x)]:
        for convention in ['arxiv','rs']:
            for c in [.1,.0526]:
                result = evaluate(fields[grid],P,c,convention)
                arrays[f'das_{grid}_{convention}_{c:g}'] = result[2]
                scored = group_rows(x,depths,result,meta,n_frames,'repo_das',grid,convention,c,'shared_coarse_DAS')
                rows.extend(scored)
                if grid == 'fine':
                    checks[f'das_{convention}_{c:g}'] = synthetic_direction_failures({'repo_das':scored[:2]})
    historical = None
    if args.saved_comparison:
        with np.load(args.saved_comparison) as data:
            historical = {k:data[k] for k in data.files}
        np.testing.assert_array_equal(historical['x_m'],coarse_x)
        np.testing.assert_array_equal(historical['z_m'],depths)
        for method,prefix in [('mach_historical','mach'),('DAS_GPU_historical','reference')]:
            scored = group_rows(coarse_x,depths,tuple(historical[f'{prefix}_{k}'] for k in ['phase','pd','upm']),
                                meta,n_frames,method,'coarse','arxiv',.1,'historical_own_projector')
            rows.extend(scored)
            checks[method] = synthetic_direction_failures({method:scored})
    fresh_mach = mach is not None
    if fresh_mach:
        mach_projector = None
        for grid,x in [('coarse',coarse_x),('fine',fine_x)]:
            stack,timings = mach_per_angle(cp,mach,rf,x,depths,acq,args.frame_chunk)
            u,z = angle_fields(stack,acq.angles_deg,angle_axis=-1)
            current = {'U':cp.asnumpy(u),'Z_ang':cp.asnumpy(z)}
            np.savez_compressed(args.out/f'mach_{grid}_fields.npz',**current)
            del stack,u,z
            if grid == 'coarse':
                mach_projector = svd_temporal_projector(current['U'],1,40)
            for filter_name,projector in [('shared_coarse_DAS',P),('own_coarse_mach',mach_projector)]:
                for convention in ['arxiv','rs']:
                    for c in [.1,.0526]:
                        result = evaluate(current,projector,c,convention)
                        arrays[f'mach_{filter_name}_{grid}_{convention}_{c:g}'] = result[2]
                        if filter_name == 'shared_coarse_DAS':
                            arrays[f'mach_{grid}_{convention}_{c:g}'] = result[2]
                        scored = group_rows(x,depths,result,meta,n_frames,'mach',grid,convention,c,filter_name)
                        rows.extend(scored)
                        if grid == 'fine':
                            checks[f'mach_{filter_name}_{convention}_{c:g}'] = synthetic_direction_failures({'mach':scored[:2]})
    np.savez_compressed(args.out/'diagnostic_maps.npz',**arrays)
    with (args.out/'direction_scores.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)
    failure_keys = [k for k in checks if k.startswith(('das_','mach_')) and k not in ['mach_historical']]
    passed = not any(checks[k] for k in failure_keys)
    k0 = 2*np.pi*acq.fc/acq.c0
    sigma = np.mean(abs(np.sin(np.deg2rad(acq.angles_deg))))
    predicted = {str(i):{str(c):float(2*c*np.tan(abs(2*k0*t['vz']/1000)/2)/(k0*sigma)*1e6)
                        for c in [.1,.0526]} for i,t in enumerate(meta['targets'][:2])}
    report = {'status':'complete' if fresh_mach else 'partial_fresh_mach_unavailable',
              'fresh_mach_checked':fresh_mach, 'mach_error':mach_error,
              'cached_mach_checked':historical is not None,
              'fresh_fine_isolated_target_checks_passed':passed,
              'checks':checks,'shared_point_relative_errors':shared_errors,
              'predicted_ideal_gate_width_um':predicted,
              'coarse_lateral_step_um':float(np.diff(coarse_x).mean()*1e6),
              'protocol':protocol,'rows':rows,
              'note':'Coarse-grid failures are retained. Fine sign checks use isolated targets only; the coherent pair is reported separately and is not treated as two resolved targets.'}
    (args.out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    plot(args.out,arrays,historical)
    print(json.dumps({k:v for k,v in report.items() if k not in ['rows','protocol']},indent=2),flush=True)
    if args.mach == 'required' and not fresh_mach:
        raise SystemExit('Fresh mach reconstruction unavailable; DAS and historical analyses saved. Full audit remains incomplete.')
    if not passed:
        raise SystemExit('A fresh fine-grid isolated-target sign check failed; inspect saved results.')


if __name__ == '__main__':
    main()
