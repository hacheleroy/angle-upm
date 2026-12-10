"""Spatial sampling diagnostics under fixed, internally defined scoring masks."""
from __future__ import annotations
import numpy as np
from .mask_sensitivity import auc_from_counts, twice_u_counts


def fixed_scores(values, flow, background, direction):
    values=np.asarray(values,dtype=float)
    flow=np.asarray(flow,bool);background=np.asarray(background,bool)
    direction=np.broadcast_to(direction,values.shape)
    if values.shape!=flow.shape or values.shape!=background.shape:
        raise ValueError('Values and masks must share a shape')
    finite=np.isfinite(values)
    flow=flow&finite;background=background&finite
    nbg=int(background.sum());nflow=int(flow.sum())
    auc=auc_from_counts(twice_u_counts(abs(values[flow]),abs(values[background])),nbg) if nbg and nflow else None
    sd=float(np.std(values[background])) if nbg else None
    cnr=float(np.mean(values[flow]*direction[flow])/sd) if nflow and sd is not None and sd>0 else None
    return dict(flow_pixels=nflow,background_pixels=nbg,auc=auc,signed_cnr=cnr,background_sd=sd)


def cell_centres(fine_x, coarse_x, width):
    """Indices of coarse centres whose complete cells fit on the fine lattice."""
    fine_x,coarse_x=np.asarray(fine_x),np.asarray(coarse_x)
    dx=float(np.median(np.diff(fine_x)))
    ratio=width/dx
    if not np.isclose(ratio,round(ratio),atol=1e-6):
        raise ValueError('Cell width must be an integer multiple of fine spacing')
    half=int(round(ratio/2))
    if not np.isclose(half*dx,width/2):
        raise ValueError('Cell endpoints must lie on the fine lattice')
    idx=np.rint((coarse_x-fine_x[0])/dx).astype(int)
    keep=(idx>=half)&(idx<len(fine_x)-half)
    np.testing.assert_allclose(fine_x[idx[keep]],coarse_x[keep],atol=dx*1e-5)
    return np.flatnonzero(keep),idx[keep],dx,half


def cell_average(values, centre_indices, half_width, stride=1):
    """Trapezoidal signed average over a fixed physical cell, before taking abs."""
    if (2*half_width)%stride:
        raise ValueError('Integration spacing must divide the cell width')
    offsets=np.arange(-half_width,half_width+1,stride)
    v=np.asarray(values)[np.asarray(centre_indices)[:,None]+offsets]
    weights=np.ones(len(offsets));weights[[0,-1]]=.5
    return np.tensordot(v,weights/weights.sum(),axes=(1,0))


def sampling_rows(values, fine_x, coarse_x, flow, background, direction, steps, *, cell_width=0.020):
    """Point-grid phases and cell integrals; masks label fixed 20-um cells.

    Coordinates use millimetres. Point samples in each cell have that cell's
    original label. Rows are descriptive: subpixels are not independent trials.
    """
    ci,fi,dx,half=cell_centres(fine_x,coarse_x,cell_width)
    flow,background,direction=[np.asarray(a)[ci] for a in (flow,background,direction)]
    rows=[]
    for step in steps:
        stride=int(round(step/dx))
        if stride<1 or not np.isclose(stride*dx,step):
            raise ValueError('Sampling step is not on the native lattice')
        for phase in range(stride):
            offsets=np.arange(-half,half)
            offsets=offsets[offsets%stride==phase]
            sampled=np.asarray(values)[fi[:,None]+offsets]
            shape=sampled.shape
            args=[np.broadcast_to(a[:,None,:],shape) for a in (flow,background,direction)]
            rows.append(dict(kind='point',step_um=float(step*1000),phase_um=float(phase*dx*1000),**fixed_scores(sampled,*args)))
        if (2*half)%stride==0:
            averaged=cell_average(values,fi,half,stride)
            rows.append(dict(kind='signed_cell_average',step_um=float(step*1000),phase_um=None,**fixed_scores(averaged,flow,background,direction)))
    return rows
