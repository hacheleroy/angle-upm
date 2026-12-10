import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from angle_upm.mask_sensitivity import core_mask, twice_u_counts, auc_from_counts
from angle_upm.analysis import auc


def test_auc_partition_and_ties():
    positive=np.array([0.,1.,1.,2.,3.]);negative=np.array([0.,1.,1.,4.])
    counts=twice_u_counts(positive,negative)
    np.testing.assert_array_equal(counts,[1,4,4,6,6])
    assert auc_from_counts(counts,4)==auc(positive,negative)
    core=np.array([False,True,True,True,False])
    a,b=auc_from_counts(counts[core],4),auc_from_counts(counts[~core],4)
    assert np.isclose((a*core.sum()+b*(~core).sum())/len(core),auc(positive,negative))


def test_pixel_erosion_respects_image_boundary():
    flow=np.ones((7,9),bool)
    core=core_mask(flow,pixels=2)
    assert core.sum()==3*5
    assert not core[:2].any() and not core[:,:2].any()
    rim=flow&~core
    assert np.array_equal(core|rim,flow) and not (core&rim).any()


def test_physical_erosion_uses_anisotropic_spacing():
    flow=np.ones((9,9),bool)
    core=core_mask(flow,radius_um=40,spacing_um=(20,100))
    assert not core[:2].any()
    assert core[4,0] and core[4,-1]


def test_empty_strata_and_background_remain_undefined():
    assert auc_from_counts(np.array([],dtype=np.uint16),10) is None
    assert auc_from_counts(np.zeros(3,dtype=np.uint16),0) is None
    assert not core_mask(np.zeros((5,5),bool),pixels=2).any()
