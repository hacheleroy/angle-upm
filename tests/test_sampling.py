import numpy as np
import pytest
from angle_upm.sampling import cell_average, fixed_scores, sampling_rows


def test_auc_ties_and_fixed_direction():
    y=np.array([[0.,2.],[-2.,1.]])
    flow=np.array([[False,True],[True,False]])
    r=fixed_scores(y,flow,~flow,np.sign(y))
    assert r['auc']==1
    assert r['signed_cnr']==4


def test_cell_integral_is_signed_and_preserves_linear_function():
    x=np.arange(41.)
    np.testing.assert_allclose(cell_average(np.column_stack((x,-x)),[10,30],10,2),[[10,-10],[30,-30]])
    with pytest.raises(ValueError):cell_average(x,[10],10,3)


def test_subpixel_phases_and_mask_labels_are_complete():
    x=np.arange(-.04,.04001,.002)
    c=np.arange(-.04,.04001,.02)
    y=np.column_stack((x,x))
    flow=np.tile([True,False],(len(c),1))
    rows=sampling_rows(y,x,c,flow,~flow,np.ones_like(y),[.002,.004,.010,.020])
    points=[r for r in rows if r['kind']=='point']
    assert len(points)==1+2+5+10
    assert sum(r['flow_pixels'] for r in points if r['step_um']==20)==30
    assert sum(r['background_pixels'] for r in points if r['step_um']==20)==30
