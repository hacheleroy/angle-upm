import numpy as np
from angle_upm.validation import score_target_profile


def test_midpoint_peak_does_not_resolve_known_pair():
    x=np.arange(-200.,202.,2.)
    y=np.exp(-(x/8)**2)
    result=score_target_profile(x,y,[-60.,60.],height=.1,prominence=.05)
    assert result['matched_targets']==0
    assert result['false_peaks']==1
    assert not result['correctly_separated']


def test_truth_assignment_and_extra_peak_rule():
    x=np.arange(-200.,202.,2.)
    y=np.exp(-((x-60)/8)**2)+np.exp(-((x+60)/8)**2)
    result=score_target_profile(x,y,[-60.,60.],height=.1,prominence=.05)
    assert result['correctly_separated']
    assert result['localization_max_error_um']==0
    contaminated=y+.4*np.exp(-(x/8)**2)
    result=score_target_profile(x,contaminated,[-60.,60.],height=.1,prominence=.05)
    assert result['matched_targets']==2 and result['false_peaks']==1
    assert not result['correctly_separated']


def test_wrong_direction_and_missing_target_are_not_success():
    x=np.arange(-200.,202.,2.)
    y=np.exp(-((x-60)/8)**2)-np.exp(-((x+60)/8)**2)
    result=score_target_profile(x,y,[-60.,60.],height=.1,prominence=.05)
    assert result['matched_targets']==1 and result['wrong_direction_peaks']==1
    assert not result['correctly_separated']
