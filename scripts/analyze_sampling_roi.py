"""Recompute mouse43 ROI sampling scores from compact maps on CPU."""
from __future__ import annotations
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from angle_upm.sampling import sampling_rows
from plot_sampling_roi import make_figure


def write_analysis(reference,out,verify=False):
    rows=[]
    with np.load(reference/'roi_inputs.npz') as d:
        for method in ('rx','ang','angcal'):
            scores=sampling_rows(d[method],d['fine_x_mm'],d['coarse_x_mm'],d['flow'],
                                 d['background'],d['direction'],[.001,.002,.004,.005,.010,.020])
            rows.extend(dict(method=method,**row) for row in scores)
    if verify:
        with (reference/'scores.csv').open(newline='',encoding='utf-8') as f:
            expected=list(csv.DictReader(f))
        assert len(expected)==len(rows)
        for actual,old in zip(rows,expected):
            assert actual.keys()==old.keys()
            for key,value in actual.items():
                if isinstance(value,str):assert value==old[key]
                elif value is None:assert old[key]==''
                else:np.testing.assert_allclose(value,float(old[key]),rtol=1e-12,atol=1e-12)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'scores.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    make_figure(reference,out)
    report={'score_rows':len(rows),'all_reference_scores_verified':verify,
            'scope':'Descriptive sampling comparisons under the same fixed PD masks and direction reference.'}
    (out/'verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,default=ROOT/'reference_results/sampling_roi')
    p.add_argument('--out',type=Path,default=ROOT/'results/sampling_roi')
    a=p.parse_args()
    print(json.dumps(write_analysis(a.reference,a.out,verify=True),indent=2))
