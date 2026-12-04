from __future__ import annotations

import numpy as np
import pandas as pd

from hsa.rsf.matched_screen import screen_matched_rsf


def test_parallel_screen_matches_serial_on_common_support():
    rng = np.random.default_rng(42)
    rows = []
    for i in range(120):
        x = rng.normal(size=(5,2))
        j = rng.choice(5,p=np.exp(x[:,0])/np.exp(x[:,0]).sum())
        rows.extend((i,2017+i//40,int(k==j),*x[k]) for k in range(5))
    data = pd.DataFrame(rows,columns=["set_id","year","used","x","y"])
    # Remove one available alternative, and one entire set whose used row
    # has a missing candidate predictor. The baseline uses the same support.
    data.loc[data.used.eq(0).idxmax(),"y"] = np.nan
    data.loc[data.used.eq(1).idxmax(),"y"] = np.nan
    kwargs = dict(experiments={"paired":{"base":["x"],"joint":["x","y"]}},
                  test_years=[2018,2019],min_controls=2,keep_scores=True)
    seen = []
    serial = screen_matched_rsf(data,workers=1,**kwargs)
    parallel = screen_matched_rsf(data,workers=2,on_result=seen.append,**kwargs)
    assert len(seen)==4
    cols = ["experiment","model","test_year","status","n_train","n_test",
            "log_gain","matched_auc","gradient"]
    assert parallel.summary.status.eq("ok").all()
    pd.testing.assert_frame_equal(serial.summary[cols],parallel.summary[cols],
                                  check_exact=False,atol=1e-8,rtol=1e-8)
    pd.testing.assert_frame_equal(serial.scores,parallel.scores,
                                  check_exact=False,atol=1e-8,rtol=1e-8)
    assert parallel.summary.loc[parallel.summary.test_year.eq(2018),"n_train"].eq(39).all()
    assert parallel.summary.groupby("test_year").n_test.nunique().eq(1).all()
    assert parallel.support.loc[parallel.support.year.eq(2017),"n_sets"].iloc[0]==39
