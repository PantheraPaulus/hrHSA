from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp
from statsmodels.discrete.conditional_models import ConditionalLogit

from hsa.rsf.matched import fit_matched_rsf, _ChoiceDesign, _loss_score


def example():
    rng = np.random.default_rng(42)
    rows = []
    for i in range(250):
        n = rng.integers(3, 12)
        x = rng.normal(size=(n, 2))
        eta = x @ np.array([0.65,-0.35])
        p = np.exp(eta-logsumexp(eta))
        j = rng.choice(n, p=p)
        for k in range(n):
            rows.append((i//125, i%125, int(j==k), *x[k]))
    return pd.DataFrame(rows,columns=["animal","set_id","used","x","y"]).sample(
        frac=1,random_state=8
    ).reset_index(drop=True)


def test_gradient_matches_finite_difference():
    d = _ChoiceDesign.from_frame(example(),["x","y"],["animal","set_id"],"used")
    _, scale = d.scaling()
    x = d.differences(scale)
    beta = np.array([0.3,-0.2])
    loss, grad = _loss_score(beta,x,d.starts,d.group)
    numeric = []
    for v in np.eye(2)*1e-6:
        numeric.append((_loss_score(beta+v,x,d.starts,d.group)[0]-
                        _loss_score(beta-v,x,d.starts,d.group)[0])/2e-6)
    np.testing.assert_allclose(grad,numeric,atol=1e-8)
    assert np.isfinite(loss)


def test_direct_ragged_fit_matches_statsmodels_and_brute_scores():
    data = example()
    fit = fit_matched_rsf(data,predictors=["x","y"],group_cols=["animal","set_id"])
    code, _ = pd.factorize(pd.MultiIndex.from_frame(data[["animal","set_id"]]))
    ref = ConditionalLogit(data.used,data[["x","y"]],groups=code).fit(
        method="bfgs",maxiter=500,gtol=1e-9,disp=False
    )
    np.testing.assert_allclose(fit.raw_params,ref.params,rtol=1e-5,atol=1e-6)
    np.testing.assert_allclose(fit.llf,ref.llf,rtol=1e-8)
    assert fit.mean_score_max < 1e-6
    scores = fit.score_choices(data).set_index(["animal","set_id"])
    for key,g in data.groupby(["animal","set_id"]):
        eta = g[["x","y"]].to_numpy() @ fit.raw_params.to_numpy()
        chosen = eta[g.used.eq(1).to_numpy()][0]
        controls = eta[g.used.eq(0).to_numpy()]
        np.testing.assert_allclose(scores.loc[key,"log_gain"],
                                   chosen-logsumexp(eta)+np.log(len(g)),atol=1e-10)
        np.testing.assert_allclose(scores.loc[key,"matched_auc"],
                                   np.mean(chosen>controls))
    assert len(scores)==250
    assert scores.n_choices.nunique()>1


def test_rejects_missing_invalid_and_rank_deficient_choices():
    d = example()
    kw = dict(predictors=["x","y"],group_cols=["animal","set_id"])
    with pytest.raises(ValueError,match="rank-deficient"):
        fit_matched_rsf(d.assign(y=d.x),**kw)
    bad = d.copy()
    bad.loc[0,"x"] = np.inf
    with pytest.raises(ValueError,match="nonfinite"):
        fit_matched_rsf(bad,**kw)
    bad = d.copy()
    bad.loc[0,"used"] = 2
    with pytest.raises(ValueError,match="binary"):
        fit_matched_rsf(bad,**kw)
    with pytest.raises(ValueError,match="exactly one"):
        fit_matched_rsf(d.assign(used=0),**kw)


def test_validation_keeps_training_scaling_and_uniform_ties():
    d = example()
    fit = fit_matched_rsf(d,predictors=["x","y"],group_cols=["animal","set_id"])
    scores = fit.score_choices(d.assign(x=0.1,y=0.2))
    np.testing.assert_allclose(scores.log_gain,0,atol=1e-12)
    np.testing.assert_allclose(scores.matched_auc,0.5)
