"""Opt-in conditional RSF estimation for one used location per choice set.

Unlike the fixed-width SSF engine, the design is ragged: each stratum may have
a different number of alternatives. The ordinary logistic RSF is unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize


@dataclass(frozen=True)
class _ChoiceDesign:
    x: np.ndarray
    keys: pd.DataFrame
    starts: np.ndarray
    counts: np.ndarray
    chosen: np.ndarray
    group: np.ndarray

    @classmethod
    def from_frame(cls, data, predictors, group_cols, used_col):
        required = [*group_cols, used_col, *predictors]
        if len(set(required)) != len(required):
            raise ValueError("group, used and predictor columns must be distinct")
        if not len(data) or data[required].isna().any().any():
            raise ValueError("choice table is empty or contains missing values")
        y = data[used_col].to_numpy()
        if not np.isin(y, [0, 1]).all():
            raise ValueError("used must be binary")
        x = data[list(predictors)].to_numpy(dtype=np.float64)
        if not np.isfinite(x).all():
            raise ValueError("nonfinite predictors; establish common support first")
        key = pd.MultiIndex.from_frame(data[list(group_cols)])
        code, unique = pd.factorize(key, sort=False)
        order = np.argsort(code, kind="stable")
        x, y = x[order], y[order].astype(bool)
        counts = np.bincount(code)
        starts = np.r_[0, np.cumsum(counts)[:-1]]
        if (counts < 2).any() or not np.all(np.add.reduceat(y.astype(int), starts) == 1):
            raise ValueError("each set requires exactly one used and at least one available row")
        return cls(x, unique.to_frame(index=False, name=list(group_cols)), starts,
                   counts, np.flatnonzero(y), np.repeat(np.arange(len(counts)), counts))

    def scaling(self):
        # Each set has equal weight; used and available each receive half.
        weights = 0.5/(self.counts[self.group]-1)
        weights[self.chosen] = 0.5
        center = np.average(self.x, axis=0, weights=weights)
        scale = np.sqrt(np.average((self.x-center)**2, axis=0, weights=weights))
        if not np.isfinite(scale).all() or (scale <= 1e-12).any():
            raise ValueError("constant or invalid predictor")
        return center, scale

    def differences(self, scale):
        # Choice-set constants cancel exactly. Subtract the chosen design
        # before computing utilities to improve numerical stability.
        return (self.x-self.x[self.chosen[self.group]])/scale


def _loss_score(beta, x, starts, group):
    """Mean negative conditional log likelihood and analytic gradient."""
    eta = x @ beta
    peak = np.maximum.reduceat(eta, starts)
    exp = np.exp(eta-peak[group])
    denom = np.add.reduceat(exp, starts)
    log_norm = peak + np.log(denom)
    probability = exp/denom[group]
    return float(log_norm.mean()), (probability @ x)/len(starts)


@dataclass(frozen=True)
class MatchedRSFFit:
    """Point estimates and diagnostics, without independence-based inference.

    params are on the training-scaled predictor scale; raw_params are in
    original units. The likelihood has no identifiable intercept.
    """
    params: pd.Series
    center: pd.Series
    scale: pd.Series
    group_cols: tuple[str, ...]
    used_col: str
    llf: float
    mean_score_max: float
    iterations: int
    optimizer_message: str
    optimizer_success: bool

    @property
    def raw_params(self):
        return self.params/self.scale

    def score_choices(self, data, *, tie_tolerance=1e-12):
        """One row per set: gain over uniform choice, matched AUC, and size."""
        if not np.isfinite(tie_tolerance) or tie_tolerance < 0:
            raise ValueError("tie_tolerance must be finite and nonnegative")
        design = _ChoiceDesign.from_frame(data, tuple(self.params.index),
                                          self.group_cols, self.used_col)
        x = design.differences(self.scale.to_numpy())
        eta = x @ self.params.to_numpy()
        peak = np.maximum.reduceat(eta, design.starts)
        denom = np.add.reduceat(np.exp(eta-peak[design.group]), design.starts)
        gain = np.log(design.counts)-peak-np.log(denom)
        wins = (eta < -tie_tolerance).astype(float)
        wins[np.abs(eta) <= tie_tolerance] = 0.5
        wins[design.chosen] = 0
        auc = np.add.reduceat(wins, design.starts)/(design.counts-1)
        return design.keys.assign(log_gain=gain, matched_auc=auc, n_choices=design.counts)


def fit_matched_rsf(
    data: pd.DataFrame, *, predictors, group_cols=("set_id",), used_col="used",
    maxiter=500, gtol=1e-9, score_tolerance=1e-6, max_abs_beta=50.0,
    standardize=True, start_params=None,
) -> MatchedRSFFit:
    """Direct BFGS conditional likelihood for variable-size matched RSF sets.

    The caller defines availability, common support and training/validation
    partitions. No rows are silently removed. Scaling is training-only and
    gives equal total weight to each set and equal weight to used/available.
    start_params, if supplied, must use standardized units (unless disabled).
    The convergence gate uses the mean analytic score, not only the optimizer
    flag; unstable or unidentified fits raise rather than silently proceeding.
    This is not a replacement for the unmatched logistic fit_rsf estimator.
    """
    predictors = tuple(predictors)
    group_cols = (group_cols,) if isinstance(group_cols, str) else tuple(group_cols)
    if not predictors or not group_cols:
        raise ValueError("predictors and group_cols cannot be empty")
    if (maxiter < 1 or not np.isfinite([gtol, score_tolerance, max_abs_beta]).all()
        or min(gtol, score_tolerance, max_abs_beta) <= 0):
        raise ValueError("invalid optimization settings")
    d = _ChoiceDesign.from_frame(data, predictors, group_cols, used_col)
    center, scale = d.scaling() if standardize else (
        np.zeros(len(predictors)), np.ones(len(predictors))
    )
    x = d.differences(scale)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite within-set design")
    # Detect exact aliases and predictors with no within-set variation.
    # Work in predictor space rather than constructing a dense padded tensor.
    if np.linalg.matrix_rank(x) < len(predictors):
        raise ValueError("rank-deficient within-set predictor design")
    start = np.zeros(len(predictors)) if start_params is None else np.asarray(
        start_params, dtype=float
    )
    if start.shape != (len(predictors),) or not np.isfinite(start).all():
        raise ValueError("invalid start_params")
    opt = minimize(_loss_score, start, args=(x, d.starts, d.group), jac=True,
                   method="BFGS", options={"maxiter": maxiter, "gtol": gtol})
    loss, grad = _loss_score(opt.x, x, d.starts, d.group)
    score = float(np.max(np.abs(grad)))
    if (not np.isfinite(opt.x).all() or not np.isfinite(loss) or not np.isfinite(score)
        or score > score_tolerance or np.max(np.abs(opt.x)) > max_abs_beta):
        raise RuntimeError(f"Unstable matched RSF: mean score={score:g}; {opt.message}")
    # Separation may drive finite, small-gradient estimates to a degenerate
    # boundary. Reject numerically singular fitted information as well.
    eta = x @ opt.x
    peak = np.maximum.reduceat(eta, d.starts)
    e = np.exp(eta-peak[d.group])
    p = e/np.add.reduceat(e, d.starts)[d.group]
    mean = np.add.reduceat(p[:, None]*x, d.starts, axis=0)
    centered = x-mean[d.group]
    info = (centered.T*p) @ centered/len(d.starts)
    if np.linalg.eigvalsh(info).min() <= 1e-12:
        raise RuntimeError("Matched RSF fitted information is singular")
    idx = pd.Index(predictors, name="predictor")
    return MatchedRSFFit(pd.Series(opt.x, index=idx), pd.Series(center, index=idx),
                         pd.Series(scale, index=idx), group_cols, used_col,
                         -loss*len(d.starts), score, int(opt.nit), str(opt.message),
                         bool(opt.success))


__all__ = ["MatchedRSFFit", "fit_matched_rsf"]
