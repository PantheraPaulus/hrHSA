"""Parallel forward-year screening for frozen matched RSF designs."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from hsa.rsf.matched import fit_matched_rsf


@dataclass
class MatchedScreenResult:
    summary: pd.DataFrame
    coefficients: pd.DataFrame
    support: pd.DataFrame
    scores: pd.DataFrame


def screen_matched_rsf(
    data, experiments, *, test_years, year_col="year", group_cols=("set_id",),
    used_col="used", min_controls=1, workers=1, blas_threads=1,
    on_result=None, keep_scores=False, fit_options=None,
):
    """Fit model/year combinations independently on common support.

    experiments maps experiment names to {model_name: predictor_columns}.
    A single common set of finite alternatives is established per experiment.
    A choice set is retained only with its used row and min_controls controls.
    Each test year uses all earlier years for training, never later years.
    The input design must have exactly one used row per original set.
    No availability resampling is performed. Failures are recorded explicitly.
    on_result, if supplied, receives a summary dict on the calling thread
    as each task completes. Numerical library thread limits are scoped to
    this call; avoid concurrent invocations with differing thread limits.
    """
    group_cols = (group_cols,) if isinstance(group_cols, str) else tuple(group_cols)
    if not group_cols or min_controls < 1 or workers < 1 or blas_threads < 1:
        raise ValueError("invalid group or execution configuration")
    if len(set([*group_cols, year_col, used_col])) != len(group_cols)+2:
        raise ValueError("group, year and used columns must be distinct")
    years = tuple(dict.fromkeys(test_years))
    if not years or not experiments:
        raise ValueError("test_years and experiments cannot be empty")
    keys = [*group_cols, year_col, used_col]
    if data[keys].isna().any().any() or not data[used_col].isin([0,1]).all():
        raise ValueError("missing choice keys or nonbinary used")
    original = data.groupby(list(group_cols), sort=False, observed=True)
    if not original[used_col].sum().eq(1).all() or not original[year_col].nunique().eq(1).all():
        raise ValueError("each original choice set must have one used row and one year")
    total = data.loc[data[used_col].eq(1)].groupby(year_col).size()
    options = dict(fit_options or {})
    if {"predictors","group_cols","used_col"} & options.keys():
        raise ValueError("fit_options cannot override choice design columns")
    summary, coefficients, supports, scores = [], [], [], []

    def task(exp, model, terms, year, train, test):
        start = perf_counter()
        row = dict(experiment=exp, model=model, test_year=year,
                   n_train=int(train[used_col].sum()), n_test=int(test[used_col].sum()))
        coef, score = None, None
        try:
            if train.empty or test.empty:
                row.update(status="skipped", error="empty training or test support")
            else:
                fit = fit_matched_rsf(train, predictors=terms, group_cols=group_cols,
                                      used_col=used_col, **options)
                s = fit.score_choices(test)
                row.update(status="ok", log_gain=s.log_gain.mean(),
                           matched_auc=s.matched_auc.mean(), gradient=fit.mean_score_max,
                           optimizer_success=fit.optimizer_success, iterations=fit.iterations,
                           optimizer_message=fit.optimizer_message)
                coef = pd.DataFrame({"predictor":fit.params.index,
                                     "beta":fit.params.to_numpy(),
                                     "beta_raw":fit.raw_params.to_numpy(),
                                     "center":fit.center.to_numpy(),
                                     "scale":fit.scale.to_numpy()})
                if keep_scores:
                    score = s.assign(experiment=exp,model=model,test_year=year)
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
            row.update(status="failed",error=str(exc))
        row["elapsed_s"] = perf_counter()-start
        return row, coef, score

    def collect(result):
        row, coef, score = result
        summary.append(row)
        if coef is not None:
            coefficients.append(coef.assign(experiment=row["experiment"],
                                            model=row["model"],test_year=row["test_year"]))
        if score is not None:
            scores.append(score)
        if on_result is not None:
            on_result(row.copy())

    with threadpool_limits(limits=blas_threads):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # One experiment at a time bounds memory; models/folds share the
            # same read-only frame rather than copying the full predictor table.
            for exp, models in experiments.items():
                models = {name:tuple(terms) for name,terms in models.items()}
                if not models or any(not terms for terms in models.values()):
                    raise ValueError("each experiment requires nonempty models")
                union = sorted({t for terms in models.values() for t in terms})
                if set(keys) & set(union):
                    raise ValueError("predictors overlap choice metadata")
                finite = np.isfinite(data[union].to_numpy(dtype=float)).all(axis=1)
                work = data.loc[finite,keys+union].copy()
                groups = work.groupby(list(group_cols),sort=False,observed=True)[used_col]
                keep = groups.transform("sum").eq(1) & groups.transform("size").ge(min_controls+1)
                work = work.loc[keep]
                n = work.loc[work[used_col].eq(1)].groupby(year_col).size()
                for year,count in total.items():
                    supports.append(dict(experiment=exp,year=year,n_sets=int(n.get(year,0)),
                                         total_sets=int(count),fraction=n.get(year,0)/count))
                folds = {year:(work.loc[work[year_col]<year],
                               work.loc[work[year_col].eq(year)]) for year in years}
                if workers == 1:
                    for year,(train,test) in folds.items():
                        for model,terms in models.items():
                            collect(task(exp,model,terms,year,train,test))
                else:
                    futures = [pool.submit(task,exp,model,terms,year,train,test)
                               for year,(train,test) in folds.items()
                               for model,terms in models.items()]
                    for future in as_completed(futures):
                        collect(future.result())

    def combine(parts, sort):
        if not parts:
            return pd.DataFrame()
        return pd.concat(parts,ignore_index=True).sort_values(sort,kind="stable").reset_index(drop=True)

    order = ["experiment","model","test_year"]
    return MatchedScreenResult(
        pd.DataFrame(summary).sort_values(order).reset_index(drop=True),
        combine(coefficients,order+["predictor"]),
        pd.DataFrame(supports),
        combine(scores,order+list(group_cols)),
    )


__all__ = ["MatchedScreenResult","screen_matched_rsf"]
