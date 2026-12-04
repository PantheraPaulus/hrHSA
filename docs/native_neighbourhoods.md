# Native-resolution neighbourhoods and matched RSF screening

These opt-in APIs support extracting local habitat composition and configuration
around existing telemetry/availability samples and comparing models on a frozen
matched design. They do not change the default logistic RSF or fixed-size SSF
engines.

## Masked neighbourhood sampling

```python
from hsa.compute import sample_raster_neighbourhoods

# NDVI is a NumPy/Zarr-like (time, y, x) array with encoded values.
# rr and cc are integer pixel indices in the projected metric grid.
features = sample_raster_neighbourhoods(
    NDVI, rr, cc, time_index=month_index,
    cell_size=10, radii=[50, 100, 250],
    scale=0.0001, fill_value=-32768,
    land_mask=land_mask,  # aligned 2-D boolean array or window callback
    valid_mask=lambda ys, xs: n_clear[month_index, ys, xs] >= 2,
    threshold=0.15, lags=[10, 30],
    min_coverage=0.8, min_land_fraction=0.5,
    min_pair_coverage=0.8, min_pairs=3,
)
```

All radii and lags use the physical units of square pixels (normally metres).
Use a projected raster and explicitly transform world coordinates to integer
pixel indices beforehand. There is no implicit reprojection, temporal matching,
or interpolation. Repeat by time slice. For Dask arrays with irregular chunks,
pass an explicit regular logical tile size; the native-chunk cache is intended
for regular Zarr-like arrays.

The sampler groups queries by storage chunk, deduplicates pixel coordinates,
reads compact halo windows, caches decoded source chunks within a byte budget
and chooses between sparse direct sampling and row-prefix summation. It never
builds a full output surface. The cache budget covers decoded source chunks,
not transient windows, footprint offsets, masks or prefix arrays. Very large
radii may still require substantial memory and time. Mask callbacks are
responsible for their own I/O.

For a radius r, the outputs are:

- local: decoded valid focal pixel.
- Mr, Hr: mean and population SD over valid terrestrial disk cells.
- Cr: signed focal value minus neighbourhood mean.
- coverager, land_fractionr: valid / terrestrial, and terrestrial / full disk.
- fractionr: proportion of valid terrestrial cells meeting the threshold.

For a lag d and radius r (column suffix d_r), the outputs are:

- E: fraction of valid cardinal pairs crossing the threshold.
- G: mean absolute pair difference divided by the physical lag.
- semivariance: half the mean squared pair difference.
- NS: semivariance divided by neighbourhood variance + sd_floor squared.
- paircoverage: valid / terrestrial pairs.

Both endpoints of a pair must lie in the disk; pairs are counted once. Missing
observations are not zero-valued habitat. Land outside the raster is treated as
absent from the sampling domain, so use enough raster halo or exclude cropped
edges. Green fraction and edge frequency depend on the chosen threshold.
Regularized normalized semivariance is not a pure autocorrelation coefficient.

Use `engine="sparse"` and `engine="prefix"` to benchmark and check agreement
with `engine="auto"`. Compare on identical coordinates, masks and quality
criteria. There is no archive-specific NDVI range validation: use valid_mask to
exclude values outside the meaningful range of the source variable.

## Matched RSF estimation

```python
from hsa.rsf import fit_matched_rsf

fit = fit_matched_rsf(
    train, predictors=["H250", "H50", "C100", "M100"],
    group_cols=("lion_id", "set_id"),
)
print(fit.raw_params, fit.mean_score_max)
scores = fit.score_choices(test)
```

Unlike the ordinary unmatched logistic RSF, this estimates the conditional
softmax likelihood with exactly one used alternative per set and any positive
number of available alternatives. The objective and gradient use contiguous
ragged reductions instead of a padded choice tensor. Scaling is learned on the
training data only, giving each set equal total weight and used/available equal
weight within each set. The intercept cancels. Invalid sets, missing predictors
and rank-deficient designs are rejected rather than silently cleaned. The fit
provides point estimates and convergence diagnostics, not standard errors or
independence-based confidence intervals. Separation may still require additional
diagnostics; inspect fitted coefficients, support and extrapolation.

## Parallel forward-year comparison

```python
from hsa.rsf import screen_matched_rsf

result = screen_matched_rsf(
    design_features,
    {"configuration": {
        "S": ["H250", "H50", "C100"],
        "F": ["H250", "H50", "C100", "M100"],
        "F_edges": ["H250", "H50", "C100", "M100", "E10_250"],
    }},
    test_years=[2018, 2019, 2020, 2021],
    group_cols=("lion_id", "set_id"),
    min_controls=10, workers=6, blas_threads=1,
    on_result=lambda row: print(row, flush=True),
)
result.summary.to_csv("cv.csv", index=False)
result.coefficients.to_csv("coefficients.csv", index=False)
result.support.to_csv("support.csv", index=False)
```

Each experiment uses the same finite rows for all its models. Sets with missing
used locations or insufficient valid controls are removed, and the retained
support is reported. Each model trains only on earlier years. Log gain is
conditional log probability of the chosen row minus its uniform-choice log
probability; matched AUC is the fraction of available rows ranked below the
chosen row, ties counting half. Results are collected on the caller's thread.
Workers share read-only tables; BLAS threads are limited for the duration of
the call. Thread parallelism is a benchmark candidate, not an asserted speedup.
Set keep_scores=True to retain per-set scores; otherwise only summaries and
coefficients are kept. Save results explicitly; the API does not write or
resume application-specific cache manifests.

## Validation before production adoption

Run from the repository root in an environment with the development dependencies:

```bash
python -m pip install -e '.[dev]'
python -m pytest -q tests/test_hpc_neighbourhood.py tests/test_rsf_matched.py tests/test_rsf_matched_screen.py
```

Then run the existing test suite. For performance assessment, benchmark sparse
and prefix extraction on the same real windows, cold and warm cache runs, and
serial versus parallel matched screening on the same retained choices. Record
wall time, peak RSS, coefficient agreement and held-out log gain. No speedup is
claimed until measured. Do not mix the new feature caches with existing ones
until the actual masks, scaling and neighbourhood definitions have been checked.
