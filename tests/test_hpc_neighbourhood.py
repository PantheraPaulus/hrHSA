from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hsa.compute.neighbourhood import sample_raster_neighbourhoods


class ChunkedArray:
    """Track source reads without requiring optional Zarr dependencies."""
    def __init__(self, data, chunks):
        self.data = data
        self.shape = data.shape
        self.dtype = data.dtype
        self.chunks = chunks
        self.reads = []

    def __getitem__(self, key):
        self.reads.append(key)
        return self.data[key]


def brute_force(z, land, good, r, c, rad, lag, threshold):
    y, x = np.indices(z.shape)
    disk = (y-r)**2+(x-c)**2 <= rad**2
    v = z[disk & good]
    a, b = [], []
    expected = 0
    for dy, dx in ((0, lag), (lag, 0)):
        s = (slice(0, z.shape[0]-dy), slice(0, z.shape[1]-dx))
        t = (slice(dy, z.shape[0]), slice(dx, z.shape[1]))
        inside = disk[s] & disk[t]
        expected += (inside & land[s] & land[t]).sum()
        valid = inside & good[s] & good[t]
        a.extend(z[s][valid])
        b.extend(z[t][valid])
    a, b = np.array(a), np.array(b)
    gamma = np.mean((a-b)**2)/2
    return {
        f"M{rad}": v.mean(), f"H{rad}": v.std(),
        f"C{rad}": z[r,c]-v.mean(), f"coverage{rad}": len(v)/(disk & land).sum(),
        f"fraction{rad}": np.mean(v >= threshold),
        f"semivariance{lag}_{rad}": gamma,
        f"NS{lag}_{rad}": gamma/(v.var()+0.005**2),
        f"G{lag}_{rad}": np.mean(np.abs(a-b))/lag,
        f"E{lag}_{rad}": np.mean((a>=threshold)!=(b>=threshold)),
        f"paircoverage{lag}_{rad}": len(a)/expected,
    }


@pytest.mark.parametrize("engine", ["sparse", "prefix", "auto"])
def test_chunked_neighbourhoods_match_brute_force(engine):
    rng = np.random.default_rng(42)
    raw = rng.integers(-1000, 5000, size=(2, 31, 37), dtype=np.int16)
    raw[1, 13, 15] = -32768
    source = ChunkedArray(raw, (1, 8, 9))
    land = np.ones(raw.shape[-2:], bool)
    land[:, :4] = False
    qa = rng.random(land.shape) > 0.1
    qa[12, 17] = True
    z = raw[1]*0.0001
    good = land & qa & (raw[1] != -32768)
    rr = np.array([12,12,16,2,-1])
    cc = np.array([17,17,18,5,0])
    result = sample_raster_neighbourhoods(
        source, rr, cc, cell_size=1, radii=[3,5], time_index=1,
        land_mask=land, valid_mask=lambda ys,xs: qa[ys,xs],
        scale=0.0001, fill_value=-32768, threshold=0.15,
        lags=[1,3], min_coverage=0, min_pair_coverage=0, engine=engine,
    )
    pd.testing.assert_series_equal(result.iloc[0], result.iloc[1], check_names=False)
    assert result.iloc[-1].isna().all()
    for i in [0,2,3]:
        for rad in [3,5]:
            for lag in [1,3]:
                expected = brute_force(z,land,good,rr[i],cc[i],rad,lag,0.15)
                for key, value in expected.items():
                    if key.startswith("C") and not good[rr[i],cc[i]]:
                        value = np.nan
                    np.testing.assert_allclose(result.loc[i,key],value,atol=1e-10,
                                               equal_nan=True)
    assert all(k[0] == 1 for k in source.reads)
    assert len(source.reads) == len(set((k[1].start,k[2].start) for k in source.reads))


def test_equal_histograms_different_configuration():
    rng = np.random.default_rng(2)
    y,x = np.indices((31,31))
    disk = (y-15)**2+(x-15)**2 <= 100
    a = np.zeros((31,31),float)
    b = a.copy()
    cells = np.flatnonzero(disk)
    n = len(cells)//2
    a.flat[cells[:n]] = 0.4
    b.flat[rng.choice(cells,n,replace=False)] = 0.4
    kw = dict(cell_size=1,radii=[10],threshold=0.15,lags=[1])
    aa = sample_raster_neighbourhoods(a,[15],[15],**kw).iloc[0]
    bb = sample_raster_neighbourhoods(b,[15],[15],**kw).iloc[0]
    np.testing.assert_allclose(aa[["M10","H10","fraction10"]],
                               bb[["M10","H10","fraction10"]])
    assert bb.E1_10 > aa.E1_10
    assert bb.NS1_10 > aa.NS1_10


def test_land_and_quality_support_are_not_zero_filled_observations():
    a = np.full((11,11),0.3)
    land = np.ones_like(a,bool)
    land[:, :5] = False
    valid = np.zeros_like(land)
    valid[5,5] = True
    result = sample_raster_neighbourhoods(
        a,[5],[5],cell_size=1,radii=[3],land_mask=land,valid_mask=valid,
        threshold=0.15,lags=[1],min_coverage=0.8,
    ).iloc[0]
    assert result.local == 0.3
    assert np.isnan(result.H3) and np.isnan(result.E1_3)
    assert 0 < result.coverage3 < 0.8
    assert 0 < result.land_fraction3 < 1


def test_empty_and_outside_queries_and_invalid_parameters():
    a = np.ones((4,4))
    empty = sample_raster_neighbourhoods(a,np.array([],int),np.array([],int),
                                        cell_size=1,radii=[1])
    assert empty.empty and "H1" in empty
    with pytest.raises(ValueError,match="lags"):
        sample_raster_neighbourhoods(a,[1],[1],cell_size=10,radii=[50],lags=[15])
    with pytest.raises(ValueError,match="integer"):
        sample_raster_neighbourhoods(a,[1.5],[1],cell_size=1,radii=[1])
