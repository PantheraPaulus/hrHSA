"""Exact, chunk-routed neighbourhood sampling on regular metric rasters.

No whole-raster materialization or implicit reprojection. Callers provide pixel
indices, metric pixel size, and optional window-level land/quality masks.
"""
from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache

import numpy as np
import pandas as pd


@lru_cache(maxsize=128)
def _offsets(radius, cell_size, dy=0, dx=0):
    k = int(radius / cell_size)
    y, x = np.mgrid[-k:k+1, -k:k+1]
    disk = (y * cell_size)**2 + (x * cell_size)**2 <= radius**2
    disk &= ((y + dy) * cell_size)**2 + ((x + dx) * cell_size)**2 <= radius**2
    return y[disk], x[disk]


def _sum_at(field, rows, cols, dy, dx, *, engine, batch_pixels):
    """Sum a footprint, switching between sparse gathers and row prefixes."""
    if not len(dy):
        return np.zeros(len(rows), dtype=float)
    sparse = engine == "sparse" or (
        engine == "auto" and len(rows) * len(dy) <= 2 * field.size
    )
    out = np.zeros(len(rows), dtype=np.float64)
    if sparse:
        batch = max(1, batch_pixels // len(dy))
        for i in range(0, len(rows), batch):
            j = slice(i, i + batch)
            out[j] = field[rows[j, None]+dy, cols[j, None]+dx].sum(
                axis=1, dtype=np.float64
            )
    else:
        p = np.zeros((field.shape[0], field.shape[1]+1), dtype=np.float64)
        np.cumsum(field, axis=1, dtype=np.float64, out=p[:, 1:])
        for y in np.unique(dy):
            xs = dx[dy == y]
            out += p[rows+y, cols+xs.max()+1] - p[rows+y, cols+xs.min()]
    return out


class _ChunkReader:
    """Bounded LRU of decoded source chunks, scoped to one call/time slice."""
    def __init__(self, source, time_index, chunks, cache_bytes):
        self.source = source
        self.time_index = time_index
        self.chunks = chunks
        self.shape = source.shape[-2:]
        self.cache = OrderedDict()
        self.bytes = 0
        self.budget = cache_bytes

    def block(self, tr, tc):
        key = (tr, tc)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        cy, cx = self.chunks
        y, x = tr*cy, tc*cx
        s = (slice(y, min(y+cy, self.shape[0])),
             slice(x, min(x+cx, self.shape[1])))
        index = s if self.time_index is None else (self.time_index, *s)
        a = np.asarray(self.source[index])
        if a.nbytes <= self.budget and self.budget:
            while self.cache and self.bytes + a.nbytes > self.budget:
                _, old = self.cache.popitem(last=False)
                self.bytes -= old.nbytes
            self.cache[key] = a
            self.bytes += a.nbytes
        return a

    def window(self, y0, y1, x0, x1):
        cy, cx = self.chunks
        out = np.empty((y1-y0, x1-x0), dtype=self.source.dtype)
        for tr in range(y0//cy, (y1-1)//cy+1):
            for tc in range(x0//cx, (x1-1)//cx+1):
                y, x = tr*cy, tc*cx
                a, b = max(y0, y), min(y1, y+cy)
                c, d = max(x0, x), min(x1, x+cx)
                out[a-y0:b-y0, c-x0:d-x0] = self.block(tr, tc)[a-y:b-y, c-x:d-x]
        return out


def _window_stats(z, good, land, rows, cols, radii, cell_size, threshold,
                  lags, min_coverage, min_land_fraction, min_pair_coverage,
                  min_pairs, sd_floor, engine, batch_pixels):
    out = {}
    local = np.where(good[rows, cols], z[rows, cols], np.nan)
    val = np.where(good, z, 0.0)

    def sums(field, offsets):
        return _sum_at(field, rows, cols, *offsets,
                       engine=engine, batch_pixels=batch_pixels)

    for rad in radii:
        suffix = f"{rad:g}"
        disk = _offsets(rad, cell_size)
        expected = sums(land, disk)
        count = sums(good, disk)
        coverage = np.divide(count, expected, out=np.zeros_like(count), where=expected > 0)
        ok = ((count > 0) & (expected >= max(1, min_land_fraction*len(disk[0])))
              & (coverage >= min_coverage) & land[rows, cols])
        mean = np.divide(sums(val, disk), count, out=np.full_like(count, np.nan), where=ok)
        m2 = np.divide(sums(val*val, disk), count, out=np.full_like(count, np.nan), where=ok)
        sd = np.sqrt(np.maximum(m2-mean*mean, 0))
        out.update({f"M{suffix}": mean, f"H{suffix}": sd,
                    f"C{suffix}": local-mean, f"coverage{suffix}": coverage,
                    f"land_fraction{suffix}": expected/len(disk[0])})
        if threshold is not None:
            out[f"fraction{suffix}"] = np.divide(
                sums(good & (z >= threshold), disk), count,
                out=np.full_like(count, np.nan), where=ok
            )
        for lag in lags:
            k = int(round(lag/cell_size))
            totals = np.zeros((5, len(rows)))
            for dy, dx in ((0, k), (k, 0)):
                offsets = _offsets(rad, cell_size, dy, dx)
                if not len(offsets[0]):
                    continue
                h, w = z.shape
                a = (slice(0, h-dy), slice(0, w-dx))
                b = (slice(dy, h), slice(dx, w))
                gp = good[a] & good[b]
                lp = land[a] & land[b]
                diff = np.where(gp, z[a]-z[b], 0)
                fields = [lp, gp, diff*diff, np.abs(diff)]
                if threshold is not None:
                    fields.append(gp & ((z[a]>=threshold) != (z[b]>=threshold)))
                for i, f in enumerate(fields):
                    padded = np.zeros(z.shape, dtype=f.dtype)
                    padded[a] = f
                    totals[i] += sums(padded, offsets)
            nland, n, sq, absolute, edges = totals
            cov = np.divide(n, nland, out=np.zeros_like(n), where=nland > 0)
            pair_ok = ok & (n >= min_pairs) & (cov >= min_pair_coverage)
            tag = f"{lag:g}_{suffix}"
            gamma = np.divide(0.5*sq, n, out=np.full_like(n, np.nan), where=pair_ok)
            out[f"semivariance{tag}"] = gamma
            out[f"NS{tag}"] = gamma/(sd*sd+sd_floor*sd_floor)
            out[f"G{tag}"] = np.divide(absolute, n*lag, out=np.full_like(n, np.nan),
                                      where=pair_ok)
            out[f"paircoverage{tag}"] = cov
            if threshold is not None:
                out[f"E{tag}"] = np.divide(edges, n, out=np.full_like(n, np.nan),
                                          where=pair_ok)
    return {"local": local, **out}


def sample_raster_neighbourhoods(
    source, rows, cols, *, cell_size, radii, time_index=None, chunks=None,
    land_mask=None, valid_mask=None, scale=1.0, fill_value=None, threshold=None,
    lags=(), min_coverage=0.8, min_land_fraction=0.0, min_pair_coverage=0.8,
    min_pairs=3, sd_floor=0.005, cache_bytes=256*1024**2,
    batch_pixels=1_000_000, engine="auto",
):
    """Sample exact disks and optional cardinal pixel-pair statistics.

    Source is a NumPy/Zarr-like (y,x) or (time,y,x) array; for the latter give
    time_index. Rows/cols are integer pixel indices in the source grid. Metric
    distances assume square pixels. Out-of-grid locations return NaNs.
    land_mask and valid_mask are optional callables (row_slice, col_slice)
    returning boolean arrays for the in-bounds window, or 2-D boolean arrays.
    The valid mask is combined with finite, non-fill and terrestrial pixels.
    Coverage is valid/land; land_fraction is land/full disk. Outside the source
    is not land. Supply a sufficient raster halo if land continues outside it.
    Pairs have both centres in the disk; only horizontal/vertical offsets are
    counted once. Thresholds apply after scaling. Output preserves input order.
    Engine controls computation only, not the statistic or missingness.
    """
    if engine not in {"auto", "sparse", "prefix"}:
        raise ValueError("engine must be auto, sparse or prefix")
    if len(source.shape) not in (2, 3):
        raise ValueError("source must be 2-D or 3-D")
    if (len(source.shape) == 3) != (time_index is not None):
        raise ValueError("provide time_index for a 3-D source only")
    if time_index is not None and (
        not isinstance(time_index, (int, np.integer))
        or not 0 <= time_index < source.shape[0]
    ):
        raise ValueError("invalid time_index")
    cell_size = float(cell_size)
    radii = tuple(dict.fromkeys(map(float, radii)))
    lags = tuple(dict.fromkeys(map(float, lags)))
    if not np.isfinite(cell_size) or cell_size <= 0 or not radii or any(
        not np.isfinite(r) or r <= 0 for r in radii
    ):
        raise ValueError("cell_size and radii must be finite and positive")
    if any(not np.isfinite(l) or l <= 0 or l < cell_size or
           not np.isclose(l/cell_size, round(l/cell_size)) for l in lags):
        raise ValueError("lags must be positive multiples of cell_size")
    if (not all(0 <= v <= 1 for v in (min_coverage, min_land_fraction, min_pair_coverage))
        or min_pairs < 1 or not np.isfinite(sd_floor) or sd_floor <= 0
        or cache_bytes < 0 or batch_pixels < 1 or not np.isfinite(scale)
        or (threshold is not None and not np.isfinite(threshold))):
        raise ValueError("invalid coverage, threshold, scale or workspace configuration")
    rows, cols = np.asarray(rows), np.asarray(cols)
    if (rows.ndim != 1 or rows.shape != cols.shape
        or rows.dtype.kind not in "iu" or cols.dtype.kind not in "iu"):
        raise ValueError("rows and cols must be equal-length integer vectors")
    rows, cols = rows.astype(np.int64), cols.astype(np.int64)
    h, w = source.shape[-2:]
    native = getattr(source, "chunks", None)
    if chunks is None:
        chunks = native[-2:] if native is not None else (512, 512)
    cy, cx = map(int, chunks)
    if cy <= 0 or cx <= 0:
        raise ValueError("chunks must be positive")
    reader = _ChunkReader(source, time_index, (cy, cx), int(cache_bytes))
    halo = int(max(radii)/cell_size)
    result = {"local": np.full(len(rows), np.nan)}
    for rad in radii:
        suffix = f"{rad:g}"
        for name in ("M", "H", "C", "coverage", "land_fraction"):
            result[name+suffix] = np.full(len(rows), np.nan)
        if threshold is not None:
            result["fraction"+suffix] = np.full(len(rows), np.nan)
        for lag in lags:
            for name in ("semivariance", "NS", "G", "paircoverage") + (
                ("E",) if threshold is not None else ()
            ):
                result[f"{name}{lag:g}_{suffix}"] = np.full(len(rows), np.nan)
    ids = np.flatnonzero((rows>=0)&(rows<h)&(cols>=0)&(cols<w))
    tiles = pd.DataFrame({"i": ids, "tr": rows[ids]//cy, "tc": cols[ids]//cx})
    for _, group in tiles.groupby(["tr", "tc"], sort=True):
        ix = group.i.to_numpy()
        coords, inverse = np.unique(np.column_stack((rows[ix], cols[ix])),
                                    axis=0, return_inverse=True)
        rr, cc = coords.T
        y0, y1 = int(rr.min()-halo), int(rr.max()+halo+1)
        x0, x1 = int(cc.min()-halo), int(cc.max()+halo+1)
        a, b, c, d = max(0,y0), min(h,y1), max(0,x0), min(w,x1)
        shape = (y1-y0, x1-x0)
        inner = (slice(a-y0,b-y0), slice(c-x0,d-x0))
        raw = reader.window(a,b,c,d)
        v = raw.astype(np.float64)*scale
        def mask(obj):
            if obj is None:
                return np.ones(raw.shape, dtype=bool)
            s = (slice(a,b), slice(c,d))
            m = np.asarray(obj(*s) if callable(obj) else obj[s], dtype=bool)
            if m.shape != raw.shape:
                raise ValueError("window mask has wrong shape")
            return m
        land = np.zeros(shape, bool)
        good = np.zeros(shape, bool)
        z = np.zeros(shape, float)
        land[inner] = mask(land_mask)
        valid = np.isfinite(v) & mask(valid_mask) & land[inner]
        if fill_value is not None:
            valid &= raw != fill_value
        good[inner] = valid
        z[inner] = np.where(valid, v, 0.0)
        stats = _window_stats(z, good, land, rr-y0, cc-x0, radii, cell_size,
                              threshold, lags, min_coverage, min_land_fraction,
                              min_pair_coverage, min_pairs, sd_floor, engine, batch_pixels)
        for name, values in stats.items():
            result[name][ix] = values[inverse]
    return pd.DataFrame(result)


__all__ = ["sample_raster_neighbourhoods"]
