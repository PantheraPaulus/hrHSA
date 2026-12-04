import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import Point, box

from hsa import FeatureSpec
from hsa.rsf import FrequentistRSF
from hsa.sampling import sample_raster_stack


def test_monthly_controls_and_raster_support():
    dates = pd.to_datetime(["2020-01-01", "2020-03-01"])
    raster = xr.DataArray(
        np.array([1., 3.])[:, None, None, None] * np.ones((2, 1, 2, 2)),
        dims=("time", "band", "y", "x"),
        coords=dict(time=dates, band=["NDVI"], y=[1., 0.], x=[0., 1.]),
    )
    pts = gpd.GeoDataFrame(
        {"Timestamp": pd.to_datetime(["2020-01-31", "2020-03-02"], utc=True), "id": "A"},
        geometry=[Point(0, 0), Point(1, 1)], crs=3857,
    )
    domain = gpd.GeoDataFrame(geometry=[box(-.1, -.1, 1.1, 1.1)], crs=3857)
    model = FrequentistRSF(pts, raster, id_col="id", domain=domain, spec=FeatureSpec(linear=["NDVI"]))
    rows = model.sample_training_data(sampling_factor=3)
    assert rows.groupby("Timestamp").size().tolist() == [4, 4]
    assert rows.groupby("Timestamp").NDVI.mean().tolist() == [1., 3.]
    pts.loc[0, "Timestamp"] = pd.Timestamp("2020-02-29", tz="UTC")
    pts.loc[1, "geometry"] = Point(2, 1)
    assert sample_raster_stack(pts, raster).NDVI.isna().all()
