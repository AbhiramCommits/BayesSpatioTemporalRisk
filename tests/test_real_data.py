"""Real-data preparation, checked on small hand-made inputs (no downloads)."""

from __future__ import annotations

from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import box

from bstr.aggregate import prepare_binned_views, run_aggregation
from bstr.baselines import fit_fixed_effects_poisson, predict_rate
from bstr.checks import group_ppc
from bstr.config import REAL_COVARIATES, Priors, RealConfig, covariate_columns, exposure_units
from bstr.model import build_model, fit_model, posterior_rate_draws
from bstr.real_data import (
    EQUAL_AREA,
    UNIT_MILES,
    cell_to_zip_shares,
    quarterly_miles,
    s2_polygon,
    zip_adjacency,
)


def release(rows):
    return pd.DataFrame(rows, columns=["county", "s2", "miles"])


def test_quarterly_miles_differences_cumulative_releases():
    miles, audit = quarterly_miles(
        [
            release([("A", "1", 100.0), ("A", "2", 50.0)]),
            release([("A", "1", 130.0), ("A", "2", 45.0), ("A", "3", 7.0), ("B", "9", 1000.0)]),
            release([("A", "1", 130.0), ("A", "2", 60.0), ("A", "3", 7.0), ("B", "9", 1010.0)]),
        ]
    )
    got = {(r.county, r.s2, r.time_block): r.miles for r in miles.itertuples()}
    # B's first release holds its whole history, so B only counts from the next one.
    assert got == {("A", "1", 0): 30.0, ("A", "3", 0): 7.0, ("A", "2", 1): 15.0, ("B", "9", 1): 10.0}
    assert audit["decreases_set_to_zero_miles"] == 5.0


def test_cell_is_split_between_zip_areas_by_area():
    s2 = "9868762014917066752"
    x0, y0, x1, y1 = (
        gpd.GeoSeries([s2_polygon(s2)], crs="EPSG:4326").to_crs(EQUAL_AREA).total_bounds
    )
    middle = (x0 + x1) / 2
    zips = gpd.GeoDataFrame(
        {"zip": ["left", "right", "elsewhere"]},
        geometry=[
            box(x0 - 1, y0 - 1, middle, y1 + 1),
            box(middle, y0 - 1, x1 + 1, y1 + 1),
            box(x1 + 9e4, y0, x1 + 9.1e4, y1),
        ],
        crs=EQUAL_AREA,
    )
    shares = cell_to_zip_shares([s2], zips).set_index("zip")["share"]
    assert set(shares.index) == {"left", "right"}
    assert shares.sum() == pytest.approx(1.0)
    assert shares["left"] == pytest.approx(0.5, abs=0.05)


def test_zip_adjacency_allows_separate_metros():
    zips = gpd.GeoDataFrame(
        geometry=[box(0, 0, 1e3, 1e3), box(1e3, 0, 2e3, 1e3), box(9e5, 0, 9.01e5, 1e3)], crs=EQUAL_AREA
    )
    left, right = zip_adjacency(zips)
    assert list(zip(left, right, strict=True)) == [(0, 1)]


@pytest.fixture(scope="module")
def real_table(tmp_path_factory):
    """Four ZIP areas x three quarters with a known rate of 5 crashes per million miles."""
    path = tmp_path_factory.mktemp("real")
    rng = np.random.default_rng(1)
    grid = pd.MultiIndex.from_product([range(4), range(3)], names=["cell_id", "time_block"])
    mileage = grid.to_frame(index=False).assign(miles=20e6)
    # A ZIP-quarter without miles, and a crash in it that has to be dropped and counted.
    mileage = mileage[(mileage["cell_id"] != 3) | (mileage["time_block"] != 0)]
    counts = rng.poisson(100, len(mileage))
    events = mileage.loc[mileage.index.repeat(counts), ["cell_id", "time_block"]]
    events = pd.concat([events, pd.DataFrame({"cell_id": [3], "time_block": [0]})])
    events["severity"] = "other"
    cells = pd.DataFrame({"cell_id": range(4), "region_id": [0, 0, 1, 1]})
    for name in REAL_COVARIATES:
        cells[name] = rng.normal(size=4)
    for name, table in {"raw_events": events, "raw_mileage": mileage, "cells": cells}.items():
        table.to_parquet(path / f"{name}.parquet", index=False)
    result = run_aggregation(
        RealConfig(4, 3, 2),
        path,
        path,
        verbose=False,
        prepare=prepare_binned_views,
        cell_table="cells.parquet",
    )
    return SimpleNamespace(df=result["exposure"].assign(unit_miles=UNIT_MILES), stats=result["stats"])


def test_rollup_accepts_prebinned_logs(real_table):
    assert len(real_table.df) == 11
    assert real_table.stats["dropped_events"] == 1
    assert covariate_columns(real_table.df) == list(REAL_COVARIATES)
    assert exposure_units(real_table.df) == pytest.approx(np.full(11, 20.0))


def test_rates_are_per_million_miles(real_table):
    df = real_table.df
    rate = predict_rate(fit_fixed_effects_poisson(df, n_regions=2, n_time_blocks=3), df)
    assert rate.mean() == pytest.approx(5.0, rel=0.1)
    model = build_model(
        df, (np.array([0, 2]), np.array([1, 3])), RealConfig(4, 3, 2), Priors(ALPHA_MU=1.6)
    )
    idata = fit_model(model, draws=150, tune=300, chains=1, seed=5)
    assert posterior_rate_draws(idata, df).mean() == pytest.approx(5.0, rel=0.15)
    by_region = group_ppc(idata, df, "region_id")
    assert by_region["observed"].sum() == df["event_count"].sum()


def test_group_ppc_flags_a_group_that_does_not_fit():
    rng = np.random.default_rng(0)
    draws = xr.DataArray(rng.poisson(5, size=(1, 4000, 4)), dims=("chain", "draw", "obs"))
    idata = SimpleNamespace(posterior_predictive={"y": draws})
    df = pd.DataFrame({"g": ["ok", "ok", "bad", "bad"], "event_count": [5, 5, 20, 20]})
    out = group_ppc(idata, df, "g").set_index("g")
    assert out.loc["bad", "p_value"] < 0.001
    assert out.loc["ok", "p_value"] > 0.5
