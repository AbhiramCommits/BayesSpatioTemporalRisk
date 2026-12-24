"""Build the real events and mileage logs from public data.

Sources (downloaded once into data/real/raw, not redistributed):

* NHTSA Standing General Order 2021-01 ADS incident reports: every reported crash.
* Waymo Safety Impact Data Hub: which of those reports were rider-only crashes and
  where they happened (CSV2), the human benchmark (CSV3), and cumulative rider-only
  miles per S2 cell at the end of each quarter (CSV4, one file per release).
* Census 2020 ZIP code tabulation areas.

The output has the same form as the simulated logs: one row per event and one row
per mileage segment, already labelled with a cell (ZIP area) and a time block
(quarter), so the same Spark rollup and models run on both.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import s2sphere
from shapely import STRtree
from shapely.geometry import Polygon

from .config import DATA_DIR

REAL_DIR = DATA_DIR / "real"
RAW_DIR = REAL_DIR / "raw"

NHTSA = "https://static.nhtsa.gov/odi/ffdd/sgo-2021-01"
WAYMO = "https://storage.googleapis.com/waymo-uploads/files/documents/safety/safety-impact-data"
ZCTA = "https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_us_zcta520_500k.zip"

# Last month covered by each mileage release. Differences between neighbours give
# the miles driven in one quarter. June 2026 uses Waymo's corrected file.
RELEASES = ("202409", "202412", "202503", "202506", "202509", "202512", "202603", "202606", "202609")
QUARTERS = tuple(f"{r[:4]}Q{int(r[4:]) // 3}" for r in RELEASES[1:])
CORRECTED = {"202606": "_v2"}
AREA_NAMES = {
    "SAN_FRANCISCO": "San Francisco",
    "PHOENIX": "Maricopa",
    "LOS_ANGELES": "Los Angeles",
    "AUSTIN": "Travis",
}
COUNTIES = ("Los Angeles", "Maricopa", "San Francisco", "San Mateo", "Santa Clara", "Travis")

# 85288 was split from 85281 after the 2020 census.
ZIP_ALIASES = {"85288": "85281"}
EQUAL_AREA = "EPSG:5070"
UNIT_MILES = 1_000_000.0


def _waymo_url(name: str) -> str:
    return f"{WAYMO}/{urllib.parse.quote(name)}"


def sources() -> dict[str, str]:
    """Local file name -> URL."""
    latest = RELEASES[-1]
    out = {
        "nhtsa_current.csv": f"{NHTSA}/SGO-2021-01_Incident_Reports_ADS.csv",
        "nhtsa_archive.csv": f"{NHTSA}/Archive-2021-2025/SGO-2021-01_Incident_Reports_ADS.csv",
        "crashes.csv": _waymo_url(
            f"CSV2 - Crashes with SGO ID and Group Membership 202009-{latest}-2022benchmark.csv"
        ),
        "benchmarks.csv": _waymo_url(
            f"CSV3 - Collision Counts and Comparison to Benchmarks 202009-{latest}-2022benchmark.csv"
        ),
        "zcta.zip": ZCTA,
    }
    for r in RELEASES:
        out[f"miles_{r}.csv"] = _waymo_url(
            "CSV4 - Miles and Benchmark Crashes for Dynamic Benchmark "
            f"202009-{r}-2022benchmark{CORRECTED.get(r, '')}.csv"
        )
    return out


def download(raw_dir: Path = RAW_DIR) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)

    def fetch(item: tuple[str, str]) -> None:
        name, url = item
        path = raw_dir / name
        if path.exists():
            return
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=300) as response:
            body = response.read()
        partial = path.with_suffix(".part")
        partial.write_bytes(body)
        partial.rename(path)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, sources().items()))


def read_miles(path: Path) -> pd.DataFrame:
    """Cumulative rider-only miles per (county, S2 cell) in one release."""
    df = pd.read_csv(path, encoding="utf-8-sig", dtype={"S2 Cell": str})
    df = df.rename(columns={"Location": "county", "county_name": "county", "S2 Cell": "s2"})
    df["county"] = df["county"].replace(AREA_NAMES)
    df = df.drop_duplicates(["county", "s2"]).rename(columns={"Waymo RO Miles": "miles"})
    return df[["county", "s2", "miles"]]


def quarterly_miles(releases: list[pd.DataFrame]) -> tuple[pd.DataFrame, dict]:
    """Difference consecutive cumulative releases.

    A county's first release holds all its earlier miles, so its quarters only start
    with the release after that. Small decreases, where a later release moved miles
    to another cell, count as zero and are reported.
    """
    rows, decreases = [], 0.0
    for t in range(1, len(releases)):
        before, after = releases[t - 1], releases[t]
        after = after[after["county"].isin(set(before["county"]))]
        merged = after.merge(before, on=["county", "s2"], how="outer", suffixes=("", "_before"))
        change = merged["miles"].fillna(0.0) - merged["miles_before"].fillna(0.0)
        decreases += float(-change[change < 0].sum())
        merged["miles"] = change.clip(lower=0.0)
        merged["time_block"] = t - 1
        rows.append(merged.loc[merged["miles"] > 0, ["county", "s2", "time_block", "miles"]])
    out = pd.concat(rows, ignore_index=True)
    return out, {"decreases_set_to_zero_miles": decreases}


def s2_polygon(token: str) -> Polygon:
    cell = s2sphere.Cell(s2sphere.CellId(int(token)))
    corners = [s2sphere.LatLng.from_point(cell.get_vertex(i)) for i in range(4)]
    return Polygon([(c.lng().degrees, c.lat().degrees) for c in corners])


def cell_to_zip_shares(s2_ids: list[str], zips: gpd.GeoDataFrame) -> pd.DataFrame:
    """Share of each S2 cell's area in each ZIP area; the shares of a cell sum to 1."""
    cells = gpd.GeoDataFrame(
        {"s2": s2_ids}, geometry=[s2_polygon(s) for s in s2_ids], crs="EPSG:4326"
    ).to_crs(EQUAL_AREA)
    pieces = gpd.overlay(cells, zips[["zip", "geometry"]], how="intersection", keep_geom_type=True)
    pieces["area"] = pieces.geometry.area
    pieces = pieces.groupby(["s2", "zip"], as_index=False)["area"].sum()
    pieces["share"] = pieces["area"] / pieces.groupby("s2")["area"].transform("sum")
    return pieces[["s2", "zip", "share"]]


def select_crashes(raw_dir: Path) -> pd.DataFrame:
    """Rider-only crashes from NHTSA's reports in the study counties and quarters.

    An event is a crash NHTSA counts as in transport that had an impact of at least
    1 mph or a reported injury. `critical` marks a reported injury.
    """
    hub = pd.read_csv(raw_dir / "crashes.csv", encoding="utf-8-sig", dtype=str)
    nhtsa = pd.concat(
        [
            pd.read_csv(raw_dir / name, encoding="utf-8-sig", encoding_errors="replace", dtype=str)
            for name in ("nhtsa_current.csv", "nhtsa_archive.csv")
        ],
        ignore_index=True,
    )
    hub["in_nhtsa"] = hub["SGO Report ID"].isin(set(nhtsa["Report ID"]))
    month = hub["Year Month"].astype(int)
    hub["quarter"] = [f"{m // 100}Q{(m % 100 - 1) // 3 + 1}" for m in month]
    hub = hub[hub["County"].isin(COUNTIES) & hub["quarter"].isin(QUARTERS)].copy()

    injury = hub["Is Any-Injury-Reported"] == "True"
    in_transport = hub["Is NHTSA Reportable In-Transport"] == "True"
    contact = hub["Is NHTSA Reportable In-Transport Delta-V Less than 1 MPH"] == "False"
    hub = hub[in_transport & (contact | injury)].copy()
    hub["severity"] = np.where(hub["Is Any-Injury-Reported"] == "True", "critical", "other")
    hub["time_block"] = hub["quarter"].map({q: i for i, q in enumerate(QUARTERS)}).astype(int)
    hub["zip"] = hub["Zip Code"].fillna("").str.strip().replace(ZIP_ALIASES)
    return hub.rename(columns={"SGO Report ID": "report_id", "County": "county"})[
        ["report_id", "county", "time_block", "zip", "severity", "in_nhtsa"]
    ].reset_index(drop=True)


def zip_adjacency(zips: gpd.GeoDataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of ZIP areas that share a border.

    Unlike the simulated grid the graph is not connected: the metros are separate.
    The model's zero-mean N(0, 1) prior on the raw field keeps the prior proper.
    """
    geoms = zips.geometry.buffer(25).values  # metres; closes gaps left by simplified borders
    left, right = STRtree(geoms).query(geoms, predicate="intersects")
    keep = left < right
    order = np.lexsort((right[keep], left[keep]))
    return left[keep][order], right[keep][order]


def _standardize(x: pd.Series) -> pd.Series:
    return (x - x.mean()) / x.std(ddof=0)


def cell_covariates(raw_dir: Path, shares: pd.DataFrame, zips: gpd.GeoDataFrame) -> pd.DataFrame:
    """Log human crash rate and log traffic density per ZIP area, standardized."""
    df = pd.read_csv(
        raw_dir / f"miles_{RELEASES[-1]}.csv", encoding="utf-8-sig", dtype={"S2 Cell": str}
    ).rename(columns={"S2 Cell": "s2", "HPMS Yearly Vehicle Miles Traveled": "vmt"})
    df = df[df["Outcome"] == "police_reported"].merge(shares, on="s2")
    for col in ("vmt", "Benchmark Crash Count"):
        df[col] = df[col] * df["share"]
    by_zip = df.groupby("zip")[["vmt", "Benchmark Crash Count"]].sum()
    out = zips.set_index("zip")[["area_km2"]].join(by_zip).fillna(0.0)
    vmt_m = out["vmt"] / 1e6
    # Adding one crash per million miles keeps ZIP areas with almost no traffic finite.
    out["human_crash_rate"] = _standardize(
        np.log((out["Benchmark Crash Count"] + 1.0) / (vmt_m + 1.0))
    )
    out["traffic_density"] = _standardize(np.log((vmt_m + 0.1) / out["area_km2"]))
    return out.reset_index()


def human_benchmarks(raw_dir: Path = RAW_DIR) -> dict[str, float]:
    """Human injury-crash rate per million miles by county, from Waymo's data hub.

    Only the two "observed" variants are used, which don't add an estimate of the
    injuries that never reached the police, and the lower of the two is returned.
    """
    df = pd.read_csv(raw_dir / "benchmarks.csv", encoding="utf-8-sig")
    observed = df["Benchmark Comparison"].str.contains(r"\(observed", case=False)
    df = df[observed & (df["Grouping Type"] == "All Crashes") & df["County Name"].isin(COUNTIES)]
    return df.groupby("County Name")["Benchmark IPMM"].min().astype(float).to_dict()


def build(raw_dir: Path = RAW_DIR, out_dir: Path = REAL_DIR) -> dict:
    """Write raw_events, raw_mileage and cells parquet files plus meta.json."""
    releases = [read_miles(raw_dir / f"miles_{r}.csv") for r in RELEASES]
    miles, audit = quarterly_miles(releases)
    miles = miles[miles["county"].isin(COUNTIES)].reset_index(drop=True)
    crashes = select_crashes(raw_dir)

    zips = gpd.read_file(raw_dir / "zcta.zip")[["ZCTA5CE20", "geometry"]]
    zips = zips.rename(columns={"ZCTA5CE20": "zip"}).to_crs(EQUAL_AREA)
    shares = cell_to_zip_shares(sorted(miles["s2"].unique()), zips)
    by_zip = miles.merge(shares, on="s2")
    by_zip["miles"] *= by_zip["share"]
    placed = float(by_zip["miles"].sum() / miles["miles"].sum())

    # The spatial units: ZIP areas with rider-only miles, in the county with most of them.
    totals = by_zip.groupby(["zip", "county"], as_index=False)["miles"].sum()
    home = totals.sort_values("miles").drop_duplicates("zip", keep="last").sort_values("zip")
    home = home[home["miles"] >= 1.0]
    zips = zips[zips["zip"].isin(home["zip"])].sort_values("zip").reset_index(drop=True)
    zips["cell_id"] = zips.index
    zips["county"] = home["county"].to_numpy()
    zips["region_id"] = zips["county"].map({c: i for i, c in enumerate(COUNTIES)}).astype(int)
    zips["area_km2"] = zips.geometry.area / 1e6
    cell_of = dict(zip(zips["zip"], zips["cell_id"], strict=True))

    # Keep only the county-quarters whose miles are known.
    known = miles[["county", "time_block"]].drop_duplicates()
    crashes = crashes.merge(known, on=["county", "time_block"])
    driven = by_zip.groupby(["zip", "time_block"])["miles"].sum()
    crashes["cell_id"] = crashes["zip"].map(cell_of)
    has_miles = np.array(
        [
            driven.get((z, t), 0.0) >= 1.0
            for z, t in zip(crashes["zip"], crashes["time_block"], strict=True)
        ]
    )
    crashes["placed"] = crashes["cell_id"].notna() & has_miles

    # Some reports have no usable ZIP code. Their miles must not count as crash-free,
    # so each county-quarter's exposure is scaled by the share of crashes placed.
    located = (
        crashes.groupby(["county", "time_block"])["placed"].agg(["mean", "size"]).reset_index()
    )
    located = located.rename(columns={"mean": "located_share", "size": "crashes"})
    by_zip = by_zip.merge(located, on=["county", "time_block"], how="left")
    by_zip["located_share"] = by_zip["located_share"].fillna(1.0)
    by_zip["reported_miles"] = by_zip["miles"]
    by_zip["miles"] *= by_zip["located_share"]

    mileage = by_zip[by_zip["zip"].isin(cell_of)].copy()
    mileage["cell_id"] = mileage["zip"].map(cell_of).astype(int)
    events = crashes[crashes["placed"]].copy()
    events["cell_id"] = events["cell_id"].astype(int)
    cells = zips.drop(columns="geometry").merge(
        cell_covariates(raw_dir, shares, zips).drop(columns="area_km2"), on="zip"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    events[["report_id", "cell_id", "time_block", "severity"]].to_parquet(
        out_dir / "raw_events.parquet", index=False
    )
    mileage[["cell_id", "time_block", "miles", "reported_miles"]].to_parquet(
        out_dir / "raw_mileage.parquet", index=False
    )
    cells.to_parquet(out_dir / "cells.parquet", index=False)
    zips.to_parquet(out_dir / "zips.parquet", index=False)
    located.to_csv(out_dir / "located.csv", index=False)

    meta = {
        "quarters": list(QUARTERS),
        "counties": list(COUNTIES),
        "zip_areas": int(len(zips)),
        "s2_cells": int(miles["s2"].nunique()),
        "rider_only_miles": float(miles["miles"].sum()),
        "share_of_miles_placed_in_a_zip": placed,
        **audit,
        "crashes": int(len(crashes)),
        "crashes_with_injury": int((crashes["severity"] == "critical").sum()),
        "crashes_found_in_nhtsa_files": int(crashes["in_nhtsa"].sum()),
        "crashes_placed": int(crashes["placed"].sum()),
        "injury_crashes_placed": int(
            (crashes["placed"] & (crashes["severity"] == "critical")).sum()
        ),
        "crashes_without_zip": int((crashes["zip"] == "").sum()),
        "human_injury_rate": human_benchmarks(raw_dir),
        **earlier_rates(raw_dir, releases[0]),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def earlier_rates(raw_dir: Path, first_release: pd.DataFrame) -> dict:
    """Crash rates before the study period, used only to centre the intercept prior."""
    hub = pd.read_csv(raw_dir / "crashes.csv", encoding="utf-8-sig", dtype=str)
    areas = first_release.groupby("county")["miles"].sum()
    hub = hub[(hub["Year Month"].astype(int) <= int(RELEASES[0])) & hub["County"].isin(areas.index)]
    injury = hub["Is Any-Injury-Reported"] == "True"
    contact = hub["Is NHTSA Reportable In-Transport Delta-V Less than 1 MPH"] == "False"
    event = (hub["Is NHTSA Reportable In-Transport"] == "True") & (contact | injury)
    millions = float(areas.sum()) / UNIT_MILES
    return {
        "earlier_million_miles": millions,
        "earlier_crash_rate": float(event.sum() / millions),
        "earlier_injury_rate": float((event & injury).sum() / millions),
    }


def load_table(outcome: str, data_dir: Path = REAL_DIR) -> pd.DataFrame:
    """The rolled-up table with `event_count` set to 'crash' or 'injury' counts."""
    df = pd.read_parquet(data_dir / "exposure_table.parquet")
    if outcome == "injury":
        df["event_count"] = df["critical_count"]
    elif outcome != "crash":
        raise ValueError(f"unknown outcome {outcome!r}")
    df["unit_miles"] = UNIT_MILES
    return df.sort_values(["cell_id", "time_block"]).reset_index(drop=True)
