"""County decisions, figures and the written readout for the real data."""

from __future__ import annotations

import json
import math
from pathlib import Path

import arviz as az
import geopandas as gpd
import numpy as np
import pandas as pd

from .config import ARTIFACTS_DIR, FIGURES_DIR, REPORTS_DIR, ROOT
from .model import posterior_rate_draws
from .readout import assurance_decision, posterior_region_block_rate
from .real_data import COUNTIES, QUARTERS, REAL_DIR, load_table

RESULTS = ROOT / "results" / "real"
LAST_YEAR = tuple(range(len(QUARTERS) - 4, len(QUARTERS)))
LABELS = {
    "Los Angeles": "Los Angeles",
    "Maricopa": "Phoenix (Maricopa)",
    "San Francisco": "San Francisco",
    "San Mateo": "San Mateo",
    "Santa Clara": "Santa Clara",
    "Travis": "Austin (Travis)",
}


def rate_draws(idata, df: pd.DataFrame, region_id: int) -> np.ndarray:
    """County rate over the last four quarters, with the nugget's mean included.

    The nugget is a log-normal factor with mean exp(sigma^2 / 2). Leaving it out
    would understate the expected number of crashes.
    """
    sigma = idata.posterior["sigma_nugget"].values.ravel()
    return posterior_region_block_rate(idata, df, region_id, LAST_YEAR) * np.exp(sigma**2 / 2)


def county_decisions(idata, df: pd.DataFrame, limits: dict[str, float]) -> pd.DataFrame:
    """GO / NO-GO / INSUFFICIENT EVIDENCE per county against the human benchmark.

    `undercount_to_flip` is the factor by which injury crashes would have to be
    under-counted, or miles over-stated, before the county stops being a GO.
    """
    rows = []
    for region_id, county in enumerate(COUNTIES):
        sel = df[(df["region_id"] == region_id) & df["time_block"].isin(LAST_YEAR)]
        draws = rate_draws(idata, df, region_id)
        decision = assurance_decision(draws, threshold=limits[county])
        rows.append(
            {
                "county": county,
                "million_miles": float(sel["exposure_miles"].sum() / 1e6),
                "crashes": int(sel["event_count"].sum()),
                "raw_rate": float(sel["event_count"].sum() / sel["exposure_miles"].sum() * 1e6),
                "rate": decision.posterior_mean,
                "low": decision.ci_low,
                "high": decision.ci_high,
                "human_benchmark": limits[county],
                "prob_below_benchmark": decision.prob_at_or_below_threshold,
                "decision": decision.decision,
                "undercount_to_flip": float(limits[county] / np.percentile(draws, 95)),
            }
        )
    return pd.DataFrame(rows)


def quarterly_rates(idata, df: pd.DataFrame) -> pd.DataFrame:
    sigma = idata.posterior["sigma_nugget"].values.ravel()
    rows = []
    for t, quarter in enumerate(QUARTERS):
        sel = df[df["time_block"] == t]
        weights = sel["exposure_miles"].to_numpy(float)
        draws = posterior_rate_draws(idata, sel) @ (weights / weights.sum())
        draws = draws * np.exp(sigma**2 / 2)
        rows.append(
            {
                "quarter": quarter,
                "raw_rate": float(sel["event_count"].sum() / weights.sum() * 1e6),
                "rate": float(draws.mean()),
                "low": float(np.percentile(draws, 2.5)),
                "high": float(np.percentile(draws, 97.5)),
            }
        )
    return pd.DataFrame(rows)


def plot_county_rates(table: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    y = np.arange(len(table))[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.hlines(y, table["low"], table["high"], color="tab:blue", lw=2)
    ax.plot(table["rate"], y, "o", color="tab:blue", label="Waymo, estimate and 95% interval")
    ax.plot(table["human_benchmark"], y, "D", color="tab:orange", label="human benchmark")
    ax.set_yticks(y, [LABELS[c] for c in table["county"]])
    ax.set_xlim(left=0)
    ax.set_xlabel("injury crashes per million miles")
    ax.set_title(f"Injury crash rate by county, {QUARTERS[LAST_YEAR[0]]} to {QUARTERS[-1]}")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_quarters(tables: dict[str, pd.DataFrame], path: Path) -> None:
    import matplotlib.pyplot as plt

    titles = {"crash": "Reported crashes", "injury": "Injury crashes"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, (outcome, table) in zip(axes, tables.items(), strict=True):
        x = np.arange(len(table))
        ax.fill_between(x, table["low"], table["high"], color="tab:blue", alpha=0.2, label="95% interval")
        ax.plot(x, table["rate"], color="tab:blue", label="model")
        ax.plot(x, table["raw_rate"], "o", color="black", ms=4, label="crashes / miles")
        ax.set_xticks(x, table["quarter"], rotation=45)
        ax.set_ylim(bottom=0)
        ax.set_title(titles[outcome])
        ax.set_ylabel("per million miles")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def zip_rates(idata, df: pd.DataFrame) -> pd.DataFrame:
    """Posterior crash rate per ZIP area over the last four quarters."""
    sel = df[df["time_block"].isin(LAST_YEAR)].reset_index(drop=True)
    rate = posterior_rate_draws(idata, sel)
    sigma = idata.posterior["sigma_nugget"].values.ravel()
    rows = []
    for cell_id, idx in sel.groupby("cell_id").indices.items():
        w = sel["exposure_miles"].to_numpy(float)[idx]
        draws = rate[:, idx] @ (w / w.sum()) * np.exp(sigma**2 / 2)
        low, high = np.percentile(draws, [2.5, 97.5])
        rows.append({"cell_id": cell_id, "rate": draws.mean(), "low": low, "high": high,
                     "million_miles": w.sum() / 1e6, "crashes": sel["event_count"].to_numpy()[idx].sum()})
    cells = pd.read_parquet(REAL_DIR / "cells.parquet")[["cell_id", "zip", "county"]]
    return pd.DataFrame(rows).merge(cells, on="cell_id")


def plot_maps(rates: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    zips = gpd.read_parquet(REAL_DIR / "zips.parquet")[["cell_id", "geometry"]]
    data = zips.merge(rates, on="cell_id")
    panels = {
        "San Francisco Bay Area": ["San Francisco", "San Mateo", "Santa Clara"],
        "Los Angeles": ["Los Angeles"],
        "Phoenix": ["Maricopa"],
        "Austin": ["Travis"],
    }
    top = float(data["rate"].quantile(0.98))
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), layout="constrained")
    for ax, (title, counties) in zip(axes.ravel(), panels.items(), strict=True):
        data[data["county"].isin(counties)].plot(
            column="rate", ax=ax, cmap="viridis", vmin=0, vmax=top, edgecolor="white", linewidth=0.3
        )
        ax.set_title(title)
        ax.set_axis_off()
    scale = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, top))
    fig.colorbar(scale, ax=axes, shrink=0.6, label="reported crashes per million miles", extend="max")
    fig.suptitle(f"Estimated crash rate by ZIP area, {QUARTERS[LAST_YEAR[0]]} to {QUARTERS[-1]}")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_readout() -> dict[str, pd.DataFrame]:
    """Write the decision tables, figures and reports/risk_readout.md."""
    import matplotlib

    matplotlib.use("Agg")
    meta = json.loads((RESULTS / "data_summary.json").read_text())
    data = {o: load_table(o) for o in ("crash", "injury")}
    fits = {o: az.from_netcdf(ARTIFACTS_DIR / f"idata_real_{o}.nc") for o in data}

    table = county_decisions(fits["injury"], data["injury"], meta["human_injury_rate"])
    table.to_csv(RESULTS / "county_decisions.csv", index=False)
    quarters = {o: quarterly_rates(fits[o], data[o]) for o in data}
    for outcome, q in quarters.items():
        q.to_csv(RESULTS / outcome / "quarterly_rates.csv", index=False)
    rates = zip_rates(fits["crash"], data["crash"])
    rates.sort_values("rate", ascending=False).to_csv(RESULTS / "crash" / "zip_rates.csv", index=False)

    plot_county_rates(table, FIGURES_DIR / "real_county_rates.png")
    plot_quarters(quarters, FIGURES_DIR / "real_quarters.png")
    plot_maps(rates, FIGURES_DIR / "real_risk_map.png")
    write_readout(table, meta, REPORTS_DIR / "risk_readout.md")
    return {"decisions": table, "zip_rates": rates, **quarters}


def write_readout(table: pd.DataFrame, meta: dict, path: Path) -> None:
    flips = table.loc[table["decision"] == "GO", "undercount_to_flip"]
    counts = table["decision"].value_counts()
    summary = ", ".join(f"{counts[d]} {d}" for d in ("GO", "NO-GO", "INSUFFICIENT EVIDENCE") if d in counts)
    span = f"{QUARTERS[LAST_YEAR[0]]} to {QUARTERS[-1]}"
    lines = [
        "# Risk readout: injury crashes of Waymo's driverless service",
        "",
        f"**Question.** In each county, was the rate of injury crashes from {span} below the published "
        "human benchmark, with at least 95% posterior probability?",
        "",
        f"**Answer.** {summary}, if the exposure assumptions below hold.",
        "",
        "| County | Miles (M) | Injury crashes | Rate per M miles (95% interval) | Human benchmark | "
        "P(below benchmark) | Decision | Undercount that would flip a GO |",
        "|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for r in table.itertuples():
        # Rounded down, so the text never claims more certainty than the draws show.
        prob = math.floor(1000 * r.prob_below_benchmark) / 1000
        shown = "> 0.999" if prob >= 1.0 else f"{prob:.3f}"
        flip = f"{r.undercount_to_flip:.1f}x" if r.decision == "GO" else ""
        lines.append(
            f"| {LABELS[r.county]} | {r.million_miles:.1f} | {r.crashes} | {r.rate:.2f} "
            f"({r.low:.2f} to {r.high:.2f}) | {r.human_benchmark:.2f} | {shown} | {r.decision} | {flip} |"
        )
    lines += [
        "",
        "The last column says how many times more injury crashes there would have to be, or how many times "
        "fewer miles, before the decision stops being a GO."
        + (f" The smallest margin is {flips.min():.1f}x." if len(flips) else ""),
        "",
        "## What the decision assumes",
        "",
        "- **Miles.** Waymo's published rider-only miles per map cell are correct. Quarterly miles are "
        "differences between its cumulative releases, and miles in a cell that crosses a ZIP border are "
        "split by area.",
        f"- **Crashes without a ZIP code.** {meta['crashes'] - meta['crashes_placed']} of "
        f"{meta['crashes']:,} crashes could not be placed, most of them from mid-2025. Each county's miles "
        "in a quarter were scaled by the share of its crashes that could be placed, which assumes the others "
        "are missing at random.",
        "- **Reporting.** An injury crash is one where the report to NHTSA mentions any injury. In June 2025 "
        "NHTSA changed what has to be reported, so trends in all reported crashes are not trends in safety.",
        "- **Benchmark.** The human rates are Waymo's, for 2022, and count only injuries the police "
        "recorded. I used the lower of the two published variants. They are treated as exact.",
        "- **One source.** Waymo publishes the miles, the benchmark and the list of rider-only crashes. "
        "Every crash was also found in NHTSA's own files, but nobody independent has published the miles.",
        "- **San Mateo and Santa Clara** only have usable miles from 2026Q1 and no injury crash since then, "
        "so their estimates lean on the other counties.",
        "",
        "## What the data can't support",
        "",
        "- **No causal claim.** Human drivers in the benchmark differ in roads, times, weather and vehicles.",
        "- **No statement about serious injuries or deaths.** They are far too rare in this many miles.",
        "- **No statement about places without service, or about other companies.** Nobody else publishes "
        "miles in this detail.",
        "- **No approval to expand.** GO only means that the past rate was below the benchmark.",
        "",
        "Written by `scripts/real_readout.py` from `results/real/`.",
        "",
    ]
    path.write_text("\n".join(lines))
