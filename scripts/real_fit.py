"""Real data, step 2: baselines, Bayesian fit and model checks for one outcome.

Usage: python scripts/real_fit.py {crash,injury}
"""

from __future__ import annotations

import argparse
import json
import math
import time

import geopandas as gpd
import numpy as np
import pandas as pd

from bstr.baselines import fit_fixed_effects_poisson, fit_negative_binomial, fit_pooled_poisson
from bstr.checks import (
    fit_bayesian_model_set,
    frequentist_log_predictive_density,
    group_ppc,
    holdout_log_predictive_density,
    model_comparison_table,
    ppc_test_statistics,
    prior_sweep,
    save_json,
)
from bstr.config import ARTIFACTS_DIR, REAL_COVARIATES, ROOT, Priors, RealConfig, exposure_units
from bstr.data import create_holdout_mask, merge_holdout
from bstr.model import build_model, convergence_diagnostics, fit_model
from bstr.real_data import COUNTIES, QUARTERS, REAL_DIR, load_table, zip_adjacency

SAMPLER = {"draws": 1500, "tune": 1000, "chains": 4, "target_accept": 0.99}


def scalar_summary(idata) -> dict:
    """Posterior mean and 95% interval of the main parameters."""
    draws = {
        name: idata.posterior[name].values.ravel()
        for name in ("alpha", "sigma_region", "sigma_phi", "sigma_tau", "sigma_nugget", "rho")
    }
    beta = idata.posterior["beta"].values.reshape(-1, 2)
    draws |= {f"beta_{name}": beta[:, i] for i, name in enumerate(REAL_COVARIATES)}
    return {
        name: {
            "mean": float(x.mean()),
            "low": float(np.percentile(x, 2.5)),
            "high": float(np.percentile(x, 97.5)),
        }
        for name, x in draws.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outcome", choices=["crash", "injury"])
    outcome = parser.parse_args().outcome
    t0 = time.time()

    out = ROOT / "results" / "real" / outcome
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((REAL_DIR / "meta.json").read_text())
    df = load_table(outcome)
    cfg = RealConfig(meta["zip_areas"], len(QUARTERS), len(COUNTIES))
    df = merge_holdout(df, create_holdout_mask(df, cfg, REAL_DIR / outcome))
    train = df[~df["holdout"]].reset_index(drop=True)
    holdout = df[df["holdout"]].reset_index(drop=True)
    edges = zip_adjacency(gpd.read_parquet(REAL_DIR / "zips.parquet"))
    # The intercept prior is centred on the rate before the study period.
    priors = Priors(ALPHA_MU=math.log(meta[f"earlier_{outcome}_rate"]))

    baselines = [
        fit_pooled_poisson(train),
        fit_fixed_effects_poisson(train, cfg.N_REGIONS, cfg.N_TIME_BLOCKS),
        fit_negative_binomial(train, cfg.N_REGIONS, cfg.N_TIME_BLOCKS),
    ]
    full = fit_model(build_model(train, edges, cfg, priors), seed=cfg.SEED, **SAMPLER)
    fits = fit_bayesian_model_set(train, edges, cfg, priors=priors)
    fits["M3_full"] = full
    model_comparison_table(fits).to_csv(out / "model_comparison.csv")

    rows = [{"model": k, **holdout_log_predictive_density(v, holdout)} for k, v in fits.items()]
    rows += [{"model": b.name, **frequentist_log_predictive_density(b, holdout)} for b in baselines]
    pd.DataFrame(rows).sort_values("log_predictive_density", ascending=False).to_csv(
        out / "holdout_comparison.csv", index=False
    )
    prior_sweep(df, edges, cfg, reference_idata=full, base_priors=priors).to_csv(
        out / "prior_sensitivity.csv", index=False
    )

    # Refit on every row for the reported rates and the predictive checks.
    final = fit_model(build_model(df, edges, cfg, priors), seed=cfg.SEED + 1, **SAMPLER)
    final.to_netcdf(ARTIFACTS_DIR / f"idata_real_{outcome}.nc")
    ppc_test_statistics(final)[0].to_csv(out / "ppc.csv", index=False)
    labelled = df.assign(
        county=[COUNTIES[r] for r in df["region_id"]],
        quarter=[QUARTERS[t] for t in df["time_block"]],
        zip=df["cell_id"].map(
            pd.read_parquet(REAL_DIR / "cells.parquet").set_index("cell_id")["zip"]
        ),
    )
    labelled["county_quarter"] = labelled["county"] + " " + labelled["quarter"]
    for by in ("county", "quarter", "county_quarter", "zip"):
        group_ppc(final, labelled, by).to_csv(out / f"ppc_by_{by}.csv", index=False)

    miles = exposure_units(df)
    save_json(
        {
            "outcome": outcome,
            "events": int(df["event_count"].sum()),
            "rows": int(len(df)),
            "train_rows": int(len(train)),
            "effective_million_miles": float(miles.sum()),
            "observed_rate": float(df["event_count"].sum() / miles.sum()),
            "prior_alpha_mean": priors.ALPHA_MU,
            "sampler": SAMPLER,
            "diagnostics_training_fit": convergence_diagnostics(full),
            "diagnostics_final_fit": convergence_diagnostics(final),
            "parameters": scalar_summary(final),
        },
        out / "fit.json",
    )
    print(f"{outcome}: done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
