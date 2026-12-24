# BayesSpatioTemporalRisk

A Bayesian model of driverless-car crash rates by place and time. It combines NHTSA's crash reports with Waymo's
published driverless mileage, and asks where the injury-crash rate was below the human benchmark. The same code is
tested on simulated data where the true rates are known.

Python 3.11, PySpark and PyMC on an Apple laptop. The whole real-data analysis takes about eight minutes.

## Results on real data

272 million rider-only miles and 1,014 crashes from October 2024 to September 2026, in 274 ZIP areas across six
counties. 166 of the crashes had a reported injury.

### Injury crashes were below the human benchmark in all six counties

Injury crashes per million miles, October 2025 to September 2026 (`results/real/county_decisions.csv`):

| County | Miles (M) | Injury crashes | Rate (95% interval) | Human benchmark | Undercount that would flip it |
|---|---:|---:|---:|---:|---:|
| Los Angeles | 56.8 | 46 | 0.80 (0.60 to 1.03) | 1.54 | 1.6x |
| Phoenix (Maricopa) | 46.0 | 23 | 0.48 (0.34 to 0.66) | 1.24 | 2.0x |
| San Francisco | 38.9 | 24 | 0.64 (0.46 to 0.87) | 3.98 | 4.8x |
| San Mateo | 7.8 | 0 | 0.20 (0.02 to 0.47) | 2.04 | 4.9x |
| Santa Clara | 8.4 | 0 | 0.20 (0.02 to 0.47) | 1.41 | 3.4x |
| Austin (Travis) | 20.4 | 10 | 0.49 (0.27 to 0.79) | 1.61 | 2.2x |

The probability of being below the benchmark is over 0.999 everywhere, **if the mileage and the benchmark are right**.
Waymo publishes both. The last column shows how wrong they could be: in Los Angeles, 1.6 times more injury crashes, or
1.6 times fewer miles, would undo the result. This says nothing about why the rates differ, about deaths, or about
other companies. The full readout is in [reports/risk_readout.md](reports/risk_readout.md).

![Injury crash rate by county](figures/real_county_rates.png)

### Where crashes happen

![Estimated crash rate by ZIP area](figures/real_risk_map.png)

### How well the model fits

Leave-one-out score compared with the full model (`results/real/*/model_comparison.csv`). Lower is worse:

| Model | All reported crashes (SE) | Injury crashes (SE) |
|---|---:|---:|
| Full: county, quarter, ZIP map | 0 | 0 |
| County and quarter | -24.1 (8.2) | -4.2 (2.8) |
| County only | -26.4 (8.8) | -3.6 (2.8) |
| One rate | -49.9 (11.7) | -6.7 (3.7) |

- **All reported crashes:** the ZIP map clearly helps, and the full model also predicts held-out rows best.
- **Injury crashes:** 148 usable crashes are too few to show local differences, so read those rates by county only.
- **Poor fits:** Los Angeles had 32 crashes in the first quarter of 2025, where the model expects 20 (95% interval 11 to
  31). Three ZIP areas are also outside their intervals. That is fewer than chance alone would give, partly because the
  model is checked on data it was fitted to.
- **Priors:** six other prior settings move the overall rate by less than 1% for all crashes and about 1% for injuries.
  With wide priors, up to 21 rows of the injury model have unreliable leave-one-out scores.

## The simulation study

The model was first tested on a simulated fleet with known rates: 1.2 million miles, 144 cells and 24 hours
([readout](reports/simulation_readout.md)). It shows that the code recovers the truth when the model is right, not
anything about real cars.

| Check | Result |
|---|---:|
| 95% intervals that contain the true rate | 95.7% of 3,456 |
| Error (RMSE) of the rates, full model | 0.47 |
| Error (RMSE) of the rates, best frequentist baseline | 0.93 |
| Correlation of the estimated and true map | 0.73 |

## How it works

```
NHTSA crash reports ─┐
Waymo crash list    ─┼─> events and miles by ZIP area and quarter ─> Spark SQL rollup
Waymo miles by cell ─┘                                                     │
                 baselines (Poisson, negative binomial) and Bayesian model <┘
                                        │
             predictive checks, leave-one-out, prior sweep ─> county decisions
```

Crash counts are Poisson, with miles as the exposure. The log rate is the sum of an intercept, two covariates (human
crash rate and traffic density), a county effect, a ZIP map where neighbours are similar (ICAR), a quarterly trend
(AR(1)) and noise.

Getting miles by quarter took some work, because Waymo only publishes totals since 2020 for each 1 km² map cell. I
subtract consecutive releases, and split cells that cross a ZIP border by area.

## How to run

You need Python 3.11 and Java 17 or newer.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
make all          # real data; downloads about 82 MB once
make simulation   # recovery study
make test lint
```

## Validated and not validated

Validated: every crash in Waymo's list was found in NHTSA's files, chains converged without divergences, and 23 tests
cover the mileage differencing, the ZIP split, the rollup, the units and the predictive checks.

Not validated: Waymo's mileage and benchmark, which nobody independent has published.

## Limitations

- 88 crashes couldn't be placed in a ZIP area, mostly from mid-2025, when the published files left the codes out. Miles
  were scaled down to match, which assumes those crashes are like the others.
- NHTSA changed its reporting rules in June 2025, so the falling rate of all reported crashes isn't a safety trend.
- San Mateo and Santa Clara only count from January 2026, after their first mileage release.
- The benchmark is treated as exact. It is for 2022 and leaves out injuries the police never recorded, which makes it
  low.
- The raw files aren't redistributed here. `make all` downloads them.

## What I learned

- **The exposure matters as much as the crash count.** Waymo only publishes running totals for each map cell, so I had to subtract
  consecutive releases and split cells that cross ZIP borders before I could estimate any rate.
- **A probability above 0.999 is only as good as its inputs.** It assumes the mileage and the benchmark are right, so I also
  report how wrong they would have to be. In Los Angeles, a 1.6x undercount of injury crashes would undo the result.
- **More detail needs more data.** The ZIP map clearly helped with all reported crashes, but the injury crashes I could use, 148
  of them, were too few to show local differences. I read those by county only.
- **A simulation tests the code, not the world.** The 95% intervals held the true rate 95.7% of the time on simulated data. That
  shows the model works when its assumptions are right, and says nothing about real cars.
- **A falling line is not always a trend.** NHTSA changed its reporting rules in June 2025, so I can't read the drop in reported
  crashes as a safety improvement.
