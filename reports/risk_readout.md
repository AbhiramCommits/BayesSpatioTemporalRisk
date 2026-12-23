# Risk readout: injury crashes of Waymo's driverless service

**Question.** In each county, was the rate of injury crashes from 2025Q4 to 2026Q3 below the published human benchmark, with at least 95% posterior probability?

**Answer.** 6 GO, if the exposure assumptions below hold.

| County | Miles (M) | Injury crashes | Rate per M miles (95% interval) | Human benchmark | P(below benchmark) | Decision | Undercount that would flip a GO |
|---|---:|---:|---:|---:|---:|---|---:|
| Los Angeles | 56.8 | 46 | 0.80 (0.60 to 1.03) | 1.54 | > 0.999 | GO | 1.6x |
| Phoenix (Maricopa) | 46.0 | 23 | 0.48 (0.34 to 0.66) | 1.24 | > 0.999 | GO | 2.0x |
| San Francisco | 38.9 | 24 | 0.64 (0.46 to 0.87) | 3.98 | > 0.999 | GO | 4.8x |
| San Mateo | 7.8 | 0 | 0.20 (0.02 to 0.47) | 2.04 | > 0.999 | GO | 4.9x |
| Santa Clara | 8.4 | 0 | 0.20 (0.02 to 0.47) | 1.41 | > 0.999 | GO | 3.4x |
| Austin (Travis) | 20.4 | 10 | 0.49 (0.27 to 0.79) | 1.61 | > 0.999 | GO | 2.2x |

The last column says how many times more injury crashes there would have to be, or how many times fewer miles, before the decision stops being a GO. The smallest margin is 1.6x.

## What the decision assumes

- **Miles.** Waymo's published rider-only miles per map cell are correct. Quarterly miles are differences between its cumulative releases, and miles in a cell that crosses a ZIP border are split by area.
- **Crashes without a ZIP code.** 88 of 1,014 crashes could not be placed, most of them from mid-2025. Each county's miles in a quarter were scaled by the share of its crashes that could be placed, which assumes the others are missing at random.
- **Reporting.** An injury crash is one where the report to NHTSA mentions any injury. In June 2025 NHTSA changed what has to be reported, so trends in all reported crashes are not trends in safety.
- **Benchmark.** The human rates are Waymo's, for 2022, and count only injuries the police recorded. I used the lower of the two published variants. They are treated as exact.
- **One source.** Waymo publishes the miles, the benchmark and the list of rider-only crashes. Every crash was also found in NHTSA's own files, but nobody independent has published the miles.
- **San Mateo and Santa Clara** only have usable miles from 2026Q1 and no injury crash since then, so their estimates lean on the other counties.

## What the data can't support

- **No causal claim.** Human drivers in the benchmark differ in roads, times, weather and vehicles.
- **No statement about serious injuries or deaths.** They are far too rare in this many miles.
- **No statement about places without service, or about other companies.** Nobody else publishes miles in this detail.
- **No approval to expand.** GO only means that the past rate was below the benchmark.

Written by `scripts/real_readout.py` from `results/real/`.
