# Progress

| Phase | Status |
| --- | --- |
| Apply the model to real AV crash data | Done. NHTSA reports and Waymo's published mileage, 274 ZIP areas, 8 quarters |
| Model checking on real data | Done. Predictive checks, leave-one-out and prior sweep in `results/real/` |
| Risk readout | Done. `reports/risk_readout.md`, conditional on the exposure and benchmark |
| Restructure the README | Done. "What I learned" is left to fill in |

The model's structure and priors are unchanged, except that the intercept prior is centred on the rate before the
study period. The simulation study is kept separate, in `reports/simulation_readout.md`.
