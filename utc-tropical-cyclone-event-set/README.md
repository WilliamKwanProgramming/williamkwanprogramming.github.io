# Climate-conditioned tropical cyclone event set

This repository documents my implementation of the tropical cyclone event set framework of Loridan and Bruneau (2025), and contains a small demonstration of the same pipeline on synthetic data.

Reference: Loridan, T. and Bruneau, N. (2025). Reask UTC: a machine learning modeling framework to generate climate-connected tropical cyclone event sets globally. *Natural Hazards and Earth System Sciences*, 25, 2863-2884. https://doi.org/10.5194/nhess-25-2863-2025

## Provenance

I built the original implementation while working on the insurance-linked securities desk at HOOPP. That code, its data and its outputs are internal to HOOPP and are not in this repository. The code here is a separate implementation written for this repository. It runs only on synthetic data that it generates itself, and every number it prints describes that synthetic world.

## What an event set of this kind is

A tropical cyclone event set is a large catalogue of simulated storm seasons used to estimate how often a given wind speed occurs at a given place. Most catalogues are fitted to the historical record as a whole. The framework in the paper ties every simulated year to a specific climate state, meaning one season of monthly fields of sea surface temperature, sea level pressure, winds at two levels, wind shear and steering flow. That allows two sources of variability to be sampled separately:

- variability under a fixed climate state (many stochastic years per state);
- variability of the climate state itself (many states, from reanalysis years or from members of a climate model ensemble).

## Method

The original implementation followed the paper for six basins (North Atlantic, East Pacific, West Pacific, North Indian, South Indian, South Pacific). The paper's code is proprietary, so the work was done from the published text alone.

| Stage | Method |
| --- | --- |
| Climate patterns | PCA of standardised monthly fields. A field is written as $`\mathrm{FLD}(t) = \mu + \sigma \sum_i W_i(t)\,\mathrm{PC}_i`$. |
| Connectors | Peak-season means of selected PC weights $`W_i`$. |
| Basin frequency | Bayesian Poisson regression: $`n_k \sim \mathrm{Poisson}(\lambda_k)`$, $`\log \lambda_k = \beta_0 + \sum_i \beta_i C_i(k)`$. |
| Genesis | A static historical map rescaled each season by SST and shear anomalies; a monthly date distribution that mixes history and the season's climate. |
| Track | Hourly changes in latitude and longitude drawn from quantile regression forests. Position is not a feature. |
| Intensity | Central pressure at genesis and its hourly change from quantile regression forests; maximum wind from the pressure deficit. |
| Lysis | A random forest gives a per-step probability that the storm ends. |
| Deployment | For each climate state and stochastic year: draw the count, place the storms, step each one forward until it ends. |

The public datasets involved are ERA5, the CESM2 Large Ensemble (LENS2) and IBTrACS best tracks.

## Results of the original implementation

These are the results of the internal project that I am able to state publicly. The demo's own results are in a separate section below.

- Two event sets were produced: 9.9 million storms driven by ERA5 climate states and 49.6 million storms driven by 50 CESM2 ensemble members.
- Long-run mean named-storm counts are within 0.25 storms a year of observations in every basin.
- North Atlantic year-to-year storm counts follow the climate state, with a correlation of 0.81.
- City wind return-period curves are 96 to 100% inside the observed range.
- US major-hurricane landfalls occur at 0.46 a year, against 0.48 in the paper.

## Limitations of the original implementation

- It is not suitable for the North Indian Ocean.
- Outside the North Atlantic the intensity tail is too heavy: the strongest storms are simulated too often.

Two points about scope follow from the paper itself. Its event sets use climate states for 1980 to 2023, and it names the use of a single climate model as a limitation. The framework also describes hazard only (storm position, pressure and wind), so any loss estimate needs a separate model.

## The demo

The demo is a one-basin toy version of the pipeline. `toyset/world.py` defines a synthetic basin with one coast, monthly climate fields driven by two hidden indices, and a "true" storm process. The true process generates a 60-season record. The model is fitted to that record alone and then simulated for 60 stochastic years under each of the 60 states. Because the truth is known and cheap to run, the true process is also run for 200 years per state and the two return-period curves are compared.

| File | Contents |
| --- | --- |
| `toyset/world.py` | Grid, coast, synthetic climate fields, true storm process |
| `toyset/patterns.py` | PCA of fields, candidate connectors, connector choice |
| `toyset/counts.py` | Bayesian Poisson regression with a Metropolis sampler |
| `toyset/seeding.py` | Genesis location and month |
| `toyset/forests.py` | Quantile regression forest sampling on scikit-learn; fitted storm kernel |
| `toyset/stepper.py` | Storm loop, landfall bookkeeping, training table |
| `toyset/hazard.py` | Annual maxima and return-period curves |
| `toyset/pipeline.py` | Record, fit, simulate |
| `run_demo.py` | Runs everything, writes `results/summary.json` and `figures/` |

### Running it

```
pip install -r requirements.txt
python run_demo.py
pytest -q
```

The run takes about 30 seconds and the tests about 25 seconds. The seed is fixed in `run_demo.py`.

### Demo results (synthetic)

All values below come from `results/summary.json` as written by `run_demo.py`.

| Check | True process | Fitted model |
| --- | --- | --- |
| Mean storms per year | 10.13 | 10.28 |
| Fraction of storms making landfall | 0.833 | 0.809 |
| Lifetime maximum wind, median / 90% / 99% (m/s) | 44.2 / 52.9 / 60.8 | 43.8 / 52.6 / 62.0 |
| Pressure deficit 12 h after landfall, as a fraction of the landfall value | 0.600 | 0.606 |
| Pressure deficit 24 h after landfall | 0.360 | 0.367 |

Frequency on 20 held-out climate states: the posterior mean rate has a correlation of 0.98 with the true rate, and an RMSE of 1.22 storms against 4.13 for a constant rate. The 50% and 90% predictive intervals contain 59.3% and 90.5% of true counts.

Landfall wind on a 20-degree coast segment, by return period:

| Return period (years) | 2 | 5 | 10 | 25 | 50 | 100 | 200 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| True process (m/s) | 41.6 | 46.7 | 49.5 | 52.6 | 54.5 | 56.6 | 58.4 |
| Fitted model (m/s) | 41.3 | 46.4 | 49.4 | 53.9 | 56.9 | 60.9 | 64.4 |
| Ratio | 0.991 | 0.995 | 0.998 | 1.025 | 1.045 | 1.076 | 1.104 |

![Return-period curve, synthetic data](figures/return_period.png)

The fitted model matches the truth up to about the 10-year level and is too strong beyond the length of the record, by 8% at 100 years. The run also shows why. For pressure deficits above 75 hPa the true process weakens storms by 0.32 hPa per step on average, while the fitted forest gives 0.05. The record has 268 rows in that range out of about 37,000, and a forest leaf at the edge of the data averages over weaker storms that are still deepening. All 60 points of the record still fall inside the range of 60-year histories drawn from the model, which shows that this kind of envelope check cannot detect a tail error at return periods longer than the record.

Other things the demo shows:

- Decay after landfall is learned from the record without an explicit rule (`figures/decay.png`).
- The season-specific genesis map gives held-out genesis points only 0.2% more probability than the static map. The synthetic anomalies are broad compared with the genesis region, so rescaling and renormalising the map changes little.
- The second connector chosen by correlation screening is a noise mode. Its coefficient has a 90% interval that excludes zero even though it is almost uncorrelated with both hidden indices. Screening many candidates on 60 seasons produces this, and it is why held-out checks matter.

### What the demo leaves out

One basin, no sub-regions, a flat grid in degrees, 3-hour steps, monthly fields without interpolation in time, constant environmental pressure, a binary lysis target, and far fewer features than the paper lists. It is a teaching model of the pipeline's structure.

## Further reading

[docs/guide.md](docs/guide.md) walks through the method stage by stage with the demo code alongside.

## References

- Loridan, T. and Bruneau, N. (2025), as above.
- Meinshausen, N. (2006). Quantile regression forests. *Journal of Machine Learning Research*, 7, 983-999.
- Holland, G. J. (1980). An analytic model of the wind and pressure profiles in hurricanes. *Monthly Weather Review*, 108, 1212-1218.
- Hersbach, H. et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society*, 146, 1999-2049.
- Rodgers, K. B. et al. (2021). Ubiquity of human-induced changes in climate variability. *Earth System Dynamics*, 12, 1393-1411. (CESM2 Large Ensemble.)
- Knapp, K. R. et al. (2010). The International Best Track Archive for Climate Stewardship (IBTrACS). *Bulletin of the American Meteorological Society*, 91, 363-376.
