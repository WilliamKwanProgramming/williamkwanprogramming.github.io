# Guide

Each chapter opens with a short plain-language summary, then gives the method as the paper describes it, then shows how the synthetic demo in this repository implements a reduced version.

The original implementation was built at HOOPP and its code and data are internal. The demo is a separate implementation on synthetic data. Numbers marked "demo" come from `results/summary.json` and describe the synthetic world only.

Throughout, "the paper" means Loridan and Bruneau (2025), NHESS 25, 2863-2884.

## 0. Summary and glossary

In plain terms: given the climate of one season, the model simulates many possible storm seasons, each with a storm count, birth places, tracks, pressures, winds and landfalls. Repeating this for many seasons gives a catalogue from which wind return periods can be read.

Results of the original implementation that can be stated here:

- implemented from the paper alone, for six basins;
- 9.9 million storms from ERA5 climate states and 49.6 million from 50 CESM2 members;
- long-run named-storm means within 0.25 a year of observations in every basin;
- North Atlantic year-to-year counts follow the climate state (correlation 0.81);
- city wind return-period curves 96 to 100% inside the observed range;
- US major-hurricane landfalls 0.46 a year against 0.48 in the paper;
- not suitable for the North Indian Ocean;
- intensity tail outside the North Atlantic too heavy.

| Term | Meaning |
| --- | --- |
| Climate state | The monthly gridded fields of a single season |
| Stochastic year | A single simulated set of storms for a given climate state |
| PCA, PC weight | Principal component analysis of a field; the weight is the time series of one pattern |
| Connector | A seasonal mean of a PC weight, used as a predictor of storm counts |
| $`\lambda`$ | Expected storm count of a basin in a season |
| $`C_p`$, $`\Delta p`$ | Central pressure; pressure deficit, environmental pressure minus $`C_p`$ |
| $`V_{max}`$ | Maximum sustained wind |
| Genesis, lysis | First and last point of a storm |
| QRF | Quantile regression forest |
| Return period | Average number of years between exceedances of a level |

## 1. Context and goal

In plain terms: a catalogue fitted to all of history at once cannot say how risk differs between an El Niño season and a La Niña season. A catalogue in which every simulated year belongs to a named climate state can.

The paper sets out two kinds of variability that a climate-connected event set should sample. The first is the spread of outcomes under one climate state, which comes from weather that monthly fields do not determine. The second is the spread between climate states. The paper samples the first with many stochastic years per state and the second by running many states: the reanalysis seasons 1980 to 2023, and the same seasons from each of 50 members of a climate model ensemble. Its reanalysis set has $`44 \times 2{,}500 = 110{,}000`$ simulated years and its ensemble set has 550,000.

The paper's code is not released, and the article describes the algorithms in outline. An implementation therefore has to make choices where the text is silent. The choices made in the original project are internal and are not listed here. Where the demo makes its own choice, the text below says so.

In the demo, the first kind of variability is the 60 stochastic years drawn per state, and the second is the 60 states of the synthetic record.

## 2. Pipeline overview

In plain terms: climate fields go in at the top, a table of storms comes out at the bottom, and each stage hands a small number of quantities to the next.

| Step | Paper | Demo module |
| --- | --- | --- |
| 1 | Monthly 1 degree fields for the state | `world.make_climate` (synthetic) |
| 2 | PC weights and connectors | `patterns.py` |
| 3 | Distribution of the storm count | `counts.py` |
| 4 | For each stochastic year: sample the count | `PoissonFit.predictive_counts` |
| 5 | For each storm: genesis point and date | `seeding.py` |
| 6 | Pressure at genesis | `FittedKernel.genesis_deficit` |
| 7 | Stepwise position change, pressure change, lysis, wind | `stepper.run_storms` with `FittedKernel` |

The paper also splits each basin into sub-regions and models the share of activity in each. The demo has one region.

## 3. Data

In plain terms: the model needs two things, gridded climate and a record of past storms.

The paper uses monthly fields at 1 degree: sea surface temperature, mean sea level pressure, zonal and meridional wind at 850 and 200 hPa, vertical wind shear and steering flow. ERA5 supplies them for training (1980 to 2020) and deployment (1980 to 2023). The CESM2 Large Ensemble supplies alternative climates after a bias correction that aligns the ensemble's monthly climatology with ERA5 cell by cell while leaving each member its own variability. Storm tracks come from IBTrACS.

The demo replaces all of this with `world.py`:

- a 60 by 45 degree box with ocean to the south and a single wavy coast near 31 degrees north;
- six monthly fields per season of SST, shear and two steering components;
- two hidden indices per season, $`a`$ and $`b`$, drawn from a standard normal. Index $`a`$ raises shear over the genesis region and cools the east of the basin. Index $`b`$ warms the genesis region and strengthens the easterly steering;
- smooth spatial noise on every field;
- a true storm process (`TruthKernel`) with a known rate $`\log\lambda = \log 9 - 0.30a + 0.30b`$.

The model is never given $`a`$, $`b`$ or the base fields. It sees the fields and the storm record.

## 4. Climate connectors and storm frequency

In plain terms: squeeze each map into a few numbers, keep the numbers that have tracked storm counts, and let a count model turn them into an expected number of storms with a spread.

### 4.1 PCA of the fields

The paper standardises each field and decomposes it as

```math
\mathrm{FLD}(t) = \mu + \sigma \sum_i W_i(t)\,\mathrm{PC}_i ,
```

where $`\mathrm{PC}_i`$ is a spatial pattern and $`W_i(t)`$ its weight in month $`t`$. Modes are kept when their weights correlate with storm activity in a basin and the link has a physical explanation. The paper ends with 13 such patterns, and each basin uses two or three.

`patterns.FieldPCA` does the same with a singular value decomposition. The demo standardises each cell within each calendar month, which removes the seasonal cycle before the decomposition. That is a choice of the demo. One of the tests checks that summing all modes rebuilds the field exactly.

### 4.2 Connectors

A connector is the mean of a PC weight over the active months of the season. `candidate_connectors` builds one candidate per retained mode of SST and shear, six in all. `pick_connectors` chooses two by correlation with the record's seasonal counts, the second against the residual of the first.

Demo result: the first pick is the leading SST mode, with correlation 0.80 with $`a`$ and $`-0.66`$ with $`b`$. PCA has no reason to return the hidden indices one per mode, and here the leading mode is close to the combination $`a - b`$ that the true rate depends on. The second pick is the third shear mode, which is almost unrelated to either index (correlations $`-0.06`$ and $`0.14`$). It was picked because, out of the remaining candidates, it happened to line up best with the residual counts of 60 seasons. Section 4.4 returns to this.

### 4.3 The count model

Following the paper,

```math
n_k \sim \mathrm{Poisson}(\lambda_k), \qquad \log\lambda_k = \beta_0 + \sum_i \beta_i\,C_i(k),
```

with the coefficients treated as uncertain and given a posterior distribution.

`counts.fit_poisson` standardises the connectors, puts independent normal priors on the coefficients, finds the posterior mode by Newton's method, and runs four random-walk Metropolis chains with a proposal covariance taken from the curvature at the mode. With $`d`$ coefficients the proposal is scaled by $`2.4^2/d`$. Convergence is checked with the $`\hat R`$ statistic.

When counts are simulated, each stochastic year takes its own posterior draw of $`\beta`$ before the Poisson draw. The count distribution of a state is then a mixture of Poissons, wider than a single Poisson at the posterior mean.

### 4.4 Demo results

| Quantity | Value (demo) |
| --- | --- |
| $`\hat R`$, largest | 1.003 |
| Acceptance rate | 0.32 |
| Coefficient of connector 1, mean and 5 to 95% | $`-0.43`$ ($`-0.50`$, $`-0.36`$) |
| Coefficient of connector 2, mean and 5 to 95% | $`0.11`$ ($`0.04`$, $`0.18`$) |
| Correlation of posterior mean rate with true rate, 20 held-out states | 0.98 |
| RMSE of the rate on held-out states, model / constant rate | 1.22 / 4.13 |
| True counts inside the 50% / 90% predictive interval, held-out states | 59.3% / 90.5% |
| Mean storms per year: record / model / truth | 10.22 / 10.28 / 10.13 |

![Frequency model, synthetic data](../figures/frequency.png)

The interval for the second coefficient excludes zero although the connector is noise. The posterior is honest about the model it was given, but the model was chosen after looking at the same 60 counts. With a real record this is the main risk of connector selection, and it is why the paper asks for a physical explanation as well as a correlation. In the demo the damage is small because the held-out rate is still predicted well.

The paper reports that observed seasonal counts fall inside its 50% and 90% intervals 64% and 94% of the time across basins.

## 5. Genesis and tracks

In plain terms: storms start where and when they have started before, nudged by the season's climate, and then move one step at a time with the steering winds and their own recent motion.

### 5.1 Genesis location

The paper scales a smoothed historical genesis map cell by cell:

```math
P_{dyn}(k) \propto P_{static}(k)\;\frac{1 + \mathrm{SST}_{anom}(k)/|\mathrm{SST}(k)|}{1 + \mathrm{SHR}_{anom}(k)/|\mathrm{SHR}(k)|}.
```

Warm anomalies raise the probability of genesis in a cell and extra shear lowers it. The paper states that the dynamic map raises the average probability at observed genesis points by up to 14.8% overall and 28% in the North Atlantic.

`seeding.GenesisModel` builds the static map from a Gaussian-smoothed histogram of record genesis points, masked to ocean. Its reading of the formula uses season-mean anomalies and takes the denominators to be the record-mean fields. That reading belongs to the demo.

Demo result: on held-out states the dynamic map gives true genesis points 0.2% more probability than the static map. The reason is geometric. The synthetic anomalies are much broader than the genesis region, so the scaling factor is nearly constant over the region and disappears when the map is renormalised. The effect of the climate on how many storms form is carried by the count model. A location scaling can only add information where anomalies have structure at the scale of the genesis region.

### 5.2 Genesis date

The paper forms a climate-based monthly probability $`P_{clim} = P_{SST}\cdot P_{SHR}^2\cdot P_{MSLP}`$, averages it with the historical monthly probability, interpolates to days and draws the hour uniformly.

The demo has no pressure field, so it uses $`P_{SST}\cdot P_{SHR}^2`$ with region-mean SST and inverse shear normalised over the six months, averaged with the record's monthly frequencies. Storms keep the fields of their genesis month for their whole life.

### 5.3 The track model

The paper draws the hourly change in latitude and in longitude from two quantile regression forests. Inputs include the storm's speed and heading, its previous displacements, the steering flow, shear gradients, pressure and SST. Latitude and longitude are deliberately left out. A forest without position has to explain motion through the environment and the storm's own history.

A quantile regression forest (Meinshausen 2006) is a random forest that keeps all training targets in each leaf. For a query $`x`$, target $`y_j`$ gets the weight

```math
w_j(x) = \frac{1}{T}\sum_{t=1}^{T}\frac{\mathbf{1}\{x_j \in L_t(x)\}}{|L_t(x)|},
```

where $`L_t(x)`$ is the leaf of tree $`t`$ that $`x`$ falls in. The weighted targets estimate the conditional distribution. Drawing a tree uniformly and then a training target uniformly from the leaf reached in that tree is a draw from the same distribution, which is what `forests.SamplingForest.sample` does on top of scikit-learn's `RandomForestRegressor`. For each tree the training rows are sorted by leaf once at fit time, so a draw is an index lookup.

The demo's track features are the previous change in latitude, the previous change in longitude and the two steering components at the storm's cell. Position is excluded as in the paper. The first step has zero previous motion in both the true process and the model.

![Tracks, synthetic data](../figures/tracks.png)

## 6. Intensity and landfall

In plain terms: the model follows central pressure, turns it into wind, lets storms weaken over land and decides at each step whether the storm ends.

### 6.1 Pressure and wind

The paper models central pressure at genesis and its hourly change with quantile regression forests. Inputs include previous pressure changes, distance to land, shear, sea level pressure, SST and gradients. Wind is derived from the pressure deficit through a coefficient $`\alpha`$, which has its own forest.

The demo uses the textbook square-root form that follows from gradient balance in a Holland (1980) vortex,

```math
V_{max} = \alpha\sqrt{\Delta p}, \qquad \alpha = \sqrt{B/(\rho e)},
```

with $`\Delta p`$ the pressure deficit, $`B`$ the Holland shape parameter and $`\rho`$ air density. Environmental pressure is a constant 1010 hPa, so the state variable is the deficit itself. The forest for the change in deficit uses the current deficit, the previous change, SST, shear, a land flag and the number of steps spent over land. The forest for $`\alpha`$ uses the deficit and the land flag.

### 6.2 Lysis

The paper trains a random forest on a target that is 0.5 at the last point of a storm, ramps up towards that value over the preceding 24 hours and is zero elsewhere. The predicted value is used as a per-step probability.

The demo trains a `RandomForestClassifier` on a binary flag for the last point and draws a Bernoulli variable from its predicted probability each step. Storms that leave the box are flagged in the record and are not counted as lysis.

### 6.3 Land

A landfall in the demo is the first step at which a storm's centre is north of the coast. The landfall wind is the wind at the last point over water. In the true process a storm over land loses 12% of its deficit per 3-hour step plus noise, and its chance of ending rises with time on land. The model is given no rule for this. It has the land flag and the land step count as features and learns the decay from the record.

| Hours since landfall | 0 | 6 | 12 | 24 | 36 |
| --- | --- | --- | --- | --- | --- |
| Deficit fraction, true process (demo) | 1.000 | 0.774 | 0.600 | 0.360 | 0.216 |
| Deficit fraction, fitted model (demo) | 1.000 | 0.780 | 0.606 | 0.367 | 0.223 |

![Decay over land, synthetic data](../figures/decay.png)

## 7. The simulator

In plain terms: one loop advances all live storms together, and the same loop is used for the true process and for the fitted model.

`stepper.run_storms` holds the state of every storm as arrays. At each step it looks up the fields at each storm's cell, builds a feature dictionary, and asks a kernel for four things: $`\alpha`$, the probability that this step is the last, and the next changes in latitude, longitude and deficit. `world.TruthKernel` answers from the known equations. `forests.FittedKernel` answers from the fitted forests. Sharing the loop means that any difference between the two event sets comes from the kernels and from genesis and counts, and cannot come from bookkeeping.

`stepper.training_table` rebuilds features from a track record by differencing consecutive points, the way one would from a best-track archive. A test checks that these features are identical to what the loop fed the kernel when the record was generated. A mismatch between training features and simulation features is easy to introduce in a model of this kind and hard to see in the output.

All randomness comes from one seeded generator, and a test checks that the same seed gives the same event set.

Demo sizes: 613 storms in the record, 37,002 storms in 3,600 model years, 121,589 storms in 12,000 true years. The whole run takes about 30 seconds.

## 8. Development history

Not published.

## 9. The production sets

The two sets of the original project hold 9.9 million storms (ERA5 states) and 49.6 million storms (50 CESM2 members). Their layout, storage and acceptance checks are internal.

## 10. Validation

In plain terms: with real data the only yardsticks are a short observed record and the paper. With synthetic data the truth can be run for as long as needed, which shows what the usual checks can and cannot detect.

### 10.1 The original implementation

The results that can be stated are listed in chapter 0. They cover long-run basin frequency, North Atlantic interannual variability, city wind return periods and US major-hurricane landfall frequency.

### 10.2 The demo against its truth

The target is the annual maximum landfall wind on the coast segment between 15 and 35 degrees longitude. For a set of $`N`$ years with annual maxima $`m_1,\dots,m_N`$, the level with return period $`T`$ is the empirical $`(1 - 1/T)`$ quantile of the maxima.

| Return period (years) | 2 | 5 | 10 | 25 | 50 | 100 | 200 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| True process, 12,000 years (m/s) | 41.6 | 46.7 | 49.5 | 52.6 | 54.5 | 56.6 | 58.4 |
| Fitted model, 3,600 years (m/s) | 41.3 | 46.4 | 49.4 | 53.9 | 56.9 | 60.9 | 64.4 |
| Model 5 to 95% bootstrap range (m/s) | 41.1 to 41.5 | 46.2 to 46.6 | 49.0 to 49.9 | 53.4 to 54.4 | 56.3 to 57.9 | 59.3 to 61.8 | 62.7 to 65.7 |
| Ratio model / truth | 0.991 | 0.995 | 0.998 | 1.025 | 1.045 | 1.076 | 1.104 |

![Return-period curve, synthetic data](../figures/return_period.png)

Up to the 10-year level the model is within 1% of the truth. Beyond that it is too strong, and the bootstrap range shows the gap is larger than sampling noise in the model set.

The cause can be located because the truth is available. The table compares the mean change in deficit per step over sea, for the same feature rows, between the true kernel and the fitted forest.

| Deficit band (hPa) | Rows in the record | True mean change (hPa/step) | Model mean change (hPa/step) |
| --- | --- | --- | --- |
| below 40 | 24,379 | 0.664 | 0.668 |
| 40 to 75 | 12,105 | 0.005 | 0.004 |
| above 75 | 268 | $`-0.323`$ | $`-0.050`$ |

In the true process a very deep storm is above the intensity its environment supports and fills. The forest has only 268 examples of this. Its leaves at the top of the deficit range also contain weaker storms that were still deepening, so the sampled changes are close to zero on average and simulated storms hold extreme intensity for too long. This is an edge effect of tree models combined with a thin tail in the record.

### 10.3 What an envelope check shows

The paper compares observed return-period points at cities with the range spanned by many record-length samples of the event set. The demo repeats this: one history takes one stochastic year from each of the 60 states, and 2,500 histories give a minimum and maximum for each rank. All 60 record points (100%) fall inside that range.

The same model is 8% too strong at 100 years. Both statements are true together. A 60-year record has almost no information about the 100-year level, so the envelope at long return periods is wide and a tail bias of this size passes. The check is a real test of the body of the distribution and of frequency. It is weak evidence about return periods longer than the record.

## 11. Limitations

Of the original implementation:

- not suitable for the North Indian Ocean;
- the intensity tail outside the North Atlantic is too heavy.

The paper itself names its reliance on a single climate model as a limitation and notes that coarse forcing fields may miss finer structure.

Of the demo:

- one basin and one coast, a flat grid in degrees, no sub-regions;
- 3-hour steps and monthly fields with no interpolation in time;
- constant environmental pressure and no pressure field;
- a short feature list and a binary lysis target;
- the true process was written by the same person as the model, so the model's structure suits it better than any model suits nature;
- connectors are chosen by screening on the fitting data, with the consequence shown in section 4.4;
- the tail bias of section 10.2 is left in place. Fixing it by tuning against the truth would defeat the purpose of the check.

## 12. Running and extending the demo

```
pip install -r requirements.txt
python run_demo.py
pytest -q
```

`run_demo.py` writes `results/summary.json` and four figures. Sizes and the seed are constants at the top of the file.

Things to try:

- lengthen the record (`N_RECORD`) and watch the tail ratio in the return-period table move towards 1;
- raise the number of connectors and compare held-out rate error;
- change the scale of the SST and shear patterns in `world.make_climate` so that anomalies vary inside the genesis region, and see the genesis gain rise;
- swap the lysis classifier for a regression on a ramped target as the paper describes.

## References

- Loridan, T. and Bruneau, N. (2025). Reask UTC: a machine learning modeling framework to generate climate-connected tropical cyclone event sets globally. *Natural Hazards and Earth System Sciences*, 25, 2863-2884. https://doi.org/10.5194/nhess-25-2863-2025
- Meinshausen, N. (2006). Quantile regression forests. *Journal of Machine Learning Research*, 7, 983-999.
- Holland, G. J. (1980). An analytic model of the wind and pressure profiles in hurricanes. *Monthly Weather Review*, 108, 1212-1218.
- Gelman, A., Roberts, G. O. and Gilks, W. R. (1996). Efficient Metropolis jumping rules. *Bayesian Statistics 5*, 599-607.
