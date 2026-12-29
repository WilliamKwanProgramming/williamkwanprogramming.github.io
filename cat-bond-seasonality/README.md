# Seasonality-adjusted relative value for US hurricane cat bonds

A hurricane catastrophe bond carries most of its risk between June and November. Two bonds with the same annual expected loss can therefore have very different amounts of risk left, depending on the valuation date and on when cover ends. This repository shows a way to account for that when comparing bonds with each other:

1. fit a seasonal hazard curve to hurricane landfall dates,
2. turn each bond's annual expected loss into the expected loss still ahead of it,
3. put every quote on one scale by converting clean prices to discount margins,
4. value each bond against similar bonds from other deals, with a calibrated range around the value,
5. test whether step 2 improves the valuation compared with using annual expected loss unchanged.

## Origin and scope

I built the original version of this project while working on the insurance-linked securities desk at HOOPP (Healthcare of Ontario Pension Plan). That code and the data it runs on are internal to HOOPP and are not in this repository.

The code here is a separate implementation written from public methods. It runs only on synthetic data that the repository generates itself. Every number, table and figure produced by the demo is synthetic and describes the simulated market in `seasonrv/synthetic.py`. None of it is a result of the original project.

## Method

**Seasonal hazard.** Landfall dates are mapped to a phase $`u \in (0, 1]`$ of the calendar year and counted in 365 equal bins. The expected count in bin $`j`$ follows a Poisson regression with annual harmonics,

```math
\log \mu_j = \beta_0 + \sum_{k=1}^{K} \left[ a_k \cos(2\pi k u_j) + c_k \sin(2\pi k u_j) \right],
```

with $`K`$ chosen by AIC. The seasonal density is $`p_j = \mu_j / \sum_i \mu_i`$ and its running sum is $`F(u)`$.

**Remaining expected loss.** Define the season position of a date $`d`$ as $`S(d) = \text{year}(d) + F(u_d)`$. It rises by exactly one per calendar year, slowly in winter and quickly in September. For a bond valued at $`t`$ with cover ending at $`T_c`$ and maturity $`T`$,

```math
N = \max\{0,\; S(T_c) - S(t)\}, \qquad \text{EL}_{\text{rem}} = \text{EL}_{\text{ann}} \cdot \frac{N}{\tau}, \qquad \tau = \frac{T - t}{365}.
```

$`N`$ is the number of hurricane seasons still covered, and $`\text{EL}_{\text{rem}}`$ is the expected loss still ahead per year of remaining life.

**Discount margin.** For a bond paying a quarterly coupon $`c`$ per 100 face, the margin $`m`$ solves

```math
P_{\text{clean}} + A = \sum_{i=1}^{n} c\, D_i + 100\, D_n, \qquad D_i = \left(1 + \frac{r + m}{4}\right)^{-4 t_i},
```

where $`A`$ is accrued interest and $`r`$ is a flat index rate (zero in the demo). The root is found with Brent's method.

**Peer valuation.** On each date, a bond's peers are its $`k`$ nearest neighbours among bonds from other deals, by distance in log risk and time to maturity. Each peer's margin is scaled to the target's risk with a log-log relation,

```math
\hat{s}_i = \mathrm{median}_{j \in \text{peers}(i)} \; s_j \left( \frac{r_i}{r_j} \right)^{b},
```

where $`b`$ is the Theil-Sen slope of $`\ln s`$ on $`\ln r`$ across bonds outside the target's deal. The risk measure $`r`$ is either $`\text{EL}_{\text{rem}}`$ (adjusted) or $`\text{EL}_{\text{ann}}`$ (baseline).

**Range.** The scores $`|\ln(s_i / \hat{s}_i)|`$ from dates before a split date give a split-conformal half-width $`q`$. The range for a later valuation is $`[\hat{s}\, e^{-q}, \hat{s}\, e^{q}]`$, and its coverage is measured on the dates after the split.

**Comparison with the baseline.** For each valuation the gain is $`|s - \hat{s}^{\text{base}}| - |s - \hat{s}^{\text{adj}}|`$ in bp. Its mean gets a 95% interval from a bootstrap that resamples whole deals, because repeated quotes of one deal are strongly dependent. Two tests are run: valuations of held-out deals on all dates, and a forward test in which the exponent and the range are frozen at the split date.

## Demo results (synthetic)

`python run_demo.py` simulates 314 landfall dates over 170 seasons, 70 deals with 128 bonds, and month-end quotes from 2020 to 2024 (3,374 valuations). The simulated market prices a blend of remaining and annual expected loss with weight $`w`$ on the remaining part. Two markets are run with the same bonds: $`w = 0.7`$ and $`w = 0`$.

| Synthetic market | Test | MAE baseline (bp) | MAE adjusted (bp) | Mean gain (bp) | 95% interval, deal bootstrap |
|---|---|---|---|---|---|
| $`w = 0.7`$ | held-out deals | 83.7 | 74.8 | 8.9 | -1.2 to 18.6 |
| $`w = 0.7`$ | forward (2024) | 91.6 | 75.4 | 16.2 | -7.5 to 37.0 |
| $`w = 0`$ | held-out deals | 69.4 | 94.3 | -24.8 | -34.8 to -15.5 |
| $`w = 0`$ | forward (2024) | 69.3 | 106.5 | -37.2 | -63.9 to -15.2 |

In the market that prices the season, the adjusted variant has the lower error in both tests, but both intervals include zero with 70 deals. In the market that ignores the season, the adjustment makes the valuation clearly worse, which is what the test should report.

The 90% range calibrated on 2020 to 2023 covered 89.6% of the 2024 valuations for the adjusted variant and 85.9% for the baseline in the $`w = 0.7`$ market. The harmonic fit selected $`K = 2`$, and the fitted density is within 0.045 of the simulating density in $`L_1`$ distance.

These numbers follow from the invented parameters of the simulation. They say nothing about real cat bond pricing. The full output is in `results/summary.json`.

| | |
|---|---|
| ![hazard curve](figures/hazard_curve.png) | ![remaining EL](figures/remaining_el.png) |
| ![log-log relation](figures/loglog_relation.png) | ![bootstrap](figures/bootstrap_gain.png) |

## Running it

```
pip install -r requirements.txt
python run_demo.py      # about 20 seconds, writes figures/ and results/summary.json
pytest                  # 28 tests
```

Seeds are fixed, so a rerun reproduces `results/summary.json` exactly.

To fit the hazard curve to observed landfalls, save NOAA's HURDAT2 Atlantic file as `data/hurdat2.txt`. The run script will then use hurricane-strength landfall records inside a rough continental US box in place of the simulated dates. The reader has been tested only on a small fixture written in the HURDAT2 layout, and the bonds and quotes stay synthetic either way.

## Layout

```
seasonrv/hazard.py      harmonic Poisson fit, seasonal density, HURDAT2 reader
seasonrv/exposure.py    season position, covered seasons, remaining EL
seasonrv/margin.py      price to discount margin and back
seasonrv/peers.py       log-log exponent and peer-implied spread
seasonrv/evaluate.py    conformal range, deal-clustered bootstrap
seasonrv/synthetic.py   simulated landfalls, bonds and quotes
run_demo.py             runs everything and draws the figures
tests/                  pytest tests
docs/guide.md           longer walkthrough
```

## Limitations

- The data are simulated. The pricing rule, the seasonal density, the deal structure and the noise are all invented, so the demo can show that the estimators behave correctly but cannot show anything about the market.
- The hazard curve counts events. It does not weight them by loss, and it is the same for every bond regardless of region.
- Remaining expected loss gives every covered season an equal share of risk and ignores any loss the bond has already taken.
- The risk period of every synthetic bond is its whole life, issue date to maturity date. Real bonds often have risk periods that end earlier.
- The discount margin uses a flat index rate and a fixed coupon. Coupon resets and the forward curve are ignored.
- Bonds with less than 0.2 covered seasons left are dropped in the demo, because $`\ln \text{EL}_{\text{rem}}`$ diverges as cover runs out. The cut-off is a demo choice.
- Split-conformal coverage is guaranteed only for exchangeable data. A split in time breaks that assumption, so the coverage is measured and reported.
- The simulated market contains no sponsor effects, liquidity differences or quote disagreement between sources.
