# Walkthrough

This is a longer walkthrough of the method. I built an earlier version of the project at HOOPP. The original code and data are internal. Everything computed below comes from the code in this repository, run on synthetic data. Chapters of the original guide that describe internal data, named bonds or desk-specific rules are replaced by a short note saying what the public version does instead.

Conventions: one basis point (bp) is 0.01%. Expected loss and spreads are annual figures in bp. Every price is clean and quoted against a face value of 100.

## 1. Background

### 1.1 Cat bonds, expected loss and spread

A catastrophe bond transfers insurance risk to investors. The sponsor, usually an insurer or reinsurer, pays a spread over a money-market rate. If a defined event occurs during the risk period, for example a hurricane that causes the sponsor losses above a threshold, the sponsor receives part or all of the principal.

The annual expected loss (EL) is the average share of principal lost per year according to a catastrophe model. The spread compensates for the expected loss and adds a premium for bearing the risk.

### 1.2 Why the calendar matters

Atlantic hurricanes are concentrated between June and November, with a peak around September. A bond valued in late October has most of that year's risk behind it. A bond valued in May has all of it ahead. The annual EL in the offering documents is the same on both dates.

A relative value comparison asks whether a bond pays more or less than similar bonds. If "similar" is judged on annual EL, two bonds with the same annual EL count as equally risky even when one of them has an extra peak season ahead of it. The approach here judges similarity on the expected loss that is still ahead.

### 1.3 The pipeline

```
landfall dates --> seasonal density --> season position S(d)
                                              |
bond terms, annual EL --------------> covered seasons, remaining EL --+
                                                                      +--> peers --> implied spread --> range
clean prices --> discount margin -------------------------------------+                |
                                                                                       v
                                           same valuation with annual EL --> gain, clustered bootstrap
```

### 1.4 Statistical tools used

- Poisson regression for counts, with a log link.
- AIC, $`2p - 2\ell`$, to choose the number of harmonics.
- The Theil-Sen estimator: the median of all pairwise slopes, which a few outliers cannot move much.
- Split-conformal prediction: a range built from the empirical quantile of past absolute errors.
- The cluster bootstrap: resampling groups of dependent observations together.

## 2. Data

`seasonrv/synthetic.py` generates all inputs:

- **Landfall dates.** Annual counts are Poisson with mean 1.7. Dates within the year follow an invented density with a sharp peak in mid September on top of a broader summer component. 170 seasons give 314 events with the fixed seed.
- **Bonds.** 70 deals with one to three tranches, issue dates between 2019 and 2023, terms of two to four years, and lognormal annual EL. Identifiers look like `SYN-012-B`.
- **Quotes.** At each month end from January 2020 to December 2024, every live bond with at least 120 days to maturity gets a spread

```math
s = \phi + \exp\left(a_t + \beta \ln r + \delta_{\text{deal}} + \varepsilon\right), \qquad \ln r = w \ln \text{EL}_{\text{rem}} + (1 - w) \ln \text{EL}_{\text{ann}},
```

  where $`a_t`$ is a slowly moving market level, $`\delta_{\text{deal}}`$ a deal effect and $`\varepsilon`$ an autocorrelated bond-level error. The spread is turned into a clean price, rounded to the cent. The analysis sees only the price.

The weight $`w`$ controls how much the simulated market cares about the calendar. With $`w = 0`$ it prices annual EL only. All parameters ($`\phi`$, $`\beta`$, the volatilities, $`w`$) are invented.

If a HURDAT2 file is placed at `data/hurdat2.txt`, the hazard curve is fitted to its hurricane-strength landfall records inside a rough continental US latitude and longitude box. HURDAT2 is NOAA's public best-track database.

## 3. The seasonal hazard curve

### 3.1 What it is

A set of 365 non-negative numbers $`p_1, \dots, p_{365}`$ that sum to one. $`p_j`$ is the share of a year's landfalls expected in the $`j`$-th slice of the year. The relative hazard $`365\, p_j`$ equals one on an average day.

### 3.2 Counts

Each event date is mapped to the phase $`u = \text{day of year} / \text{days in year}`$, and the phases are counted in 365 equal bins. Working in phase means a leap year needs no special treatment: 31 December is $`u = 1`$ in every year.

The curve describes when events happen. It gives every event the same weight, whatever its size.

### 3.3 The harmonic model

Raw daily counts are noisy, so a smooth periodic function is fitted. With $`u_j`$ the midpoint of bin $`j`$,

```math
Y_j \sim \text{Poisson}(\mu_j), \qquad \log \mu_j = \beta_0 + \sum_{k=1}^{K} \left[ a_k \cos(2\pi k u_j) + c_k \sin(2\pi k u_j) \right].
```

The log link keeps $`\mu_j`$ positive and the harmonics make the curve join up smoothly across the year end. The fit uses iteratively reweighted least squares: at each step the working response $`z = \eta + (y - \mu)/\mu`$ is regressed on the harmonics with weights $`\mu`$. Steps are damped, because empty winter bins push the linear predictor a long way.

$`K`$ runs from 1 to 5 and the lowest AIC is kept. In the demo run $`K = 2`$ wins, with AIC 552.6 against 605.5 for $`K = 1`$ and 554.0 for $`K = 3`$.

The density is $`p_j = \mu_j / \sum_i \mu_i`$.

### 3.4 Checking the fit

Because the simulating density is known, the fit can be compared with it. The $`L_1`$ distance between the two is 0.045 in the demo run. The Pearson dispersion statistic is 0.83, which gives no sign of overdispersion. That is expected, since the simulated counts are Poisson. Observed landfall counts tend to cluster in active years, and a negative binomial model would be the usual next step if the statistic were well above one.

![hazard curve](../figures/hazard_curve.png)

*Synthetic landfall dates. Grey: rescaled counts. Blue: fitted relative hazard. Dashed: the density used in the simulation.*

## 4. Covered seasons and remaining expected loss

### 4.1 Season position

Let $`F(u) = \sum_{j \le 365u} p_j`$, interpolated linearly inside a bin. The season position of a date is

```math
S(d) = \text{year}(d) + F(u_d).
```

It is continuous across the year end and rises by one per year. With the curve fitted in the demo run, $`F`$ is 0.062 on 1 July, 0.430 on 1 September, 0.867 on 1 October and 0.995 on 1 November.

### 4.2 Covered seasons

For a valuation date $`t`$, cover start $`T_s`$ and cover end $`T_c`$,

```math
N = \max\{0,\; S(T_c) - S(\max(t, T_s))\}.
```

Only future cover counts, and $`N`$ is zero once cover has ended. Over whole calendar years $`N`$ is the number of years.

### 4.3 Worked example

An invented bond with cover from 1 April 2024, valued on 20 October 2024, using the curve from the demo run:

| Cover ends | Covered seasons $`N`$ | Years left $`\tau`$ |
|---|---|---|
| 31 December 2026 | 2.021 | 2.197 |
| 30 April 2026 | 1.025 | 1.526 |

In the first row, 0.021 of the 2024 season is left and two full seasons follow. In the second row the bond ends before the 2026 season has started, so it has about one season of risk left across a year and a half.

### 4.4 Remaining expected loss

```math
\text{EL}_{\text{rem}} = \text{EL}_{\text{ann}} \cdot \frac{N}{\tau}.
```

$`\text{EL}_{\text{ann}} \cdot N`$ is the expected loss still ahead, as a share of principal. Dividing by $`\tau`$ puts it on a per-year basis so that it can be compared with a spread. With an annual EL of 150bp the two rows above give 138.0bp and 100.8bp.

![remaining EL](../figures/remaining_el.png)

*An invented three-year bond. Left: covered seasons fall in steps while time to maturity falls linearly. Right: remaining EL moves above and below the annual figure through each year and collapses after the last covered season.*

The formula gives every covered season an equal share of risk and treats the bond as untouched by past events. As $`N \to 0`$ the logarithm of $`\text{EL}_{\text{rem}}`$ diverges, so the demo leaves out bonds with fewer than 0.2 covered seasons left. That cut-off is a choice made for this demo.

## 5. Discount margin

### 5.1 The problem

A price alone says little about value, because coupon and maturity differ from bond to bond. The same discount to par is earned over a few months on a short bond and over several years on a long one, so it stands for very different annual pickups.

### 5.2 Definition

The bond pays a coupon $`c = 100 (r + \text{coupon}) / 4`$ each quarter and 100 at maturity. Payment dates step back from maturity in three-month intervals. With $`t_i`$ the time to payment $`i`$ in years (actual days over 365), the discount margin $`m`$ solves

```math
P_{\text{clean}} + A = \sum_{i=1}^{n} c\, D_i + 100\, D_n, \qquad D_i = \left(1 + \frac{r + m}{4}\right)^{-4 t_i},
```

where $`A`$ is the coupon accrued linearly since the previous payment date. This is the standard discount margin calculation for a floating-rate note with a flat index assumption. The demo sets $`r = 0`$, so only the spread component is modelled.

There is no closed form for $`m`$. The left side minus the right side is monotone in $`m`$, so Brent's method finds the root between two bracketing values.

### 5.3 Worked example

An invented bond with a 650bp coupon maturing on 30 November 2026, valued on 20 October 2024. Nine payments remain and the last coupon date was 30 August 2024.

| Clean price | Discount margin (bp) |
|---|---|
| 101 | 598.9 |
| 99 | 701.0 |
| 96 | 858.7 |

In the other direction, a margin of 850bp corresponds to a clean price of 96.16.

![price to margin](../figures/price_to_margin.png)

*Invented 650bp-coupon bonds. A one-point change in price moves the margin most for the shortest bond.*

## 6. The universe

In the demo every synthetic bond is treated as a single-peril US hurricane bond. A valuation row is kept if the bond has at least 120 days to maturity, at least 0.2 covered seasons left and a positive discount margin. With the fixed seed this leaves 3,374 valuations over 60 month ends, with between 29 and 75 bonds per date.

## 7. Peers and the implied spread

### 7.1 Choosing peers

For a target bond $`i`$ on a given date, candidates are all bonds from other deals quoted on that date. Sister tranches are excluded because they share deal-specific pricing, and including them would let a deal partly set its own benchmark. The distance to candidate $`j`$ is

```math
d_{ij} = \left| \ln r_i - \ln r_j \right| + \lambda \left| \tau_i - \tau_j \right|,
```

with $`\lambda = 0.3`$ per year in the demo. The $`k = 8`$ nearest are the peers. Both values are demo choices.

### 7.2 Scaling a peer to the target's risk

A peer rarely has exactly the target's risk. If spreads follow a power law in risk, $`s \propto r^b`$, a peer with spread $`s_j`$ and risk $`r_j`$ implies $`s_j (r_i / r_j)^b`$ for the target. The implied spread is the median over the peers:

```math
\hat{s}_i = \mathrm{median}_{j} \; s_j \left( \frac{r_i}{r_j} \right)^{b}.
```

The exponent $`b`$ is estimated on each date as the Theil-Sen slope of $`\ln s`$ on $`\ln r`$ over the bonds outside the target's deal. $`b = 1`$ would mean spread proportional to risk. In the synthetic market the additive floor $`\phi`$ and the blend of the two risk measures in the pricing rule flatten the relation, and the estimates come out below the $`\beta = 0.8`$ used in the simulation: the median over pre-split dates is 0.66 with remaining EL and 0.70 with annual EL.

![log-log relation](../figures/loglog_relation.png)

*One synthetic cross-section. The colour shows covered seasons left.*

### 7.3 Two variants

The same procedure runs twice. The adjusted variant uses $`r = \text{EL}_{\text{rem}}`$ for both the distance and the scaling. The baseline uses $`r = \text{EL}_{\text{ann}}`$. Everything else is identical, so any difference in accuracy comes from the seasonal adjustment.

## 8. The range

An implied spread without an error band invites over-reading small gaps. The band here comes from how wrong the method has been before.

For every valuation before the split date (1 January 2024 in the demo) the score is $`e = |\ln(s / \hat{s})|`$. With $`n`$ calibration scores and level $`1 - \alpha = 0.9`$, the half-width $`q`$ is the $`\lceil (n + 1)(1 - \alpha) \rceil`$-th smallest score. The range for a later valuation is

```math
\left[ \hat{s}\, e^{-q},\; \hat{s}\, e^{q} \right].
```

Under exchangeability this covers a new observation with probability at least $`1 - \alpha`$. A split in time is not exchangeable, so the coverage has to be checked. In the demo run with $`w = 0.7`$:

| Variant | Half-width $`q`$ (log) | Coverage on 2024 valuations |
|---|---|---|
| adjusted | 0.223 | 89.6% |
| baseline | 0.249 | 85.9% |

![range coverage](../figures/conformal_coverage.png)


## 9. Explanation outputs

The original produced a per-bond explanation of each valuation. Those outputs describe named bonds and are not reproduced. The per-bond seasonal profile in section 4 is the publishable part of that chapter.

## 10. Does the seasonal adjustment help?

### 10.1 The question

Section 7 uses remaining EL by assumption. The test asks whether that assumption improves the valuation of bonds the method has not seen.

### 10.2 The two tests

- **Held-out deals.** Every valuation in section 7 already excludes the target's own deal from the peers and from the exponent fit. All dates are used.
- **Forward in time.** The exponent is frozen at its median over the dates before the split, the range is calibrated on those dates, and both are applied unchanged to the dates after the split. Peers are still taken from the same date as the target, as any relative value method requires.

### 10.3 The comparison

For each valuation the gain of the adjusted variant is

```math
g = \left| s - \hat{s}^{\text{base}} \right| - \left| s - \hat{s}^{\text{adj}} \right| \quad \text{(bp)}.
```

A positive mean gain favours the adjustment. Monthly quotes of the same deal are far from independent, so resampling rows would overstate the evidence. The bootstrap resamples whole deals with replacement 5,000 times and recomputes the mean gain each time. The interval runs from the 2.5% to the 97.5% quantile of the resampled means.

### 10.4 Demo results (synthetic)

| Synthetic market | Test | Valuations | Deals | Mean gain (bp) | 95% interval |
|---|---|---|---|---|---|
| $`w = 0.7`$ | held-out deals | 3,374 | 70 | 8.9 | -1.2 to 18.6 |
| $`w = 0.7`$ | forward | 616 | 36 | 16.2 | -7.5 to 37.0 |
| $`w = 0`$ | held-out deals | 3,374 | 70 | -24.8 | -34.8 to -15.5 |
| $`w = 0`$ | forward | 616 | 36 | -37.2 | -63.9 to -15.2 |

![bootstrap](../figures/bootstrap_gain.png)

When the simulated market prices the season, the adjusted variant is more accurate on average in both tests, yet neither interval excludes zero. The forward test has fewer deals and a wider interval. When the simulated market ignores the season, the adjustment adds calendar variation that the prices do not contain, and the test reports a clear loss.

The second market matters as a check on the procedure: a test that favoured the adjustment in both markets would be reporting something about itself.


## 11. Tests

`pytest` runs 28 tests in four files.

- `test_hazard.py`: the Poisson fit recovers known harmonic coefficients, the fitted density is close to the simulating density with a long record, the phase mapping handles leap years, and the HURDAT2 reader keeps only hurricane-status landfall rows inside the box.
- `test_exposure.py`: whole calendar years count as whole seasons, the season position is monotone, little of a season is left by November, cover that has not started counts from its start, and remaining EL equals annual EL over whole years.
- `test_margin.py`: price to margin to price round trips on several dates including 29 February, a par bond has a margin close to its coupon, lower prices mean higher margins, and the coupon schedule steps back from maturity.
- `test_valuation.py`: an exact power law is recovered with zero error, changing a deal's own quotes does not move its own valuation, conformal coverage is close to nominal on independent data, and the cluster bootstrap gives wider intervals than a row bootstrap when rows are correlated within clusters.

The run script and the figures are not unit tested.

## 12. Running it

```
pip install -r requirements.txt
python run_demo.py
pytest
```

Inputs: none, apart from the optional `data/hurdat2.txt`. Outputs: six PNG files in `figures/` and `results/summary.json`. The run takes about 20 seconds.

## 13. Limitations

- All bond data are simulated. The demo checks that the code does what the formulas say and shows how the test behaves in two known markets.
- The hazard curve is an event-count curve, the same for every bond. A bond exposed mainly to one coastline, or to large events only, has a different seasonal profile.
- Remaining EL gives every covered season an equal share of risk and ignores erosion from past events.
- The risk period of every synthetic bond is its whole life, issue date to maturity date.
- The discount margin ignores coupon resets and uses a flat index rate.
- The peer distance weight, peer count, eligibility cut-offs, range level and split date are demo choices. Results will move with them.
- The synthetic market has no sponsor effects, no liquidity effects and one clean quote per bond.
- The conformal range is calibrated on earlier dates and applied to later ones, which is outside the setting where its guarantee holds.

## Glossary

| Term | Meaning |
|---|---|
| Annual EL | Modelled average loss of principal per year, in bp |
| Clean price | Quoted price excluding accrued interest |
| Covered seasons | Seasons of hazard between the valuation date and the end of cover, $`N`$ |
| Discount margin | Spread over the index at which discounted payments equal the dirty price |
| Relative hazard | Seasonal density divided by the uniform density |
| Remaining EL | $`\text{EL}_{\text{ann}} \cdot N / \tau`$ |
| Season position | Calendar year plus the cumulative seasonal share, $`S(d)`$ |
| Sponsor | The party buying protection through the bond |
| Theil-Sen slope | Median of pairwise slopes |
