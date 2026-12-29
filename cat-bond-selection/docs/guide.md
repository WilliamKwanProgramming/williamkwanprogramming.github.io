# Cat bond selection against a cat bond index: a guide

This guide explains the method from the start. It assumes no background in finance or statistics beyond means and standard deviations. Each chapter opens with a plain-English summary and says why the step matters.

It follows the chapter order of the guide I wrote for the original tool at HOOPP. That tool's code, data and internal results stay at HOOPP. Where a chapter of the original covered internal material (the data feeds, the build history, the code map, the run instructions for the desk), this guide either describes the step in general terms or replaces it with the synthetic demonstration in this repository. The only results of the original quoted here are the ones in chapter 10.1.

Everything labelled "demo" is computed by `run_demo.py` on invented bonds and an invented index.

Contents

0. Start here
1. Background and research
2. The question as statistics
3. Data
4. Rebuilding the index
5. Spreads
6. Losses over the one-year horizon
7. The two-layer simulation
8. Scores and probabilities
9. Reading the output
10. Results
11. Tests
12. How to run it
13. Limitations

Glossary

---

## 0. Start here

**In plain English.** A catastrophe bond (cat bond) pays a high rate of interest, and its holder can lose part or all of the money lent when a specified disaster strikes. Many cat bond books are judged by how they do against an index covering the whole market. A manager of such a book cares less about whether a new bond is good in isolation than about what owning it does to the book's standing against that index: the expected lead, and the extra risk of falling behind. The method here measures that for the new bond and, on the same footing, for each bond in the secondary market, for an index-weighted basket, and for leaving the money in cash.

**Why it matters.** Cheapness against comparable bonds and usefulness to a benchmarked book are different things. A cheap bond adds little when the book is already overweight its peril. One common scale for all alternatives, with an uncertainty range on each figure, also makes it visible when the data cannot separate two of them.

### 0.1 What the method answers

1. Over a one-year horizon, how does a purchase change the book's expected lead over the index, its tracking error and its chance of finishing ahead?
2. Is there a better destination for that money: a secondary bond, an index-weighted basket, or cash?
3. How much confidence do the estimated inputs allow in either answer?

### 0.2 Reading paths

| If you want | Read |
|---|---|
| A quick overview | Chapters 0 and 2, then 10 |
| The background on cat bonds and the index | Chapter 1 |
| The method in full | Chapters 4 to 8 |
| How to read the demo's tables | Chapter 9 |
| What can go wrong | Chapter 13 |

### 0.3 Conventions

Returns are over 12 months and in excess of the collateral rate unless stated. Spreads and expected losses are annual. Formulas use decimals, while the text uses percent or basis points (1bp = 0.01%). Every price is clean and quoted against a face value of 100. "Draw" always means a parameter draw (the outer layer of the simulation) and "scenario" always means one simulated year (the inner layer).

---

## 1. Background and research

**In plain English.** This chapter covers the instrument, the way it trades, the index, and the main findings of the academic literature on cat bond pricing. It closes with what the method borrows from that literature.

### 1.1 The instrument

An ordinary bond is a tradable loan: the investor hands over the principal, collects coupons on a schedule and is repaid at maturity. With a cat bond the repayment is conditional. Should a specified catastrophe occur during the bond's life, the sponsoring insurer keeps part or all of the principal to pay its claims. In effect the sponsor buys insurance from the investor.

The principal is held as collateral in money-market assets for the life of the bond. Investors receive what the collateral earns, and on top of it a spread funded by the sponsor's premium payments. A cat bond is therefore a floating-rate note: its coupon is a money-market rate plus a fixed spread.

Terms used in the rest of the guide:

- **Expected loss (EL).** The average share of principal lost per year. It comes from a catastrophe model, which simulates many years of possible disasters and the bond's payout in each. Nobody observes an EL directly.
- **Multiple.** The spread divided by the EL.
- **Attachment and exhaustion.** The sponsor loss at which principal begins to be written down, and the loss at which none is left. The attachment probability is the annual chance of any loss.
- **Peril.** The kind of disaster and the region: for example US hurricane, US earthquake, European windstorm or Japanese typhoon.
- **Risk period.** The dates the bond covers.

### 1.2 Trading and prices

A new issue is marketed with a range for the spread, and the final spread is fixed when the order book closes. Afterwards the bond trades between investors through dealers. Dealers publish indicative bid and ask prices, and their midpoint is the mid. Converting a price back into a spread gives the discount margin. A bond trading above par has a discount margin below its coupon spread, and the reverse.

Two features of this market shape the method. The expected excess return of a typical bond (spread minus EL) is small compared with the uncertainty in its EL. And prices are indications from a few dealers, with a bid-ask cost on every trade. Many comparisons between bonds will be too close to call, and a method that sorts bonds by a point estimate will hide that.

### 1.3 The index

The Swiss Re Global Cat Bond Index is a widely used benchmark for cat bond portfolios. Swiss Re Capital Markets launched its cat bond indices in 2007 and publishes a methodology document. In broad terms the index is calculated weekly from indicative prices, weights bonds by market value, and comes as a total return series with price return and coupon return components.

The general arithmetic of a market-value-weighted index is all this guide needs. With clean price $`P_k`$, accrued interest $`a_k`$ and outstanding amount $`N_k`$, bond $`k`$ has market value $`M_k = N_k (P_k + a_k)`$ and weight

```math
w_k = \frac{M_k}{\sum_j M_j}.
```

The index return over a period is $`\sum_k w_k r_k`$ with the weights taken at the start of the period. A principal loss shows up as a fall in price, while the coupon component adds up the spread accrued and the collateral yield.

### 1.4 What the research says

A short reading list is in the README. The findings that matter for the method, stated qualitatively:

- **Expected loss dominates spreads, and the relation is concave.** Spreads rise less than proportionally with EL (Lane 2000; Galeotti, Gürtler and Winkelvos 2013; Braun 2016).
- **Peril and the market cycle matter.** Peak US perils pay more than diversifying perils, and spreads move with the reinsurance cycle (Braun 2016).
- **Large events and financial crises widen spreads for a time** (Gürtler, Hibbeln and Winkelvos 2016).
- **Spreads are seasonal.** A hurricane bond carries most of its annual risk in a few months, and its spread falls as the season passes, more so in its final year (Herrmann and Hibbeln 2021).
- **Benchmark-relative skill is measured by the information ratio**, and it takes many years of realised returns to tell skill from luck (Grinold and Kahn 2000).

### 1.5 What the method takes from the research

| Lesson | What the method does | Chapter |
|---|---|---|
| The benchmark is market-value weighted | The index is modelled bond by bond at market-value weights | 4 |
| Spreads fall as remaining risk runs off | A roll-down term in the spread model | 5 |
| Spreads move together and widen after events | Market and peril-group factors, and a post-event shock tied to each scenario's losses | 5 |
| Risk within the year depends on the season and on maturity | Losses are placed on the 12-month horizon by event date | 6 |
| ELs are estimates | Every parameter draw perturbs each bond's EL | 7 |
| History is too short to measure cat risk | Risk against the index comes from simulated scenarios | 7 |
| Trading costs are real | Purchases are made at the ask | 7 |
| Differences are often within the noise | Options are compared by paired probabilities | 8 |

---

## 2. The question as statistics

**In plain English.** A benchmarked book wants to finish ahead of its index while staying reasonably close to it. To make that measurable, the method simulates one year many times and records, for each simulated year, the difference between the two returns. Three things are then read from those differences: their mean, their variability, and the share of years in which the book is ahead. A candidate purchase is rated by the change it brings to the ratio of the first to the second. The inputs are estimates, so the exercise is repeated across many plausible versions of them.

**Why it matters.** A buy decision needs a stated alternative and a stated yardstick before it can be answered. This chapter supplies the two.

### 2.1 The steps

| Step | What happens | Chapter |
|---|---|---|
| 1 | Assemble the bonds, their prices and their loss scenarios | 3 |
| 2 | Build the index: members and weights | 4 |
| 3 | Model how spreads move over the year | 5 |
| 4 | Place each bond's losses on the 12-month horizon | 6 |
| 5 | Simulate: parameter draws outside, scenarios inside | 7 |
| 6 | Score every option and compare them in pairs | 8 |
| 7 | Read the tables | 9 |

### 2.2 The active return and its summary

In scenario $`s`$ the book returns $`r_P(s)`$ and the index returns $`r_B(s)`$. The collateral rate is common to all bonds, to the index and to cash, which removes it from any comparison between them. The active return is

```math
A(s) = r_P(s) - r_B(s).
```

Six numbers summarise its distribution:

| Number | Definition | Meaning |
|---|---|---|
| $`E[A]`$ | mean of $`A`$ | expected return over the index |
| $`\mathrm{TE}`$ | standard deviation of $`A`$ | tracking error |
| $`\mathrm{IR}`$ | $`E[A]/\mathrm{TE}`$ | information ratio |
| $`P(\text{beat})`$ | $`P(A > 0)`$ | probability of beating the index |
| $`p_5`$ | 5th percentile of $`A`$ | a bad year |
| worst 1% | mean of the lowest 1% of $`A`$ | a very bad year |

![Active return of the demo book in one parameter draw](../figures/active_return.png)

The figure shows the demo's base book in one parameter draw (synthetic). The distribution has a narrow centre, where no large event happens and the book earns its spread advantage, and two tails. The left tail comes from scenarios that hit the book's overweight positions. The right tail comes from scenarios that hit the index harder than the book.

### 2.3 The choice of ranking measure

Used alone, each of the simpler candidates has a flaw.

- Ranking on $`E[A]`$ favours the highest-yielding bonds and is blind to the tracking error they bring.
- Ranking on $`\mathrm{TE}`$ favours replicating the index, a strategy with no chance of outperforming.
- Ranking on $`P(\text{beat})`$ favours bonds with a fat spread and a remote trigger. They improve the odds of a good year and leave the book exposed to a severe one.

Grinold and Kahn (2000) measure benchmark-relative performance by the information ratio, the active return earned per unit of tracking error. The method ranks options by the increase in that ratio.

### 2.4 The score

Buying option $`k`$ moves a share $`\delta`$ of the book from cash into the option. Let $`x_k`$ be the option's excess return over cash. The new active return is $`A_k = A + \delta x_k`$, so

```math
E[A_k] = E[A] + \delta E[x_k], \qquad \mathrm{Var}(A_k) = \mathrm{Var}(A) + 2\delta\,\mathrm{Cov}(A, x_k) + \delta^2 \mathrm{Var}(x_k),
```

and the score is

```math
\text{score}_k = \frac{E[A_k]}{\sqrt{\mathrm{Var}(A_k)}} - \frac{E[A]}{\sqrt{\mathrm{Var}(A)}}.
```

Only five moments are needed per option, so the book does not have to be simulated again for each one.

The covariance term carries the benchmark logic. A bond that tends to lose in the scenarios where the book already trails the index has a positive covariance with $`A`$ and adds tracking error. A bond the index holds and the book lacks has a negative covariance: buying it closes a gap and removes tracking error. Two bonds with the same spread and EL can therefore score very differently for the same book.

Cash scores exactly zero, since its $`x`$ is zero in every scenario.

**Watch out.** A score is specific to a single purchase of a given size made by a given book. Summing the scores of several purchases is not valid, and a different book would produce different scores.

### 2.5 The options

A run scores four types of option at an equal ticket size:

- the new issue, bought at par at its issue spread;
- every eligible secondary bond, bought at the ask;
- an index slice, meaning the ticket divided among all index members in proportion to their index weights, which nudges the book closer to its benchmark;
- cash, the zero-score reference that any purchase has to beat.

The new issue enters the index when it is issued, whether or not the book buys it. The demo's index therefore includes the new issue at its market-value weight, and passing on it is itself a small bet against it.

### 2.6 Two layers of uncertainty

With the inputs held fixed, outcomes still vary from one scenario to the next. That variation is the book's risk, and the tracking error carries it into each score. Results also vary from one parameter draw to the next. That variation reflects ignorance about the inputs, and it is reported as the interval attached to each figure. Chapter 7 describes both layers.

### 2.7 Decisions as probabilities

With $`D`$ draws, each option has $`D`$ scores. All options in a draw share one set of random numbers, so their scores can be paired. The fraction of draws where option $`a`$ outscores option $`b`$ estimates the probability that $`a`$ is the better purchase. Chapter 8 explains why this is sharper than comparing two intervals.

---

## 3. Data

**In plain English.** The method needs, for every bond: its terms, a price, a set of simulated losses, and its weight in the index. The original tool took these from market and vendor sources that cannot be shared. The demo invents them.

### 3.1 What the method needs

| Input | Used for |
|---|---|
| Bond terms: coupon spread, maturity, size, peril | Returns and index weights |
| Prices: bid, ask and the spread they imply | Purchase cost and starting value |
| Simulated losses by scenario, on one common set of scenarios | Loss in each simulated year, bond by bond |
| The book: holdings and cash | The base active return |
| Index members and weights | The benchmark return |

The losses matter most. They must come from one common scenario set. Only then do the book, the index and a new issue experience identical events within any simulated year. Expected losses taken from separate offering documents do not have that property.

### 3.2 The synthetic universe

`cbselect/universe.py` generates everything from a seed:

- 120 secondary bonds and one new issue, each assigned to one of five peril groups (US wind, US earthquake, a multi-peril group that responds to the worse of the two, European wind, Pacific typhoon);
- time to maturity between 0.3 and 3.5 years, and an invented size;
- an attachment probability and an exhaustion probability, from which the loss model of chapter 6 gives each bond's EL;
- a market spread that is a concave function of EL plus a peril premium and noise, and a coupon spread that differs from the market spread, so that bonds trade above or below par;
- a bid-ask cost on every secondary bond;
- an index weighted by market value, and a book of 40 secondary bonds tilted towards a wide spread over EL, plus 5% cash.

The coefficients are invented and are not fitted to any market. `output/universe.csv` lists the result.

---

## 4. Rebuilding the index

**In plain English.** An active return needs an index return for each simulated year, and that return has to be driven by exactly the events and spread changes that drive the book. A published index level cannot provide this. The constituents and their weights are required.

**Why it matters.** Every active return in the method is a difference between the book and the index. An error in the index's composition is an error in every score.

### 4.1 What was done in the original

The original project rebuilt the Swiss Re Global Cat Bond Index from weekly pricing sheets and checked the rebuild against the published series. Over 210 weeks the rebuilt index had a weekly correlation of 0.99 with the published series and an annualised tracking error of 0.39% against it. The rules of the rebuild are not reproduced here.

### 4.2 The index in the simulation

Given members and weights $`w_k`$ at the valuation date, the index's return in scenario $`s`$ is

```math
r_B(s) = \sum_k w_k\, r_k(s),
```

with each bond valued from its starting price to its simulated price a year later, including losses and coupons. The index pays no trading costs.

### 4.3 The index slice

The index slice is the option of putting the ticket into the index's bonds at index weights. Its return is the index's return less the bid-ask cost of buying each member at the ask. It is the natural alternative to any single bond: if a bond cannot beat the slice, the same money would do as well by moving the book towards the benchmark.

### 4.4 In the demo

The demo's index is all 121 invented bonds at market-value weights, $`w_k \propto N_k P_k`$. A test checks that a book holding exactly the index's weights has zero active return in every scenario.

---

## 5. Spreads

**In plain English.** Part of a cat bond's one-year return is the change in its price, and the price at the horizon is set by where its spread stands then. A lower spread means a higher price. The model assembles the change in spread from several pieces: a roll-down as remaining risk shrinks, a factor shared by the whole market, a factor shared by the peril group, an idiosyncratic term, and an extra widening when the simulated year contains a large loss.

**Why it matters.** In a year without a major event, differences in price moves between the book and the index are most of the tracking error.

The original tool used spread roll-down, spread-factor and post-event shock models. Their specification and fitted parameters are internal. The rest of this chapter describes the demo's simple stand-ins.

### 5.1 From spread to price

A cat bond with coupon spread $`c`$, market spread $`s`$ and $`\tau`$ years to maturity, discounted at the collateral rate $`r_f`$ plus $`s`$, has a clean price close to

```math
P(s, \tau) = 100 + 100\,(c - s)\,a(\tau, r_f + s), \qquad a(\tau, y) = \frac{1 - e^{-y\tau}}{y}.
```

The annuity factor $`a`$ is the bond's spread duration. A bond with a coupon above the market spread trades above par, and a longer bond's price moves more for the same change in spread.

### 5.2 The spread move in the demo

For bond $`k`$ in peril group $`g`$ and scenario $`s`$, the change in log spread over the year is

```math
\Delta \log s_k = -\rho\,u_k + \sigma_m\, m(s) + \sigma_g\, f_g(s) + \sigma_o\, e_k(s) + \kappa_m\, h\!\left(\frac{L_B(s)}{\ell}\right) + \kappa_g\, h\!\left(\frac{L_g(s)}{\ell}\right).
```

- **Roll-down.** $`u_k = \min(1/\tau_k, 1)`$ is the share of the bond's remaining life used up during the year, and $`\rho`$ is the fall in log spread over a full remaining life.
- **Factors.** $`m`$, $`f_g`$ and $`e_k`$ are independent standard normal draws for the market, the peril group and the bond.
- **Post-event shock.** $`L_B(s)`$ is the index's loss in the scenario and $`L_g(s)`$ the loss of the index's bonds in group $`g`$; $`\ell`$ is a loss scale and $`h(z) = 1 - e^{-z}`$, which rises quickly for small losses and levels off at one. A scenario with a large loss widens every spread, and widens the affected group more. The form and its parameters are invented for the demo.

The shock is tied to the losses of the same scenario. A year with a large hurricane is then also a year in which surviving bonds are marked down, which is when a book that is overweight the affected peril trails the index twice.

### 5.3 Parameter uncertainty

$`\rho`$, $`\sigma_m`$, $`\sigma_g`$, $`\kappa_m`$ and $`\kappa_g`$ are each drawn once per parameter draw from a normal distribution around a central value. In a real application the central values and standard errors would come from fitting the model to a history of quotes. In the demo they are invented.

---

## 6. Losses over the one-year horizon

**In plain English.** Every return runs over the 12 months from the valuation date. A bond is at risk only until it matures, and for some perils most of the year's risk falls in a few months. A hurricane bond that matures before the season carries almost none of a year's expected loss.

**Why it matters.** Comparing bonds on annual EL treats a bond with two months of off-season risk left the same as a bond with a full season ahead.

### 6.1 Scenarios

`cbselect/events.py` simulates 10,000 years. In each year, each peril group $`g`$ has a standard normal severity driver $`Z_g`$ and an event date $`T_g`$ expressed as a fraction of the year. Bond $`k`$ in group $`g`$ has its own driver

```math
D_k = \sqrt{\beta}\, Z_g + \sqrt{1 - \beta}\, \varepsilon_k,
```

with independent standard normal $`\varepsilon_k`$. This is a one-factor Gaussian copula: bonds on the same peril tend to lose in the same years, and $`\beta`$ sets how strongly. The multi-peril group uses the larger of the US wind and US earthquake drivers and takes that peril's event date.

### 6.2 From driver to principal loss

Bond $`k`$ loses principal linearly between its attachment level $`d^A_k`$ and its exhaustion level $`d^E_k`$:

```math
\ell_k = \min\!\left(\max\!\left(\frac{D_k - d^A_k}{d^E_k - d^A_k},\, 0\right),\, 1\right) \cdot \mathbf{1}\{T_g < \tau_k\}.
```

The two levels are set as quantiles of $`D_k`$ so that the bond's attachment and exhaustion probabilities match their targets. The indicator keeps a loss only if the event falls before the bond matures.

### 6.3 Seasonality

The event dates follow invented seasonal shapes: late summer for US wind and Pacific typhoon, winter for European wind, and uniform through the year for earthquake. The demo's valuation date is 1 January, so the horizon is a calendar year.

The horizon EL is the mean of $`\ell_k`$ over the scenarios. For a bond with more than a year to run it equals the annual EL. For a short bond it can be far lower. In the demo's universe, one US wind bond with 0.4 years to maturity has an annual EL of 4.27% and a horizon EL of 0.06%.

### 6.4 From loss to return

Over the year, 1 unit of money invested in bond $`k`$ at price $`P_0`$ returns, in excess of the collateral rate,

```math
x_k = \frac{(1 - \ell_k)\,P_1 + 100\,c_k \min(\tau_k, 1)\,(1 - \ell_k/2)}{P_0} - 1,
```

where $`P_1`$ is the price from 5.1 at the new spread and $`\tau_k - 1`$ years to maturity, or 100 if the bond matures inside the year. The coupon accrues on surviving principal, and a loss is assumed to fall halfway through the holding period on average. After a bond matures the money earns the collateral rate, which adds no excess return.

---

## 7. The two-layer simulation

**In plain English.** Expected losses and spread-model parameters are estimated quantities. The simulation therefore has an outer loop that redraws them, and each pass of that loop is a full one-year simulation. Within a pass the book, the index and all options face identical scenarios, and a handful of moments is stored for each option. The tables report how those stored results vary across passes.

### 7.1 Two layers

| Drawn once per parameter draw | Drawn once per scenario |
|---|---|
| each bond's EL error | the simulated year |
| the roll-down slope | the market and peril-group spread factors |
| the factor volatilities | each bond's own spread move |
| the two shock sizes | |

The original tool ran 200 parameter draws of 10,000 catastrophe scenarios. The demo uses the same two counts because they are cheap at its size.

### 7.2 What a draw samples in the demo

- **Scenario years.** Each draw takes a bootstrap sample of the 10,000 years. An extreme year may be absent from one sample and duplicated in another, so the draws also reflect the error from working with a finite scenario set.
- **EL error.** Each bond's attachment and exhaustion levels are shifted by $`\eta_g + \eta_k`$, a normal error shared by the peril group plus a normal error of its own. Lowering the levels makes losses more frequent. The group part represents a catastrophe model being wrong about a whole peril, and the bond part represents it being wrong about one structure.
- **Spread parameters.** As in 5.3.

### 7.3 Common random numbers

Each draw has its own random number stream, spawned from the run's seed. Within a draw, every option uses that one stream. This has two uses.

- **Paired comparisons.** All options in a draw face identical years, factors and EL errors. If the draw is unkind to US wind, every US wind bond suffers together, and the difference between two such bonds is left almost untouched.
- **Repeatable runs.** The same inputs and seed give the same numbers, which a test checks.

Common random numbers are a standard variance-reduction technique (Glasserman 2004). With independent streams, an estimated difference between two options carries the simulation noise of both. With a shared stream, the bulk of that noise is identical in the two estimates and drops out when one is subtracted from the other.

### 7.4 Prices paid

Existing holdings and the index are valued from mid to mid. A purchase is made at the ask and valued at the mid a year later, so it pays half the bid-ask on the way in. The new issue is bought at par.

### 7.5 One draw, step by step

1. Sample the draw's parameters and resample the scenario years.
2. Compute every bond's loss in every scenario (6.2), with the draw's EL error.
3. Compute the index's loss and each peril group's loss per scenario, and from them the post-event shock (5.2).
4. Compute every bond's spread move and return (5.2, 6.4).
5. Form the active return $`A`$ of the book against the index.
6. For each option, compute $`E[x]`$, $`\mathrm{Var}(x)`$ and $`\mathrm{Cov}(A, x)`$, and from them the score (2.4).
7. Keep the scores and the book's six numbers. Discard the scenario arrays.

---

## 8. Scores and probabilities

**In plain English.** Every option gets one score per draw. Pairing the scores of two options across draws yields statements such as "this bond beats cash in 98.5% of the draws". Overlapping ranges are no proof that two options are equivalent, and a higher median is no proof that one is clearly better.

### 8.1 Probabilities from paired draws

A run gives a matrix of scores with one row per draw and one column per option. For two options $`a`$ and $`b`$,

```math
P(a > b) = \frac{1}{D}\sum_{d=1}^{D} \left( \mathbf{1}\{S_{d,a} > S_{d,b}\} + \tfrac{1}{2}\,\mathbf{1}\{S_{d,a} = S_{d,b}\} \right).
```

Exact ties count half, so an option compared with itself gets 0.5. The demo reports three such probabilities for every option: against cash (whose score is always 0), against the index slice, and against the new issue.

Because of the shared random numbers, one option may outscore another in almost all draws even though their two intervals nearly coincide. A unit test builds that case: two series that share their noise and differ by a small constant have a paired probability of 1, and the probability falls towards a coin flip once one series is shuffled.

![Scores of the new issue and the index slice on the same draws](../figures/paired_draws.png)

### 8.2 Too close to call

A probability near 0.5 means the two options cannot be told apart with these inputs. The demo counts the secondary bonds that beat the new issue in at least 90% of draws, those that beat it in at most 10%, and the rest. The 90% level is a choice made for the demo.

### 8.3 What the score does not do

The original tool went on to give a verdict on each new issue. The verdict rule is internal and is not part of this repository. The demo stops at the ranked table and the probabilities.

---

## 9. Reading the output

**In plain English.** The demo prints three things: a summary of the base book, a ranked table of options, and a summary of the matched book. The tables are also saved in `output/` and four figures in `figures/`. A median score should always be read together with its interval and the paired probabilities.

### 9.1 The ranked table

`output/ranked_options.csv` has one row per option:

| Column | Meaning |
|---|---|
| `rank` | position by median score |
| `option`, `kind` | the bond, `INDEX-SLICE` or `CASH`; secondary, new issue, index slice or cash |
| `median_score`, `score_low`, `score_high` | the change in the book's IR: median and 10th to 90th percentile over draws |
| `p_beats_cash` | share of draws with a positive score |
| `p_beats_slice` | share of draws in which the option outscores the index slice |
| `p_beats_candidate` | share of draws in which the option outscores the new issue |
| `peril`, `years`, `el_annual`, `el_horizon`, `spread`, `ask` | the bond's terms, for context |

### 9.2 Reading a row

In the demo's run (synthetic), the top two rows make the point about intervals. The first has the higher median score, 0.029, with a range of 0.013 to 0.044. The second has a median of 0.027 with a range of 0.025 to 0.029 and beats cash, the slice and the new issue in every draw. The first is the better bet on the median and the second is the surer one. A sort order alone would hide that. The second row is also a short wind bond of the kind described in 13.1, so its high rank is an artefact of the synthetic market.

![Ranked options](../figures/ranking.png)

### 9.3 The summary file

`output/summary.json` holds the numbers quoted in the README and in chapter 10.2, so that the text can be checked against the run.

---

## 10. Results

### 10.1 The original project

These results are from the original tool on market data. The code in this repository does not reproduce them.

- The rebuilt index matched the published Swiss Re Global Cat Bond Index series with a weekly correlation of 0.99 and an annualised tracking error of 0.39% over 210 weeks.
- A walk-forward test ran from October 2023 to October 2026. A book of about 48 bonds, matched to the index's peril weights and expected loss, beat the rebuilt index by 3.1% a year after bid-ask costs, with a 90% interval of 0.5% to 5.7%, and was ahead in 9 of 12 quarters.

What this does and does not show:

- Three years is short. Cat bond risk sits in rare events, and a three-year window holds few of them.
- The backtest tests the return forecast at the centre of the tool. It does not replay the tool's verdicts on individual purchases.

### 10.2 The synthetic demonstration

All numbers below are from `run_demo.py` on invented data: 120 secondary bonds, one new issue, 200 draws of 10,000 scenarios.

**The base book against the index** (median over draws, 10th to 90th percentile):

| | Median | Range |
|---|---|---|
| Expected active return | +0.38% | +0.21% to +0.54% |
| Tracking error | 1.62% | 1.53% to 1.72% |
| Information ratio | 0.24 | 0.12 to 0.33 |
| Probability of beating the index | 0.71 | 0.67 to 0.75 |
| 5th percentile | -2.13% | -2.50% to -1.94% |
| Mean of the worst 1% | -6.01% | -6.96% to -5.35% |

**The new issue.** At a ticket of 1% of NAV it ranks 68th of 123 options with a median score of 0.013 (0.006 to 0.019). It beats cash in 98.5% of draws, so buying it is better than holding the money. It beats the index slice in 39% of draws, so the run does not separate it from moving the same money towards the benchmark. Eight secondary bonds beat it in at least 90% of draws, six beat it in at most 10%, and 106 are too close to call.

**The matched book.** The linear programme of 10.3 holds 43 bonds with a largest weight of 2.5%. Its horizon EL is 1.87% against the index's 2.08%. Bought at the ask and simulated over 50 draws it has an expected active return of +0.67% (+0.55% to +0.83%), a tracking error of 1.59% (1.52% to 1.68%), an information ratio of 0.42 (0.35 to 0.51) and a probability of beating the index of 0.79 (0.77 to 0.82).

This last result checks that the pieces fit together and nothing more. The model that produces the forecast also produces the outcomes, so a book built on the forecast will look good. A real test needs a walk-forward design on market data, as in 10.1.

### 10.3 The matching problem

Let $`f_k`$ be the forecast excess return of bond $`k`$ bought at the ask (the median over draws of $`E[x_k]`$), $`e_k`$ its horizon EL, $`g(k)`$ its peril group, and $`w^B`$ the index weights. The book's weights $`w`$ solve

```math
\max_w \sum_k f_k w_k \quad \text{subject to} \quad \sum_{k:\,g(k)=g} w_k = \sum_{k:\,g(k)=g} w^B_k \ \text{ for each group } g, \qquad \sum_k e_k w_k \le \sum_k e_k w^B_k, \qquad 0 \le w_k \le \bar{w}.
```

The peril constraints add up to one, so the book is fully invested. The cap $`\bar{w}`$ sets how many bonds the book holds: a solution of a linear programme puts most bonds at either zero or the cap. The demo uses $`\bar{w} = 2.5\%`$ and solves the problem with the HiGHS solver in SciPy.

![Peril weights of the index, the base book and the matched book](../figures/matched_book.png)

The constraints remove the two easiest ways to beat a cat bond index on paper: taking more expected loss than the index, and concentrating in the peril that pays most. What is left is selection within each peril group at the index's level of risk.

---

## 11. Tests

`python -m pytest -q` runs 18 tests in under a second on small synthetic inputs. They pin down:

- **Losses.** Loss fractions stay between 0 and 1; the simulated attachment probability matches its target; EL lies between the exhaustion and attachment probabilities; a wind bond maturing before the season carries a small share of a long bond's loss; a positive EL error raises EL.
- **Pricing.** A par bond with no loss and no spread move earns exactly its spread; a total loss leaves half a coupon; a wider spread lowers the return of a long bond and leaves a bond that matures inside the year untouched.
- **Scoring.** The score computed from moments equals the change in IR computed directly from simulated returns; cash scores zero; of two assets with the same expected return, the one that hedges the book scores higher; ties count half; paired comparison removes shared noise; the ranking table orders by median and reports the right probabilities.
- **Simulation.** The same seed gives identical scores; a book equal to the index has zero active return; buying at the ask costs the weighted bid-ask.
- **Matching.** The solution meets the peril, EL and cap constraints; loosening the cap cannot lower the objective; an infeasible cap raises an error.

---

## 12. How to run it

```
pip install -r requirements.txt
python run_demo.py
python -m pytest -q
```

The run takes about 15 seconds. Settings live in `cbselect/montecarlo.py` (`Settings`): the number of draws, the seed, the ticket as a share of NAV, and the central value and standard error of each model parameter. The universe is built by `universe.make_market(n_secondary, n_scen, seed)`.

---

## 13. Limitations

### 13.1 Of the demonstration

- **It is a teaching model.** One severity driver per peril group and one event per year is far simpler than a catastrophe model's event set. There are no aggregate structures, no multiple events in a year and no loss development after an event.
- **Its market ignores the season.** Synthetic spreads are set from annual EL. A short wind bond that matures before the season is quoted at a spread that pays for a full year of risk while it carries almost none, so it ranks near the top. A real market prices the season, and the roll-down in a real spread model would too.
- **Normal factors.** Spread moves are normal draws with invented volatilities. Real spread changes are fat-tailed and come in regimes.
- **The EL error is a shift, with no mean correction.** Shifting a layer's levels up and down by the same amount does not leave the average EL unchanged, so the demo's draws have a slightly higher mean EL than its base case.
- **Self-consistency.** The matched book is tested inside the model that built it.

### 13.2 Of the method

- **The score is local.** It describes a single purchase of a fixed size by the book as it stands, and it says nothing about a sequence of purchases.
- **A weak book breaks the score.** When the book's IR is near zero or negative, adding tracking error raises the ratio, and the plain change in IR rewards risk.
- **Scores grow with the ticket.** Options must be compared at the same ticket.
- **One loss model.** Losses from a single catastrophe model share that model's errors. Perturbing EL in each draw widens the intervals and does not replace a second view.
- **Indicative prices.** Dealer indications are not trades, and the price paid can differ from the quote.

### 13.3 Of the original results

- Three years of walk-forward history is short.
- The backtest covers the return forecast and not the tool's verdicts.

---

## Glossary

| Term | Meaning |
|---|---|
| Active return | The book's return minus the index's |
| Attachment probability | Annual chance that a bond loses any principal |
| Bid, ask, mid | The price a dealer would pay, the price it would sell at, and their average |
| Collateral rate | The money-market return on the bond's collateral, earned by every bond |
| Common random numbers | Valuing alternatives on the same random draws so that shared noise cancels |
| Discount margin | The spread over the collateral rate implied by a bond's price |
| Draw | One set of sampled input parameters; the outer layer of the simulation |
| Expected loss (EL) | Average share of principal lost per year |
| Horizon EL | Average share of principal lost over the next 12 months, given maturity and season |
| Index slice | A purchase of the index's bonds at index weights |
| Information ratio (IR) | Expected active return divided by tracking error |
| Multiple | Spread divided by expected loss |
| Peril group | A class of disaster and region shared by a set of bonds |
| Roll-down | The fall in a bond's spread as its remaining risk runs off |
| Scenario | One simulated year of losses and spread moves; the inner layer of the simulation |
| Score | The change in the book's information ratio from one purchase |
| Tracking error (TE) | Standard deviation of the active return |
