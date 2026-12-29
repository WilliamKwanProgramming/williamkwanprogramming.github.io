# Cat bond selection against a cat bond index

A cat bond book that is measured against a market index faces a narrower question than "is this bond cheap?". What matters for such a book is how a purchase changes its chances against the index: does it raise the expected lead, how much tracking risk does it bring, and would another bond, the index itself or plain cash be a better home for the money?

This repository describes a tool I built for that question while working on the insurance-linked securities desk at HOOPP, and contains a small demonstration of the method on synthetic data.

**What is and is not here.** The original tool was built at HOOPP. Its code and data are internal and are not in this repository. The code here is a separate implementation written for this repository. It runs on invented bonds and an invented index, and every number it prints is synthetic. The results of the original project are quoted only in the section "Results of the original project" below.

## The method in brief

1. **One yardstick.** For a book with 12-month return $`r_P`$ and an index with return $`r_B`$, the active return is $`A = r_P - r_B`$. Its mean is the expected active return, its standard deviation is the tracking error $`\mathrm{TE}`$, and their ratio is the information ratio $`\mathrm{IR} = E[A]/\mathrm{TE}`$.
2. **One score per option.** Moving a share $`\delta`$ of the book from cash into an option with excess return $`x`$ changes the active return to $`A + \delta x`$. The score is the change in the information ratio,
   ```math
   \Delta\mathrm{IR} = \frac{E[A] + \delta E[x]}{\sqrt{\mathrm{Var}(A) + 2\delta\,\mathrm{Cov}(A,x) + \delta^2\mathrm{Var}(x)}} - \frac{E[A]}{\sqrt{\mathrm{Var}(A)}}.
   ```
   Cash scores exactly zero. A new issue, every eligible secondary bond and a slice of the index are scored the same way at the same ticket.
3. **Two layers of simulation.** The inner layer is a set of catastrophe scenarios, each one simulated year of losses with its own spread moves. The outer layer is a set of parameter draws, each a different guess at inputs that are estimated and uncertain. The original tool modelled spreads with roll-down, spread-factor and post-event shock models. The demo has a simple version of each, and its parameter draws cover each bond's expected loss and the spread-model parameters.
4. **Probabilities in place of a sort order.** Every option is valued on the same random numbers within a draw. Counting the draws in which one option outscores another turns each pairwise comparison into a probability, and many pairs turn out too close to call.
5. **A risk-matched book.** A linear programme picks the weights with the highest forecast return. Its constraints fix every peril group's weight to the index's and stop the book's expected loss from exceeding the index's.

[docs/guide.md](docs/guide.md) walks through each step with the mathematics.

## Results of the original project

These are the results of the original tool on market data. They are not reproduced by the code in this repository.

- The tool ranks each new issue against the eligible secondary bonds, a slice of the index and cash by the change in the book's information ratio against the Swiss Re Global Cat Bond Index over 12 months.
- The index was rebuilt from weekly pricing sheets. Against the published series over 210 weeks, the rebuilt index had a weekly correlation of 0.99 and an annualised tracking error of 0.39%.
- Each run used 200 parameter draws of 10,000 catastrophe scenarios, with spread roll-down, spread-factor and post-event shock models.
- In a walk-forward test from October 2023 to October 2026, a book of about 48 bonds matched to the index's peril weights and expected loss beat the rebuilt index by 3.1% a year after bid-ask costs. The 90% interval was 0.5% to 5.7%, and the book was ahead in 9 of 12 quarters.

Two caveats belong next to that last number. Three years is a short history for an asset class whose risk sits in rare events. And the backtest tests the return forecast at the centre of the tool; it does not replay the tool's buy and pass verdicts.

## The synthetic demonstration

`run_demo.py` builds 120 invented secondary bonds and one invented new issue across five peril groups, an index weighted by market value, and a book of 40 bonds plus cash. It then runs 200 parameter draws of 10,000 scenarios, scores every option, and solves the matching problem. It takes about 15 seconds.

Output of the run in this repository (all synthetic, seeds fixed):

| Base book against the synthetic index | Median over draws | 10th to 90th percentile |
|---|---|---|
| Expected active return | +0.38% | +0.21% to +0.54% |
| Tracking error | 1.62% | 1.53% to 1.72% |
| Information ratio | 0.24 | 0.12 to 0.33 |
| Probability of beating the index | 0.71 | 0.67 to 0.75 |
| 5th percentile of active return | -2.13% | -2.50% to -1.94% |
| Mean of the worst 1% | -6.01% | -6.96% to -5.35% |

The synthetic new issue ranks 68th of 123 options at a ticket of 1% of NAV. It beats cash in 98.5% of draws and the index slice in 39% of draws, so the run cannot say with confidence which of those two is better. Eight secondary bonds beat it in at least 90% of draws, six beat it in at most 10%, and the other 106 cannot be separated from it at that level.

![Ranked options](figures/ranking.png)

The matched book from the linear programme holds 43 bonds with a cap of 2.5% each, the index's peril weights, and an expected loss of 1.87% against the index's 2.08%. Bought at the ask and simulated over 50 draws, it has an expected active return of +0.67% (+0.55% to +0.83%) and a tracking error of 1.59%. This checks the mechanics only: the same synthetic model produces the forecast and the outcome, so the book is bound to look good.

Other figures from the run: [active return distribution](figures/active_return.png), [paired draws](figures/paired_draws.png), [peril weights of the matched book](figures/matched_book.png).

## Running it

```
pip install -r requirements.txt
python run_demo.py
python -m pytest -q
```

Tables are written to `output/` and figures to `figures/`.

```
cbselect/
  events.py      catastrophe scenarios and layer losses
  pricing.py     price and one-year return of a floating-rate cat bond
  universe.py    the invented bonds, index and book
  montecarlo.py    the two-layer Monte Carlo
  scoring.py     active-return metrics, the score, paired probabilities
  matching.py    the linear programme
  plots.py       figures
run_demo.py
tests/
docs/guide.md
```

## Limitations

- The demonstration is a teaching model. Its catastrophe scenarios are a one-factor copula per peril group, its spread model is a few normal factors with invented parameters, and its prices come from a par-floater approximation. None of it is calibrated to a market.
- The synthetic market quotes spreads on annual expected loss and ignores the season. A short wind bond that matures before the season is then quoted at a spread that pays for a full year of risk while it carries almost none, so it looks like free return in the demo. Real markets price the season, and the demo's ranking of such bonds should be read as an artefact.
- A score belongs to a single purchase of a given size made by a given book. Scores of several purchases cannot be summed, and a bond that improves one book may worsen a different one.
- The change in information ratio is a poor guide for a book whose information ratio is near zero or negative, because adding tracking error then raises the ratio.
- For the original project: the walk-forward history is three years, and the backtest covers the return forecast only.

## References

- Swiss Re Capital Markets, *Swiss Re Cat Bond Indices Methodology* (2014).
- Grinold, R. and Kahn, R., *Active Portfolio Management*, 2nd edition, McGraw-Hill (2000).
- Glasserman, P., *Monte Carlo Methods in Financial Engineering*, Springer (2004).
- Lane, M., "Pricing risk transfer transactions", *ASTIN Bulletin* 30(2), 2000.
- Galeotti, M., Gürtler, M. and Winkelvos, C., "Accuracy of premium calculation models for CAT bonds: an empirical analysis", *Journal of Risk and Insurance* 80(2), 2013.
- Braun, A., "Pricing in the primary market for cat bonds: new empirical evidence", *Journal of Risk and Insurance* 83(4), 2016.
- Gürtler, M., Hibbeln, M. and Winkelvos, C., "The impact of the financial crisis and natural catastrophes on CAT bonds", *Journal of Risk and Insurance* 83(3), 2016.
- Herrmann, M. and Hibbeln, M., "Seasonality in catastrophe bonds and market-implied catastrophe arrival frequencies", *Journal of Risk and Insurance* 88(3), 2021.
