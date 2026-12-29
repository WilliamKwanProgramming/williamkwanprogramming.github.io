"""Run the synthetic demonstration end to end.

Writes tables to output/ and figures to figures/. Every number it prints
comes from invented bonds and an invented index.
"""
import json
import time
from pathlib import Path

import numpy as np

from cbselect import matching, montecarlo, plots, scoring, universe

HERE = Path(__file__).parent
OUT = HERE / "output"
FIG = HERE / "figures"
MAX_WEIGHT = 0.025


def interval(values):
    lo, mid, hi = np.quantile(values, [0.10, 0.50, 0.90])
    return {"median": float(mid), "p10": float(lo), "p90": float(hi)}


def show(label, stats, pct=True, signed=False):
    k = 100.0 if pct else 1.0
    unit = "%" if pct else ""
    f = "+.2f" if signed else ".2f"
    print(f"  {label:<26}{k * stats['median']:{f}}{unit}  ({k * stats['p10']:{f}}{unit} to {k * stats['p90']:{f}}{unit})")


def main():
    start = time.time()
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    market = universe.make_market()
    cfg = montecarlo.Settings()
    bonds = market.bonds
    n_scen = market.drivers.shape[0]
    print("SYNTHETIC DEMONSTRATION: invented bonds, invented index")
    print(f"{len(bonds) - 1} secondary bonds and 1 new issue, {cfg.draws} parameter draws x {n_scen} scenarios")

    res = montecarlo.run_simulation(market, cfg)
    book = {m: interval(v) for m, v in res.book.items()}
    print("\nBase book against the index, median over draws (10th to 90th percentile):")
    show("expected active return", book["mean"], signed=True)
    show("tracking error", book["te"])
    show("information ratio", book["ir"], pct=False)
    show("P(beat the index)", book["p_beat"], pct=False)
    show("5th percentile", book["q05"], signed=True)
    show("mean of worst 1%", book["tail_1pct"], signed=True)

    table = scoring.rank_options(res.scores, res.option_names, res.option_kinds)
    info = bonds.set_index("name")[["peril", "years", "el_annual", "el_horizon", "spread", "ask"]]
    table = table.join(info, on="option")
    table.to_csv(OUT / "ranked_options.csv", index=False, float_format="%.5f")
    bonds.drop(columns=["peril_idx", "attach", "exhaust"]).to_csv(
        OUT / "universe.csv", index=False, float_format="%.5f"
    )

    cols = ["rank", "option", "kind", "median_score", "score_low", "score_high",
            "p_beats_cash", "p_beats_slice", "p_beats_candidate"]
    print(f"\nTop 10 of {len(table)} options at a ticket of {cfg.ticket:.0%} of NAV:")
    print(table[cols].head(10).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nThe new issue, the index slice and cash:")
    print(table.loc[table["kind"] != "secondary", cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    secondary = table[table["kind"] == "secondary"]
    clearly_better = int((secondary["p_beats_candidate"] >= 0.9).sum())
    clearly_worse = int((secondary["p_beats_candidate"] <= 0.1).sum())
    print(f"\nSecondary bonds that beat the new issue in at least 90% of draws: {clearly_better}")
    print(f"Secondary bonds that beat it in at most 10% of draws: {clearly_worse}")
    print(f"Secondary bonds in between, too close to call: {len(secondary) - clearly_better - clearly_worse}")

    # A book matched to the index on peril weights and expected loss.
    forecast = np.median(res.forecast, axis=0)
    peril = bonds["peril_idx"].to_numpy()
    el = bonds["el_horizon"].to_numpy()
    lp_w = matching.match_book(forecast, peril, el, market.index_w, MAX_WEIGHT)
    lp_cfg = montecarlo.Settings(draws=50)
    lp = montecarlo.run_simulation(market, lp_cfg, book_w=lp_w, book_at_ask=True)
    lp_book = {m: interval(v) for m, v in lp.book.items()}
    held = int((lp_w > 1e-6).sum())
    print(f"\nMatched book from the linear programme: {held} bonds, largest weight {lp_w.max():.2%}")
    print(f"  expected loss over the horizon: book {el @ lp_w:.3%}, index {el @ market.index_w:.3%}")
    print(f"  bought at the ask, {lp_cfg.draws} draws:")
    show("expected active return", lp_book["mean"], signed=True)
    show("tracking error", lp_book["te"])
    show("information ratio", lp_book["ir"], pct=False)
    show("P(beat the index)", lp_book["p_beat"], pct=False)

    names = res.option_names
    plots.active_return(res.sample_active, FIG / "active_return.png")
    plots.ranking(table, FIG / "ranking.png")
    plots.paired(
        res.scores[:, names.index("NEW-ISSUE")],
        res.scores[:, names.index("INDEX-SLICE")],
        FIG / "paired_draws.png",
    )
    plots.matched_book(peril, market.index_w, market.book_w, lp_w, FIG / "matched_book.png")

    cand = table[table["option"] == "NEW-ISSUE"].iloc[0]
    summary = {
        "label": "synthetic demonstration, invented bonds and index",
        "n_secondary": len(bonds) - 1,
        "draws": cfg.draws,
        "scenario_count": n_scen,
        "ticket_share_of_nav": cfg.ticket,
        "base_book": book,
        "new_issue": {
            "rank": int(cand["rank"]),
            "option_count": len(table),
            "score": {"median": cand.median_score, "p10": cand.score_low, "p90": cand.score_high},
            "p_beats_cash": cand.p_beats_cash,
            "p_beats_slice": cand.p_beats_slice,
            "secondaries_clearly_better": clearly_better,
            "secondaries_clearly_worse": clearly_worse,
        },
        "matched_book": {
            "bonds_held": held,
            "max_weight": float(lp_w.max()),
            "lp_expected_loss": float(el @ lp_w),
            "index_expected_loss": float(el @ market.index_w),
            "draws": lp_cfg.draws,
            **lp_book,
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDone in {time.time() - start:.0f}s. Tables in output/, figures in figures/.")


if __name__ == "__main__":
    main()
