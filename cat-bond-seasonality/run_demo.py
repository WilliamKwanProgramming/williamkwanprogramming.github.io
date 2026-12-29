"""Run the synthetic demo end to end and write figures/ and results/summary.json."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd

from seasonrv import evaluate, exposure, hazard, margin, peers, synthetic

SEED = 20240917
SPLIT = pd.Timestamp("2024-01-01")
LEVEL = 0.90
MIN_SEASONS = 0.2
HERE = Path(__file__).parent
FIG = HERE / "figures"
RES = HERE / "results"


def load_events(rng):
    """Use data/hurdat2.txt when present, otherwise simulate landfall dates."""
    path = HERE / "data" / "hurdat2.txt"
    if path.exists():
        return hazard.read_hurdat2_landfalls(path), "HURDAT2 (approximate US box)"
    return synthetic.simulate_landfalls(rng), "synthetic"


def prepare_valuations(quotes, curve):
    """Add discount margin, covered seasons and remaining EL to the quote table."""
    p = quotes.copy()
    p["tau"] = (p["maturity"] - p["date"]).dt.days / 365.0
    p["margin_bp"] = [
        margin.margin_from_price(px, c, d, m)
        for px, c, d, m in zip(p["clean_price"], p["coupon_spread_bp"], p["date"], p["maturity"])
    ]
    p["seasons"] = exposure.covered_seasons(p["date"], p["cover_start"], p["maturity"], curve)
    p["el_remaining_bp"] = exposure.remaining_el(p["el_annual_bp"], p["seasons"], p["tau"])
    keep = (p["seasons"] >= MIN_SEASONS) & np.isfinite(p["margin_bp"]) & (p["margin_bp"] > 0)
    return p[keep].reset_index(drop=True)


def score_variants(panel, rng):
    """Value every bond with remaining EL and with annual EL, then compare the two."""
    p = panel.copy()
    p["adj"], p["b_adj"] = peers.value_panel(p, "el_remaining_bp")
    p["base"], p["b_base"] = peers.value_panel(p, "el_annual_bp")
    p = p.dropna(subset=["adj", "base"]).reset_index(drop=True)
    p["gain_bp"] = evaluate.abs_error_gain(p["margin_bp"], p["base"], p["adj"])

    pre, post = p[p["date"] < SPLIT], p[p["date"] >= SPLIT].copy()
    b_adj = float(pre.groupby("date")["b_adj"].median().median())
    b_base = float(pre.groupby("date")["b_base"].median().median())
    post["adj_fwd"], _ = peers.value_panel(post, "el_remaining_bp", exponent=b_adj)
    post["base_fwd"], _ = peers.value_panel(post, "el_annual_bp", exponent=b_base)
    post = post.dropna(subset=["adj_fwd", "base_fwd"])
    post["gain_fwd_bp"] = evaluate.abs_error_gain(post["margin_bp"], post["base_fwd"], post["adj_fwd"])

    held = evaluate.grouped_bootstrap_mean(p["gain_bp"], p["deal"], rng)
    fwd = evaluate.grouped_bootstrap_mean(post["gain_fwd_bp"], post["deal"], rng)

    ranges = {}
    for name, col, fcol in [("adjusted", "adj", "adj_fwd"), ("baseline", "base", "base_fwd")]:
        cal = np.abs(np.log(pre["margin_bp"] / pre[col]))
        test = np.abs(np.log(post["margin_bp"] / post[fcol]))
        q = evaluate.conformal_halfwidth(cal, LEVEL)
        ranges[name] = {
            "halfwidth_log": q,
            "coverage": evaluate.coverage(test, q),
            "n_calibration": int(len(cal)),
            "n_test": int(len(test)),
        }

    def mae(a, b):
        return float(np.mean(np.abs(a - b)))

    return {
        "panel": p, "post": post, "held": held, "fwd": fwd, "ranges": ranges,
        "b_adj": b_adj, "b_base": b_base,
        "mae": {
            "held_adjusted": mae(p["margin_bp"], p["adj"]),
            "held_baseline": mae(p["margin_bp"], p["base"]),
            "fwd_adjusted": mae(post["margin_bp"], post["adj_fwd"]),
            "fwd_baseline": mae(post["margin_bp"], post["base_fwd"]),
        },
    }


def run_scenario(seasonal_weight, curve, bonds, seed):
    rng = np.random.default_rng(seed)
    quotes = synthetic.make_quotes(rng, bonds, seasonal_weight=seasonal_weight)
    panel = prepare_valuations(quotes, curve)
    return score_variants(panel, rng)


def boot_summary(b):
    return {k: b[k] for k in ("mean", "lo", "hi", "n_rows", "n_clusters")}


def fig_hazard(counts, curve, source):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    u = (np.arange(curve.n_bins) + 0.5) / curve.n_bins * 365
    raw = counts / counts.sum() * curve.n_bins
    ax.bar(u, raw, width=1.0, color="0.75", label="event counts per day, rescaled")
    ax.plot(u, curve.relative_hazard, color="C0", lw=2, label=f"harmonic Poisson fit, K={curve.K}")
    if source == "synthetic":
        ax.plot(u, synthetic.true_density() * curve.n_bins, color="k", lw=1, ls="--",
                label="density used to simulate")
    ax.set_xlabel("day of year")
    ax.set_ylabel("hazard relative to a uniform year")
    ax.set_title(f"Seasonal hazard curve ({source} landfall dates)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "hazard_curve.png", dpi=150)
    plt.close(fig)


def fig_remaining_el(curve):
    start, end, el = pd.Timestamp("2022-03-15"), pd.Timestamp("2025-03-15"), 150.0
    days = pd.date_range(start, end - pd.Timedelta(days=120), freq="W")
    seasons = exposure.covered_seasons(days, [start] * len(days), [end] * len(days), curve)
    tau = (end - days).days / 365.0
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    axes[0].plot(days, seasons, label="covered seasons left")
    axes[0].plot(days, tau, ls="--", color="0.4", label="years to maturity")
    axes[0].set_title("Seasons left against time left")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].plot(days, exposure.remaining_el(el, seasons, tau), label="remaining EL")
    axes[1].axhline(el, ls="--", color="0.4", label="annual EL")
    axes[1].set_ylabel("bp per year")
    axes[1].set_title("Invented bond, annual EL 150bp, matures 15 Mar 2025")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=30)
    fig.tight_layout()
    fig.savefig(FIG / "remaining_el.png", dpi=150)
    plt.close(fig)


def fig_margin():
    asof = pd.Timestamp("2024-01-15")
    prices = np.linspace(93, 104, 45)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for years in (1, 2, 3):
        mat = asof + pd.DateOffset(years=years)
        ax.plot(prices, [margin.margin_from_price(p, 650, asof, mat) for p in prices],
                label=f"{years} year{'s' if years > 1 else ''} to maturity")
    ax.axvline(100, color="0.6", lw=0.8)
    ax.set_xlabel("clean price")
    ax.set_ylabel("discount margin (bp)")
    ax.set_title("Invented 650bp-coupon bonds")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "price_to_margin.png", dpi=150)
    plt.close(fig)


def fig_loglog(panel):
    date = panel[panel["date"] < SPLIT]["date"].max()
    xs = panel[panel["date"] == date]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for ax, col, title in [(axes[0], "el_annual_bp", "annual EL"),
                           (axes[1], "el_remaining_bp", "remaining EL")]:
        b = peers.loglog_exponent(xs[col], xs["margin_bp"])
        sc = ax.scatter(xs[col], xs["margin_bp"], c=xs["seasons"], cmap="viridis", s=18)
        grid = np.geomspace(xs[col].min(), xs[col].max(), 50)
        mid = np.median(np.log(xs["margin_bp"]) - b * np.log(xs[col]))
        ax.plot(grid, np.exp(mid) * grid ** b, color="k", lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(f"{title} (bp)")
        ax.set_title(f"{title}: Theil-Sen exponent {b:.2f}")
    axes[0].set_ylabel("discount margin (bp)")
    fig.colorbar(sc, ax=axes, label="covered seasons left")
    fig.suptitle(f"Synthetic cross-section on {date:%Y-%m-%d}", y=1.02, fontsize=10)
    fig.savefig(FIG / "loglog_relation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_range(res):
    p, post = res["panel"], res["post"]
    q = res["ranges"]["adjusted"]["halfwidth_log"]
    pre = p[p["date"] < SPLIT]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.scatter(pre["date"], np.log(pre["margin_bp"] / pre["adj"]), s=4, color="0.6",
               label="calibration errors")
    ax.scatter(post["date"], np.log(post["margin_bp"] / post["adj_fwd"]), s=4, color="C0",
               label="test errors")
    ax.hlines([-q, q], SPLIT, post["date"].max(), color="C3",
              label=f"{LEVEL:.0%} conformal range")
    ax.axvline(SPLIT, color="k", lw=0.8)
    ax.set_ylabel("ln(quoted margin / peer-implied)")
    cov = res["ranges"]["adjusted"]["coverage"]
    ax.set_title(f"Synthetic data: measured coverage after the split {cov:.1%}")
    ax.legend(frameon=False, fontsize=8, loc="lower left", ncol=3)
    fig.tight_layout()
    fig.savefig(FIG / "conformal_coverage.png", dpi=150)
    plt.close(fig)


def fig_bootstrap(main, null):
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6), sharex="row")
    rows = [(main, "market prices the season (w = 0.7)"),
            (null, "market ignores the season (w = 0)")]
    for r, (res, label) in enumerate(rows):
        for c, (key, name) in enumerate([("held", "held-out deals"), ("fwd", "forward period")]):
            b = res[key]
            ax = axes[r, c]
            ax.hist(b["draws"], bins=40, color="0.7")
            ax.axvline(0, color="C3")
            ax.axvline(b["lo"], color="k", ls="--", lw=0.8)
            ax.axvline(b["hi"], color="k", ls="--", lw=0.8)
            ax.set_title(f"{name}; {label}", fontsize=9)
            ax.set_xlabel("mean gain of remaining-EL variant (bp)")
    fig.suptitle("Deal-clustered bootstrap, synthetic data", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "bootstrap_gain.png", dpi=150)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    events, source = load_events(rng)
    counts = hazard.bin_counts(events)
    curve = hazard.fit_hazard(counts)
    bonds = synthetic.make_bonds(rng)

    main_res = run_scenario(0.7, curve, bonds, SEED + 1)
    null_res = run_scenario(0.0, curve, bonds, SEED + 1)

    fig_hazard(counts, curve, source)
    fig_remaining_el(curve)
    fig_margin()
    fig_loglog(main_res["panel"])
    fig_range(main_res)
    fig_bootstrap(main_res, null_res)

    summary = {
        "label": "All figures below come from synthetic data generated in this repository.",
        "event_source": source,
        "n_events": int(len(events)),
        "hazard": {
            "K": curve.K,
            "aic_by_K": {str(k): round(v, 2) for k, v in curve.aic_by_K.items()},
            "pearson_dispersion": round(curve.dispersion, 3),
            "share_jun_to_nov": round(float(curve.cumulative(334 / 365) - curve.cumulative(151 / 365)), 4),
        },
        "universe": {
            "n_deals": int(bonds["deal"].nunique()),
            "n_bonds": int(len(bonds)),
            "n_valuations": int(len(main_res["panel"])),
        },
    }
    if source == "synthetic":
        err = np.abs(curve.density - synthetic.true_density()).sum()
        summary["hazard"]["l1_distance_to_true_density"] = round(float(err), 4)
    for name, res in [("seasonal_market_w0.7", main_res), ("flat_market_w0.0", null_res)]:
        summary[name] = {
            "exponent_remaining_el": round(res["b_adj"], 3),
            "exponent_annual_el": round(res["b_base"], 3),
            "mae_bp": {k: round(v, 1) for k, v in res["mae"].items()},
            "gain_held_out_deals_bp": {k: round(v, 2) for k, v in boot_summary(res["held"]).items()},
            "gain_forward_bp": {k: round(v, 2) for k, v in boot_summary(res["fwd"]).items()},
            "range": {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in res["ranges"].items()},
        }
    (RES / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
