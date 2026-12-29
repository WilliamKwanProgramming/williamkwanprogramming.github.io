"""Two-layer Monte Carlo.

Outer layer: parameter draws. Each draw fixes the quantities that are
estimated and uncertain (expected-loss error, spread-model parameters) and
resamples the scenario years. Inner layer: within a draw, every scenario year
gives each bond a loss and a spread move, and from them a one-year return.

Every option is valued on the same random numbers within a draw, so options
can be compared draw by draw.
"""
from dataclasses import dataclass

import numpy as np

from . import events, pricing, scoring
from .universe import RF


@dataclass
class Settings:
    draws: int = 200
    base_seed: int = 2024
    ticket: float = 0.01          # purchase size as a share of NAV
    min_years: float = 0.3        # shortest maturity that can be bought
    # Expected-loss error: sd of the shift of a bond's layer, per peril group
    # and per bond, in units of the driver's standard deviation.
    el_group_sd: float = 0.06
    el_bond_sd: float = 0.15
    # Spread model: central value and standard error of each parameter.
    rolldown: tuple = (0.10, 0.04)        # fall in log spread over a full remaining life
    market_vol: tuple = (0.15, 0.03)      # sd of the market factor over a year
    group_vol: tuple = (0.08, 0.02)       # sd of each peril-group factor
    own_vol: float = 0.12                 # sd of a bond's own spread move
    shock_market: tuple = (0.25, 0.10)    # largest widening after an index loss
    shock_group: tuple = (0.15, 0.08)     # largest extra widening in the peril group hit
    shock_scale: float = 0.04             # loss at which about 63% of the widening is reached


@dataclass
class Results:
    option_names: list
    option_kinds: list
    scores: np.ndarray        # (D, K) change in information ratio
    book: dict                # metric -> (D,) array for the base book
    forecast: np.ndarray      # (D, N) expected excess return of each bond bought at the ask
    sample_active: np.ndarray # active returns of the first draw
    sample_index_loss: np.ndarray


def _positive(rng, centre_se):
    centre, se = centre_se
    return max(rng.normal(centre, se), 0.0)


def draw_inputs(rng, cfg, n_scen, n_secondary, n_perils):
    """Everything a draw needs, sampled in a fixed order."""
    return {
        "years": rng.integers(0, n_scen, n_scen),
        "el_group": cfg.el_group_sd * rng.standard_normal(n_perils),
        "el_bond": cfg.el_bond_sd * rng.standard_normal(n_secondary),
        "rolldown": rng.normal(*cfg.rolldown),
        "market_vol": _positive(rng, cfg.market_vol),
        "group_vol": _positive(rng, cfg.group_vol),
        "shock_market": _positive(rng, cfg.shock_market),
        "shock_group": _positive(rng, cfg.shock_group),
        "market": rng.standard_normal(n_scen).astype(np.float32),
        "group": rng.standard_normal((n_scen, n_perils)).astype(np.float32),
        "own": rng.standard_normal((n_scen, n_secondary), dtype=np.float32),
    }


def bond_returns(market, par, cfg):
    """(S, N) excess returns from mid, and (S,) index loss, for one draw."""
    b = market.bonds
    peril = b["peril_idx"].to_numpy()
    years = b["years"].to_numpy(dtype=np.float32)
    rows = par["years"]

    shift = (par["el_group"][peril] + par["el_bond"]).astype(np.float32)
    loss = events.loss_fraction(
        market.drivers[rows],
        b["attach"].to_numpy(dtype=np.float32),
        b["exhaust"].to_numpy(dtype=np.float32),
        mask=market.mask[rows],
        shift=shift,
    )

    # Post-event widening, driven by the scenario's own losses.
    index_loss = loss @ market.index_w.astype(np.float32)
    n_perils = len(events.PERILS)
    within_group = np.zeros((len(b), n_perils), dtype=np.float32)
    within_group[np.arange(len(b)), peril] = market.index_w
    within_group /= within_group.sum(axis=0, keepdims=True)
    group_loss = loss @ within_group
    shock = par["shock_market"] * (1.0 - np.exp(-index_loss / cfg.shock_scale))[:, None] + par[
        "shock_group"
    ] * (1.0 - np.exp(-group_loss / cfg.shock_scale))[:, peril]

    used_life = np.minimum(1.0 / years, 1.0)
    dlog = (
        -par["rolldown"] * used_life[None, :]
        + par["market_vol"] * par["market"][:, None]
        + par["group_vol"] * par["group"][:, peril]
        + cfg.own_vol * par["own"]
        + shock
    )
    spread1 = b["spread"].to_numpy(dtype=np.float32)[None, :] * np.exp(dlog)
    x = pricing.horizon_excess_return(
        b["mid"].to_numpy(dtype=np.float32)[None, :],
        b["coupon"].to_numpy(dtype=np.float32)[None, :],
        spread1,
        years[None, :],
        loss,
        RF,
    )
    return x.astype(np.float32), index_loss


def run_simulation(market, cfg=None, book_w=None, book_at_ask=False):
    """Run the two-layer simulation and score every option.

    book_w defaults to the market's base book. With book_at_ask the book is
    treated as bought today at the ask, which charges it half the bid-ask on
    every position.
    """
    cfg = cfg or Settings()
    b = market.bonds
    n = len(b)
    n_scen = market.drivers.shape[0]
    book_w = market.book_w if book_w is None else np.asarray(book_w, dtype=float)
    cost = (b["mid"] / b["ask"]).to_numpy(dtype=np.float32)

    cand = market.candidate
    eligible = np.flatnonzero((b["years"].to_numpy() >= cfg.min_years))
    names = list(b["name"].iloc[eligible]) + ["INDEX-SLICE", "CASH"]
    kinds = ["new issue" if i == cand else "secondary" for i in eligible] + ["index slice", "cash"]

    k = len(names)
    scores = np.empty((cfg.draws, k))
    forecast = np.empty((cfg.draws, n))
    book = {m: np.empty(cfg.draws) for m in ("mean", "te", "ir", "p_beat", "q05", "tail_1pct")}
    sample_active = sample_index_loss = None
    index_w = market.index_w.astype(np.float32)

    streams = np.random.SeedSequence(cfg.base_seed).spawn(cfg.draws)
    for d, stream in enumerate(streams):
        rng = np.random.Generator(np.random.PCG64(stream))
        par = draw_inputs(rng, cfg, n_scen, n, len(events.PERILS))
        x_mid, index_loss = bond_returns(market, par, cfg)
        x_buy = (1.0 + x_mid) * cost[None, :] - 1.0

        r_book = (x_buy if book_at_ask else x_mid) @ book_w.astype(np.float32)
        active = (r_book - x_mid @ index_w).astype(float)

        opt = np.empty((n_scen, k), dtype=np.float32)
        opt[:, : eligible.size] = x_buy[:, eligible]
        opt[:, -2] = x_buy @ index_w
        opt[:, -1] = 0.0

        mean_a, var_a = active.mean(), active.var()
        mean_x = opt.mean(axis=0, dtype=float)
        var_x = opt.var(axis=0, dtype=float)
        cov_ax = (opt.T @ (active - mean_a).astype(np.float32)).astype(float) / n_scen
        scores[d] = scoring.delta_ir(mean_a, var_a, mean_x, var_x, cov_ax, cfg.ticket)
        forecast[d] = x_buy.mean(axis=0, dtype=float)

        for key, val in scoring.active_metrics(active).items():
            book[key][d] = val
        if d == 0:
            sample_active, sample_index_loss = active, index_loss.astype(float)

    return Results(names, kinds, scores, book, forecast, sample_active, sample_index_loss)
