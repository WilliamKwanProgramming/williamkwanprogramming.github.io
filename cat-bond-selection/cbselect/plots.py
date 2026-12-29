"""Figures written by run_demo.py. All show synthetic results."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import events

NOTE = "synthetic data"


def active_return(active, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(100 * active, bins=120, color="#4c72b0")
    ax.axvline(0, color="black", lw=0.8)
    ax.axvline(100 * active.mean(), color="#c44e52", lw=1.2, label="mean")
    ax.axvline(100 * np.quantile(active, 0.05), color="#dd8452", lw=1.2, ls="--", label="5th percentile")
    ax.set_xlabel("active return over 12 months, % of NAV")
    ax.set_ylabel("scenarios")
    ax.set_title(f"Book minus index, one parameter draw ({NOTE})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def ranking(table, path, top=15):
    special = table[table["kind"] != "secondary"]
    rows = table.head(top)
    rows = pd.concat([rows, special[~special["option"].isin(rows["option"])]])
    colors = {"secondary": "#4c72b0", "new issue": "#c44e52", "index slice": "#55a868", "cash": "#8c8c8c"}
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    for yi, (_, r) in zip(y, rows.iterrows()):
        ax.plot([r.score_low, r.score_high], [yi, yi], color=colors[r.kind], lw=2)
        ax.plot(r.median_score, yi, "o", color=colors[r.kind])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.rank}. {r.option}" for r in rows.itertuples()])
    ax.set_xlabel("score: change in the book's information ratio (median, 10th to 90th percentile)")
    ax.set_title(f"Ranked options ({NOTE})")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def paired(cand, slc, path):
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(slc, cand, s=12, color="#4c72b0")
    lo, hi = min(slc.min(), cand.min()), max(slc.max(), cand.max())
    ax.plot([lo, hi], [lo, hi], color="black", lw=0.8)
    ax.set_xlabel("score of the index slice")
    ax.set_ylabel("score of the new issue")
    share = (cand > slc).mean()
    ax.set_title(f"New issue ahead in {share:.0%} of draws ({NOTE})", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def matched_book(peril_idx, index_w, base_w, lp_w, path):
    n_perils = len(events.PERILS)

    def by_peril(w):
        return np.bincount(peril_idx, weights=w, minlength=n_perils) / w.sum()

    x = np.arange(n_perils)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - 0.27, 100 * by_peril(index_w), 0.27, label="index", color="#8c8c8c")
    ax.bar(x, 100 * by_peril(base_w), 0.27, label="base book (invested part)", color="#4c72b0")
    ax.bar(x + 0.27, 100 * by_peril(lp_w), 0.27, label="matched book", color="#55a868")
    ax.set_xticks(x)
    ax.set_xticklabels(events.PERILS)
    ax.set_ylabel("weight, %")
    ax.set_title(f"Peril weights ({NOTE})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
