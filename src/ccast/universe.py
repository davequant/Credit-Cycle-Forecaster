"""The firm universe: US non-financial companies with meaningful debt, from SEC XBRL frames.

A company enters once its total liabilities pass the threshold in any quarter since 2009. Banks,
insurers, REITs and other financials (SIC 6000-6799) are dropped, as are utilities' regulated
subsidiaries without a traded ticker. Balance sheets without current liabilities (unclassified,
as most financials report) are dropped too, because the KMV default point needs them.

Survivorship: Yahoo only serves tickers that still trade, so firms that went bankrupt or were
taken over mostly drop out of the price panel. `coverage()` measures how much of the SEC universe
we price in each quarter so the bias is visible rather than hidden.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .data import sources

log = logging.getLogger(__name__)


def balance_sheets(cfg: dict) -> pd.DataFrame:
    """Wide quarterly panel: one row per (cik, quarter) with liabilities, current liabilities, shares."""
    f = sources.sec_frames(cfg)
    f = f.sort_values("end").drop_duplicates(["cik", "quarter", "item"], keep="last")
    w = f.pivot_table(index=["cik", "quarter"], columns="item", values="val", aggfunc="last")
    ends = f[f["item"] == "liabilities_current"].set_index(["cik", "quarter"])["end"]
    w["end"] = ends.reindex(w.index)
    col = lambda c: w[c] if c in w else pd.Series(np.nan, index=w.index)  # noqa: E731
    equity = col("equity_total").fillna(col("equity_parent"))
    w["liabilities"] = col("liabilities").fillna(col("liab_and_equity") - equity)
    w["shares"] = np.nan
    for c in ("shares_dei", "shares_bs", "shares_wavg"):
        w["shares"] = w["shares"].fillna(col(c).where(col(c) > 0))
    w = w.reset_index()
    w["qend"] = pd.PeriodIndex(w["quarter"], freq="Q").to_timestamp(how="end").normalize()
    w["end"] = w["end"].fillna(w["qend"])
    return w[["cik", "quarter", "qend", "end", "liabilities", "liabilities_current", "shares"]]


def build(cfg: dict) -> pd.DataFrame:
    """Return the universe table (cik, ticker, name, sic) and cache it as data/universe.csv."""
    path = Path(cfg["paths"]["data"]) / "universe.csv"
    bs = balance_sheets(cfg)
    big = bs[(bs["liabilities"] >= cfg["sec"]["min_liabilities_usd"]) & bs["liabilities_current"].gt(0)]
    ciks = sorted(big["cik"].unique().tolist())
    log.info("SEC universe: %d companies with liabilities over the threshold", len(ciks))
    sub = sources.sec_submissions(cfg, ciks)
    sub["sic"] = pd.to_numeric(sub["sic"], errors="coerce")
    fin = sub["sic"].between(6000, 6799)
    sub = sub[~fin & sub["sic"].notna()].copy()

    def pick(row) -> str | None:
        tick, exch = row.get("tickers") or [], row.get("exchanges") or []
        for t, e in zip(tick, exch):
            if e in ("NYSE", "Nasdaq", "NYSE American", "NYSE MKT", "BATS", "CBOE") and t:
                return t.replace(".", "-").upper()
        return tick[0].replace(".", "-").upper() if tick else None

    sub["ticker"] = sub.apply(pick, axis=1)
    sub = sub.dropna(subset=["ticker"]).drop_duplicates("ticker")
    out = sub[["cik", "ticker", "name", "sic", "sic_desc"]].sort_values("ticker")
    out.to_csv(path, index=False)
    return out


def coverage(bs: pd.DataFrame, priced: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Per quarter: SEC firms over the threshold, how many we price, and their share of liabilities."""
    big = bs[(bs["liabilities"] >= threshold) & bs["liabilities_current"].gt(0)]
    g = big.groupby("qend")
    tot = g["liabilities"].sum()
    n = g["cik"].nunique()
    p = big[big["cik"].isin(priced["cik"])].groupby("qend")
    return pd.DataFrame({"sec_firms": n, "priced_firms": p["cik"].nunique(),
                         "liability_share": p["liabilities"].sum() / tot}).fillna(0)
