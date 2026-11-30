"""Firm-level distance to default every month-end since 2009, and the market-wide gauge built from it.

Point in time: the default point at date t comes from the latest quarter whose period ended at least
`filing_lag_days` before t. Market capitalisation = split-adjusted close x shares from that filing,
with the shares restated onto today's split basis, so the two always use the same units.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import merton
from .data import sources

log = logging.getLogger(__name__)


def default_point(bs: pd.DataFrame) -> pd.DataFrame:
    """KMV default point: current liabilities plus half of long-term liabilities."""
    out = bs.copy()
    lt = (out["liabilities"] - out["liabilities_current"]).clip(lower=0)
    out["F"] = out["liabilities_current"] + 0.5 * lt.fillna(0)
    return out


def split_factor_after(splits: pd.Series, dates: pd.Series) -> np.ndarray:
    """Product of split ratios strictly after each date (to restate old share counts to today's basis)."""
    s = splits[splits > 0]
    if s.empty:
        return np.ones(len(dates))
    cum = np.cumprod(s.values[::-1])[::-1]          # product from each split to the last one
    pos = np.searchsorted(s.index.values, pd.to_datetime(dates).values, side="right")
    return np.where(pos < len(s), cum[np.minimum(pos, len(s) - 1)], 1.0)


def firm_daily(px: pd.DataFrame, sheets: pd.DataFrame, lag_days: int) -> pd.DataFrame:
    """Daily E (market cap, $) and F (default point, $) for one firm, point in time."""
    sh = sheets.dropna(subset=["F"]).sort_values("end").copy()
    if sh.empty or px.empty:
        return pd.DataFrame()
    sh["avail"] = sh["end"] + pd.Timedelta(days=lag_days)
    sh["shares_today"] = sh["shares"] * split_factor_after(px["split"], sh["end"])
    # share counts tagged in the wrong unit or for one share class only: drop values far off the
    # firm's own median, and never carry a share count forward for more than a year
    med = sh["shares_today"].median()
    sh.loc[~(sh["shares_today"] / med).between(0.2, 5), "shares_today"] = np.nan
    sh = sh.drop_duplicates("avail", keep="last").set_index("avail").sort_index()
    sh["shares_today"] = sh["shares_today"].ffill(limit=4)
    idx = px.index
    F = sh["F"].reindex(sh.index.union(idx)).ffill().reindex(idx)
    shares = sh["shares_today"].reindex(sh.index.union(idx)).ffill().reindex(idx)
    # stale balance sheets (no filing for over 15 months) are dropped rather than carried forward
    last = pd.Series(sh.index, index=sh.index).reindex(sh.index.union(idx)).ffill().reindex(idx)
    stale = (idx.to_series() - last).dt.days > 455
    E = px["close"] * shares
    out = pd.DataFrame({"E": E, "F": F, "ret": np.log(px["adj_close"]).diff()})
    out.loc[stale.values, ["E", "F"]] = np.nan
    out.loc[~out["E"].between(1e6, 5e12), "E"] = np.nan     # implausible market caps are data errors
    return out


def month_ends(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(idx, index=idx)
    return pd.DatetimeIndex(s.groupby(idx.to_period("M")).max().values)


def firm_monthly(daily: pd.DataFrame, rf_daily: pd.Series, cfg: dict) -> pd.DataFrame:
    """Month-end naive and KMV distance to default from trailing one-year daily windows."""
    m = cfg["merton"]
    W, T = int(m["vol_window_days"]), float(m["horizon_years"])
    d = daily.dropna(subset=["E", "F"])
    d = d[(d["E"] > 0) & (d["F"] > 0)]
    if len(d) < m["min_price_days"]:
        return pd.DataFrame()
    E, F, ret = d["E"].values, d["F"].values, d["ret"].values
    r = rf_daily.reindex(d.index).ffill().fillna(0.02).values
    ends = month_ends(d.index)
    pos = d.index.get_indexer(ends)
    pos = pos[pos >= m["min_price_days"] - 1]
    if len(pos) == 0:
        return pd.DataFrame()
    win = np.full((len(pos), W), np.nan)
    winF, winR, winRet = win.copy(), win.copy(), win.copy()
    for k, p in enumerate(pos):
        a = max(0, p - W + 1)
        n = p - a + 1
        win[k, -n:], winF[k, -n:], winR[k, -n:], winRet[k, -n:] = E[a:p + 1], F[a:p + 1], r[a:p + 1], ret[a:p + 1]
    sig_e = np.nanstd(winRet, axis=1) * np.sqrt(252)
    mu = np.nansum(winRet, axis=1) * 252 / np.sum(np.isfinite(winRet), axis=1)
    Ee, Fe = E[pos], F[pos]
    dd_n, sv_n = merton.naive_dd(Ee, Fe, sig_e, mu, T, m["debt_vol_floor"], m["debt_vol_slope"])
    dd_k, sv_k, V = merton.kmv_windows(win, winF, winR, T, int(m["kmv_iterations"]))
    return pd.DataFrame({"E": Ee, "F": Fe, "sigma_e": sig_e, "mu": mu, "dd_naive": dd_n, "sv_naive": sv_n,
                         "dd_kmv": dd_k, "sv_kmv": sv_k, "lev": Fe / (Ee + Fe)},
                        index=pd.DatetimeIndex(d.index[pos]).to_period("M").to_timestamp("M"))


def build_panel(cfg: dict, universe: pd.DataFrame, sheets: pd.DataFrame, rf_daily: pd.Series,
                workers: int = 4) -> pd.DataFrame:
    """Download prices for the universe and return the long monthly panel (cached as data/firm_panel.csv.gz)."""
    from concurrent.futures import ProcessPoolExecutor

    tickers = universe["ticker"].tolist()
    prices = sources.yahoo(tickers, cfg["paths"]["data"], start="2008-01-01", refresh_days=None)
    sh = default_point(sheets)
    by_cik = {c: g for c, g in sh.groupby("cik")}
    jobs = [(row.ticker, row.cik, prices[row.ticker], by_cik.get(row.cik))
            for row in universe.itertuples() if row.ticker in prices and row.cik in by_cik]
    log.info("Distance to default for %d priced firms", len(jobs))
    lag = int(cfg["sec"]["filing_lag_days"])
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(_one, jobs, [lag] * len(jobs), [rf_daily] * len(jobs), [cfg] * len(jobs),
                            chunksize=8))
    panel = pd.concat([p for p in parts if p is not None and not p.empty])
    panel.index.name = "month"
    panel = panel.reset_index()
    panel.to_csv(Path(cfg["paths"]["data"]) / "firm_panel.csv.gz", index=False, float_format="%.6g")
    return panel


def _one(job, lag, rf_daily, cfg):
    ticker, cik, px, sheets = job
    try:
        daily = firm_daily(px, sheets, lag)
        if daily.empty:
            return None
        m = firm_monthly(daily, rf_daily, cfg)
        if m.empty:
            return None
        m["ticker"], m["cik"] = ticker, cik
        # forward 12-month equity outcome, for validation only (never used as a signal)
        adj = px["adj_close"].resample("ME").last()
        fwd_min = adj[::-1].rolling(12, min_periods=1).min()[::-1].shift(-1)
        m["fwd_min_ret_12m"] = (fwd_min / adj - 1).reindex(m.index).values
        return m
    except Exception as e:  # one bad firm must not stop the panel
        log.debug("%s failed: %s", ticker, e)
        return None


def load_panel(cfg: dict) -> pd.DataFrame:
    p = Path(cfg["paths"]["data"]) / "firm_panel.csv.gz"
    df = pd.read_csv(p, parse_dates=["month"])
    return df


def gauge(panel: pd.DataFrame, distress_dd: float = 2.0, min_firms: int = 200) -> pd.DataFrame:
    """Market-wide credit gauge from the firm panel, one row per month."""
    p = panel.replace([np.inf, -np.inf], np.nan).dropna(subset=["dd_naive", "dd_kmv"])
    g = p.groupby("month")
    pd_k = merton.pd_from_dd(p["dd_kmv"])
    p = p.assign(pd_kmv=pd_k, wF=p["F"])
    out = pd.DataFrame({
        "n_firms": g.size(),
        "dd_median": g["dd_kmv"].median(),
        "dd_naive_median": g["dd_naive"].median(),
        "dd_p10": g["dd_kmv"].quantile(0.10),
        "breadth": g["dd_kmv"].apply(lambda x: float((x < distress_dd).mean())),
        "edf_debt_weighted": p.groupby("month").apply(lambda x: np.average(x["pd_kmv"], weights=x["wF"]),
                                                       include_groups=False),
        "lev_median": g["lev"].median(),
        "sv_median": g["sv_kmv"].median(),
    })
    # same-firm 3-month change: the median of each firm's own change, so firms entering the panel
    # (XBRL phased in smaller filers until 2011) cannot move it
    q = p[["month", "ticker", "dd_kmv"]].sort_values("month")
    q["chg3"] = q.groupby("ticker")["dd_kmv"].diff(3)
    gap = q.groupby("ticker")["month"].diff(3).dt.days
    q.loc[gap > 100, "chg3"] = np.nan
    out["dd_chg3_matched"] = q.groupby("month")["chg3"].median()
    return out[out["n_firms"] >= min_firms]
