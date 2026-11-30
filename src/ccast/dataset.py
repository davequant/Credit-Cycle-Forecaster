"""Monthly study dataset: assets, real-time signals and forward targets, one row per month-end.

Timing rules (all signals are what an investor could have read at the month-end close):
  * Baa spread, Treasury yields, VIX: that day's value (FRED daily series, month-end close).
  * Excess bond premium: the previous month's value (the Fed posts each month with a lag).
  * Bank lending standards (SLOOS): the latest survey released, about 45 days after its date.
  * Sector distance to default: latest Fed Z.1 quarter released, equity rolled forward to the day.
  * Firm gauge: balance sheets at least 90 days old, prices to the day.
Trades happen at the close of the next trading day, so a decision earns nothing until one full
trading day after the information it uses.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import sector
from .data import sources

log = logging.getLogger(__name__)
EXEC_LAG_DAYS = 2       # decide at close t, trade at close t+1, so returns accrue from day t+2


def market_data(cfg: dict, refresh_days: float | None = 1.0) -> dict:
    d = cfg["paths"]["data"]
    fr = {s: sources.fred(s, d, refresh_days) for s in cfg["fred"]["series"]}
    eb = sources.ebp(d, None if refresh_days is None else 7.0)
    y = cfg["yahoo"]
    tick = [y["hy_fund"], y["treasury_fund"], y["long_treasury"], y["equity_index"], *y["etfs"]]
    px = sources.yahoo(tick, d, start="1980-01-01", refresh_days=refresh_days)
    return {"fred": fr, "ebp": eb, "px": px}


def rf_daily(fred: dict) -> pd.Series:
    """Daily T-bill rate as a decimal, forward-filled over holidays."""
    return (fred["DTB3"] / 100).ffill()


def daily_returns(md: dict, cfg: dict) -> pd.DataFrame:
    y = cfg["yahoo"]
    px = md["px"]
    hy = px[y["hy_fund"]]["adj_close"]
    tsy = px[y["treasury_fund"]]["adj_close"]
    ltsy = px[y["long_treasury"]]["adj_close"]
    idx = hy.index
    r = pd.DataFrame(index=idx)
    r["hy"] = hy.pct_change()
    t = tsy.reindex(idx).pct_change()
    r["tsy"] = t.where(t.notna(), ltsy.reindex(idx).pct_change())    # long Treasuries before VFITX exists
    rf = rf_daily(md["fred"]).reindex(idx).ffill()
    gap = idx.to_series().diff().dt.days.fillna(1).values
    r["cash"] = (1 + rf) ** (gap / 365.0) - 1
    for e in y["etfs"]:
        if e in px:
            r[e.lower()] = px[e]["adj_close"].reindex(idx).pct_change()
    return r.iloc[1:]


def monthly_from_daily(r: pd.Series, lag: int = EXEC_LAG_DAYS) -> pd.Series:
    """Return earned by a position set at each month-end and held for the following month.

    Month m's value is the compound return from the close `lag - 1` trading days after the end of
    month m to the close `lag - 1` trading days after the end of month m+1.
    """
    s = r.shift(-(lag - 1)).dropna() if lag > 1 else r
    g = (1 + s).groupby(s.index.to_period("M")).prod() - 1
    g.index = g.index.to_timestamp("M")
    return g.shift(-1)


def expanding_gap(y: pd.Series, x: pd.Series, min_obs: int = 60) -> pd.Series:
    """Residual of y on [1, x] using only data up to each date (real-time 'spread versus fundamentals')."""
    df = pd.DataFrame({"y": y, "x": x}).dropna()
    out = pd.Series(np.nan, index=df.index)
    X = np.column_stack([np.ones(len(df)), df["x"].values])
    for i in range(min_obs, len(df)):
        b, *_ = np.linalg.lstsq(X[: i + 1], df["y"].values[: i + 1], rcond=None)
        out.iloc[i] = df["y"].iloc[i] - X[i] @ b
    return out


def build(cfg: dict, md: dict, firm_gauge: pd.DataFrame | None = None) -> pd.DataFrame:
    fr = md["fred"]
    me = lambda s: s.dropna().resample("ME").last()  # noqa: E731
    df = pd.DataFrame(index=pd.date_range(cfg["study"]["start"], pd.Timestamp.today(), freq="ME"))
    df["baa"] = me(fr["BAA10Y"])
    df["aaa"] = me(fr["AAA10Y"])
    df["baa_aaa"] = df["baa"] - df["aaa"]
    df["y10"] = me(fr["DGS10"])
    df["tbill"] = me(fr["DTB3"])
    df["vix"] = me(fr["VIXCLS"])
    rec = fr["USREC"].copy()
    rec.index = rec.index + pd.offsets.MonthEnd(0)
    df["recession"] = rec.reindex(df.index)
    eb = md["ebp"].copy()
    eb.index = eb.index + pd.offsets.MonthEnd(0)
    df["ebp"] = eb["ebp"].reindex(df.index).shift(1)
    df["gz_spread"] = eb["gz_spread"].reindex(df.index).shift(1)
    sl = fr["DRTSCILM"].dropna().copy()
    sl.index = sl.index + pd.Timedelta(days=45)
    df["sloos"] = sl.reindex(sl.index.union(df.index)).ffill().reindex(df.index)

    spx = md["px"][cfg["yahoo"]["equity_index"]]["close"]
    sec = sector.sector_dd(fr["NCBEILQ027S"], fr["BCNSDODNS"], spx, cfg)
    df = df.join(sec[["sector_dd", "sector_lev", "sector_sv"]])
    df["d3_sector_dd"] = df["sector_dd"].diff(3)
    df["gap"] = expanding_gap(df["baa"], df["sector_dd"])
    df["d3_baa"] = df["baa"].diff(3)
    df["d1_baa"] = df["baa"].diff(1)

    r = daily_returns(md, cfg)
    hy_idx = (1 + r["hy"]).cumprod()
    hm = hy_idx.resample("ME").last()
    df["hy_trend"] = np.log(hm / hm.rolling(10).mean()).reindex(df.index)
    for k in ["hy", "tsy", "cash", "hyg", "jnk", "ief", "shy", "bil"]:
        if k in r:
            df[f"ret_{k}"] = monthly_from_daily(r[k].dropna()).reindex(df.index)
    df["xr_hy"] = df["ret_hy"] - df["ret_cash"]
    df["hy_minus_tsy"] = df["ret_hy"] - df["ret_tsy"]
    for h in cfg["study"]["horizons"]:
        df[f"d_baa_{h}"] = df["baa"].shift(-h) - df["baa"]
        df[f"xr_hy_{h}"] = np.log1p(df["xr_hy"]).rolling(h).sum().shift(-(h - 1))
        df[f"hy_vs_tsy_{h}"] = (np.log1p(df["ret_hy"]) - np.log1p(df["ret_tsy"])).rolling(h).sum().shift(-(h - 1))
    if firm_gauge is not None and not firm_gauge.empty:
        g = firm_gauge.copy()
        g.index = pd.DatetimeIndex(g.index) + pd.offsets.MonthEnd(0)
        g = g.reindex(df.index)
        for c in ["dd_median", "dd_p10", "breadth", "edf_debt_weighted", "lev_median", "n_firms", "dd_chg3_matched"]:
            df[f"firm_{c}"] = g[c]
        df["firm_d3_dd_median"] = df["firm_dd_median"].diff(3)
        df["firm_d3_breadth"] = df["firm_breadth"].diff(3)
    # the last row is the current partial month; keep it for live readings
    return df


def save(df: pd.DataFrame, cfg: dict) -> Path:
    p = Path(cfg["paths"]["reports"]) / "monthly.csv"
    df.to_csv(p, index_label="month", float_format="%.6g")
    return p
