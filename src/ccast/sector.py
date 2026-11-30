"""Sector-wide distance to default back to 1986: all US non-financial corporations as one Merton firm.

Fed Z.1 (Financial Accounts) gives the market value of non-financial corporate equity and the
sector's debt securities and loans each quarter, published about ten weeks after quarter end. At
each month-end we take the latest released quarter, roll its equity value forward with the S&P 500
price index to that month-end, and use the index's trailing one-year volatility and return.
Z.1 levels are revised after release; the current vintage is used (revisions to these totals are
small relative to the monthly swings in equity value) and this is disclosed in the README.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import merton


def sector_dd(equity_q: pd.Series, debt_q: pd.Series, spx: pd.Series, cfg: dict) -> pd.DataFrame:
    m = cfg["merton"]
    lag = pd.Timedelta(days=int(m["z1_release_lag_days"]))
    q = pd.DataFrame({"E": equity_q, "F": debt_q}).dropna()
    q.index = q.index + pd.offsets.QuarterEnd(0)        # Z.1 dates are quarter starts
    px = spx.dropna()
    lr = np.log(px).diff()
    vol = lr.rolling(int(m["vol_window_days"])).std() * np.sqrt(252)
    mu = lr.rolling(int(m["vol_window_days"])).sum()
    me = px.resample("ME").last().index
    rows = []
    for t in me:
        avail = q[q.index + lag <= t]
        if avail.empty:
            continue
        qe = avail.index[-1]
        p_q = px[:qe].iloc[-1] if len(px[:qe]) else np.nan
        p_t = px[:t].iloc[-1]
        E = avail["E"].iloc[-1] * p_t / p_q
        F = avail["F"].iloc[-1]
        s_e, m_e = vol[:t].iloc[-1], mu[:t].iloc[-1]
        dd, sv = merton.naive_dd(E, F, s_e, m_e, m["horizon_years"], m["debt_vol_floor"], m["debt_vol_slope"])
        rows.append({"month": t, "z1_quarter": qe, "E": E, "F": F, "sigma_e": s_e, "mu": m_e,
                     "sector_dd": float(dd), "sector_sv": float(sv), "sector_lev": F / (E + F)})
    return pd.DataFrame(rows).set_index("month")
