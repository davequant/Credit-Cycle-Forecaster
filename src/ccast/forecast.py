"""Out-of-sample forecast race: expanding-window regressions on real-time signals.

Each model is a linear regression of a target on a fixed, pre-registered set of signals,
re-estimated every month with only the data available then. For an h-month target the last h
months before each forecast date are left out of the fit, because their outcomes are not yet known.

Benchmarks: the historical mean (returns) and no change (spreads, a random walk). Scores are
out-of-sample R2 (Campbell & Thompson 2008) and the Clark & West (2007) test with Newey-West
standard errors for overlapping horizons.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# Pre-registered models: name -> (signals, label). Fixed before any out-of-sample run.
MACRO_MODELS = {
    "momentum": (["d3_baa"], "Spread momentum (3-month change)"),
    "carry": (["baa"], "Spread level (carry)"),
    "ebp": (["ebp"], "Fed excess bond premium"),
    "sloos": (["sloos"], "Bank lending standards"),
    "vix": (["vix"], "VIX"),
    "trend": (["hy_trend"], "HY fund 10-month trend"),
    "sector_dd": (["sector_dd"], "Sector distance to default"),
    "sector_dd_chg": (["d3_sector_dd"], "Change in sector distance to default"),
    "gap": (["gap"], "Spread versus fundamentals gap"),
    "creditcast": (["sector_dd", "d3_sector_dd", "gap"], "CreditCast: DD level, DD change and gap"),
    "kitchen_sink": (["d3_baa", "baa", "ebp", "vix", "hy_trend", "sector_dd", "d3_sector_dd", "gap"],
                     "All macro signals together"),
}
FIRM_MODELS = {
    "firm_dd": (["firm_dd_median"], "Median firm distance to default"),
    "firm_breadth": (["firm_breadth"], "Distress breadth (share of firms with DD < 2)"),
    "firm_breadth_chg": (["firm_d3_breadth"], "Change in distress breadth"),
    "firm_dd_chg": (["firm_dd_chg3_matched"], "Same-firm 3-month change in distance to default"),
    "firm_edf": (["firm_edf_debt_weighted"], "Debt-weighted default probability"),
    "creditcast_firm": (["firm_dd_median", "firm_dd_chg3_matched", "gap"], "CreditCast firm gauge"),
}


def oos_forecasts(df: pd.DataFrame, target: str, signals: list[str], h: int, start: str,
                  min_train: int = 60, benchmark: str = "mean") -> pd.DataFrame:
    """Expanding-window OLS forecasts of df[target] made at each month from `start`.

    Returns columns: y (realised), f (model forecast), b (benchmark forecast).
    """
    cols = [target] + signals
    d = df[cols].copy()
    dates = d.index[d.index >= pd.Timestamp(start)]
    out = []
    for t in dates:
        x_t = d.loc[t, signals]
        if x_t.isna().any():
            continue
        pos = d.index.get_loc(t)
        train = d.iloc[: max(0, pos - h + 1)].dropna()
        if len(train) < min_train:
            continue
        X = np.column_stack([np.ones(len(train)), train[signals].values])
        beta, *_ = np.linalg.lstsq(X, train[target].values, rcond=None)
        f = float(np.r_[1.0, x_t.values] @ beta)
        b = float(train[target].mean()) if benchmark == "mean" else 0.0
        out.append((t, d.loc[t, target], f, b))
    return pd.DataFrame(out, columns=["date", "y", "f", "b"]).set_index("date")


def r2_os(fc: pd.DataFrame) -> float:
    f = fc.dropna()
    return float(1 - ((f.y - f.f) ** 2).sum() / ((f.y - f.b) ** 2).sum())


def clark_west(fc: pd.DataFrame, h: int) -> tuple[float, float]:
    """One-sided Clark-West statistic and p-value (model nests the benchmark)."""
    f = fc.dropna()
    adj = (f.y - f.b) ** 2 - ((f.y - f.f) ** 2 - (f.b - f.f) ** 2)
    t = _nw_tstat(adj.values, lags=max(h - 1, 0) + 3)
    return t, float(1 - stats.norm.cdf(t))


def _nw_tstat(x: np.ndarray, lags: int) -> float:
    x = np.asarray(x, float)
    n = len(x)
    m = x.mean()
    e = x - m
    v = e @ e / n
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        v += 2 * w * (e[L:] @ e[:-L]) / n
    return float(m / np.sqrt(v / n)) if v > 0 else 0.0


def race(df: pd.DataFrame, models: dict, targets: dict, horizons: list[int], start: str,
         holdout: str) -> tuple[pd.DataFrame, dict]:
    """Score every model on every target and horizon. Returns a score table and the forecasts."""
    rows, fcs = [], {}
    for tname, (col_fmt, bench) in targets.items():
        for h in horizons:
            col = col_fmt.format(h=h)
            if col not in df:
                continue
            for m, (sig, label) in models.items():
                if any(s not in df for s in sig):
                    continue
                fc = oos_forecasts(df, col, sig, h, start, benchmark=bench)
                if len(fc) < 24:
                    continue
                fcs[(tname, h, m)] = fc
                for period, sub in (("full", fc), ("pre_holdout", fc[fc.index < holdout]),
                                    ("holdout", fc[fc.index >= holdout])):
                    if len(sub.dropna()) < 12:
                        continue
                    t, p = clark_west(sub, h)
                    rows.append({"target": tname, "h": h, "model": m, "label": label, "period": period,
                                 "n": len(sub.dropna()), "start": sub.index[0].strftime("%Y-%m"),
                                 "r2_os": r2_os(sub), "cw_t": t, "cw_p": p})
    return pd.DataFrame(rows), fcs


def combine(fcs: dict, target: str, h: int, members: list[str]) -> pd.DataFrame | None:
    """Equal-weight forecast combination (Rapach, Strauss & Zhou 2010)."""
    parts = [fcs[(target, h, m)] for m in members if (target, h, m) in fcs]
    if not parts:
        return None
    idx = parts[0].index
    for p in parts[1:]:
        idx = idx.intersection(p.index)
    out = parts[0].loc[idx, ["y", "b"]].copy()
    out["f"] = np.mean([p.loc[idx, "f"].values for p in parts], axis=0)
    return out
