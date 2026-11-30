"""Firm-level validation: does a low distance to default pick out the firms whose shares collapse?

Bankruptcy dates are not in a free bulk dataset we can rely on here, and Yahoo drops most bankrupt
tickers, so the test target is a severe equity collapse instead: the share price (with dividends)
falling at least 50% below its month-end level at some point in the next 12 months. Scores are
area under the ROC curve, pooled over all firm-months, against simpler one-number rivals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def auc(score: np.ndarray, label: np.ndarray) -> float:
    """AUC where a higher score should mean a higher chance of label 1 (Mann-Whitney form)."""
    s, y = np.asarray(score, float), np.asarray(label, bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(s).rank().values
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def collapse_auc(panel: pd.DataFrame, threshold: float = -0.5, end: str | None = None) -> pd.DataFrame:
    p = panel.dropna(subset=["fwd_min_ret_12m", "dd_kmv"]).copy()
    if end:
        p = p[p["month"] < end]
    y = (p["fwd_min_ret_12m"] <= threshold).values
    rivals = {
        "KMV distance to default": -p["dd_kmv"],
        "Naive distance to default": -p["dd_naive"],
        "Stock volatility alone": p["sigma_e"],
        "Leverage alone (debt / assets)": p["lev"],
        "Past-year return alone (lower = riskier)": -p["mu"],
    }
    rows = [{"score": k, "auc": auc(v.values, y)} for k, v in rivals.items()]
    out = pd.DataFrame(rows)
    out["events"] = int(y.sum())
    out["firm_months"] = len(y)
    return out


def decile_hit_rates(panel: pd.DataFrame, threshold: float = -0.5) -> pd.DataFrame:
    p = panel.dropna(subset=["fwd_min_ret_12m", "dd_kmv"]).copy()
    p["decile"] = p.groupby("month")["dd_kmv"].transform(lambda x: pd.qcut(x.rank(method="first"), 10, labels=False) + 1)
    p["hit"] = p["fwd_min_ret_12m"] <= threshold
    return p.groupby("decile").agg(dd_median=("dd_kmv", "median"), collapse_rate=("hit", "mean"),
                                   firm_months=("hit", "size")).reset_index()
