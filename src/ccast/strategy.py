"""High-yield timing backtests: hold the HY fund or switch to Treasuries, decided each month-end.

Rules (pre-registered):
  * buy_hold        always in the HY fund
  * treasuries      always in the Treasury fund
  * trend           HY when its total-return index is above its 10-month average
  * momentum_rule   HY when 3 months of carry beat the price loss if the last 3 months' spread change repeats
  * sign:<model>    HY when the model's forecast of HY-minus-Treasury return over the next 3 months > 0
  * carry:<model>   HY when 3 months of spread carry beat the expected price loss from widening,
                    baa * 3/12 > duration * forecast spread change over 3 months (the rule behind the
                    best public spread-momentum result)
Every switch pays `switch_cost_bp` on the amount moved. Returns accrue from the second trading day
after each decision (dataset.EXEC_LAG_DAYS).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def run(pos: pd.Series, df: pd.DataFrame, cost_bp: float) -> pd.DataFrame:
    """pos: 1 = HY, 0 = Treasuries, indexed by decision month. Returns monthly net returns."""
    p = pos.dropna().astype(float)
    r = df.loc[p.index, ["ret_hy", "ret_tsy", "ret_cash"]]
    ok = r.notna().all(axis=1)
    p, r = p[ok], r[ok]
    gross = p * r["ret_hy"] + (1 - p) * r["ret_tsy"]
    turn = p.diff().abs().fillna(0)
    net = gross - turn * cost_bp / 1e4
    return pd.DataFrame({"pos": p, "gross": gross, "net": net, "cash": r["ret_cash"], "switch": turn})


def metrics(bt: pd.DataFrame, col: str = "net") -> dict:
    r = bt[col]
    x = r - bt["cash"]
    n = len(r)
    eq = (1 + r).cumprod()
    dd = eq / eq.cummax() - 1
    yrs = n / 12
    return {"months": n, "cagr": float(eq.iloc[-1] ** (1 / yrs) - 1), "vol": float(r.std() * np.sqrt(12)),
            "sharpe": float(x.mean() / x.std() * np.sqrt(12)) if x.std() > 0 else np.nan,
            "max_dd": float(dd.min()), "worst_month": float(r.min()),
            "time_in_hy": float(bt["pos"].mean()), "switches_per_year": float(bt["switch"].sum() / yrs),
            "skew": float(stats.skew(x)), "kurt": float(stats.kurtosis(x, fisher=False))}


def deflated_sharpe(sr_ann: float, n_months: int, n_trials: int, sr_var_ann: float, skew: float,
                    kurt: float) -> float:
    """Bailey & Lopez de Prado (2014) probability that the true Sharpe beats the best of n_trials by luck."""
    if n_trials < 2 or not np.isfinite(sr_ann):
        return np.nan
    sr = sr_ann / np.sqrt(12)
    v = sr_var_ann / 12
    g = 0.5772156649
    sr0 = np.sqrt(v) * ((1 - g) * stats.norm.ppf(1 - 1 / n_trials) + g * stats.norm.ppf(1 - 1 / (n_trials * np.e)))
    num = (sr - sr0) * np.sqrt(n_months - 1)
    den = np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    return float(stats.norm.cdf(num / den))


def block_bootstrap_sharpe_diff(a: pd.Series, b: pd.Series, cash: pd.Series, reps: int, block: int,
                                seed: int) -> float:
    """One-sided p-value that strategy a's Sharpe does not beat b's (paired circular block bootstrap)."""
    xa, xb = (a - cash).values, (b - cash).values
    n = len(xa)
    rng = np.random.default_rng(seed)
    sh = lambda x: x.mean() / x.std() if x.std() > 0 else 0.0  # noqa: E731
    d0 = sh(xa) - sh(xb)
    nb = int(np.ceil(n / block))
    diffs = np.empty(reps)
    for k in range(reps):
        starts = rng.integers(0, n, nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n] % n
        diffs[k] = sh(xa[idx]) - sh(xb[idx])
    # centre the bootstrap distribution on zero (null of no difference)
    return float(np.mean(diffs - d0 >= d0))


def positions(df: pd.DataFrame, fcs: dict, cfg: dict, models: list[str]) -> dict[str, pd.Series]:
    s = cfg["study"]
    dur = float(s["duration_years"])
    out = {"buy_hold": pd.Series(1.0, index=df.index), "treasuries": pd.Series(0.0, index=df.index),
           "trend": (df["hy_trend"] > 0).astype(float).where(df["hy_trend"].notna()),
           # public benchmark: carry beats the widening implied by extrapolating the last 3 months
           "momentum_rule": (df["baa"] * 3 / 12 > dur * df["d3_baa"]).astype(float).where(df["d3_baa"].notna())}
    for m in models:
        k = ("hy_vs_tsy", 3, m)
        if k in fcs:
            out[f"sign:{m}"] = (fcs[k]["f"] > 0).astype(float)
        k = ("spread", 3, m)
        if k in fcs:
            f = fcs[k]["f"]
            carry = df.loc[f.index, "baa"] * 3 / 12
            out[f"carry:{m}"] = (carry > dur * f).astype(float)
    return out


def backtest_all(df: pd.DataFrame, fcs: dict, cfg: dict, models: list[str], start: str, end: str | None = None
                 ) -> tuple[pd.DataFrame, dict]:
    s = cfg["study"]
    pos = positions(df, fcs, cfg, models)
    common = None
    for k, p in pos.items():
        if k.startswith(("sign:", "carry:")):
            common = p.index if common is None else common.intersection(p.index)
    rows, bts = [], {}
    for k, p in pos.items():
        p = p[p.index >= start]
        if end:
            p = p[p.index < end]
        if common is not None:
            p = p[p.index.isin(common)]
        bt = run(p, df, float(s["switch_cost_bp"]))
        if len(bt) < 24:
            continue
        bts[k] = bt
        rows.append({"strategy": k, **metrics(bt), "sharpe_gross": metrics(bt, "gross")["sharpe"]})
    tab = pd.DataFrame(rows).set_index("strategy")
    trials = tab.drop(index=["buy_hold", "treasuries"], errors="ignore")
    var = float(trials["sharpe"].var()) if len(trials) > 1 else 0.0
    tab["dsr"] = [deflated_sharpe(r["sharpe"], int(r["months"]), len(trials), var, r["skew"], r["kurt"])
                  if k not in ("buy_hold", "treasuries") else np.nan for k, r in tab.iterrows()]
    bh = bts["buy_hold"]
    tab["p_vs_buy_hold"] = [block_bootstrap_sharpe_diff(bts[k]["net"], bh.loc[bts[k].index, "net"],
                                                         bts[k]["cash"], int(s["bootstrap_reps"]),
                                                         int(s["block_months"]), int(s["seed"]))
                            if k != "buy_hold" else np.nan for k in tab.index]
    return tab, bts
