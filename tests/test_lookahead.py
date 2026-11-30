"""Look-ahead tests: no forecast, signal or trade may use information from after its date."""

import numpy as np
import pandas as pd

from ccast import dataset, firms, forecast, strategy


def _frame(n=180, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-31", periods=n, freq="ME")
    x = rng.normal(size=n).cumsum()
    y = 0.3 * x + rng.normal(size=n)
    return pd.DataFrame({"x": x, "y": y}, index=idx)


def test_forecast_ignores_the_future():
    df = _frame()
    t = df.index[120]
    a = forecast.oos_forecasts(df, "y", ["x"], 3, str(t.date()))
    b_df = df.copy()
    b_df.loc[b_df.index > t, ["x", "y"]] = 1e6          # wreck everything after t
    b = forecast.oos_forecasts(b_df, "y", ["x"], 3, str(t.date()))
    assert np.isclose(a.loc[t, "f"], b.loc[t, "f"])


def test_h_month_target_leaves_out_unfinished_outcomes():
    df = _frame()
    t = df.index[100]
    pos = df.index.get_loc(t)
    # an h=12 target at t-1 is not known at t, so changing it must not move the forecast
    a = forecast.oos_forecasts(df, "y", ["x"], 12, str(t.date())).loc[t, "f"]
    df2 = df.copy()
    df2.iloc[pos - 5, df2.columns.get_loc("y")] += 100
    b = forecast.oos_forecasts(df2, "y", ["x"], 12, str(t.date())).loc[t, "f"]
    assert np.isclose(a, b)


def test_expanding_gap_is_real_time():
    df = _frame()
    g1 = dataset.expanding_gap(df["y"], df["x"])
    df2 = df.copy()
    df2.iloc[150:] = 999.0
    g2 = dataset.expanding_gap(df2["y"], df2["x"])
    assert np.allclose(g1.iloc[60:150].values, g2.iloc[60:150].values, equal_nan=True)


def test_trades_start_after_the_decision():
    idx = pd.bdate_range("2020-01-01", "2020-04-30")
    r = pd.Series(0.0, index=idx)
    jan_last = idx[idx.month == 1][-1]
    r[jan_last] = 0.5                                    # a jump on the decision day itself
    m = dataset.monthly_from_daily(r)
    assert m.loc["2020-01-31"] == 0.0                    # a position set at the January close misses it


def test_balance_sheet_waits_for_the_filing_lag():
    idx = pd.bdate_range("2019-01-01", "2020-12-31")
    px = pd.DataFrame({"close": 10.0, "adj_close": 10.0, "split": 0.0}, index=idx)
    sheets = pd.DataFrame({"end": pd.to_datetime(["2019-03-31", "2019-06-30"]), "F": [100.0, 999.0],
                           "shares": [1e6, 1e6]})
    d = firms.firm_daily(px, sheets, 90)
    assert d.loc["2019-09-27", "F"] == 100.0             # June quarter not usable until late September
    assert d.loc["2019-10-01", "F"] == 999.0


def test_switch_costs_are_charged():
    idx = pd.date_range("2000-01-31", periods=4, freq="ME")
    df = pd.DataFrame({"ret_hy": 0.01, "ret_tsy": 0.0, "ret_cash": 0.0}, index=idx)
    bt = strategy.run(pd.Series([1, 0, 1, 1], index=idx), df, 10)
    assert np.isclose(bt["net"].sum(), 0.03 - 2 * 0.001)
