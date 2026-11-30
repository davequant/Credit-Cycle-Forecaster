"""The Merton engine recovers known asset values and volatilities from synthetic equity."""

import numpy as np
from scipy.special import ndtr

from ccast import merton


def _equity(V, F, r, s, T=1.0):
    d1 = (np.log(V / F) + (r + 0.5 * s * s) * T) / (s * np.sqrt(T))
    return V * ndtr(d1) - F * np.exp(-r * T) * ndtr(d1 - s * np.sqrt(T))


def test_implied_assets_inverts_black_scholes():
    V = np.array([50.0, 120.0, 400.0])
    F = np.array([60.0, 80.0, 100.0])
    E = _equity(V, F, 0.03, 0.3)
    got = merton.implied_assets(E, F, np.full(3, 0.03), 0.3)
    assert np.allclose(got, V, rtol=1e-6)


def test_kmv_recovers_asset_volatility():
    rng = np.random.default_rng(1)
    n, s_true = 252, 0.25
    rows_E, rows_F, rows_r = [], [], []
    for k in range(5):
        lv = np.log(100.0) + np.cumsum(rng.normal(0.0, s_true / np.sqrt(252), n))
        V = np.exp(lv)
        F = np.full(n, 60.0 + 5 * k)
        rows_E.append(_equity(V, F, 0.02, s_true))
        rows_F.append(F)
        rows_r.append(np.full(n, 0.02))
    dd, s, _ = merton.kmv_windows(np.array(rows_E), np.array(rows_F), np.array(rows_r))
    assert np.all(np.abs(s - s_true) < 0.04)         # within sampling noise of the true volatility
    assert np.all(np.isfinite(dd))


def test_naive_dd_orders_risk():
    dd, _ = merton.naive_dd([45, 5, 0.8], [4, 6, 6], [0.24, 0.42, 0.85], [0.18, 0.04, -0.35])
    assert dd[0] > dd[1] > dd[2]
    assert merton.pd_from_dd(dd)[2] > 0.3
