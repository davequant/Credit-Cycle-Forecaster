"""Merton (1974) distance to default: the Bharath-Shumway naive form and the iterative KMV solution.

Equity is a call option on the firm's assets with the debt as strike. With asset value V, asset
volatility s, default point F, drift mu and horizon T:

    DD = [ln(V / F) + (mu - s^2 / 2) T] / (s sqrt T)        PD = N(-DD)

Naive (Bharath & Shumway 2008): V = E + F and s = E/V sE + F/V (0.05 + 0.25 sE), mu = the stock's
past-year return. KMV (Crosbie & Bohn 2003; Vassalou & Xing 2004): solve E = V N(d1) - F e^{-rT} N(d2)
for the daily asset values given s, re-estimate s from those values, and repeat until s settles.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

DD_CLIP = (-5.0, 30.0)


def naive_dd(E, F, sigma_e, mu, T=1.0, floor=0.05, slope=0.25):
    E, F, sigma_e, mu = (np.asarray(x, dtype=float) for x in (E, F, sigma_e, mu))
    V = E + F
    sd = floor + slope * sigma_e
    sv = E / V * sigma_e + F / V * sd
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = (np.log(V / F) + (mu - 0.5 * sv ** 2) * T) / (sv * np.sqrt(T))
    return np.clip(dd, *DD_CLIP), sv


def pd_from_dd(dd):
    return ndtr(-np.asarray(dd, dtype=float))


def _bs_call(V, F, r, s, T):
    sq = s * np.sqrt(T)
    d1 = (np.log(V / F) + (r + 0.5 * s * s) * T) / sq
    return V * ndtr(d1) - F * np.exp(-r * T) * ndtr(d1 - sq), ndtr(d1)


def implied_assets(E, F, r, s, T=1.0, iters=40):
    """Invert the Black-Scholes call for asset value V, elementwise (Newton with a safe start)."""
    E, F, r = (np.asarray(x, dtype=float) for x in (E, F, r))
    s = np.broadcast_to(np.asarray(s, dtype=float), E.shape) if np.ndim(s) < E.ndim else np.asarray(s, float)
    V = E + F * np.exp(-r * T)
    for _ in range(iters):
        c, delta = _bs_call(V, F, r, s, T)
        step = (c - E) / np.maximum(delta, 1e-6)
        V_new = np.maximum(V - step, E)          # an option is never worth more than the asset
        if np.nanmax(np.abs(V_new - V) / V) < 1e-9:
            V = V_new
            break
        V = V_new
    return V


def kmv_windows(E, F, r, T=1.0, iters=30, tol=1e-4):
    """KMV on stacked windows.

    E, F, r: arrays of shape (n_windows, window_len), daily equity value, default point and the
    risk-free rate (decimal). Rows may hold NaN at the start. Returns per-window (DD, sigma_v, V_last).
    """
    E, F, r = (np.asarray(x, dtype=float) for x in (E, F, r))
    with np.errstate(invalid="ignore", divide="ignore"):
        lr = np.diff(np.log(E), axis=1)
        se = np.nanstd(lr, axis=1) * np.sqrt(252)
        Fl = F[np.arange(len(F)), _last_valid(F)]
        El = E[np.arange(len(E)), _last_valid(E)]
        s = np.where(np.isfinite(se), se * El / (El + Fl), np.nan)
        s = np.clip(s, 0.01, 3.0)
        V = E.copy()
        for _ in range(iters):
            V = implied_assets(E, F, r, s[:, None], T)
            lv = np.diff(np.log(V), axis=1)
            s_new = np.clip(np.nanstd(lv, axis=1) * np.sqrt(252), 0.01, 3.0)
            done = np.nanmax(np.abs(s_new - s)) < tol
            s = s_new
            if done:
                break
        lv = np.diff(np.log(V), axis=1)
        mu = np.nanmean(lv, axis=1) * 252 + 0.5 * s ** 2
        idx = _last_valid(V)
        Vl = V[np.arange(len(V)), idx]
        Fl = F[np.arange(len(F)), idx]
        dd = (np.log(Vl / Fl) + (mu - 0.5 * s ** 2) * T) / (s * np.sqrt(T))
    return np.clip(dd, *DD_CLIP), s, Vl


def _last_valid(a):
    ok = np.isfinite(a)
    idx = a.shape[1] - 1 - np.argmax(ok[:, ::-1], axis=1)
    return idx
