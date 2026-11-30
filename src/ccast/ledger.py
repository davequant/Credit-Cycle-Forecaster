"""Forward forecast ledger: each month's live call, written down before the outcome is known.

`append` refreshes the macro data, re-estimates the pre-registered models on everything available
and adds one row per model for the latest month-end to reports/ledger.csv. Existing rows are never
changed, so the file is an untouched out-of-sample record from its first row onward.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import dataset, firms, forecast

LEDGER_MODELS = ["creditcast", "sector_dd", "ebp", "momentum", "combination"]


def latest_calls(cfg: dict, refresh_days: float | None = 1.0) -> pd.DataFrame:
    md = dataset.market_data(cfg, refresh_days=refresh_days)
    gp = Path(cfg["paths"]["data"]) / "firm_panel.csv.gz"
    gauge = firms.gauge(firms.load_panel(cfg), cfg["merton"]["distress_dd"]) if gp.exists() else None
    df = dataset.build(cfg, md, gauge)
    # the month-end that has just closed (drop the running month)
    month_start = pd.Timestamp.today().normalize().replace(day=1)
    last_close = df.index[df.index < month_start][-1]
    rows = []
    single = ["momentum", "carry", "ebp", "sloos", "vix", "trend", "sector_dd", "sector_dd_chg", "gap"]
    for target, col in (("hy_vs_tsy", "hy_vs_tsy_3"), ("spread", "d_baa_3")):
        bench = "mean" if target == "hy_vs_tsy" else "zero"
        sub = df[df.index <= last_close]
        f = {}
        for m in set(LEDGER_MODELS + single) - {"combination"}:
            sig = forecast.MACRO_MODELS[m][0]
            fc = forecast.oos_forecasts(sub, col, sig, 3, str(last_close.date()), benchmark=bench)
            if len(fc):
                f[m] = float(fc["f"].iloc[-1])
        f["combination"] = sum(f[m] for m in single if m in f) / max(1, sum(m in f for m in single))
        for m in LEDGER_MODELS:
            if m in f:
                rows.append({"month": last_close.strftime("%Y-%m-%d"), "target": target, "horizon_m": 3,
                             "model": m, "forecast": f[m], "baa": float(sub.loc[last_close, "baa"]),
                             "in_hy": int(f[m] > 0) if target == "hy_vs_tsy" else None})
    return pd.DataFrame(rows)


def append(cfg: dict) -> pd.DataFrame:
    path = Path(cfg["paths"]["reports"]) / "ledger.csv"
    new = latest_calls(cfg)
    if path.exists():
        old = pd.read_csv(path)
        done = set(zip(old["month"], old["target"], old["model"]))
        new = new[[(m, t, k) not in done for m, t, k in zip(new["month"], new["target"], new["model"])]]
        out = pd.concat([old, new], ignore_index=True)
    else:
        out = new
    out.to_csv(path, index=False, float_format="%.5g")
    return out
