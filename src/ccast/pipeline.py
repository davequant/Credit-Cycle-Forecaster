"""End-to-end study: download -> firm panel -> dataset -> forecast race -> backtests -> reports/.

Everything the results page and the app show is written to reports/ as CSV or JSON, so the page
can be rebuilt (and CI can check it) without downloading anything.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from . import dataset, firms, forecast, strategy, universe, validate

log = logging.getLogger(__name__)

TARGETS = {"spread": ("d_baa_{h}", "zero"), "hy_vs_tsy": ("hy_vs_tsy_{h}", "mean"),
           "xr_hy": ("xr_hy_{h}", "mean")}
HEADLINE = "sign:creditcast"          # pre-registered headline strategy
HEADLINE_FIRM = "sign:creditcast_firm"


def download(cfg: dict) -> None:
    dataset.market_data(cfg, refresh_days=1.0)
    universe.build(cfg)


def build_firms(cfg: dict) -> pd.DataFrame:
    md = dataset.market_data(cfg, refresh_days=None)
    u = pd.read_csv(Path(cfg["paths"]["data"]) / "universe.csv")
    bs = universe.balance_sheets(cfg)
    panel = firms.build_panel(cfg, u, bs, dataset.rf_daily(md["fred"]))
    cov = universe.coverage(bs, panel[["cik"]].drop_duplicates(), cfg["sec"]["min_liabilities_usd"])
    cov.to_csv(Path(cfg["paths"]["reports"]) / "coverage.csv", index_label="quarter_end", float_format="%.4g")
    return panel


def study(cfg: dict) -> dict:
    rep = Path(cfg["paths"]["reports"])
    s = cfg["study"]
    md = dataset.market_data(cfg, refresh_days=None)
    panel_path = Path(cfg["paths"]["data"]) / "firm_panel.csv.gz"
    panel = firms.load_panel(cfg) if panel_path.exists() else None
    gauge = firms.gauge(panel, cfg["merton"]["distress_dd"]) if panel is not None else None
    df = dataset.build(cfg, md, gauge)
    dataset.save(df, cfg)

    horizons = list(s["horizons"])
    scores, fcs = forecast.race(df, forecast.MACRO_MODELS, TARGETS, horizons, s["oos_start"], s["holdout_start"])
    combo_members = ["momentum", "carry", "ebp", "sloos", "vix", "trend", "sector_dd", "sector_dd_chg", "gap"]
    for t in TARGETS:
        for h in horizons:
            c = forecast.combine(fcs, t, h, combo_members)
            if c is not None:
                fcs[(t, h, "combination")] = c
                scores = pd.concat([scores, _score_rows(c, t, h, "combination", "Equal-weight combination of the 9 single signals", s)])
    fscores = pd.DataFrame()
    if gauge is not None:
        fscores, ffcs = forecast.race(df, forecast.FIRM_MODELS, TARGETS, horizons, s["firm_oos_start"], s["holdout_start"])
        fcs.update(ffcs)
    allscores = pd.concat([scores.assign(family="macro"), fscores.assign(family="firm")], ignore_index=True)
    allscores.to_csv(rep / "scores.csv", index=False, float_format="%.5g")

    macro_models = list(forecast.MACRO_MODELS) + ["combination"]
    bt_tab, bts = strategy.backtest_all(df, fcs, cfg, macro_models, s["oos_start"])
    bt_hold, _ = strategy.backtest_all(df, fcs, cfg, macro_models, s["holdout_start"])
    tabs = [bt_tab.assign(sample="1996+"), bt_hold.assign(sample="holdout 2018+")]
    eq = {k: v["net"] for k, v in bts.items()}
    if gauge is not None:
        firm_models = list(forecast.FIRM_MODELS) + ["sector_dd", "creditcast", "ebp"]
        bt_f, bts_f = strategy.backtest_all(df, fcs, cfg, firm_models, s["firm_oos_start"])
        tabs.append(bt_f.assign(sample="firm era 2014+"))
        eq.update({f"{k} (2014+)": v["net"] for k, v in bts_f.items()})
    bt_all = pd.concat(tabs).reset_index()
    bt_all.to_csv(rep / "backtests.csv", index=False, float_format="%.5g")
    pd.DataFrame(eq).to_csv(rep / "strategy_returns.csv", index_label="month", float_format="%.6g")
    pos = pd.DataFrame({k: v["pos"] for k, v in bts.items() if k.startswith(("sign:", "trend", "momentum"))})
    pos.to_csv(rep / "positions.csv", index_label="month", float_format="%.0f")

    keep = [k for k in fcs if k[1] in (3, 12)]
    fc_long = pd.concat([fcs[k].assign(target=k[0], h=k[1], model=k[2]) for k in keep])
    fc_long.to_csv(rep / "forecasts.csv.gz", index_label="date", float_format="%.5g")

    summary = {"as_of": df["baa"].dropna().index[-1].strftime("%Y-%m-%d"), "headline": HEADLINE}
    if gauge is not None:
        gauge.to_csv(rep / "firm_gauge.csv", index_label="month", float_format="%.5g")
        val = validate.collapse_auc(panel)
        val_pre = validate.collapse_auc(panel, end=s["holdout_start"])
        val.assign(sample="all").pipe(lambda v: pd.concat([v, val_pre.assign(sample="pre-2018")])).to_csv(
            rep / "validation_auc.csv", index=False, float_format="%.4g")
        validate.decile_hit_rates(panel).to_csv(rep / "validation_deciles.csv", index=False, float_format="%.4g")
        last = panel[panel["month"] == panel["month"].max()]
        last[["ticker", "cik", "dd_kmv", "dd_naive", "lev", "sigma_e", "E", "F"]].to_csv(
            rep / "firms_latest.csv", index=False, float_format="%.5g")
        panel[["month", "ticker", "dd_kmv", "dd_naive", "lev"]].to_csv(
            rep / "firm_dd.csv.gz", index=False, float_format="%.4g")
        summary["firms_latest"] = int(len(last))
        summary["firms_total"] = int(panel["ticker"].nunique())
    (rep / "summary.json").write_text(json.dumps(summary, indent=2))
    return {"scores": allscores, "backtests": bt_all}


def _score_rows(fc, t, h, m, label, s):
    rows = []
    for period, sub in (("full", fc), ("pre_holdout", fc[fc.index < s["holdout_start"]]),
                        ("holdout", fc[fc.index >= s["holdout_start"]])):
        if len(sub.dropna()) < 12:
            continue
        tt, p = forecast.clark_west(sub, h)
        rows.append({"target": t, "h": h, "model": m, "label": label, "period": period, "n": len(sub.dropna()),
                     "start": sub.index[0].strftime("%Y-%m"), "r2_os": forecast.r2_os(sub), "cw_t": tt, "cw_p": p})
    return pd.DataFrame(rows)


__all__ = ["download", "build_firms", "study"]
