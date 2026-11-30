"""Build the results page: one self-contained HTML file with every number inlined from reports/.

The same page is the Streamlit app's home view and the static page from `make page`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .forecast import FIRM_MODELS, MACRO_MODELS

PLACEHOLDER = "__CCAST_DATA__"
TEMPLATE = Path(__file__).resolve().parents[2] / "web" / "results_page.html"
STRATEGY_LABELS = {"buy_hold": "Buy and hold HY", "treasuries": "Treasuries only", "trend": "10-month trend rule",
                   "momentum_rule": "Spread-momentum carry rule (public benchmark)"}


def _r(x, d=4):
    a = np.round(np.asarray(x, dtype=float), d)
    return [None if not np.isfinite(v) else float(v) for v in a.ravel()]


def _rec(df: pd.DataFrame, d: int = 4) -> list[dict]:
    return json.loads(df.round(d).to_json(orient="records"))


def _dates(idx) -> list[str]:
    return [pd.Timestamp(t).strftime("%Y-%m") for t in idx]


def labels() -> dict:
    lab = {k: v[1] for k, v in {**MACRO_MODELS, **FIRM_MODELS}.items()}
    lab["combination"] = "Equal-weight combination of 9 single signals"
    return lab


def build_page_data(cfg: dict, live: pd.DataFrame | None = None) -> dict:
    rep = Path(cfg["paths"]["reports"])
    lab = labels()
    m = pd.read_csv(rep / "monthly.csv", index_col=0, parse_dates=True)
    D: dict = {"labels": lab, "strategy_labels": STRATEGY_LABELS,
               "summary": json.loads((rep / "summary.json").read_text()),
               "cfg": {"oos_start": cfg["study"]["oos_start"], "holdout_start": cfg["study"]["holdout_start"],
                       "cost_bp": cfg["study"]["switch_cost_bp"], "distress_dd": cfg["merton"]["distress_dd"],
                       "min_liab": cfg["sec"]["min_liabilities_usd"], "lag": cfg["sec"]["filing_lag_days"]}}
    h = m[m.index >= "1986-01-31"]
    cols = ["baa", "ebp", "sector_dd", "gap", "recession", "firm_dd_median", "firm_breadth", "firm_dd_chg3_matched",
            "firm_edf_debt_weighted", "firm_n_firms", "vix"]
    D["hist"] = {"dates": _dates(h.index), **{c: _r(h[c], 4) for c in cols if c in h}}
    sd = m["sector_dd"].dropna()
    last = m.dropna(subset=["baa"]).iloc[-1]
    from .data import sources

    try:
        last_day = sources.fred("BAA10Y", cfg["paths"]["data"], refresh_days=None).dropna().index[-1]
    except Exception:  # offline CI: no cached FRED file, fall back to the month-end
        last_day = m.dropna(subset=["baa"]).index[-1]
    D["now"] = {"date": pd.Timestamp(last_day).strftime("%d %b %Y"), "baa": float(last["baa"]),
                "d3_baa": float(last["d3_baa"]), "sector_dd": float(last["sector_dd"]),
                "sector_dd_pct": float((sd < last["sector_dd"]).mean()), "gap": float(last["gap"]),
                "breadth": float(last.get("firm_breadth", np.nan)), "firm_dd": float(last.get("firm_dd_median", np.nan)),
                "baa_pct": float((m["baa"].dropna() < last["baa"]).mean())}
    D["now"] = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in D["now"].items()}

    sc = pd.read_csv(rep / "scores.csv")
    sc = sc[sc["target"].isin(["spread", "hy_vs_tsy"])]
    D["scores"] = _rec(sc[["family", "target", "h", "model", "period", "n", "start", "r2_os", "cw_t", "cw_p"]], 4)

    bt = pd.read_csv(rep / "backtests.csv")
    D["backtests"] = _rec(bt[["sample", "strategy", "months", "cagr", "vol", "sharpe", "sharpe_gross", "max_dd",
                              "worst_month", "time_in_hy", "switches_per_year", "dsr", "p_vs_buy_hold"]], 4)
    sr = pd.read_csv(rep / "strategy_returns.csv", index_col=0, parse_dates=True)
    keep = [c for c in sr.columns if "(2014+)" not in c]
    D["returns"] = {"dates": _dates(sr.index), **{c: _r(sr[c], 5) for c in keep}}
    fk = [c for c in sr.columns if "(2014+)" in c]
    if fk:
        s2 = sr[fk].dropna(how="all")
        D["returns_firm"] = {"dates": _dates(s2.index), **{c.replace(" (2014+)", ""): _r(s2[c], 5) for c in fk}}
    pos = pd.read_csv(rep / "positions.csv", index_col=0, parse_dates=True)
    D["positions"] = {"dates": _dates(pos.index), **{c: _r(pos[c], 0) for c in pos.columns}}

    if (rep / "validation_auc.csv").exists():
        D["auc"] = _rec(pd.read_csv(rep / "validation_auc.csv"), 4)
        D["deciles"] = _rec(pd.read_csv(rep / "validation_deciles.csv"), 4)
        cov = pd.read_csv(rep / "coverage.csv", parse_dates=["quarter_end"])
        D["coverage"] = {"dates": _dates(cov["quarter_end"]), "sec": _r(cov["sec_firms"], 0),
                         "priced": _r(cov["priced_firms"], 0), "share": _r(cov["liability_share"], 3)}
        fl = pd.read_csv(rep / "firms_latest.csv")
        D["riskiest"] = _rec(fl.sort_values("dd_kmv").head(20).assign(E=lambda d: d.E / 1e9, F=lambda d: d.F / 1e9)
                             [["ticker", "dd_kmv", "dd_naive", "lev", "sigma_e", "E", "F"]], 3)
        D["dd_dist"] = _r(np.histogram(fl["dd_kmv"].clip(-5, 20), bins=50, range=(-5, 20))[0], 0)
    if (rep / "ledger.csv").exists():
        D["ledger"] = _rec(pd.read_csv(rep / "ledger.csv").tail(20), 4)
    if live is not None and len(live):
        D["live"] = _rec(live, 4)
    return D


def render_page(cfg: dict, live: pd.DataFrame | None = None) -> str:
    html = TEMPLATE.read_text()
    data = json.dumps(build_page_data(cfg, live), separators=(",", ":")).replace("</", "<\\/")
    return html.replace(PLACEHOLDER, data)


def build_page(cfg: dict, out: Path, live: pd.DataFrame | None = None) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_page(cfg, live))
    return out
