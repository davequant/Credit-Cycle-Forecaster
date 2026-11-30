"""Streamlit dashboard: Credit Clock, Firm Explorer and Timing Lab over the saved study."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ccast.config import load_config
from ccast.forecast import FIRM_MODELS, MACRO_MODELS

cfg = load_config()
REP = Path(cfg["paths"]["reports"])
TEMPLATE = "plotly_dark"
AMBER, ROSE, NAVY, GREY = "#fbbf24", "#fb7185", "#7f9bd1", "#8fa3c8"
LABELS = {k: v[1] for k, v in {**MACRO_MODELS, **FIRM_MODELS}.items()}
LABELS.update({"combination": "Equal-weight combination", "buy_hold": "Buy and hold HY",
               "treasuries": "Treasuries only", "trend": "10-month trend rule",
               "momentum_rule": "Spread-momentum carry rule"})


def lay(fig: go.Figure, h: int = 420, **kw) -> go.Figure:
    fig.update_layout(template=TEMPLATE, height=h, margin=dict(l=50, r=20, t=30, b=40),
                      legend=dict(orientation="h", y=-0.18), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", **kw)
    # Drag zooms time only, so a twin axis can't be panned away from the spread it is compared with.
    fig.update_yaxes(fixedrange=True)
    if "yaxis2" in kw:
        fig.update_layout(yaxis2_fixedrange=True)
    return fig


@st.cache_data(ttl=3600)
def load():
    m = pd.read_csv(REP / "monthly.csv", index_col=0, parse_dates=True)
    bt = pd.read_csv(REP / "backtests.csv")
    rets = pd.read_csv(REP / "strategy_returns.csv", index_col=0, parse_dates=True)
    fd = pd.read_csv(REP / "firm_dd.csv.gz", parse_dates=["month"]) if (REP / "firm_dd.csv.gz").exists() else None
    fl = pd.read_csv(REP / "firms_latest.csv") if (REP / "firms_latest.csv").exists() else None
    return m, bt, rets, fd, fl


def rec_shading(fig, m):
    r = m["recession"].fillna(0)
    on = None
    for t, v in r.items():
        if v == 1 and on is None:
            on = t
        if v == 0 and on is not None:
            fig.add_vrect(x0=on, x1=t, fillcolor=ROSE, opacity=0.10, line_width=0)
            on = None


m, bt, rets, fd, fl = load()
st.title("CreditCast dashboard")
tab1, tab2, tab3 = st.tabs(["Credit Clock", "Firm Explorer", "Timing Lab"])

with tab1:
    st.caption("Where the credit cycle stands, from the sector-wide and firm-level distance to default.")
    last = m.dropna(subset=["sector_dd"]).iloc[-1]
    c = st.columns(4)
    c[0].metric("Baa spread", f"{last['baa']:.2f}%", f"{last['d3_baa']:+.2f} over 3 months", delta_color="inverse")
    c[1].metric("Sector distance to default", f"{last['sector_dd']:.1f}", f"{last['d3_sector_dd']:+.1f} over 3 months")
    c[2].metric("Spread vs fundamentals gap", f"{last['gap']:+.2f} pp")
    if "firm_breadth" in m and np.isfinite(last.get("firm_breadth", np.nan)):
        c[3].metric("Distress breadth (DD < 2)", f"{last['firm_breadth']:.1%}")
    pct = (m["sector_dd"].dropna() < last["sector_dd"]).mean()
    st.write(f"Sector distance to default is higher than in **{pct:.0%}** of months since 1986. "
             "High readings have historically been followed by wider spreads (complacency), low readings by recovery.")
    fig = go.Figure()
    rec_shading(fig, m)
    fig.add_trace(go.Scatter(x=m.index, y=m["baa"], name="Baa spread (%)", line=dict(color=AMBER)))
    fig.add_trace(go.Scatter(x=m.index, y=m["sector_dd"], name="Sector DD (right)", yaxis="y2",
                             line=dict(color=ROSE, dash="dot")))
    if "firm_dd_median" in m:
        fig.add_trace(go.Scatter(x=m.index, y=m["firm_dd_median"], name="Median firm DD (right)", yaxis="y2",
                                 line=dict(color=NAVY)))
    lay(fig, 460, yaxis2=dict(overlaying="y", side="right", autorange="reversed", title="DD (reversed)", dtick=5))
    st.plotly_chart(fig, width="stretch")
    if "firm_breadth" in m:
        f2 = go.Figure(go.Scatter(x=m.index, y=m["firm_breadth"], fill="tozeroy", line=dict(color=ROSE),
                                  name="Share of firms with DD < 2"))
        st.plotly_chart(lay(f2, 300, yaxis_tickformat=".0%"), width="stretch")

with tab2:
    if fd is None:
        st.info("The firm panel has not been built. Run `make firms study`.")
    else:
        st.caption("KMV distance to default for every firm in the panel, month-ends since 2010.")
        tick = st.selectbox("Firm", sorted(fd["ticker"].unique()), index=None, placeholder="Search a ticker")
        if tick:
            g = fd[fd["ticker"] == tick].set_index("month")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=g.index, y=g["dd_kmv"], name="KMV DD", line=dict(color=AMBER)))
            fig.add_trace(go.Scatter(x=g.index, y=g["dd_naive"], name="Naive DD", line=dict(color=NAVY, dash="dot")))
            med = fd.groupby("month")["dd_kmv"].median()
            fig.add_trace(go.Scatter(x=med.index, y=med.values, name="Market median", line=dict(color=GREY, width=1)))
            fig.add_hline(y=2, line_dash="dash", line_color=ROSE)
            st.plotly_chart(lay(fig, 420), width="stretch")
        if fl is not None:
            st.subheader("Closest to default today")
            show = fl.sort_values("dd_kmv").head(25).copy()
            show["equity_$bn"] = show["E"] / 1e9
            show["default_point_$bn"] = show["F"] / 1e9
            st.dataframe(show[["ticker", "dd_kmv", "dd_naive", "lev", "sigma_e", "equity_$bn", "default_point_$bn"]]
                         .round(2), hide_index=True, width="stretch")

with tab3:
    st.caption("Hold the high-yield fund or switch to Treasuries each month. Net of switching costs.")
    sample = st.radio("Sample", sorted(bt["sample"].unique()), horizontal=True)
    t = bt[bt["sample"] == sample].copy()
    t["name"] = [s if ":" not in s else f"{s.split(':')[0]}: {LABELS.get(s.split(':')[1], s)}" for s in t["strategy"]]
    st.dataframe(t[["name", "sharpe", "cagr", "vol", "max_dd", "worst_month", "time_in_hy", "switches_per_year",
                    "p_vs_buy_hold"]].sort_values("sharpe", ascending=False).round(3),
                 hide_index=True, width="stretch")
    pick = st.multiselect("Equity curves", list(rets.columns), default=[c for c in ["buy_hold", "sign:creditcast", "trend"]
                                                                       if c in rets.columns])
    fig = go.Figure()
    for k in pick:
        r = rets[k].dropna()
        fig.add_trace(go.Scatter(x=r.index, y=(1 + r).cumprod(), name=k))
    st.plotly_chart(lay(fig, 440, yaxis_type="log"), width="stretch")
