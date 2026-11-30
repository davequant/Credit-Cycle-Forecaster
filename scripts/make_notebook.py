"""Write notebooks/creditcast_walkthrough.ipynb (then run `make notebook` to execute it in place)."""

from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# CreditCast walkthrough

This notebook retraces the study from the saved outputs in `reports/`, so it runs without any download.
To rebuild those outputs from scratch run `make all` (set `SEC_USER_AGENT` to your name and email first).

1. Merton's idea in a few lines of code
2. The sector-wide and firm-level distance to default
3. The forecast race
4. Timing high yield after costs
5. Firm-level validation
""")
code("""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from ccast import merton
plt.style.use("dark_background")
REP = Path("..") / "reports" if Path("../reports").exists() else Path("reports")
m = pd.read_csv(REP / "monthly.csv", index_col=0, parse_dates=True)
""")
md("""
## 1. Equity is a call option on the firm

A firm with $5bn of equity, a $6bn default point and 42% stock volatility, using the Bharath–Shumway naive form
and its default probability `N(-DD)`:
""")
code("""
dd, sv = merton.naive_dd(E=5.0, F=6.0, sigma_e=0.42, mu=0.04)
print(f"distance to default {float(dd):.2f}, asset volatility {float(sv):.1%}, 1-year PD {float(merton.pd_from_dd(dd)):.2%}")
""")
md("## 2. The credit cycle from the equity market")
code("""
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(m.index, m["baa"], color="#fbbf24", label="Baa spread (%)")
ax2 = ax.twinx()
ax2.plot(m.index, m["sector_dd"], color="#fb7185", ls=":", label="sector DD")
ax2.plot(m.index, m["firm_dd_median"], color="#7f9bd1", label="median firm DD")
ax2.invert_yaxis()
ax.set_title("Baa spread against distance to default (right axis reversed)")
fig.legend(loc="upper left"); plt.show()
print(m[["baa", "sector_dd", "firm_dd_median"]].corr().round(2))
""")
md("""
## 3. Forecast race

Out-of-sample R² against no change (spread) or the historical mean (returns), with Clark–West p-values.
Macro models forecast from 1996, firm-gauge models from 2016.
""")
code("""
sc = pd.read_csv(REP / "scores.csv")
view = sc[(sc.period == "full") & (sc.target.isin(["spread", "hy_vs_tsy"])) & (sc.h.isin([3, 12]))]
view.pivot_table(index=["family", "model"], columns=["target", "h"], values="r2_os").round(3)
""")
md("## 4. Timing high yield after costs")
code("""
bt = pd.read_csv(REP / "backtests.csv")
cols = ["strategy", "sharpe", "cagr", "max_dd", "worst_month", "time_in_hy", "switches_per_year", "p_vs_buy_hold"]
bt[bt["sample"] == "1996+"][cols].sort_values("sharpe", ascending=False).head(12).round(3)
""")
code("""
r = pd.read_csv(REP / "strategy_returns.csv", index_col=0, parse_dates=True)
fig, ax = plt.subplots(figsize=(11, 4))
for k, c in [("buy_hold", "#8f93ab"), ("sign:creditcast", "#fbbf24"), ("momentum_rule", "#5fb3e0")]:
    ax.plot((1 + r[k].dropna()).cumprod(), label=k, color=c)
ax.set_yscale("log"); ax.legend(); ax.set_title("Growth of $1, net of 10 bp per switch"); plt.show()
""")
md("## 5. Does a low distance to default find firms in trouble?")
code("""
dec = pd.read_csv(REP / "validation_deciles.csv")
print(pd.read_csv(REP / "validation_auc.csv").round(3).to_string(index=False))
dec.plot.bar(x="decile", y="collapse_rate", legend=False, color="#fb7185", figsize=(8, 3),
             title="Share of firms whose stock falls 50%+ within 12 months"); plt.show()
""")
md("""
## Takeaways

* Distance to default reads the cycle well and the CreditCast rule roughly halved the worst high-yield drawdown since 1996,
  but no timing rule beats buy-and-hold with statistical confidence, and the public spread-momentum rule did better.
* The firm-level gauge is the most promising piece: it forecasts 12-month spread changes out of sample since 2016,
  on only ten years of data.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "creditcast_walkthrough.ipynb"
nbf.write(nb, out)
print(out)
