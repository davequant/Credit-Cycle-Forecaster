<p align="center">
  <a href="https://creditcast.streamlit.app/"><img src="docs/images/creditcast-banner.png" alt="CreditCast: reading the credit cycle from the equity market" width="100%"></a>
</p>

<p align="center">
  <a href="https://creditcast.streamlit.app/"><b>Live app: creditcast.streamlit.app</b></a> ·
  <a href="notebooks/creditcast_walkthrough.ipynb">Walkthrough notebook</a> ·
  <a href="#results">Results</a> ·
  <a href="#limitations">Limitations</a>
</p>

# CreditCast: Credit Cycle Forecaster

CreditCast computes a Merton distance to default (DD) for about 1,650 US non-financial companies every
month since 2010. It uses free, point-in-time SEC filings and Yahoo prices, adds a sector-wide DD from
the Fed's Z.1 accounts back to 1986, and rolls both into a gauge of the credit cycle. It then tests that
gauge honestly. Does it forecast corporate bond spreads out of sample? Does a rule that switches between a
high-yield bond fund and Treasuries beat buy-and-hold after costs, and does it beat the best public
benchmark?

The short answer: the gauge reads the cycle well and the firm-level version forecasts 12-month spread
changes. **No timing rule beats buy-and-hold with statistical confidence**, and a simple public
spread-momentum rule did better than ours. The README and the app say so plainly.

> Research code, not investment advice. Results are backtests on public data with the biases listed under
> [Limitations](#limitations).

## Contents

- [What it does](#what-it-does)
- [Quick start](#quick-start)
- [Results](#results)
- [App tour](#app-tour)
- [Deploying the app](#deploying-the-app)
- [Method](#method)
- [Data](#data)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)

## What it does

Merton's insight is that a company's equity is a call option on its assets, struck at its debt. From the
stock's price and volatility you can back out how many standard deviations the firm's assets sit above the
point where it defaults. That number is the distance to default, and `N(−DD)` is a default probability.

| Piece | What it adds over the textbook version |
|---|---|
| Firm DD panel | KMV iterative solve **and** the Bharath–Shumway naive form, for every firm with $500m+ liabilities, from SEC XBRL frames used only 90 days after period end (no look-ahead) |
| Same-firm DD change | The median 3-month DD change across the *same* firms, so the gauge isn't moved by the XBRL phase-in of smaller filers |
| Sector DD | Whole non-financial corporate sector from Fed Z.1, lagged 75 days for release, rolled forward daily with the S&P 500 |
| Spread vs fundamentals gap | Baa spread minus what an expanding-window fit on sector DD implies |
| Forecast race | 11 macro and 6 firm models against a random walk or the historical mean, scored by out-of-sample R² and Clark–West tests, with a 2018+ holdout |
| Timing rules | HY fund vs Treasury fund each month, 2-day execution lag, 10 bp per switch, compared with buy-and-hold, a 10-month trend rule and the spread-momentum rule from the strongest public study |
| Honest statistics | Deflated Sharpe ratio and a paired block bootstrap for every rule against buy-and-hold |
| Firm validation | Does a low DD find firms whose stock collapses 50%+ within a year? AUC against simpler scores |
| Live ledger | Each month's calls are appended to `reports/ledger.csv` by a GitHub Action, so the forecast record can't be rewritten later |

## Quick start

You need Python 3.11 or newer and about 2 GB of free disk. One command sets up a virtual environment,
downloads everything and runs the full study (the first run takes about an hour, mostly the firm panel):

```bash
git clone https://github.com/davequant/credit-cycle-forecaster.git
cd credit-cycle-forecaster
make all
```

The SEC asks automated clients to identify themselves. CreditCast sends a generic name by default. To send
your own, set the variable first (for example `export SEC_USER_AGENT="Your Name you@example.com"`, or
`set SEC_USER_AGENT=...` on Windows).

Individual steps:

| Command | What it does |
|---|---|
| `make setup` | Create `.venv` and install the package with app and dev extras |
| `make data` | Download FRED, Fed, Yahoo and SEC data into `data/` (never committed) |
| `make firms` | Build the monthly firm DD panel |
| `make study` | Forecast race, backtests and validation, written to `reports/` |
| `make page` | Rebuild the results page from `reports/` (no download needed) |
| `make app` | Run the Streamlit app locally |
| `make notebook` | Re-run the walkthrough notebook |
| `make test` / `make lint` | Tests and ruff |

`reports/` is committed, so the page, the app and the notebook all work straight after cloning.

## Results

Data to November 2026. Macro forecasts are out of sample from January 1996, firm-gauge forecasts from
2016 (the panel starts in 2010 and the models need a training window).

**Forecasting the Baa spread and high-yield returns** (out-of-sample R², Clark–West p-value)

| Model | Target | Horizon | R²OS | p | Holdout 2018+ |
|---|---|---|---|---|---|
| Firm gauge (median DD, same-firm change, gap) | Baa spread change | 12 months | **+25.3%** | 0.041 | +45.5% |
| Firm gauge | HY minus Treasury return | 12 months | +10.7% | 0.050 | |
| Firm gauge | Baa spread change | 3 months | +10.6% | 0.046 | |
| Sector DD | Baa spread change | 12 months | +4.0% | 0.026 | +36% |
| CreditCast macro (sector DD, change, gap) | Baa spread change | 3 months | −7.6% | 0.52 | |

At 3 months almost no macro model beats a random walk for the spread, which matches the strongest
published work. The firm gauge is the promising piece, but it rests on about ten years of data (112
forecasts).

**Timing high yield, net of 10 bp per switch, 1996–2026**

| Rule | Sharpe | CAGR | Max drawdown | Bootstrap p vs buy-and-hold |
|---|---|---|---|---|
| Buy and hold HY (VWEHX) | 0.49 | 5.7% | −29% | |
| CreditCast sign rule (pre-registered headline) | 0.57 | 5.6% | **−14%** | 0.31 |
| Spread-momentum rule (public benchmark) | **0.66** | 5.9% | −18% | 0.16 |
| Fed excess bond premium | 0.62 | 5.8% | | 0.24 |
| 10-month trend rule | 0.55 | 5.3% | | 0.33 |

CreditCast halved the worst drawdown, but the Sharpe gain is not significant and the momentum rule did
better. In the 2018+ holdout nothing beat buy-and-hold (Sharpe 0.25; CreditCast 0.10). Since 2016 the firm
gauge's switching rule earned a Sharpe of 0.42 against 0.46 for buy-and-hold: better forecasts have not yet
turned into better trading.

**Firm-level validation**: firms in the lowest DD decile saw their stock fall 50%+ within a year 23% of the
time, against 1.3% in the top decile. The KMV DD scores an AUC of 0.73, but stock volatility alone scores
0.76, so most of DD's ranking power comes from volatility.

## App tour

The app has two pages. **Results** is the interactive results page, and **Dashboard** lets you explore the
gauge, any firm and any timing rule.

| | |
|---|---|
| ![Header](docs/images/app-1-header.png) | ![Today's reading](docs/images/app-2-today.png) |
| **Today**: the gauge and this month's calls | |
| ![Verdicts](docs/images/app-3-verdicts.png) | ![Credit cycle chart](docs/images/app-4-cycle.png) |
| **Verdicts**: what held up and what didn't | **The cycle**: Baa spread against sector and firm DD |
| ![Forecast race](docs/images/app-5-forecast-race.png) | ![Timing](docs/images/app-6-timing.png) |
| **Forecast race** by target and horizon | **Timing**: backtest table, equity and drawdowns |
| ![Firm evidence](docs/images/app-7-firm-evidence.png) | ![Credit Clock](docs/images/app-8-dashboard-clock.png) |
| **Firm evidence**: deciles, AUC and coverage | **Dashboard, Credit Clock** |
| ![Firm Explorer](docs/images/app-9-dashboard-firms.png) | ![Timing Lab](docs/images/app-10-dashboard-timing.png) |
| **Dashboard, Firm Explorer**: any firm's DD | **Dashboard, Timing Lab** |

## Deploying the app

The app runs on Streamlit Community Cloud from the committed `reports/`, so it needs no data download.

1. Make sure the repository is **public** (GitHub → Settings → General → Danger Zone → Change visibility).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **Create app** → **Deploy a public app from GitHub**.
4. Repository `davequant/credit-cycle-forecaster`, branch `main`, main file path `streamlit_app.py`.
5. Under **App URL**, type `creditcast`, then click **Deploy**. The first build takes a few minutes.

The `monthly-ledger` GitHub Action refreshes the ledger at the start of each month, and the app redeploys
on every push.

## Method

**Distance to default.** The KMV default point is current liabilities plus half of long-term liabilities.
Equity value is shares outstanding (restated for later splits) times the close. For each month-end the KMV
form inverts the Black–Scholes call over the past 252 trading days to get daily asset values, re-estimates
asset volatility, and repeats until it converges. The naive form uses `V = E + F` and
`σV = E/V·σE + F/V·(0.05 + 0.25σE)`.

**Point in time.** A balance sheet becomes usable 90 days after its period end (the 10-K deadline). Fed Z.1
totals are lagged 75 days and the excess bond premium one month, and bank lending standards are used 45
days after the survey quarter. Sheets older than 455 days are dropped. Tests in `tests/test_lookahead.py`
check that no forecast uses data from after its date.

**Forecasts.** Each model is an expanding-window OLS fitted only on data known at the time. For an h-month
target the last h months are left out of training. Spread changes are scored against no change, returns
against their historical mean. Clark–West tests use Newey–West errors.

**Timing.** At each month-end the sign rule holds the HY fund if the forecast 3-month HY-minus-Treasury
return is positive, otherwise the Treasury fund. Trades execute two trading days later and pay 10 bp per
switch. `sign:creditcast` was fixed as the headline before the first backtest was run.

## Data

All free and public. Nothing downloaded is committed.

| Source | Series |
|---|---|
| FRED | Moody's Baa–10-year spread (daily, 1986+), Treasury yields, T-bills, NBER recessions, Fed Z.1 corporate equity and debt, SLOOS, VIX |
| Federal Reserve | Gilchrist–Zakrajšek spread and excess bond premium |
| Yahoo Finance | VWEHX (HY fund), VFITX and VUSTX (Treasury funds), HYG, JNK, the S&P 500 and each firm's daily prices |
| SEC EDGAR | XBRL frames for liabilities, current liabilities, equity and shares, and the submissions index for ticker and industry |

## Repository layout

```
configs/default.toml     every parameter of the study
src/ccast/
  data/sources.py        FRED, Fed, Yahoo and SEC downloads with caching
  universe.py            SEC balance sheets and the firm universe
  merton.py              naive and KMV distance to default
  firms.py               monthly firm panel and the firm gauge
  sector.py              sector-wide DD from Fed Z.1
  dataset.py             monthly study dataset
  forecast.py            models, forecast race, Clark–West
  strategy.py            timing rules, deflated Sharpe, block bootstrap
  validate.py            AUC and decile tests
  ledger.py              monthly live calls
  webpage.py, pipeline.py, cli.py
web/results_page.html    the results page template
streamlit_app.py, views/ the Streamlit app
reports/                 committed study outputs
notebooks/               walkthrough notebook
tests/                   pytest suite
```

## Limitations

- **Survivorship.** Yahoo only serves tickers that still trade, so many firms that defaulted or were taken
  over are missing. `reports/coverage.csv` shows we price about 80% of the liabilities of qualifying SEC
  filers in recent quarters and less in 2009–2011. This likely makes the firm gauge look calmer than the
  true market in bad years.
- **Restated filings.** SEC frames carry the latest filed value for each quarter, so a later restatement can
  replace the number a reader saw at the time.
- **Short firm history.** Firm-gauge forecasts start in 2016: about ten years, one real credit shock
  (2020) and 112 monthly forecasts. Promising, not proven.
- **Multiple testing.** Many models, targets and horizons were tried. The deflated Sharpe ratio and the
  pre-registered headline rule guard against this, but small p-values in the forecast race should still be
  read with care.
- **Fund proxies.** Mutual funds stand in for the HY and Treasury indices, so returns include fund fees and
  the fund manager's own choices.
- **Moody's Baa is investment grade.** The spread target is the lowest investment-grade bucket, not high
  yield; HY returns come from the fund.
