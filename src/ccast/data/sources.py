"""Downloads from free public sources, cached as files under data/.

Sources
-------
FRED              Moody's Baa/Aaa spreads, Treasury yields, T-bills, recessions, Fed Z.1 corporate totals
Federal Reserve   Gilchrist-Zakrajsek spread and excess bond premium (monthly CSV)
Yahoo Finance     daily prices: high-yield and Treasury mutual funds, ETFs, the S&P 500 and each firm
SEC EDGAR         XBRL "frames" (one value per company per quarter for a balance-sheet item) and the
                  submissions index (ticker, exchange and industry code of each company)

Nothing downloaded is committed to the repository.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

import pandas as pd
import requests

from ..config import sec_user_agent

log = logging.getLogger(__name__)

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
EBP_URL = "https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv"
FRAMES_URL = "https://data.sec.gov/api/xbrl/frames/{tax}/{concept}/{unit}/CY{q}{inst}.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{:010d}.json"

# Items pulled for every quarter: (taxonomy, concept, unit, instant?). Many filers never tag total
# liabilities, so it is rebuilt from total liabilities-and-equity minus equity when missing. Shares
# come from the cover page (dei), else the balance sheet, else basic weighted-average shares from
# the income statement (which multi-class filers such as Ford always report).
FRAMES = {
    "liabilities": ("us-gaap", "Liabilities", "USD", True),
    "liabilities_current": ("us-gaap", "LiabilitiesCurrent", "USD", True),
    "liab_and_equity": ("us-gaap", "LiabilitiesAndStockholdersEquity", "USD", True),
    "equity_total": ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", "USD", True),
    "equity_parent": ("us-gaap", "StockholdersEquity", "USD", True),
    "shares_dei": ("dei", "EntityCommonStockSharesOutstanding", "shares", True),
    "shares_bs": ("us-gaap", "CommonStockSharesOutstanding", "shares", True),
    "shares_wavg": ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic", "shares", False),
}


def _fresh(path: Path, max_age_days: float | None) -> bool:
    if not path.exists():
        return False
    if max_age_days is None:
        return True
    return (time.time() - path.stat().st_mtime) < max_age_days * 86400


# ----------------------------------------------------------------------------------------- FRED
def fred(series: str, data_dir: Path, refresh_days: float | None = 1.0) -> pd.Series:
    path = Path(data_dir) / "fred" / f"{series}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not _fresh(path, refresh_days):
        for attempt in range(4):
            try:
                # FRED's CSV endpoint times out on custom user agents, so keep requests' default.
                r = requests.get(FRED_URL.format(series), timeout=60)
                r.raise_for_status()
                path.write_text(r.text)
                break
            except requests.RequestException as e:
                if attempt == 3:
                    if path.exists():
                        log.warning("FRED %s refresh failed (%s); using cache", series, e)
                        break
                    raise
                time.sleep(2 ** attempt)
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    s = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    s.name = series
    return s


def ebp(data_dir: Path, refresh_days: float | None = 7.0) -> pd.DataFrame:
    """Gilchrist-Zakrajsek spread, excess bond premium and recession probability, month-start index."""
    path = Path(data_dir) / "fed" / "ebp.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not _fresh(path, refresh_days):
        try:
            r = requests.get(EBP_URL, timeout=60)
            r.raise_for_status()
            path.write_text(r.text)
        except requests.RequestException as e:
            if not path.exists():
                raise
            log.warning("EBP refresh failed (%s); using cache", e)
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df.apply(pd.to_numeric, errors="coerce")


# ---------------------------------------------------------------------------------------- Yahoo
def yahoo(tickers: list[str], data_dir: Path, start: str = "1980-01-01", refresh_days: float | None = 1.0,
          batch: int = 80) -> dict[str, pd.DataFrame]:
    """Daily Close (split-adjusted), Adj Close (split and distribution adjusted) and split factors.

    One parquet-free CSV per ticker under data/yahoo/. Tickers Yahoo does not know are recorded in
    data/yahoo/_missing.txt so they are not requested again.
    """
    import yfinance as yf

    d = Path(data_dir) / "yahoo"
    d.mkdir(parents=True, exist_ok=True)
    miss_path = d / "_missing.txt"
    missing = set(miss_path.read_text().split()) if miss_path.exists() else set()
    want = [t for t in tickers if t not in missing and not _fresh(d / f"{_safe(t)}.csv", refresh_days)]
    for i in range(0, len(want), batch):
        chunk = want[i:i + batch]
        log.info("Yahoo: %d-%d of %d", i + 1, i + len(chunk), len(want))
        for attempt in range(3):
            try:
                raw = yf.download(chunk, start=start, auto_adjust=False, actions=True, progress=False,
                                  group_by="ticker", threads=True)
                break
            except Exception as e:  # network hiccups: back off and retry
                log.warning("Yahoo batch failed (%s), retrying", e)
                time.sleep(5 * (attempt + 1))
        else:
            continue
        for t in chunk:
            try:
                sub = raw[t] if len(chunk) > 1 else raw.droplevel(0, axis=1) if isinstance(raw.columns, pd.MultiIndex) else raw
            except KeyError:
                missing.add(t)
                continue
            sub = sub.dropna(subset=["Close"]) if "Close" in sub else pd.DataFrame()
            if sub.empty:
                missing.add(t)
                continue
            out = pd.DataFrame({"close": sub["Close"], "adj_close": sub["Adj Close"],
                                "split": sub.get("Stock Splits", 0.0)})
            out.index = pd.DatetimeIndex(out.index).tz_localize(None)
            out.to_csv(d / f"{_safe(t)}.csv", float_format="%.6g")
        miss_path.write_text("\n".join(sorted(missing)))
    out = {}
    for t in tickers:
        p = d / f"{_safe(t)}.csv"
        if p.exists():
            out[t] = pd.read_csv(p, index_col=0, parse_dates=True)
    return out


def _safe(t: str) -> str:
    return t.replace("^", "_").replace("/", "-")


# ------------------------------------------------------------------------------------------ SEC
class _Sec:
    """Polite SEC client: identifies itself and stays under the published rate limit."""

    def __init__(self, cfg: dict):
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": sec_user_agent(cfg), "Accept-Encoding": "gzip, deflate"})
        self.gap = 1.0 / float(cfg["sec"]["requests_per_second"])
        self.lock = threading.Lock()
        self.last = 0.0

    def get(self, url: str) -> requests.Response | None:
        for attempt in range(5):
            with self.lock:
                wait = self.last + self.gap - time.time()
                if wait > 0:
                    time.sleep(wait)
                self.last = time.time()
            try:
                r = self.s.get(url, timeout=90)
            except requests.RequestException:
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 404:
                return None
            if r.status_code in (429, 503):
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            return r
        raise RuntimeError(f"SEC request kept failing: {url}")


def quarters(first: str, last: pd.Timestamp | None = None) -> list[str]:
    last = last or (pd.Timestamp.today() - pd.Timedelta(days=45))
    return [f"{p.year}Q{p.quarter}" for p in pd.period_range(pd.Period(first, "Q"), pd.Period(last, "Q"))]


def sec_frames(cfg: dict, refresh_recent: int = 3) -> pd.DataFrame:
    """Long table: cik, quarter, item, value, period end and accession, for every frame item.

    Frames carry the latest filed value for each company and calendar quarter. Filing dates are not
    in frames, so a value is treated as usable only `filing_lag_days` after its period end (the 10-K
    deadline), which never uses a number before it could have been read.
    """
    d = Path(cfg["paths"]["data"]) / "sec" / "frames"
    d.mkdir(parents=True, exist_ok=True)
    sec = _Sec(cfg)
    qs = quarters(cfg["sec"]["first_quarter"])
    rows = []
    for item, (tax, concept, unit, inst) in FRAMES.items():
        for k, q in enumerate(qs):
            path = d / f"{item}_{q}.json"
            recent = k >= len(qs) - refresh_recent
            if not path.exists() or (recent and not _fresh(path, 7)):
                r = sec.get(FRAMES_URL.format(tax=tax, concept=concept, unit=unit, q=q, inst="I" if inst else ""))
                path.write_text(r.text if r is not None else '{"data": []}')
            data = json.loads(path.read_text()).get("data", [])
            if not data:
                continue
            f = pd.DataFrame(data)[["cik", "end", "val", "accn"]]
            f["item"], f["quarter"] = item, q
            rows.append(f)
    out = pd.concat(rows, ignore_index=True)
    out["end"] = pd.to_datetime(out["end"])
    return out


def sec_submissions(cfg: dict, ciks: list[int], workers: int = 4) -> pd.DataFrame:
    """Ticker, exchange, SIC industry code and name for each CIK (cached as one small JSON each)."""
    from concurrent.futures import ThreadPoolExecutor

    d = Path(cfg["paths"]["data"]) / "sec" / "submissions"
    d.mkdir(parents=True, exist_ok=True)
    sec = _Sec(cfg)

    def one(cik: int) -> dict:
        path = d / f"{cik}.json"
        if not path.exists():
            r = sec.get(SUBMISSIONS_URL.format(cik))
            if r is None:
                rec = {"cik": cik}
            else:
                j = r.json()
                rec = {"cik": cik, "name": j.get("name"), "tickers": j.get("tickers", []),
                       "exchanges": j.get("exchanges", []), "sic": j.get("sic"),
                       "sic_desc": j.get("sicDescription"), "category": j.get("category")}
            path.write_text(json.dumps(rec))
        return json.loads(path.read_text())

    with ThreadPoolExecutor(workers) as ex:
        recs = list(ex.map(one, ciks))
    return pd.DataFrame(recs)


__all__ = ["fred", "ebp", "yahoo", "sec_frames", "sec_submissions", "quarters"]
