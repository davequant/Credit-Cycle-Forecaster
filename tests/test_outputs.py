"""The committed reports are complete and the results page builds from them alone."""

import json

import pandas as pd

from ccast.config import load_config
from ccast.webpage import PLACEHOLDER, build_page_data, render_page


def test_reports_are_consistent():
    cfg = load_config()
    rep = cfg["paths"]["reports"]
    bt = pd.read_csv(rep / "backtests.csv")
    assert {"1996+", "holdout 2018+"} <= set(bt["sample"])
    assert "sign:creditcast" in set(bt["strategy"])
    sc = pd.read_csv(rep / "scores.csv")
    assert sc["r2_os"].between(-50, 1).all()
    assert json.loads((rep / "summary.json").read_text())["headline"] == "sign:creditcast"


def test_page_renders():
    cfg = load_config()
    html = render_page(cfg)
    assert PLACEHOLDER not in html and "CreditCast" in html
    d = build_page_data(cfg)
    assert d["backtests"] and d["scores"] and d["hist"]["dates"]
