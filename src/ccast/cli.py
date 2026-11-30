"""Command line: `ccast download | firms | study | ledger | page | app`."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from .config import load_config


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="ccast", description="CreditCast: credit cycle and high-yield forecasting")
    ap.add_argument("command", choices=["download", "firms", "study", "ledger", "page", "app", "all"])
    ap.add_argument("--config", default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config(a.config)
    from . import pipeline

    if a.command in ("download", "all"):
        pipeline.download(cfg)
    if a.command in ("firms", "all"):
        pipeline.build_firms(cfg)
    if a.command in ("study", "all"):
        pipeline.study(cfg)
    if a.command in ("page", "all"):
        from .webpage import build_page

        out = Path(cfg["root"]) / "web" / "build" / "index.html"
        build_page(cfg, out)
        print(f"wrote {out}")
    if a.command == "ledger":
        from .ledger import append

        print(append(cfg).tail(3).to_string())
    if a.command == "app":
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(Path(cfg["root"]) / "streamlit_app.py")])
