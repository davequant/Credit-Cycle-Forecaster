"""Load the TOML study configuration into a plain dict with resolved paths."""

from __future__ import annotations

import os
import sys
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "configs" / "default.toml"


def load_config(path: str | Path | None = None) -> dict:
    p = Path(path) if path else DEFAULT
    with open(p, "rb") as f:
        cfg = tomllib.load(f)
    base = p.resolve().parent.parent
    for k, v in cfg["paths"].items():
        q = Path(v)
        cfg["paths"][k] = q if q.is_absolute() else base / q
        cfg["paths"][k].mkdir(parents=True, exist_ok=True)
    cfg["root"] = base
    return cfg


def sec_user_agent(cfg: dict) -> str:
    """The SEC wants '<name> <email>'. Read it from the environment; never commit it."""
    return os.environ.get("SEC_USER_AGENT") or cfg["sec"]["user_agent_fallback"]
