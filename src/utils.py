"""
utils.py — Helper functions, config loader, and logging setup.
All other modules import from here.
"""

import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ──────────────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


# ──────────────────────────────────────────────────────────────────────────────
# Config loader
# ──────────────────────────────────────────────────────────────────────────────
_CONFIG_PATH = Path(__file__).parent.parent / "config" / "config.json"
_config: dict | None = None


def load_config(path: str | Path | None = None) -> dict:
    """Load and cache the JSON config. Pass a custom path to override."""
    global _config
    if _config is None or path is not None:
        resolved = Path(path) if path else _CONFIG_PATH
        with open(resolved, "r", encoding="utf-8") as fh:
            _config = json.load(fh)
    return _config


def cfg(key_path: str, default=None):
    """
    Dot-notation accessor for nested config values.
    e.g. cfg("thresholds.auto_accept") → 0.92
    """
    parts = key_path.split(".")
    node = load_config()
    for p in parts:
        if not isinstance(node, dict):
            return default
        node = node.get(p, default)
    return node


# ──────────────────────────────────────────────────────────────────────────────
# Path helpers
# ──────────────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent


def abs_path(relative: str) -> Path:
    """Convert a config-relative path to absolute."""
    return ROOT / relative


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
