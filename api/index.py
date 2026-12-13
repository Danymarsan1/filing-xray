"""Vercel Python serverless entrypoint exposing FastAPI `app` from `filing_xray.server`."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from filing_xray.server import app

__all__ = ["app"]
