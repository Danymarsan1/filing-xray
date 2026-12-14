import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

SUBQ_API_KEY = os.getenv("SUBQ_API_KEY", "")
SUBQ_BASE_URL = os.getenv("SUBQ_BASE_URL", "https://api.subq.ai/v1")
SUBQ_MODEL = os.getenv("SUBQ_MODEL", "subq-savant-1.4")
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "FilingXRay/1.0 (contact@filingxray.dev)")

DATA_DIR = ROOT_DIR / "data"
FILINGS_DIR = DATA_DIR / "filings"
SHOWCASE_DIR = DATA_DIR / "showcase"
WEB_DIR = ROOT_DIR / "web"

import tempfile

try:
    if os.getenv("VERCEL") or not os.access(ROOT_DIR, os.W_OK):
        raise OSError("Read-only deployment root")
    for d in (DATA_DIR, FILINGS_DIR, SHOWCASE_DIR):
        d.mkdir(parents=True, exist_ok=True)
except OSError:
    FILINGS_DIR = Path(tempfile.gettempdir()) / "filing_xray_filings"
    FILINGS_DIR.mkdir(parents=True, exist_ok=True)

# Official SubQ Savant pricing (USD per 1M tokens)
PRICE_INPUT_PER_1M = 0.10
PRICE_CACHED_INPUT_PER_1M = 0.01
PRICE_OUTPUT_PER_1M = 0.50
# Reference comparison: Claude Sonnet 4 input pricing (USD per 1M tokens)
SONNET_INPUT_PER_1M = 3.00
