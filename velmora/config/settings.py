"""
Velmora Configuration Settings
Institutional IPO Analytics Platform
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# ─── Database ───────────────────────────────────────────────────────────────
DATABASE = {
    "engine": os.getenv("DB_ENGINE", "postgresql"),
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", 5432)),
    "name": os.getenv("DB_NAME", "velmora"),
    "user": os.getenv("DB_USER", "velmora_user"),
    "password": os.getenv("DB_PASSWORD", ""),
}

DATABASE_URL = (
    f"postgresql://{DATABASE['user']}:{DATABASE['password']}"
    f"@{DATABASE['host']}:{DATABASE['port']}/{DATABASE['name']}"
)

# SQLite fallback for local dev
SQLITE_URL = f"sqlite:///{BASE_DIR}/data/velmora.db"

# ─── Data Directories ────────────────────────────────────────────────────────
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FEATURES_DIR = DATA_DIR / "features"
MODELS_DIR = BASE_DIR / "models"
BACKTESTS_DIR = BASE_DIR / "backtests"

for d in [RAW_DIR, PROCESSED_DIR, FEATURES_DIR, MODELS_DIR, BACKTESTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─── SEC EDGAR ───────────────────────────────────────────────────────────────
SEC_BASE_URL = "https://www.sec.gov"
SEC_EDGAR_FULL_INDEX = "https://www.sec.gov/Archives/edgar/full-index"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions"
SEC_COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts"
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "Velmora Research contact@velmora.io")
SEC_REQUEST_DELAY = 0.15  # seconds between requests (SEC rate limit: 10/sec)

# ─── Market Data ─────────────────────────────────────────────────────────────
ALPHA_VANTAGE_KEY = os.getenv("ALPHA_VANTAGE_KEY", "")
NASDAQ_API_KEY = os.getenv("NASDAQ_API_KEY", "")
MARKET_DATA_START = "2010-01-01"

# ─── Feature Store ───────────────────────────────────────────────────────────
FEATURE_STORE_PATH = FEATURES_DIR / "feature_store.parquet"
FEATURE_VERSION = "v1.0"

# ─── ML Pipeline ─────────────────────────────────────────────────────────────
RANDOM_SEED = 42
TRAIN_CUTOFF = "2021-12-31"   # temporal split
VAL_CUTOFF = "2022-12-31"
TEST_START = "2023-01-01"

EXIT_HORIZONS = [30, 90, 180]  # days

# ─── Economic Metrics ────────────────────────────────────────────────────────
HPI_WEIGHTS = {
    "vc": 0.85,
    "pe": 0.75,
    "hedge_fund": 0.70,
    "mutual_fund": 0.35,
    "insider": 0.40,
    "unknown": 0.50,
}

FRAGILITY_WEIGHTS = {
    "ownership_concentration": 0.35,
    "holder_correlation": 0.25,
    "liquidity_risk": 0.20,
    "lockup_clustering": 0.20,
}

# ─── Logging ─────────────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
