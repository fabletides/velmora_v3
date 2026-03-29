# Velmora Phase 1 — Data & Economic Core

**Institutional IPO Analytics Platform**
*Production-grade institutional holder pressure modeling*

---

## Overview

Velmora models **institutional holder behavior after IPOs** — specifically, the probability that major holders (VCs, PE firms, hedge funds, insiders) will sell their positions following lock-up expiration, and the resulting **supply pressure** on the stock.

Traditional financial models analyze price, volatility, and liquidity. Velmora analyzes:

- **Institutional ownership structures** (13F filings)
- **Lock-up mechanisms and expiry clustering**
- **Holder-type-specific exit behavior**
- **Supply shock dynamics post lock-up**

---

## Architecture

```
velmora/
├── config/
│   ├── settings.py            # Configuration, paths, weights
│   └── database.py            # SQLAlchemy ORM (PostgreSQL / SQLite)
│
├── data_pipeline/
│   ├── sec/
│   │   ├── sec_downloader.py  # EDGAR submissions API, full-index
│   │   ├── s1_parser.py       # S-1/F-1 filing parser (IPO price, lockups)
│   │   └── form13f_parser.py  # 13F holdings parser
│   ├── ipo/
│   │   └── ipo_dataset_builder.py   # IPO dataset construction
│   ├── holders/
│   │   └── holder_identity_resolver.py  # Name normalization + type classification
│   ├── lockups/
│   │   └── lockup_parser.py   # Lock-up event database builder
│   └── market/
│       └── market_data_downloader.py  # OHLCV data (yfinance)
│
├── economic_metrics/
│   └── economic_metrics.py    # HPI, Fragility Index, Supply Pressure
│
├── ml_pipeline/
│   ├── feature_builder.py     # Feature store construction
│   └── train_exit_model.py    # XGBoost/LightGBM/LogReg training
│
├── backtesting/
│   └── backtesting_engine.py  # Historical prediction backtesting
│
├── models/                    # Saved ML models (.pkl)
├── data/
│   ├── raw/                   # Raw downloads (SEC filings, market data)
│   ├── processed/             # Cleaned datasets
│   └── features/              # ML feature store (.parquet)
├── backtests/                 # Backtest reports (.json)
│
├── main_pipeline.py           # End-to-end pipeline runner
└── requirements.txt
```

---

## Real Data Sources

| Source | URL | What We Extract |
|--------|-----|-----------------|
| **SEC EDGAR Submissions API** | `data.sec.gov/submissions/` | Company metadata, filing history |
| **SEC EDGAR Full-Index** | `sec.gov/Archives/edgar/full-index/` | S-1 filer discovery (quarterly) |
| **SEC 13F Filings** | `sec.gov/Archives/edgar/data/` | Institutional holdings |
| **SEC XBRL Company Facts** | `data.sec.gov/api/xbrl/companyfacts/` | Shares outstanding, financials |
| **Yahoo Finance (yfinance)** | Unofficial API | OHLCV market data |

---

## Economic Metrics

### 1. Holder Pressure Index (HPI)

```
HPI = Σ (w_i × p_i × t_i)
```

| Variable | Definition |
|----------|------------|
| `w_i` | Holder weight = stake / total tracked float |
| `p_i` | Exit probability (from ML model or type prior) |
| `t_i` | Timing factor = f(days until lock-up expiry) |

**Output**: 0–100, normalized. Score of 70+ = high selling pressure expected.

**Timing factor decay:**
- Lock-up expired: `t = 1.0`
- 1–30 days before: `t ∈ [0.80, 1.00]`
- 31–90 days: `t ∈ [0.50, 0.80]`
- 91–180 days: `t ∈ [0.20, 0.50]`
- >180 days: `t = 0.10`

---

### 2. Fragility Index

```
Fragility = 0.35 × ownership_concentration
          + 0.25 × holder_correlation
          + 0.20 × liquidity_risk
          + 0.20 × lockup_clustering
```

| Component | Measurement |
|-----------|-------------|
| `ownership_concentration` | HHI of float distribution |
| `holder_correlation` | Fraction of high-corr holder types (VC/PE/HF) × stake weight |
| `liquidity_risk` | Expected supply / (20 × ADV) |
| `lockup_clustering` | Concurrent lock-up expirations within 30-day window |

**Output**: 0–100. Score of 75+ = critical fragility.

---

### 3. Supply Pressure Metric

```
Supply = Σ (shares_held_i × p_i × t_i × partial_factor_i)
Days to absorb = Supply / (ADV × 0.20)
```

The 20% factor reflects market micro-structure capacity — informed by Kyle (1985) lambda models. Institutions rarely dump full positions; partial factor (`0.65` for VC/PE, `0.45` for others) captures typical selling patterns.

**Output**: Expected days for market to absorb the supply shock.

---

## ML Models

Three horizons: **30 days**, **90 days**, **180 days** post-observation.

| Model | Algorithm | Key Features |
|-------|-----------|--------------|
| `exit_model_30d` | XGBoost + LightGBM + LR | Timing, lockup proximity, holder type |
| `exit_model_90d` | XGBoost + LightGBM + LR | + Market regime, ownership changes |
| `exit_model_180d` | XGBoost + LightGBM + LR | + Sector, macro, historical exit speed |

**Ground truth labels**: 13F ownership records. If a holder reduces by >25% or closes a position in the subsequent quarter, `exit = 1`.

**Temporal split**:
- Train: 2010–2021
- Validation: 2022
- Test: 2023+

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Seed Pipeline (Fast — ~30 IPOs from real SEC data)

```bash
python main_pipeline.py --mode seed
```

This:
- Fetches real S-1 data for 30 known IPOs from SEC EDGAR
- Downloads OHLCV data from Yahoo Finance
- Builds lock-up events
- Runs feature engineering
- Trains exit models
- Backtests on available data

### 3. Run Full Pipeline (Production — 5000+ IPOs)

```bash
python main_pipeline.py --mode full
```

⚠️ This downloads the full SEC EDGAR quarterly indices and processes all S-1 filers from 2015–2023. This takes several hours and respects SEC's rate limit (0.15s between requests).

### 4. Compute Metrics for a Specific IPO

```python
from economic_metrics.economic_metrics import EconomicMetricsEngine
from datetime import date

engine = EconomicMetricsEngine(use_sqlite=True)
report = engine.compute_full_metrics("CIK0001559720", date(2021, 5, 8))

print(f"HPI: {report['summary']['hpi_score']}")
print(f"Fragility: {report['summary']['fragility_score']}")
print(f"Days to absorb: {report['summary']['days_to_absorb']}")
print(f"Risk Level: {report['summary']['risk_level']}")
```

### 5. Run Backtest Only

```bash
python main_pipeline.py --mode backtest
```

---

## Database Schema

```
ipos                  — IPO metadata (ticker, date, price, sector, CIK)
holders               — Institutional holders (type, AUM, exit speed)
ownership_history     — 13F snapshots (stake, changes, quarter)
lockups               — Lock-up expiry events (date, pct_float, type)
market_data           — OHLCV + derived (VWAP, vol, price_vs_ipo)
macro_snapshots       — Daily macro (VIX, SPY, yields)
predictions           — Archived model predictions (for monitoring)
```

Default: **SQLite** (zero setup). Switch to PostgreSQL:
```bash
export DB_ENGINE=postgresql
export DB_HOST=localhost
export DB_NAME=velmora
export DB_USER=velmora_user
export DB_PASSWORD=your_password
```

---

## Configuration

See `config/settings.py`. Key parameters:

```python
# Holder type exit probability priors (from academic literature)
HPI_WEIGHTS = {
    "vc": 0.85,          # Field & Hanka (2001)
    "pe": 0.75,
    "hedge_fund": 0.70,
    "mutual_fund": 0.35,
    "insider": 0.40,
}

# Fragility component weights
FRAGILITY_WEIGHTS = {
    "ownership_concentration": 0.35,
    "holder_correlation": 0.25,
    "liquidity_risk": 0.20,
    "lockup_clustering": 0.20,
}

# Temporal split dates
TRAIN_CUTOFF = "2021-12-31"
VAL_CUTOFF = "2022-12-31"
TEST_START = "2023-01-01"
```

---

## Academic Grounding

The economic models are grounded in published research:

| Paper | Finding | Application |
|-------|---------|-------------|
| Field & Hanka (2001) | Lock-up expiry causes abnormal volume (+40%) and negative returns (-2%) | HPI timing factor |
| Bradley et al. (2001) | VC-backed IPOs have worse long-run performance after lockup | VC prior in HPI_WEIGHTS |
| Brav & Gompers (2003) | Lock-up provisions signal insiders' confidence | Lock-up type classification |
| Ofek & Richardson (2003) | Internet IPO lock-up expirations caused significant price drops | Supply pressure model |
| Kyle (1985) | Market depth λ — price impact proportional to order flow | Supply absorption rate |

---

## Phase 2 Preview

Phase 2 will add:
- Real-time 13F amendment monitoring
- Sell-side analyst coverage impact
- Secondary offering detection
- Holder-level communication signals
- Real-time HPI dashboard

---

## License

Velmora Phase 1 — Proprietary research infrastructure.
All data sourced from public SEC EDGAR APIs per SEC fair use policy.
Market data sourced from Yahoo Finance.
