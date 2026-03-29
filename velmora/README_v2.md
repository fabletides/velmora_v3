# Velmora v2 — Institutional Holder Intelligence Platform

**Production-grade IPO analytics: network contagion, temporal forecasting, stochastic stress testing, and AI narrative insights**

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                      VELMORA v2 ARCHITECTURE                        │
│                                                                     │
│  DATA FOUNDATION (Phase 1)                                          │
│  ┌─────────────┐  ┌─────────────┐  ┌──────────────┐               │
│  │ SEC EDGAR   │  │ 13F Holdings│  │  Yahoo Finance│               │
│  │ S-1 Parser  │  │ Form Parser │  │  Market Data  │               │
│  └──────┬──────┘  └──────┬──────┘  └──────┬───────┘               │
│         └────────────────┼────────────────┘                        │
│                          ▼                                          │
│  ┌─────────────────────────────────────────────────────┐           │
│  │          PHASE 1 DATABASE (SQLite / PostgreSQL)      │           │
│  │  ipos │ holders │ ownership_history │ lockups │ market_data │   │
│  └──────────────────────────┬──────────────────────────┘           │
│                             ▼                                       │
│  ECONOMIC METRICS ENGINE (Phase 1)                                  │
│  ┌──────────┐  ┌─────────────┐  ┌──────────────────┐               │
│  │   HPI    │  │  Fragility  │  │  Supply Pressure  │              │
│  │  0–100   │  │   0–100     │  │  days to absorb   │              │
│  └────┬─────┘  └──────┬──────┘  └────────┬──────────┘              │
│       └───────────────┼─────────────────┘                          │
│                       ▼                                             │
│  ══════════════ VELMORA v2 ANALYTICS LAYERS ══════════════         │
│                                                                     │
│  LAYER 1: NETWORK           LAYER 2: TEMPORAL PRESSURE             │
│  ┌─────────────────┐        ┌────────────────────────┐             │
│  │ Holder Graph    │        │ Prophet (structural)    │             │
│  │  • 5-attr edges │        │ LightGBM (ML residual)  │             │
│  │ Graph Metrics   │        │ Blended 365-day forecast│             │
│  │  • PageRank     │        │ scipy peak detection    │             │
│  │  • Eigenvector  │        └────────────────────────┘             │
│  │  • k-core       │                                               │
│  │ Contagion P(i|j)│        LAYER 3: MONTE CARLO                   │
│  │ CRI Index       │        ┌────────────────────────┐             │
│  └─────────────────┘        │ Gaussian Copula Sampler │             │
│                             │ Cascade Propagation     │             │
│  LAYER 4: AI INSIGHTS       │ Kyle√ Impact Model      │             │
│  ┌─────────────────┐        │ 10,000 paths            │             │
│  │ Executive       │        │ VaR/CVaR/Recovery       │             │
│  │  Summary        │        └────────────────────────┘             │
│  │ Lockup Risk     │                                               │
│  │ Contagion Risk  │  ┌──────────────────────────────┐             │
│  │ Timing Advice   │  │       REST API (FastAPI)      │             │
│  │ MC Narrative    │  │  /network  /contagion          │            │
│  └─────────────────┘  │  /pressure-forecast /insights │            │
│                        │  /monte-carlo /ipo/summary    │            │
│                        └──────────────────────────────┘            │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Module Reference

### `network/holder_contagion.py` — Holder Contagion Engine

**Graph construction** — Nodes = institutional holders; directed weighted edges:
```
w = 0.35 × co_investment_score
  + 0.25 × historical_co_selling
  + 0.20 × mandate_similarity
  + 0.10 × board_overlap
  + 0.10 × sector_overlap
```

**Graph metrics** (per node):
- Eigenvector centrality (numpy-based, weight-aware)
- PageRank (α=0.85, weighted)
- Clustering coefficient
- k-core decomposition
- Betweenness centrality (sampled for large graphs)

**Contagion model** — `P(sell_i | sell_j)` via `GradientBoostingClassifier` on 17-dimensional pairwise features including network distance, edge weight, PageRank scores, holder type similarity.

**Contagion Risk Index:**
```
CRI_i = eigenvector_centrality_i × exit_probability_i × contagion_degree_i
```
Normalized 0–100. Identifies systemic holders.

---

### `temporal_models/pressure_model.py` — Temporal Pressure Forecasting

**Dual-model architecture:**

| Model | Role | Key Parameters |
|-------|------|----------------|
| **Prophet** | Structural trend + lockup event spikes | 4 regressors, additive seasonality |
| **LightGBM** | ML residual learner with lag features | 500 trees, 7-lag rolling features, early stopping |
| **Blend** | 0.45 × Prophet + 0.55 × LightGBM | Empirically tuned |

**Peak detection** — `scipy.signal.find_peaks`:
- height threshold: 55/100
- prominence: 8 points
- minimum separation: 14 days
- width: 3 days

Output: 365-day pressure timeline with confidence bands (±1.96σ).

---

### `simulation/monte_carlo.py` — Monte Carlo Stress Engine

**10,000 simulation paths** with full cascade propagation:

**Step 1 — Correlated Bernoulli sampling (Gaussian copula):**
```
Z ~ N(0, I),  Z_corr = L Z   (L = Cholesky of Σ)
U = Φ(Z_corr)
exit_i = 𝟙[U_i < p_i]
```
Intra-type correlations: VC-VC=0.48, PE-PE=0.38, HF-HF=0.32, MF-MF=0.22

**Step 2 — Cascade propagation (3 rounds):**
```
P(i triggered) = 1 - Π_j(1 - C[i,j] × exit_j)
```

**Step 3 — Market impact (Kyle-Almgren-Chriss):**
```
ΔP/P = σ × √(Q / ADV)
```

**Step 4 — Recovery time (Ornstein-Uhlenbeck):**
```
E[recovery_days] = -ln(0.10) / κ × (1 + 2√|ΔP|)   κ = 0.05/day
```

**7 scenarios:** base, vc_dump, coordinated, lockup_burst, bear_market, stress, liquidity_crisis

**Output metrics:** VaR(95%), VaR(99%), CVaR(95%), cascade probability, recovery days, full histogram.

---

### `insights/narrative_engine.py` — AI Narrative Engine

LLM-agnostic structured narrative generator. Each insight block:
- Title + risk level (CRITICAL/HIGH/MODERATE/LOW) + emoji
- Calibrated body text from domain-expert templates
- Evidence dict for frontend rendering

**5 blocks:** Lock-Up Risk | Network Contagion | Liquidity Stress | Timing Guidance | Monte Carlo Interpretation

---

### `api/main.py` — FastAPI REST API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | System status |
| `/api/ipos` | GET | List all IPOs |
| `/api/holders` | GET | List all holders |
| `/api/ipo/{id}/summary` | GET | Full metrics summary |
| `/api/network` | POST | Holder graph + metrics |
| `/api/contagion` | POST | CRI scores + contagion matrix |
| `/api/pressure-forecast` | POST | 365-day timeline |
| `/api/monte-carlo` | POST | Stochastic simulation |
| `/api/monte-carlo/compare` | POST | All scenarios comparison |
| `/api/insights` | POST | Full AI narrative report |

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run full v2 pipeline (demo mode = 500 MC iterations)
python velmora_v2.py --mode demo

# Run with 10,000 MC iterations (production)
python velmora_v2.py --mode all --mc-iterations 10000

# Run individual layers
python velmora_v2.py --mode network
python velmora_v2.py --mode temporal
python velmora_v2.py --mode montecarlo
python velmora_v2.py --mode insights

# Start REST API
cd velmora && uvicorn api.main:app --host 0.0.0.0 --port 8000

# API docs at http://localhost:8000/docs
```

---

## Performance Notes

- **Network layer**: NetworkX scales to 20k+ nodes with sparse adjacency (O(nodes + edges))
- **Temporal model**: LightGBM with vectorized pandas; 365-day recursive forecast in <2s per IPO
- **Monte Carlo**: NumPy vectorized Gaussian copula; 10,000 paths in <3s (N≤50 holders)
- **Cascade propagation**: 3 rounds of matrix multiplication, O(N²) per round
- **Database**: SQLite (dev) / PostgreSQL (prod) via SQLAlchemy ORM

For 10k+ IPOs and 20k+ holders:
- Use PostgreSQL with indexed queries
- Cache contagion matrix per quarterly 13F update cycle
- Parallelize Monte Carlo with `joblib` (drop-in replacement for `np.random.default_rng`)

---

## Academic References

| Paper | Application in Velmora v2 |
|-------|---------------------------|
| Kyle (1985) | Square-root market impact model |
| Almgren & Chriss (2001) | Optimal liquidation / recovery model |
| Greenwood, Landier & Thesmar (2015) | Asset fire sale contagion mechanics |
| Bradley et al. (2001) | VC exit probability calibration |
| Field & Hanka (2001) | Lock-up expiry price impact |
| Uhlenbeck & Ornstein (1930) | Mean-reversion recovery time model |
| Brav & Gompers (2003) | Institutional lock-up structures |
| Taylor & Letham (2018) | Facebook Prophet forecasting |

---

## File Structure

```
velmora/
├── network/
│   └── holder_contagion.py     # Layer 1: CRI, contagion matrix
├── temporal_models/
│   └── pressure_model.py       # Layer 2: Prophet + LightGBM
├── simulation/
│   └── monte_carlo.py          # Layer 3: 10k-path simulation
├── insights/
│   └── narrative_engine.py     # Layer 4: AI narratives
├── api/
│   └── main.py                 # FastAPI REST backend
├── velmora_v2.py               # Full pipeline orchestrator
│
│── [Phase 1 modules]
├── config/                     # Database ORM + settings
├── data_pipeline/              # SEC EDGAR, 13F, market data
├── economic_metrics/           # HPI, Fragility, Supply Pressure
├── ml_pipeline/                # Exit prediction models
├── backtesting/                # Backtesting engine
├── advanced_ml_engine/         # Phase 2: GNN, TGAT, MAS
│
├── data/                       # SQLite DB + Parquet feature store
├── models/                     # Trained models (.pkl)
├── backtests/                  # Backtest reports (.json)
└── requirements.txt
```
