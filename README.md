# Velmora — Institutional IPO Analytics Platform

Full-stack application for analysing institutional ownership behaviour, selling pressure, and supply shock risk after IPOs.

---

## Stack

| Layer | Technology |
|---|---|
| **Frontend** | Next.js 14, TypeScript, TailwindCSS, Recharts, D3.js, React Query |
| **Backend API** | Python, FastAPI, SQLAlchemy (async), Pydantic |
| **Database** | PostgreSQL 16 |
| **Cache / Queue** | Redis 7, Celery |
| **ML Abstraction** | Pluggable ML service client (stubs included) |

---

## Quick Start (local)

### Option 1 — Docker Compose (full stack)

```bash
docker-compose up --build
```

| Service | URL |
|---|---|
| Frontend dashboard | http://localhost:3000 |
| Backend API | http://localhost:8000 |
| API docs (Swagger) | http://localhost:8000/docs |
| PostgreSQL | localhost:5432 |
| Redis | localhost:6379 |

### Option 2 — Local development (with embedded ML engine)

**1. Run the ML data + training pipeline (optional but recommended):**

```bash
./scripts/run_ml_pipeline.sh          # or: ./scripts/run_ml_pipeline.sh --mode seed
```

This populates the Velmora Phase 1 SQLite database used by the ML engine
for HPI, fragility, contagion, and Monte Carlo analytics.

**2. Start the backend API (FastAPI):**

```bash
./scripts/start_backend.sh
```

This:
- Exposes `http://localhost:8000`
- Sets `PYTHONPATH` so the backend can import the `velmora` ML engine
- Uses `backend/.env` for DB / Redis settings

**3. Start the frontend dashboard (Next.js):**

```bash
./scripts/start_frontend.sh
```

This:
- Exposes `http://localhost:3000`
- Uses `frontend/.env.local` so all API calls go to `http://localhost:8000`

---

## Project Structure (monorepo)

```
velmora/
├── backend/                  # FastAPI backend (orchestrates ML engine)
│   ├── app/
│   │   ├── main.py
│   │   ├── api/routes/       # ipo, analysis, simulation, scenario
│   │   ├── services/         # business logic
│   │   ├── ml_client/        # ML abstraction layer (stubs)
│   │   ├── database/         # models + repositories
│   │   ├── schemas/          # Pydantic request/response
│   │   └── tasks/            # Celery background workers
│   └── README.md
│
├── frontend/                 # Next.js frontend (analytics dashboard)
│   ├── src/
│   │   ├── app/              # pages (dashboard, ipo, analysis, simulations, scenarios)
│   │   ├── components/       # charts, metrics, tables, simulations, layout, ui
│   │   ├── hooks/            # React Query hooks
│   │   ├── services/         # API client (Axios)
│   │   └── types/            # TypeScript interfaces
│   └── README.md
│
├── velmora/                  # Phase 1 ML engine + data pipeline
│   ├── data_pipeline/        # SEC / market data ingestion
│   ├── economic_metrics/     # HPI, fragility, supply pressure
│   ├── ml_pipeline/          # Feature store + model training
│   ├── simulation/           # Monte Carlo stress engine
│   ├── network/              # Holder contagion network
│   └── advanced_ml_engine/   # Temporal models, multi-agent simulator, GNN, explainability
│
├── scripts/                  # Convenience scripts
│   ├── run_ml_pipeline.sh    # Run Phase 1 ML/data pipeline
│   ├── start_backend.sh      # Start FastAPI backend with ML engine
│   └── start_frontend.sh     # Start Next.js dashboard
│
└── docker-compose.yml        # Full stack orchestration (backend + frontend + Postgres + Redis)
```

---

## ML Service Integration

The backend does **not** reimplement ML logic. Instead it calls into the
Velmora ML engine package via a thin adapter:

- `backend/app/ml_client/ml_service_client.py`
  - `compute_hpi()` → `velmora.economic_metrics.EconomicMetricsEngine`
  - `compute_fragility()` → same engine
  - `compute_supply_pressure()` → same engine
  - `compute_contagion()` → `velmora.network.HolderContagionNetwork`
  - `run_monte_carlo()` → `velmora.simulation.MonteCarloStressEngine`
  - `run_agent_simulation()` → `velmora.advanced_ml_engine.MultiAgentMarketSimulator`
  - `run_scenario()` → scenario wrapper on top of the above

API services (`AnalysisService`, `SimulationService`, `ScenarioService`) only
depend on this ML client layer, keeping the architecture clean and testable.

---

## End-to-end flow

1. **Run ML pipeline (optional):**
   - `./scripts/run_ml_pipeline.sh`
   - Builds raw → features → trained models → economic metrics & backtests (SQLite).

2. **Start backend API:**
   - `./scripts/start_backend.sh`
   - Provides:
     - `GET /api/ipos`
     - `POST /api/analysis/run`
     - `POST /api/simulation/montecarlo`
     - `POST /api/simulation/agents`
     - `POST /api/scenario/run`

3. **Start frontend dashboard:**
   - `./scripts/start_frontend.sh`
   - User flow:
     - Open `http://localhost:3000`
     - Go to `/ipo` and select an IPO
     - Trigger analysis/simulations from the IPO detail page

4. **Data path:**
   - Frontend → Backend:
     - `src/services/api_client.ts` calls `/api/...` endpoints.
   - Backend → ML engine:
     - Services call `ml_service_client` which uses the `velmora` package.
   - ML engine:
     - Reads from its SQLite DB populated by the Phase 1 pipeline.

