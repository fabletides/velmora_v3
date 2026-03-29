# IPO Analytics Platform — Backend API

Production-grade FastAPI backend for analysing institutional ownership behaviour after IPOs. The system estimates selling pressure, institutional exit probability, contagion risk, and supply shocks by delegating all ML computation to an **external ML engine** via a clean abstraction layer.

---

## Architecture

```
┌─────────────┐     HTTP      ┌──────────────────────────────────────────────────┐
│   Frontend  │ ────────────► │                  FastAPI Backend                  │
└─────────────┘               │                                                  │
                               │  api/routes/        services/        ml_client/  │
                               │  ipo_routes    ──► ipo_service  ──► ml_service_ │
                               │  analysis_routes ► analysis_svc     client.py   │
                               │  simulation_routes► simulation_svc      │        │
                               │  scenario_routes ► scenario_svc        │        │
                               └────────────────────────────────────────┼────────┘
                                                                         │ HTTP
                               ┌──────────────────────────────────────── ▼ ──────┐
                               │              ML Engine (separate service)        │
                               │   /ml/holder-pressure  /ml/fragility             │
                               │   /ml/contagion  /ml/forecast                    │
                               │   /ml/montecarlo  /ml/agents  /ml/scenario       │
                               └─────────────────────────────────────────────────┘

                               ┌───────────────────┐   ┌─────────────────────────┐
                               │    PostgreSQL      │   │     Redis + Celery      │
                               │  ipos             │   │  Monte Carlo tasks      │
                               │  holders          │   │  Agent sim tasks        │
                               │  analysis_sessions│   │  Forecast tasks         │
                               │  analysis_results │   └─────────────────────────┘
                               │  simulation_results│
                               │  scenarios        │
                               └───────────────────┘
```

### Key Design Decisions

| Decision | Rationale |
|---|---|
| ML abstraction layer (`ml_client/`) | Backend is fully functional with stubs; Cursor wires real models |
| Async FastAPI + asyncpg | Non-blocking I/O throughout; handles concurrent ML requests |
| Celery for heavy simulations | Monte Carlo / agent sims can take seconds–minutes; async by default |
| Repository pattern | Database logic isolated from service logic; easy to test/swap |
| Pydantic schemas | Strict input validation; auto-generates OpenAPI docs |

---

## Project Structure

```
backend/
├── app/
│   ├── main.py                     # FastAPI app, middleware, route registration
│   ├── config.py                   # Settings from environment variables
│   ├── api/routes/
│   │   ├── ipo_routes.py           # GET/POST /api/ipos
│   │   ├── analysis_routes.py      # POST /api/analysis/run
│   │   ├── simulation_routes.py    # POST /api/simulation/montecarlo|agents
│   │   └── scenario_routes.py      # POST /api/scenario/run
│   ├── services/
│   │   ├── ipo_service.py
│   │   ├── analysis_service.py     # Orchestrates ML calls + DB writes
│   │   ├── simulation_service.py
│   │   └── scenario_service.py
│   ├── ml_client/
│   │   ├── ml_service_client.py    # ← Cursor connects this to real ML models
│   │   └── ml_interfaces.py        # Typed dataclasses for ML request/response
│   ├── database/
│   │   ├── database.py             # SQLAlchemy async engine + session factory
│   │   ├── models.py               # ORM models (6 tables)
│   │   └── repositories/           # Data access layer per entity
│   ├── schemas/
│   │   ├── ipo_schema.py
│   │   ├── analysis_schema.py
│   │   └── simulation_schema.py
│   ├── tasks/
│   │   └── celery_tasks.py         # Background workers for heavy simulations
│   └── utils/
│       └── logger.py               # Structured logging (structlog)
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

---

## Quick Start

### Option 1 — Docker Compose (recommended)

```bash
cp .env.example .env
docker-compose up --build
```

Services start on:
- **API**: http://localhost:8000
- **Docs**: http://localhost:8000/docs
- **PostgreSQL**: localhost:5432
- **Redis**: localhost:6379

### Option 2 — Local (requires Postgres + Redis running)

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env with your local DB/Redis URLs

# Start API
uvicorn app.main:app --reload

# Start Celery worker (separate terminal)
celery -A app.tasks.celery_tasks.celery_app worker --loglevel=info
```

---

## API Reference

Full interactive docs at **http://localhost:8000/docs**

### Core Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/ipos` | List all tracked IPOs |
| GET | `/api/ipos/{ipo_id}` | IPO detail + holders |
| POST | `/api/ipos` | Register new IPO |
| POST | `/api/analysis/run` | Run full ML analysis |
| GET | `/api/analysis/ipos/{ipo_id}/latest` | Latest analysis result |
| POST | `/api/simulation/montecarlo` | Queue Monte Carlo simulation |
| POST | `/api/simulation/agents` | Queue agent-based simulation |
| GET | `/api/simulation/{sim_id}` | Poll simulation status/result |
| POST | `/api/scenario/run` | Run what-if scenario |
| GET | `/health` | Health check |

### Example: Run Analysis

```bash
curl -X POST http://localhost:8000/api/analysis/run \
  -H "Content-Type: application/json" \
  -d '{"ipo_id": "your-ipo-uuid", "include_forecast": true, "forecast_horizon_days": 90}'
```

Response:
```json
{
  "session_id": "...",
  "ipo_id": "...",
  "status": "completed",
  "hpi": 71.2,
  "fragility_index": 63.4,
  "contagion_risk": 44.1,
  "supply_shock_index": 38.7,
  "temporal_forecast": [...]
}
```

### Example: Run Monte Carlo (async)

```bash
curl -X POST http://localhost:8000/api/simulation/montecarlo \
  -H "Content-Type: application/json" \
  -d '{"ipo_id": "...", "num_simulations": 1000, "horizon_days": 90}'

# Returns immediately:
# {"simulation_id": "...", "task_id": "...", "status": "queued"}

# Poll for result:
curl http://localhost:8000/api/simulation/{simulation_id}
```

### Example: Run Scenario

```bash
curl -X POST http://localhost:8000/api/scenario/run \
  -H "Content-Type: application/json" \
  -d '{
    "ipo_id": "...",
    "name": "Top holder exits",
    "scenario_type": "holder_exit",
    "parameters": {"holder_id": "...", "exit_pct": 100}
  }'
```

---

## ML Service Integration

The `ml_client/ml_service_client.py` file is the **only file that needs to change** when connecting the real ML engine.

Each function contains a clearly marked `# ── STUB ──` section with a comment showing the exact HTTP call to replace it with:

```python
# STUB — replace body with:
#   data = await _post("/ml/holder-pressure", {"ipo_id": ipo_id})
#   return HolderPressureResult(**data)
```

The ML engine must implement these endpoints:

| Endpoint | Called by |
|---|---|
| `POST /ml/holder-pressure` | `get_holder_pressure(ipo_id)` |
| `POST /ml/fragility` | `get_fragility_score(ipo_id)` |
| `POST /ml/contagion` | `get_contagion_risk(ipo_id)` |
| `POST /ml/forecast` | `get_temporal_forecast(ipo_id, horizon_days)` |
| `POST /ml/montecarlo` | `run_monte_carlo_simulation(...)` |
| `POST /ml/agents` | `run_agent_simulation(...)` |
| `POST /ml/scenario` | `run_scenario(...)` |

Response shapes are defined in `ml_client/ml_interfaces.py`.

---

## Database Schema

| Table | Purpose |
|---|---|
| `ipos` | IPO metadata (ticker, price, date, sector) |
| `holders` | Institutional holders per IPO |
| `analysis_sessions` | Each analysis run with status tracking |
| `analysis_results` | HPI, fragility, contagion, forecast from ML |
| `simulation_results` | Monte Carlo + agent simulation output |
| `scenarios` | User what-if scenario runs |

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | — | Async PostgreSQL URL (`postgresql+asyncpg://...`) |
| `SYNC_DATABASE_URL` | — | Sync URL for Celery workers |
| `REDIS_URL` | — | Redis connection URL |
| `CELERY_BROKER_URL` | — | Celery task broker |
| `CELERY_RESULT_BACKEND` | — | Celery result store |
| `ML_SERVICE_BASE_URL` | `http://localhost:8001` | ML engine base URL |
| `ML_SERVICE_API_KEY` | — | Optional API key for ML service |
| `APP_DEBUG` | `true` | Enable debug logging |
