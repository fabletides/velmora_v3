"""
Velmora v2 — FastAPI Backend
==============================
Production REST API exposing all analytics layers.

Endpoints:
  GET  /api/health
  POST /api/network           — holder graph + contagion matrix
  POST /api/contagion         — CRI scores + cascade analysis
  POST /api/pressure-forecast — 365-day pressure timeline
  POST /api/monte-carlo       — stochastic supply shock simulation
  POST /api/insights          — AI narrative report
  GET  /api/ipos              — list all IPOs in database
  GET  /api/holders           — list all holders
  GET  /api/ipo/{ipo_id}/summary — full summary for one IPO

Run with:
  uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
"""

import logging
import sys, os
from datetime import date, datetime, timedelta
from typing import Optional, List, Dict, Any

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from fastapi import FastAPI, HTTPException, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config.database import get_engine, get_session, init_db, IPO, Holder, OwnershipRecord
from economic_metrics.economic_metrics import EconomicMetricsEngine

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Velmora v2 — Institutional Analytics API",
    description=(
        "Institutional IPO holder intelligence platform. "
        "Provides network contagion, temporal pressure forecasting, "
        "Monte Carlo stress testing, and AI narrative insights."
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Shared DB session ─────────────────────────────────────────────────────────
engine = get_engine(use_sqlite=True)
init_db(engine)


# ── Request / Response models ─────────────────────────────────────────────────

class IPORequest(BaseModel):
    ipo_id:   str
    as_of:    Optional[str] = None   # YYYY-MM-DD, default = today

class MonteCarloRequest(BaseModel):
    ipo_id:    str
    as_of:     Optional[str] = None
    scenario:  str = "base"
    n_iterations: int = Field(default=10000, ge=100, le=100000)

class ScenarioCompareRequest(BaseModel):
    ipo_id: str
    as_of:  Optional[str] = None

class InsightRequest(BaseModel):
    ipo_id:     str
    as_of:      Optional[str] = None
    run_network: bool = True
    run_temporal: bool = True
    run_monte_carlo: bool = True


def _parse_date(s: Optional[str]) -> date:
    if s is None:
        return date.today()
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError:
        raise HTTPException(400, f"Invalid date format: {s!r}. Use YYYY-MM-DD.")


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/api/health")
def health_check():
    session = get_session(engine)
    n_ipos    = session.query(IPO).count()
    n_holders = session.query(Holder).count()
    return {
        "status": "ok",
        "version": "2.0.0",
        "database": {"ipos": n_ipos, "holders": n_holders},
        "timestamp": str(datetime.utcnow()),
    }


# ── IPO List ──────────────────────────────────────────────────────────────────

@app.get("/api/ipos")
def list_ipos(
    sector: Optional[str] = Query(None),
    exchange: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=500),
):
    session = get_session(engine)
    q = session.query(IPO)
    if sector:
        q = q.filter(IPO.sector == sector)
    if exchange:
        q = q.filter(IPO.exchange == exchange)
    ipos = q.order_by(IPO.ipo_date.desc()).limit(limit).all()
    return {
        "count": len(ipos),
        "ipos": [
            {
                "id":           ipo.id,
                "ticker":       ipo.ticker,
                "company_name": ipo.company_name,
                "ipo_date":     str(ipo.ipo_date),
                "exchange":     ipo.exchange,
                "sector":       ipo.sector,
                "market_cap":   float(ipo.market_cap_ipo) if ipo.market_cap_ipo else None,
            }
            for ipo in ipos
        ],
    }


# ── Holders ───────────────────────────────────────────────────────────────────

@app.get("/api/holders")
def list_holders(holder_type: Optional[str] = None, limit: int = 100):
    session = get_session(engine)
    q = session.query(Holder)
    if holder_type:
        q = q.filter(Holder.holder_type == holder_type)
    holders = q.order_by(Holder.name).limit(limit).all()
    return {
        "count": len(holders),
        "holders": [
            {
                "id":           h.id,
                "name":         h.name,
                "holder_type":  h.holder_type,
                "exit_speed":   h.exit_speed_score,
                "avg_holding_days": h.avg_holding_days,
                "is_insider":   h.is_insider,
            }
            for h in holders
        ],
    }


# ── Network ───────────────────────────────────────────────────────────────────

@app.post("/api/network")
def get_network(req: IPORequest):
    """Build/return the institutional holder network graph and metrics."""
    try:
        from network.holder_contagion import HolderContagionNetwork
        net = HolderContagionNetwork()
        G   = net.build_graph()
        metrics = net.compute_graph_metrics()
        summary = net.get_network_summary()

        # Return node list + edge list for frontend graph rendering
        nodes = [
            {
                "id":             n,
                "label":          data.get("name", n),
                "holder_type":    data.get("holder_type", "unknown"),
                "pagerank":       data.get("pagerank", 0),
                "eigenvector":    data.get("eigenvector_cent", 0),
                "kcore":          data.get("kcore", 0),
                "exit_speed":     data.get("exit_speed", 0.45),
            }
            for n, data in G.nodes(data=True)
        ]
        edges = [
            {
                "source":         u,
                "target":         v,
                "weight":         round(data.get("weight", 0), 4),
                "co_invest":      round(data.get("co_invest_score", 0), 4),
                "co_selling":     round(data.get("co_selling_score", 0), 4),
                "mandate_sim":    round(data.get("mandate_similarity", 0), 4),
            }
            for u, v, data in G.edges(data=True)
        ]
        return {"summary": summary, "nodes": nodes, "edges": edges}

    except Exception as e:
        logger.exception("[API/network] Error")
        raise HTTPException(500, str(e))


# ── Contagion ─────────────────────────────────────────────────────────────────

@app.post("/api/contagion")
def get_contagion(req: IPORequest):
    """Compute contagion risk index for all holders."""
    try:
        from network.holder_contagion import HolderContagionNetwork
        net = HolderContagionNetwork()
        net.build_graph()
        net.compute_graph_metrics()
        net.train_contagion_model()
        C   = net.compute_contagion_matrix()
        cri = net.compute_cri()

        # Top contagion pairs from matrix
        top_pairs = []
        if C is not None and len(C) > 0:
            C_vals = C.values
            idx = np.unravel_index(
                np.argsort(C_vals, axis=None)[-20:], C_vals.shape
            )
            nodes = list(C.index)
            for i, j in zip(idx[0], idx[1]):
                if i != j:
                    top_pairs.append({
                        "from_holder": nodes[i],
                        "to_holder":   nodes[j],
                        "probability": round(float(C_vals[i, j]), 4),
                    })
            top_pairs = sorted(top_pairs, key=lambda x: x["probability"], reverse=True)[:10]

        return {
            "cri_ranking":   cri.to_dict("records"),
            "top_contagion_pairs": top_pairs,
            "matrix_shape":  list(C.shape) if C is not None else [0, 0],
        }
    except Exception as e:
        logger.exception("[API/contagion] Error")
        raise HTTPException(500, str(e))


# ── Pressure Forecast ─────────────────────────────────────────────────────────

@app.post("/api/pressure-forecast")
def get_pressure_forecast(req: IPORequest):
    """Generate 365-day selling pressure forecast (Prophet + LightGBM blend)."""
    as_of = _parse_date(req.as_of)
    try:
        from temporal_models.pressure_model import TemporalPressureModel
        model = TemporalPressureModel()
        train_result = model.train([req.ipo_id])
        forecast     = model.forecast(req.ipo_id, as_of, horizon_days=365)
        return {"training_status": train_result, "forecast": forecast}
    except Exception as e:
        logger.exception("[API/pressure-forecast] Error")
        raise HTTPException(500, str(e))


# ── Monte Carlo ───────────────────────────────────────────────────────────────

@app.post("/api/monte-carlo")
def run_monte_carlo(req: MonteCarloRequest):
    """Run Monte Carlo supply shock simulation."""
    as_of = _parse_date(req.as_of)
    try:
        from simulation.monte_carlo import MonteCarloStressEngine
        mc = MonteCarloStressEngine(n_iterations=req.n_iterations)
        result = mc.run(req.ipo_id, as_of, req.scenario)
        return result
    except Exception as e:
        logger.exception("[API/monte-carlo] Error")
        raise HTTPException(500, str(e))


@app.post("/api/monte-carlo/compare")
def compare_scenarios(req: ScenarioCompareRequest):
    """Run all scenarios and return comparison."""
    as_of = _parse_date(req.as_of)
    try:
        from simulation.monte_carlo import MonteCarloStressEngine
        mc = MonteCarloStressEngine(n_iterations=2000)
        return mc.run_all_scenarios(req.ipo_id, as_of)
    except Exception as e:
        logger.exception("[API/monte-carlo/compare] Error")
        raise HTTPException(500, str(e))


# ── Insights ──────────────────────────────────────────────────────────────────

@app.post("/api/insights")
def get_insights(req: InsightRequest):
    """Generate AI executive narrative insights."""
    as_of = _parse_date(req.as_of)
    try:
        from insights.narrative_engine import VelmoraInsightsEngine
        insights_engine = VelmoraInsightsEngine()

        # Optionally gather advanced inputs
        cri_df = None
        net_summary = None
        forecast = None
        mc_result = None
        mc_scenarios = None

        if req.run_network:
            try:
                from network.holder_contagion import HolderContagionNetwork
                net = HolderContagionNetwork()
                net.build_graph()
                net.compute_graph_metrics()
                net.train_contagion_model()
                net.compute_contagion_matrix()
                cri_df = net.compute_cri()
                net_summary = net.get_network_summary()
            except Exception as e:
                logger.warning(f"[Insights] Network layer failed: {e}")

        if req.run_temporal:
            try:
                from temporal_models.pressure_model import TemporalPressureModel
                tpm = TemporalPressureModel()
                tpm.train([req.ipo_id])
                forecast = tpm.forecast(req.ipo_id, as_of, 365)
            except Exception as e:
                logger.warning(f"[Insights] Temporal layer failed: {e}")

        if req.run_monte_carlo:
            try:
                from simulation.monte_carlo import MonteCarloStressEngine
                mc = MonteCarloStressEngine(n_iterations=5000)
                mc_result    = mc.run(req.ipo_id, as_of, "base")
                mc_scenarios = mc.run_all_scenarios(req.ipo_id, as_of)
            except Exception as e:
                logger.warning(f"[Insights] MC layer failed: {e}")

        report = insights_engine.generate(
            ipo_id=req.ipo_id,
            as_of=as_of,
            cri_df=cri_df,
            network_summary=net_summary,
            forecast_result=forecast,
            mc_result=mc_result,
            mc_scenarios=mc_scenarios,
        )
        return report

    except Exception as e:
        logger.exception("[API/insights] Error")
        raise HTTPException(500, str(e))


# ── IPO Summary ───────────────────────────────────────────────────────────────

@app.get("/api/ipo/{ipo_id}/summary")
def ipo_summary(ipo_id: str, as_of: Optional[str] = Query(None)):
    """Full Phase 1 + Phase 2 metrics summary for one IPO."""
    as_of_date = _parse_date(as_of)
    session    = get_session(engine)
    ipo = session.query(IPO).filter_by(id=ipo_id).first()
    if not ipo:
        raise HTTPException(404, f"IPO {ipo_id} not found")

    metrics = EconomicMetricsEngine()
    report  = metrics.compute_full_metrics(ipo_id, as_of_date)

    holders_q = (
        session.query(OwnershipRecord)
        .filter_by(ipo_id=ipo_id)
        .order_by(OwnershipRecord.report_date.desc())
        .limit(20)
        .all()
    )

    return {
        "ipo": {
            "id":         ipo.id,
            "ticker":     ipo.ticker,
            "company":    ipo.company_name,
            "ipo_date":   str(ipo.ipo_date),
            "exchange":   ipo.exchange,
            "sector":     ipo.sector,
            "market_cap": float(ipo.market_cap_ipo) if ipo.market_cap_ipo else None,
        },
        "metrics": report,
        "ownership_count": len(holders_q),
    }


# ── Import numpy (used in contagion endpoint) ─────────────────────────────────
try:
    import numpy as np
except ImportError:
    pass


if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(level=logging.INFO)
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
