from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.database import get_db
from app.services.simulation_service import SimulationService
from app.schemas.simulation_schema import MonteCarloRequest, AgentSimulationRequest

router = APIRouter(prefix="/api/simulation", tags=["Simulations"])


@router.post("/montecarlo", summary="Run Monte Carlo simulation")
async def run_montecarlo(payload: MonteCarloRequest, db: AsyncSession = Depends(get_db)):
    """
    Dispatch a Monte Carlo simulation for an IPO.

    By default runs asynchronously via Celery — poll the returned
    `simulation_id` at `/api/simulation/{simulation_id}` for results.

    Set `run_async: false` for a synchronous (blocking) response.
    """
    service = SimulationService(db)
    try:
        return await service.run_montecarlo(payload)
    except Exception as exc:
        raise HTTPException(status_code=502, detail={
            "error": "Monte Carlo simulation failed",
            "message": str(exc),
        })


@router.post("/agents", summary="Run agent-based simulation")
async def run_agents(payload: AgentSimulationRequest, db: AsyncSession = Depends(get_db)):
    """
    Dispatch an agent-based selling simulation for an IPO.

    Returns a selling timeline showing how institutional agents exit over time.
    """
    service = SimulationService(db)
    try:
        return await service.run_agents(payload)
    except Exception as exc:
        raise HTTPException(status_code=502, detail={
            "error": "Agent simulation failed",
            "message": str(exc),
        })


@router.get("/{simulation_id}", summary="Get simulation status / result")
async def get_simulation(simulation_id: str, db: AsyncSession = Depends(get_db)):
    """Poll the status and results of a queued or completed simulation."""
    service = SimulationService(db)
    sim = await service.get_simulation(simulation_id)
    if not sim:
        raise HTTPException(status_code=404, detail=f"Simulation '{simulation_id}' not found")
    return {
        "simulation_id": sim.id,
        "ipo_id": sim.ipo_id,
        "simulation_type": sim.simulation_type,
        "status": sim.status,
        "celery_task_id": sim.celery_task_id,
        "parameters": sim.parameters,
        "summary": sim.summary,
        "percentiles": sim.percentiles,
        "selling_timeline": sim.paths if sim.simulation_type == "agent" else None,
        "created_at": sim.created_at,
        "completed_at": sim.completed_at,
    }


@router.get("/ipo/{ipo_id}", summary="List simulations for an IPO")
async def list_simulations(ipo_id: str, db: AsyncSession = Depends(get_db)):
    """List all simulations run for a given IPO."""
    service = SimulationService(db)
    sims = await service.list_simulations(ipo_id)
    return [
        {
            "simulation_id": s.id,
            "simulation_type": s.simulation_type,
            "status": s.status,
            "created_at": s.created_at,
        }
        for s in sims
    ]
