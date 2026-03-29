from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.database import get_db
from app.services.scenario_service import ScenarioService
from app.schemas.simulation_schema import ScenarioRequest

router = APIRouter(prefix="/api/scenario", tags=["Scenarios"])


@router.post("/run", summary="Run a user-defined scenario")
async def run_scenario(payload: ScenarioRequest, db: AsyncSession = Depends(get_db)):
    """
    Run a what-if scenario through the ML engine.

    **Supported scenario types:**
    - `holder_exit` — simulate one or more major holders exiting
    - `lockup_expiry` — simulate lockup expiration pressure

    Returns updated HPI, fragility, and contagion metrics versus baseline.
    """
    service = ScenarioService(db)
    try:
        return await service.run_scenario(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail={"error": "Invalid scenario", "message": str(exc)})
    except Exception as exc:
        raise HTTPException(status_code=502, detail={
            "error": "Scenario failed",
            "message": str(exc),
        })


@router.get("/{scenario_id}", summary="Get scenario result")
async def get_scenario(scenario_id: str, db: AsyncSession = Depends(get_db)):
    """Retrieve the result of a specific scenario run."""
    service = ScenarioService(db)
    scenario = await service.get_scenario(scenario_id)
    if not scenario:
        raise HTTPException(status_code=404, detail=f"Scenario '{scenario_id}' not found")
    return {
        "scenario_id": scenario.id,
        "ipo_id": scenario.ipo_id,
        "name": scenario.name,
        "scenario_type": scenario.scenario_type,
        "parameters": scenario.parameters,
        "status": scenario.status,
        "result_metrics": scenario.result_metrics,
        "created_at": scenario.created_at,
    }


@router.get("/ipo/{ipo_id}", summary="List scenarios for an IPO")
async def list_scenarios(ipo_id: str, db: AsyncSession = Depends(get_db)):
    """List all scenario experiments run for a given IPO."""
    service = ScenarioService(db)
    scenarios = await service.list_scenarios(ipo_id)
    return [
        {
            "scenario_id": s.id,
            "name": s.name,
            "scenario_type": s.scenario_type,
            "status": s.status,
            "created_at": s.created_at,
        }
        for s in scenarios
    ]
