from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.database import get_db
from app.services.analysis_service import AnalysisService
from app.schemas.analysis_schema import (
    RunAnalysisRequest, AnalysisResultResponse, AnalysisSessionResponse
)

router = APIRouter(prefix="/api/analysis", tags=["Analysis"])


@router.post("/run", response_model=AnalysisResultResponse, summary="Run full analysis")
async def run_analysis(payload: RunAnalysisRequest, db: AsyncSession = Depends(get_db)):
    """
    Run a complete analysis for an IPO.

    Calls the ML service to compute:
    - Holder Pressure Index (HPI)
    - Fragility / institutional exit probability
    - Contagion risk and supply shock
    - Optional temporal forecast

    Results are stored in the database and returned.
    """
    service = AnalysisService(db)
    try:
        return await service.run_analysis(payload)
    except Exception as exc:
        raise HTTPException(status_code=502, detail={
            "error": "Analysis failed",
            "message": str(exc),
        })


@router.get("/sessions/{session_id}", response_model=AnalysisSessionResponse,
            summary="Get analysis session")
async def get_session(session_id: str, db: AsyncSession = Depends(get_db)):
    """Retrieve a specific analysis session and its status."""
    service = AnalysisService(db)
    session = await service.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
    return session


@router.get("/ipos/{ipo_id}/latest", response_model=AnalysisResultResponse,
            summary="Get latest analysis result")
async def get_latest_result(ipo_id: str, db: AsyncSession = Depends(get_db)):
    """Return the most recent analysis result for an IPO."""
    service = AnalysisService(db)
    result = await service.get_latest_result(ipo_id)
    if not result:
        raise HTTPException(status_code=404, detail=f"No analysis results found for IPO '{ipo_id}'")
    return AnalysisResultResponse(
        session_id=result.session_id,
        ipo_id=result.ipo_id,
        status="completed",
        hpi=result.hpi,
        fragility_index=result.fragility_index,
        contagion_risk=result.contagion_risk,
        supply_shock_index=result.supply_shock_index,
        temporal_forecast=result.temporal_forecast,
        created_at=result.created_at,
    )
