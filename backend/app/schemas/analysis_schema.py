from datetime import datetime
from typing import Optional, List, Dict, Any
from pydantic import BaseModel


class RunAnalysisRequest(BaseModel):
    ipo_id: str
    include_forecast: bool = True
    forecast_horizon_days: int = 90


class AnalysisResultResponse(BaseModel):
    session_id: str
    ipo_id: str
    status: str
    hpi: Optional[float] = None
    fragility_index: Optional[float] = None
    contagion_risk: Optional[float] = None
    supply_shock_index: Optional[float] = None
    temporal_forecast: Optional[List[Dict[str, Any]]] = None
    simulation_summary: Optional[Dict[str, Any]] = None
    created_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class AnalysisSessionResponse(BaseModel):
    id: str
    ipo_id: str
    status: str
    triggered_by: Optional[str]
    error_message: Optional[str]
    started_at: Optional[datetime]
    completed_at: Optional[datetime]
    created_at: datetime

    class Config:
        from_attributes = True
