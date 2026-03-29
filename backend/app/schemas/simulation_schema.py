from datetime import datetime
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field


class MonteCarloRequest(BaseModel):
    ipo_id: str
    num_simulations: int = Field(default=1000, ge=100, le=100_000)
    horizon_days: int = Field(default=90, ge=1, le=365)
    extra_params: Optional[Dict[str, Any]] = None
    run_async: bool = True


class AgentSimulationRequest(BaseModel):
    ipo_id: str
    num_agents: int = Field(default=100, ge=10, le=10_000)
    extra_params: Optional[Dict[str, Any]] = None
    run_async: bool = True


class SimulationStatusResponse(BaseModel):
    simulation_id: str
    ipo_id: str
    simulation_type: str
    status: str
    celery_task_id: Optional[str] = None
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error_message: Optional[str] = None

    class Config:
        from_attributes = True


class SimulationResultResponse(SimulationStatusResponse):
    parameters: Optional[Dict[str, Any]] = None
    summary: Optional[Dict[str, Any]] = None
    percentiles: Optional[Dict[str, Any]] = None
    selling_timeline: Optional[List[Dict[str, Any]]] = None

    class Config:
        from_attributes = True


class ScenarioRequest(BaseModel):
    ipo_id: str
    name: str
    description: Optional[str] = None
    scenario_type: str  # holder_exit | lockup_expiry
    parameters: Dict[str, Any] = Field(default_factory=dict)


class ScenarioResponse(BaseModel):
    scenario_id: str
    ipo_id: str
    scenario_type: str
    status: str
    result_metrics: Optional[Dict[str, Any]] = None
    created_at: datetime

    class Config:
        from_attributes = True
