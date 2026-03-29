"""
ML Service Interface Definitions.

These dataclasses define the contract between the backend and the ML engine.
Cursor will connect these interfaces to real ML model implementations.
"""
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any


@dataclass
class HolderPressureResult:
    """Result from get_holder_pressure()"""
    ipo_id: str
    hpi: float                          # Holder Pressure Index (0–100)
    sell_volume_estimate: float         # Estimated shares likely to be sold
    pressure_breakdown: Dict[str, float] = field(default_factory=dict)
    confidence: float = 0.0
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FragilityResult:
    """Result from get_fragility_score()"""
    ipo_id: str
    fragility_index: float              # Exit probability index (0–100)
    institutional_exit_prob: float      # Probability institutions exit within 90 days
    risk_factors: Dict[str, float] = field(default_factory=dict)
    confidence: float = 0.0
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ContagionResult:
    """Result from get_contagion_risk()"""
    ipo_id: str
    contagion_risk: float               # Contagion risk score (0–100)
    supply_shock_index: float           # Supply shock estimate (0–100)
    affected_tickers: List[str] = field(default_factory=list)
    spillover_map: Dict[str, float] = field(default_factory=dict)
    confidence: float = 0.0
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TemporalForecastResult:
    """Result from get_temporal_forecast()"""
    ipo_id: str
    forecast_horizon_days: int
    forecast_points: List[Dict[str, Any]] = field(default_factory=list)
    # e.g. [{"day": 1, "predicted_pressure": 71.2, "confidence_interval": [65, 78]}, ...]
    model_version: str = "unknown"
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MonteCarloResult:
    """Result from run_monte_carlo_simulation()"""
    ipo_id: str
    simulation_id: str
    num_simulations: int
    summary: Dict[str, Any] = field(default_factory=dict)
    # e.g. {"mean_exit_day": 45, "median_price_impact": -12.3}
    paths: List[List[float]] = field(default_factory=list)
    percentiles: Dict[str, float] = field(default_factory=dict)
    # e.g. {"p5": -22.1, "p25": -10.5, "p50": -4.2, "p75": 2.1, "p95": 15.0}
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentSimulationResult:
    """Result from run_agent_simulation()"""
    ipo_id: str
    simulation_id: str
    num_agents: int
    selling_timeline: List[Dict[str, Any]] = field(default_factory=list)
    # e.g. [{"day": 1, "agents_selling": 3, "volume_sold": 500000}, ...]
    final_state: Dict[str, Any] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ScenarioResult:
    """Result from run_scenario()"""
    ipo_id: str
    scenario_type: str
    parameters: Dict[str, Any]
    updated_hpi: float
    updated_fragility: float
    updated_contagion: float
    delta_metrics: Dict[str, float] = field(default_factory=dict)
    narrative: str = ""
    raw: Dict[str, Any] = field(default_factory=dict)
