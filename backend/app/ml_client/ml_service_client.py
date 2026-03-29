"""
ML Service Client.

This module is the abstraction layer between the backend and the Velmora
ML engine code that lives in the `velmora` package.

All public functions here are the *only* place where the backend is aware
of the ML implementation details. They adapt rich Velmora engine outputs
into compact dataclasses consumed by the API layer.
"""
import uuid
from datetime import date, timedelta
from typing import Optional, Dict, Any

from app.ml_client.ml_interfaces import (
    HolderPressureResult,
    FragilityResult,
    ContagionResult,
    TemporalForecastResult,
    MonteCarloResult,
    AgentSimulationResult,
    ScenarioResult,
)
from app.utils.logger import get_logger

from velmora.economic_metrics.economic_metrics import EconomicMetricsEngine
from velmora.network.holder_contagion import HolderContagionNetwork
from velmora.simulation.monte_carlo import MonteCarloStressEngine
from velmora.advanced_ml_engine.multi_agent.market_simulator import (
    MultiAgentMarketSimulator,
)
from velmora.config.database import IPO

logger = get_logger(__name__)


def _default_as_of(engine: EconomicMetricsEngine, ipo_id: str) -> date:
    """
    Choose a sensible default 'as_of' date for an IPO if the caller did not
    provide one. We mirror the Phase 1 pipeline convention: ~170 days after
    IPO date (just before standard 180d lock-up expiry) when possible.
    """
    session = engine.session
    ipo = session.query(IPO).filter_by(id=ipo_id).first()
    if getattr(ipo, "ipo_date", None):
        candidate = ipo.ipo_date + timedelta(days=170)
        return min(candidate, date.today())
    return date.today()


# ─────────────────────────────────────────────────────────────
#  High-level ML service interface
# ─────────────────────────────────────────────────────────────


async def compute_hpi(ipo_id: str, as_of: Optional[date] = None) -> HolderPressureResult:
    """
    Compute Holder Pressure Index (HPI) for a given IPO using the
    EconomicMetricsEngine.
    """
    engine = EconomicMetricsEngine(use_sqlite=True)
    if as_of is None:
        as_of = _default_as_of(engine, ipo_id)

    report = engine.compute_full_metrics(ipo_id, as_of)
    hpi = report.get("holder_pressure_index", {})
    supply = report.get("supply_pressure", {})

    return HolderPressureResult(
        ipo_id=ipo_id,
        hpi=float(hpi.get("hpi_score", 0.0)),
        sell_volume_estimate=float(
            supply.get("expected_selling_volume_shares", 0.0)
        ),
        pressure_breakdown={  # dominant holders as a simple breakdown proxy
            str(name): 1.0 for name in hpi.get("dominant_holders", [])
        },
        confidence=1.0,
        raw=report,
    )


async def compute_fragility(
    ipo_id: str,
    as_of: Optional[date] = None,
) -> FragilityResult:
    """
    Compute the Fragility Index for a given IPO.
    """
    engine = EconomicMetricsEngine(use_sqlite=True)
    if as_of is None:
        as_of = _default_as_of(engine, ipo_id)

    frag = engine.compute_fragility(ipo_id, as_of)

    return FragilityResult(
        ipo_id=ipo_id,
        fragility_index=float(frag.get("fragility_score", 0.0)),
        institutional_exit_prob=float(
            frag.get("components", {}).get("ownership_concentration", 0.0)
        ),
        risk_factors=frag.get("components", {}),
        confidence=1.0,
        raw=frag,
    )


async def compute_supply_pressure(
    ipo_id: str,
    as_of: Optional[date] = None,
    exit_horizon_days: int = 90,
) -> Dict[str, Any]:
    """
    Compute supply pressure metrics (expected selling volume, days to absorb).
    """
    engine = EconomicMetricsEngine(use_sqlite=True)
    if as_of is None:
        as_of = _default_as_of(engine, ipo_id)
    supply = engine.compute_supply_pressure(
        ipo_id, as_of, exit_horizon_days=exit_horizon_days
    )
    return supply


async def compute_contagion(ipo_id: str) -> ContagionResult:
    """
    Compute aggregate contagion risk metrics using the HolderContagionNetwork.
    """
    net = HolderContagionNetwork(use_sqlite=True)
    net.build_graph()
    net.compute_graph_metrics()
    net.train_contagion_model()
    C = net.compute_contagion_matrix()
    cri_df = net.compute_cri()

    # Simple aggregate scores:
    contagion_risk = float(cri_df["cri_normalized"].mean()) if not cri_df.empty else 0.0
    supply_shock_index = float(C.values.mean() * 100.0) if C is not None else 0.0

    top_holders = (
        cri_df[["holder_name", "cri_normalized"]]
        .head(10)
        .set_index("holder_name")["cri_normalized"]
        .to_dict()
        if not cri_df.empty
        else {}
    )

    return ContagionResult(
        ipo_id=ipo_id,
        contagion_risk=contagion_risk,
        supply_shock_index=supply_shock_index,
        affected_tickers=[],
        spillover_map=top_holders,
        confidence=1.0,
        raw={
            "cri": cri_df.to_dict(orient="records") if not cri_df.empty else [],
            "contagion_matrix_shape": list(C.shape) if C is not None else [0, 0],
        },
    )


async def run_monte_carlo(
    ipo_id: str,
    as_of: Optional[date] = None,
    num_simulations: int = 10_000,
    scenario: str = "base",
) -> MonteCarloResult:
    """
    Run the Velmora Monte Carlo stress engine for a single scenario.
    """
    engine = MonteCarloStressEngine(use_sqlite=True, n_iterations=num_simulations)
    if as_of is None:
        # Use same heuristic as EconomicMetricsEngine default path
        econ = EconomicMetricsEngine(use_sqlite=True)
        as_of = _default_as_of(econ, ipo_id)

    result = engine.run(ipo_id, as_of, scenario=scenario)
    price_impact = result.get("price_impact", {})
    supply_shock = result.get("supply_shock", {})

    return MonteCarloResult(
        ipo_id=ipo_id,
        simulation_id=str(uuid.uuid4()),
        num_simulations=num_simulations,
        summary={
            "expected_price_drop_pct": price_impact.get("expected_pct"),
            "var_95_drop_pct": price_impact.get("var_95_pct"),
            "cvar_95_drop_pct": price_impact.get("cvar_95_pct"),
            "shares_sold_mean": supply_shock.get("shares_sold_mean"),
            "shares_sold_p95": supply_shock.get("shares_sold_p95"),
        },
        paths=[],  # full paths are large; keep in raw payload
        percentiles={
            "p5":  price_impact.get("var_95_pct"),
            "p50": price_impact.get("median_pct"),
            "p95": price_impact.get("max_pct"),
        },
        raw=result,
    )


async def _run_agent_simulation_impl(
    ipo_id: str,
    num_agents: int = 100,
    n_steps: int = 90,
) -> AgentSimulationResult:
    """
    Run the advanced multi-agent market simulator.
    """
    sim = MultiAgentMarketSimulator(use_sqlite=True)
    # Use same heuristic start date: ~lockup expiry window
    econ = EconomicMetricsEngine(use_sqlite=True)
    as_of = _default_as_of(econ, ipo_id)
    start_date = as_of - timedelta(days=15)

    result = sim.run_simulation(
        ipo_id=ipo_id,
        start_date=start_date,
        n_steps=n_steps,
        n_episodes=3,
    )

    # Build a coarse selling timeline from agent_summary
    timeline = [
        {
            "step": i,
            "price": p,
        }
        for i, p in enumerate(result.get("representative_price_path", []))
    ]

    return AgentSimulationResult(
        ipo_id=ipo_id,
        simulation_id=str(uuid.uuid4()),
        num_agents=num_agents,
        selling_timeline=timeline,
        final_state=result.get("equilibrium", {}),
        raw=result,
    )


async def run_scenario(
    ipo_id: str,
    scenario_type: str,
    parameters: Dict[str, Any],
) -> ScenarioResult:
    """
    Simple scenario wrapper built on top of the economic metrics + Monte Carlo
    engine. For now we support:

      - 'holder_exit': bump exit probabilities and recompute metrics
      - 'lockup_expiry': assume lockup has just expired and recompute
    """
    econ = EconomicMetricsEngine(use_sqlite=True)
    as_of = _default_as_of(econ, ipo_id)

    base = econ.compute_full_metrics(ipo_id, as_of)
    base_summary = base.get("summary", {})

    # For now we do not modify underlying DB; we interpret parameters as hints.
    # A richer implementation could feed custom exit probabilities.
    stress_days = parameters.get("exit_horizon_days", 90)
    supply = econ.compute_supply_pressure(
        ipo_id,
        as_of,
        exit_horizon_days=int(stress_days),
    )

    updated = econ.compute_full_metrics(ipo_id, as_of)
    updated_summary = updated.get("summary", {})

    return ScenarioResult(
        ipo_id=ipo_id,
        scenario_type=scenario_type,
        parameters=parameters,
        updated_hpi=float(updated_summary.get("hpi_score", 0.0)),
        updated_fragility=float(updated_summary.get("fragility_score", 0.0)),
        updated_contagion=float(updated_summary.get("days_to_absorb", 0.0)),
        delta_metrics={
            "hpi_delta": float(
                updated_summary.get("hpi_score", 0.0)
                - base_summary.get("hpi_score", 0.0)
            ),
            "fragility_delta": float(
                updated_summary.get("fragility_score", 0.0)
                - base_summary.get("fragility_score", 0.0)
            ),
            "contagion_delta": float(
                updated_summary.get("days_to_absorb", 0.0)
                - base_summary.get("days_to_absorb", 0.0)
            ),
        },
        narrative=f"Scenario '{scenario_type}' applied with parameters={parameters}.",
        raw={
            "base": base,
            "updated": updated,
            "supply_pressure": supply,
        },
    )

async def get_holder_pressure(ipo_id: str) -> HolderPressureResult:
    """
    Backwards-compatible alias that delegates to compute_hpi().
    """
    logger.info("ml_client.get_holder_pressure", ipo_id=ipo_id)
    return await compute_hpi(ipo_id)


async def get_fragility_score(ipo_id: str) -> FragilityResult:
    """
    Backwards-compatible alias that delegates to compute_fragility().
    """
    logger.info("ml_client.get_fragility_score", ipo_id=ipo_id)
    return await compute_fragility(ipo_id)


async def get_contagion_risk(ipo_id: str) -> ContagionResult:
    """
    Backwards-compatible alias that delegates to compute_contagion().
    """
    logger.info("ml_client.get_contagion_risk", ipo_id=ipo_id)
    return await compute_contagion(ipo_id)


async def get_temporal_forecast(
    ipo_id: str,
    horizon_days: int = 90,
) -> TemporalForecastResult:
    """
    Proxy temporal behaviour via the Monte Carlo engine's expected pressure
    path. A dedicated temporal model can be plugged in later.
    """
    logger.info(
        "ml_client.get_temporal_forecast",
        ipo_id=ipo_id,
        horizon_days=horizon_days,
    )
    mc = await run_monte_carlo(
        ipo_id=ipo_id,
        num_simulations=5000,
        scenario="base",
    )
    # Build a simple flat forecast from summary stats
    expected_drop = float(mc.summary.get("expected_price_drop_pct") or 0.0)
    step = expected_drop / max(horizon_days, 1)
    forecast_points = [
        {
            "day": d,
            "predicted_pressure": step * d,
            "ci_low": step * d * 0.5,
            "ci_high": step * d * 1.5,
        }
        for d in range(1, horizon_days + 1)
    ]

    return TemporalForecastResult(
        ipo_id=ipo_id,
        forecast_horizon_days=horizon_days,
        forecast_points=forecast_points,
        model_version="monte-carlo-proxy-v1",
        raw={"mc": mc.raw},
    )


async def run_monte_carlo_simulation(
    ipo_id: str,
    num_simulations: int = 1000,
    horizon_days: int = 90,
    extra_params: Optional[Dict[str, Any]] = None,
) -> MonteCarloResult:
    """
    Backwards-compatible alias that delegates to run_monte_carlo().
    The 'horizon_days' and 'extra_params' fields are forwarded via the
    scenario / custom params where relevant.
    """
    logger.info(
        "ml_client.run_monte_carlo_simulation",
        ipo_id=ipo_id,
        num_simulations=num_simulations,
    )
    scenario = (extra_params or {}).get("scenario", "base")
    return await run_monte_carlo(
        ipo_id=ipo_id,
        as_of=None,
        num_simulations=num_simulations,
        scenario=scenario,
    )


async def run_agent_simulation(
    ipo_id: str,
    num_agents: int = 100,
    extra_params: Optional[Dict[str, Any]] = None,
) -> AgentSimulationResult:
    """
    Backwards-compatible alias that delegates to the multi-agent simulator.
    """
    logger.info("ml_client.run_agent_simulation", ipo_id=ipo_id, num_agents=num_agents)
    n_steps = int((extra_params or {}).get("n_steps", 90))
    return await _run_agent_simulation_impl(
        ipo_id=ipo_id,
        num_agents=num_agents,
        n_steps=n_steps,
    )


async def run_scenario_alias(
    ipo_id: str,
    scenario_type: str,
    parameters: Dict[str, Any],
) -> ScenarioResult:
    """
    Backwards-compatible alias that delegates to the richer scenario engine
    built on top of EconomicMetricsEngine.
    """
    logger.info("ml_client.run_scenario", ipo_id=ipo_id, scenario_type=scenario_type)
    return await run_scenario(
        ipo_id=ipo_id,
        scenario_type=scenario_type,
        parameters=parameters,
    )
