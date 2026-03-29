"""
Scenario Engine
================
Unified interface for running custom what-if scenarios.
Integrates Phase 1 metrics with Phase 2 advanced models.

Supported scenarios:
  holder_exit     — What if holder X exits today?
  market_shock    — What if VIX spikes to 40?
  lockup_burst    — What if lock-up expires tomorrow?
  coordinated     — What if top-3 holders exit simultaneously?
  custom          — Full user-defined parameter overrides

Each scenario returns updated values of:
  • HPI score
  • Contagion Risk Score
  • Supply pressure (days to absorb)
  • Monte Carlo distribution
  • Agent simulation outcome
"""

import logging
from datetime import date, timedelta
from typing import Dict, List, Optional
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from config.database import get_engine, get_session, IPO, Holder, OwnershipRecord, LockupEvent
from economic_metrics.economic_metrics import EconomicMetricsEngine
from advanced_ml_engine.monte_carlo.supply_shock_simulator import MonteCarloSupplyShockSimulator
from advanced_ml_engine.multi_agent.market_simulator import MultiAgentMarketSimulator

logger = logging.getLogger(__name__)


class ScenarioRunner:
    """Unified scenario simulation engine."""

    def __init__(self, use_sqlite: bool = True):
        self.use_sqlite = use_sqlite
        self.engine = get_engine(use_sqlite)
        self.session = get_session(self.engine)
        self.metrics = EconomicMetricsEngine(use_sqlite)
        self.mc_sim = MonteCarloSupplyShockSimulator(use_sqlite, n_paths=1000)
        self.mas_sim = MultiAgentMarketSimulator(use_sqlite)

    def run_scenario(
        self,
        ipo_id: str,
        scenario_type: str,
        as_of_date: Optional[date] = None,
        params: Optional[Dict] = None,
    ) -> Dict:
        """
        Run a scenario and return full impact analysis.

        scenario_type options:
          holder_exit, market_shock, lockup_burst, coordinated, custom
        """
        if as_of_date is None:
            ipo = self.session.query(IPO).filter_by(id=ipo_id).first()
            as_of_date = (ipo.ipo_date + timedelta(days=170)) if ipo and ipo.ipo_date else date.today()

        ipo = self.session.query(IPO).filter_by(id=ipo_id).first()
        if not ipo:
            return {"error": f"IPO {ipo_id} not found"}

        logger.info(f"[Scenario] Running: {scenario_type} | IPO={ipo.ticker} | Date={as_of_date}")

        # Baseline metrics
        baseline = self._compute_baseline(ipo_id, as_of_date)

        # Apply scenario
        scenario_fn = {
            "holder_exit": self._scenario_holder_exit,
            "market_shock": self._scenario_market_shock,
            "lockup_burst": self._scenario_lockup_burst,
            "coordinated": self._scenario_coordinated_exit,
            "custom": self._scenario_custom,
        }.get(scenario_type)

        if not scenario_fn:
            return {"error": f"Unknown scenario: {scenario_type}"}

        scenario_result = scenario_fn(ipo_id, as_of_date, params or {})

        # Monte Carlo under this scenario
        mc_scenario_map = {
            "holder_exit": "vc_dump",
            "market_shock": "bear_market",
            "lockup_burst": "lockup_burst",
            "coordinated": "coordinated",
            "custom": "custom",
        }
        mc_result = self.mc_sim.run_simulation(
            ipo_id, as_of_date,
            scenario=mc_scenario_map.get(scenario_type, "base"),
            custom_params=params,
        )

        # Multi-agent simulation
        mas_result = self.mas_sim.run_simulation(
            ipo_id, as_of_date, n_steps=60, n_episodes=3
        )

        return {
            "scenario_type": scenario_type,
            "ipo_id": ipo_id,
            "ticker": ipo.ticker,
            "as_of_date": str(as_of_date),
            "baseline": baseline,
            "scenario_impact": scenario_result,
            "delta": self._compute_deltas(baseline, scenario_result),
            "monte_carlo": {
                "expected_price_impact_pct": mc_result.get("price_impact", {}).get("mean"),
                "var95_price_impact_pct": mc_result.get("price_impact", {}).get("var_95"),
                "tail_risk_score": mc_result.get("tail_risk_score"),
                "days_to_absorb_mean": mc_result.get("days_to_absorb", {}).get("mean"),
            },
            "agent_simulation": {
                "mean_price_return": mas_result.get("price_outcomes", {}).get("mean_return"),
                "worst_case_return": mas_result.get("price_outcomes", {}).get("worst_return"),
                "dominant_strategy": mas_result.get("equilibrium", {}).get("dominant_strategy"),
            },
        }

    def _compute_baseline(self, ipo_id: str, as_of_date: date) -> Dict:
        hpi = self.metrics.compute_hpi(ipo_id, as_of_date)
        frag = self.metrics.compute_fragility(ipo_id, as_of_date)
        supply = self.metrics.compute_supply_pressure(ipo_id, as_of_date)
        return {
            "hpi_score": hpi.get("hpi_score", 0),
            "fragility_score": frag.get("fragility_score", 0),
            "days_to_absorb": supply.get("days_to_absorb", 0),
            "supply_pressure_score": supply.get("supply_pressure_score", 0),
        }

    def _scenario_holder_exit(self, ipo_id: str, as_of_date: date, params: Dict) -> Dict:
        """Simulate a specific holder (or largest holder) exiting."""
        holder_id = params.get("holder_id")

        # Find largest VC/PE holder if not specified
        if not holder_id:
            rec = (
                self.session.query(OwnershipRecord)
                .join(Holder, OwnershipRecord.holder_id == Holder.id)
                .filter(
                    OwnershipRecord.ipo_id == ipo_id,
                    Holder.holder_type.in_(["vc", "pe", "hedge_fund"]),
                )
                .order_by(OwnershipRecord.pct_float.desc())
                .first()
            )
            holder_id = rec.holder_id if rec else None

        if not holder_id:
            return {"status": "no_eligible_holder"}

        holder = self.session.query(Holder).filter_by(id=holder_id).first()
        exit_probs = {holder_id: 0.95} if holder_id else {}

        hpi = self.metrics.compute_hpi(ipo_id, as_of_date, exit_probs)
        supply = self.metrics.compute_supply_pressure(ipo_id, as_of_date, 90, exit_probs)

        return {
            "trigger_holder": holder.name if holder else holder_id,
            "trigger_holder_type": holder.holder_type if holder else "unknown",
            "hpi_score": hpi.get("hpi_score", 0),
            "days_to_absorb": supply.get("days_to_absorb", 0),
            "supply_pressure_score": supply.get("supply_pressure_score", 0),
        }

    def _scenario_market_shock(self, ipo_id: str, as_of_date: date, params: Dict) -> Dict:
        """Simulate a market shock (VIX spike, bear regime)."""
        vix_spike = params.get("vix_level", 40)
        # High VIX → higher exit probabilities for hedge funds/mutual funds
        shock_multipliers = {
            "hedge_fund": min(0.95, 0.70 * (vix_spike / 20)),
            "mutual_fund": min(0.60, 0.35 * (vix_spike / 20)),
            "vc": 0.72,   # VC less affected by market regime
        }
        exit_probs_override = {
            rec.holder_id: shock_multipliers.get(
                self.session.query(Holder).filter_by(id=rec.holder_id).first().holder_type
                if self.session.query(Holder).filter_by(id=rec.holder_id).first() else "unknown",
                0.5
            )
            for rec in (
                self.session.query(OwnershipRecord)
                .filter_by(ipo_id=ipo_id)
                .all()
            )
        }
        hpi = self.metrics.compute_hpi(ipo_id, as_of_date, exit_probs_override)
        supply = self.metrics.compute_supply_pressure(ipo_id, as_of_date, 90, exit_probs_override)
        return {
            "vix_level": vix_spike,
            "hpi_score": hpi.get("hpi_score", 0),
            "days_to_absorb": supply.get("days_to_absorb", 0),
            "supply_pressure_score": supply.get("supply_pressure_score", 0),
        }

    def _scenario_lockup_burst(self, ipo_id: str, as_of_date: date, params: Dict) -> Dict:
        """Simulate lock-up expiry happening tomorrow."""
        # Move as_of_date to day after lockup
        lockup = (
            self.session.query(LockupEvent)
            .filter(LockupEvent.ipo_id == ipo_id,
                    LockupEvent.holder_category != "underwriter")
            .order_by(LockupEvent.expiry_date)
            .first()
        )
        lockup_date = lockup.expiry_date if lockup else as_of_date
        one_day_after = lockup_date + timedelta(days=1)

        hpi = self.metrics.compute_hpi(ipo_id, one_day_after)
        frag = self.metrics.compute_fragility(ipo_id, one_day_after)
        supply = self.metrics.compute_supply_pressure(ipo_id, one_day_after)

        return {
            "lockup_expiry_date": str(lockup_date),
            "simulation_date": str(one_day_after),
            "hpi_score": hpi.get("hpi_score", 0),
            "fragility_score": frag.get("fragility_score", 0),
            "days_to_absorb": supply.get("days_to_absorb", 0),
            "supply_pressure_score": supply.get("supply_pressure_score", 0),
            "dominant_holders": hpi.get("dominant_holders", []),
        }

    def _scenario_coordinated_exit(self, ipo_id: str, as_of_date: date, params: Dict) -> Dict:
        """Simulate top-N holders exiting simultaneously."""
        n_holders = params.get("n_holders", 3)
        hpi_baseline = self.metrics.compute_hpi(ipo_id, as_of_date)
        breakdown = hpi_baseline.get("breakdown", [])
        top_holders = [b["holder_id"] for b in breakdown[:n_holders]]
        exit_probs = {hid: 0.95 for hid in top_holders}

        hpi = self.metrics.compute_hpi(ipo_id, as_of_date, exit_probs)
        supply = self.metrics.compute_supply_pressure(ipo_id, as_of_date, 90, exit_probs)

        return {
            "n_coordinated_exits": n_holders,
            "exiting_holders": top_holders,
            "hpi_score": hpi.get("hpi_score", 0),
            "days_to_absorb": supply.get("days_to_absorb", 0),
            "supply_pressure_score": supply.get("supply_pressure_score", 0),
        }

    def _scenario_custom(self, ipo_id: str, as_of_date: date, params: Dict) -> Dict:
        """Custom scenario with user-specified exit probabilities."""
        exit_probs = params.get("exit_probs", {})
        hpi = self.metrics.compute_hpi(ipo_id, as_of_date, exit_probs)
        supply = self.metrics.compute_supply_pressure(ipo_id, as_of_date, 90, exit_probs)
        return {
            "hpi_score": hpi.get("hpi_score", 0),
            "days_to_absorb": supply.get("days_to_absorb", 0),
            "supply_pressure_score": supply.get("supply_pressure_score", 0),
        }

    def _compute_deltas(self, baseline: Dict, scenario: Dict) -> Dict:
        """Compute change from baseline to scenario."""
        deltas = {}
        for key in ["hpi_score", "fragility_score", "days_to_absorb", "supply_pressure_score"]:
            b = baseline.get(key)
            s = scenario.get(key)
            if b is not None and s is not None:
                deltas[f"{key}_delta"] = round(s - b, 2)
                deltas[f"{key}_pct_change"] = round((s - b) / max(abs(b), 0.01) * 100, 2)
        return deltas
