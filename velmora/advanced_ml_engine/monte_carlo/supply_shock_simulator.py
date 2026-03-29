"""
Monte Carlo Supply Shock Simulator
=====================================
Stochastic simulation engine for stress-testing supply shocks under
different exit scenarios. Runs thousands of simulation paths to
produce empirical distributions of selling pressure outcomes.

Scenarios modeled:
  1. Single large VC exit (baseline)
  2. Multiple funds exiting simultaneously (coordinated scenario)
  3. Lock-up expiration cluster (calendar risk)
  4. Tail scenario: all high-probability sellers exit in 30 days

Model:
  For each simulation path:
    - Sample each holder's exit decision from Bernoulli(p_i × correlation_factor)
    - Compute total selling volume for that path
    - Apply market impact function: ΔP/P = λ × (Volume / ADV)^γ
    - Record price impact and days-to-absorb

Market impact model (Kyle-Obizhaeva-Wang):
  ΔP/P = σ × sqrt(Q / ADV_daily) × sign(direction)
  where σ = daily volatility, Q = selling volume

Output metrics:
  E[supply_shock]             expected shock
  VaR(95%)                    value at risk
  CVaR(95%)                   expected shortfall
  P(extreme shock > 20%)      tail risk probability
"""

import math
import logging
import json
import numpy as np
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from config.settings import HPI_WEIGHTS, BACKTESTS_DIR
from config.database import get_engine, get_session, init_db
from config.database import IPO, Holder, OwnershipRecord, MarketDataPoint, LockupEvent

logger = logging.getLogger(__name__)


class StochasticEngine:
    """
    Core stochastic simulation engine.
    Handles correlated Bernoulli sampling across holders.
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

    def sample_correlated_exits(
        self,
        exit_probs: np.ndarray,     # (N,) individual exit probabilities
        correlation_matrix: np.ndarray,  # (N, N) holder correlation matrix
        n_paths: int = 1000,
    ) -> np.ndarray:
        """
        Sample correlated exit decisions using Gaussian copula.
        Outputs: (n_paths, N) binary matrix of who exits in each path.

        Gaussian copula approach:
          1. Generate correlated Gaussians from Σ
          2. Map to uniform via Φ (normal CDF)
          3. Compare to thresholds Φ^{-1}(p_i) per holder
        """
        N = len(exit_probs)
        # Cholesky decomposition of correlation matrix
        try:
            L = np.linalg.cholesky(correlation_matrix + 1e-6 * np.eye(N))
        except np.linalg.LinAlgError:
            # Fallback: independent sampling if matrix is ill-conditioned
            L = np.eye(N)

        # Sample standard normals: (n_paths, N)
        Z = self.rng.standard_normal((n_paths, N)) @ L.T

        # Convert to uniform: Φ(Z)
        from scipy.stats import norm
        U = norm.cdf(Z)

        # Exit = 1 if U_i < p_i
        thresholds = exit_probs[np.newaxis, :]   # (1, N)
        exits = (U < thresholds).astype(np.int32)

        return exits

    def compute_holder_correlation_matrix(
        self,
        holder_types: List[str],
        co_invest_matrix: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Build correlation matrix between holders.
        Same-type holders are more correlated (herding behavior).
        Co-investing holders are additionally correlated.

        Base correlations (from empirical literature):
          VC-VC: 0.45   (herding, same lockup structures)
          PE-PE: 0.35
          HF-HF: 0.30
          MF-MF: 0.20
          Cross-type: 0.10–0.20
        """
        N = len(holder_types)
        BASE_CORR = {
            ("vc", "vc"): 0.45,
            ("pe", "pe"): 0.35,
            ("hedge_fund", "hedge_fund"): 0.30,
            ("mutual_fund", "mutual_fund"): 0.20,
            ("insider", "insider"): 0.25,
        }
        CROSS_CORR = 0.10

        C = np.eye(N, dtype=np.float32)
        for i in range(N):
            for j in range(i + 1, N):
                ti, tj = holder_types[i], holder_types[j]
                key1, key2 = (ti, tj), (tj, ti)
                base = BASE_CORR.get(key1, BASE_CORR.get(key2, CROSS_CORR))

                # Add co-investment bonus
                if co_invest_matrix is not None:
                    base = min(0.95, base + co_invest_matrix[i, j] * 0.20)

                C[i, j] = base
                C[j, i] = base

        return C


class MonteCarloSupplyShockSimulator:
    """
    Runs Monte Carlo simulations of supply shocks for IPO stocks.
    """

    # Kyle-Obizhaeva-Wang market impact parameters
    KYLE_LAMBDA = 0.1      # market impact coefficient
    MARKET_CAPACITY = 0.20  # fraction of ADV absorbable per day without major impact

    def __init__(self, use_sqlite: bool = True, n_paths: int = 2000, seed: int = 42):
        self.engine = get_engine(use_sqlite)
        init_db(self.engine)
        self.session = get_session(self.engine)
        self.n_paths = n_paths
        self.stochastic = StochasticEngine(seed)
        self.rng = np.random.default_rng(seed)

    def run_simulation(
        self,
        ipo_id: str,
        as_of_date: date,
        scenario: str = "base",
        custom_params: Optional[Dict] = None,
    ) -> Dict:
        """
        Run Monte Carlo simulation for an IPO.

        Scenarios:
          base        — Each holder exits with their modeled probability
          vc_dump     — All VC holders set to 95% exit probability
          coordinated — All high-probability holders synchronized exit
          lockup_burst — Lock-up expires tomorrow
          stress      — 2× all exit probabilities, high correlation
          bear_market — Exit probs × 1.5, VIX doubled, liquidity halved

        Returns full simulation result including distribution metrics.
        """
        ipo = self.session.query(IPO).filter_by(id=ipo_id).first()
        if not ipo:
            return {"error": f"IPO {ipo_id} not found"}

        # Gather holders and their positions
        holders_data = self._get_holders_data(ipo_id, as_of_date)
        if not holders_data:
            return {"error": "no holder data available"}

        # Apply scenario modifications
        holders_data = self._apply_scenario(holders_data, scenario, custom_params)

        # Get market data for ADV and volatility
        market_params = self._get_market_params(ipo, as_of_date)

        # Build probability vector and correlation matrix
        exit_probs = np.array([h["exit_prob"] for h in holders_data], dtype=np.float32)
        holder_types = [h["holder_type"] for h in holders_data]
        N = len(holders_data)

        # Build co-investment matrix (proxy: all co-invest since same IPO)
        co_invest = np.ones((N, N), dtype=np.float32) * 0.5
        np.fill_diagonal(co_invest, 0)

        correlation_matrix = self.stochastic.compute_holder_correlation_matrix(
            holder_types, co_invest
        )

        # Monte Carlo sampling
        exits_matrix = self.stochastic.sample_correlated_exits(
            exit_probs, correlation_matrix, self.n_paths
        )

        # Compute supply shock for each path
        shares_held = np.array([h["shares_held"] for h in holders_data], dtype=np.float32)
        partial_factors = np.array([h["partial_exit_factor"] for h in holders_data], dtype=np.float32)

        # Total shares sold per path: (n_paths,)
        shares_sold_paths = (exits_matrix * shares_held * partial_factors).sum(axis=1)

        # Market impact per path: price drop estimate
        adv = market_params["adv"]
        volatility = market_params["volatility"]
        price = market_params["price"]

        # Kyle-Wang impact model: ΔP/P = σ × sqrt(Q/ADV)
        if adv > 0:
            impact_paths = volatility * np.sqrt(shares_sold_paths / adv)
        else:
            impact_paths = np.zeros(self.n_paths)

        # Days to absorb
        daily_capacity = adv * self.MARKET_CAPACITY
        days_absorb_paths = np.where(
            daily_capacity > 0,
            shares_sold_paths / daily_capacity,
            np.full(self.n_paths, 999.0),
        )

        # Clip to reasonable range
        impact_paths = np.clip(impact_paths, 0, 1)
        days_absorb_paths = np.clip(days_absorb_paths, 0, 365)

        result = self._compute_distribution_metrics(
            impact_paths=impact_paths,
            days_absorb_paths=days_absorb_paths,
            shares_sold_paths=shares_sold_paths,
            price=price,
            n_paths=self.n_paths,
        )

        result.update({
            "ipo_id": ipo_id,
            "ticker": ipo.ticker,
            "scenario": scenario,
            "as_of_date": str(as_of_date),
            "n_paths": self.n_paths,
            "n_holders": N,
            "market_params": market_params,
            "holder_summary": self._summarize_holders(holders_data),
        })

        return result

    def _compute_distribution_metrics(
        self,
        impact_paths: np.ndarray,
        days_absorb_paths: np.ndarray,
        shares_sold_paths: np.ndarray,
        price: float,
        n_paths: int,
    ) -> Dict:
        """Compute distribution statistics from simulation paths."""

        # Price impact distribution
        pct_impact = impact_paths * 100  # convert to percentage

        metrics = {
            "price_impact": {
                "mean": round(float(np.mean(pct_impact)), 3),
                "median": round(float(np.median(pct_impact)), 3),
                "std": round(float(np.std(pct_impact)), 3),
                "var_95": round(float(np.percentile(pct_impact, 95)), 3),
                "cvar_95": round(float(pct_impact[pct_impact >= np.percentile(pct_impact, 95)].mean()), 3),
                "var_99": round(float(np.percentile(pct_impact, 99)), 3),
                "max": round(float(np.max(pct_impact)), 3),
                "p_above_5pct": round(float(np.mean(pct_impact > 5)), 4),
                "p_above_10pct": round(float(np.mean(pct_impact > 10)), 4),
                "p_above_20pct": round(float(np.mean(pct_impact > 20)), 4),
            },
            "days_to_absorb": {
                "mean": round(float(np.mean(days_absorb_paths)), 2),
                "median": round(float(np.median(days_absorb_paths)), 2),
                "var_95": round(float(np.percentile(days_absorb_paths, 95)), 2),
                "max": round(float(np.max(days_absorb_paths)), 2),
            },
            "shares_sold": {
                "mean": round(float(np.mean(shares_sold_paths))),
                "var_95": round(float(np.percentile(shares_sold_paths, 95))),
                "value_usd_mean": round(float(np.mean(shares_sold_paths)) * price, 2),
                "value_usd_95": round(float(np.percentile(shares_sold_paths, 95)) * price, 2),
            },
            # Histogram buckets for visualization
            "impact_histogram": self._histogram(pct_impact, bins=20, range_=(0, 50)),
            "tail_risk_score": round(min(100, float(np.mean(pct_impact > 10)) * 100 * 3), 2),
        }
        return metrics

    def _histogram(self, data: np.ndarray, bins: int = 20, range_: Tuple = (0, 50)) -> Dict:
        counts, edges = np.histogram(data, bins=bins, range=range_)
        return {
            "counts": counts.tolist(),
            "bin_edges": [round(float(e), 2) for e in edges.tolist()],
            "bin_centers": [round(float((edges[i] + edges[i+1]) / 2), 2) for i in range(len(edges)-1)],
        }

    def _get_holders_data(self, ipo_id: str, as_of_date: date) -> List[Dict]:
        """Fetch holder positions for this IPO."""
        # Get latest ownership snapshot
        latest_date = (
            self.session.query(OwnershipRecord.report_date)
            .filter(OwnershipRecord.ipo_id == ipo_id, OwnershipRecord.report_date <= as_of_date)
            .order_by(OwnershipRecord.report_date.desc())
            .first()
        )
        if not latest_date:
            return []

        records = (
            self.session.query(OwnershipRecord)
            .filter(OwnershipRecord.ipo_id == ipo_id, OwnershipRecord.report_date == latest_date[0])
            .all()
        )

        result = []
        for rec in records:
            holder = self.session.query(Holder).filter_by(id=rec.holder_id).first()
            if not holder:
                continue

            htype = holder.holder_type or "unknown"
            base_exit_prob = HPI_WEIGHTS.get(htype, 0.45)

            # Partial exit factor: VC/PE sell in tranches, MF less so
            partial = {"vc": 0.65, "pe": 0.60, "hedge_fund": 0.55,
                       "mutual_fund": 0.35, "insider": 0.40}.get(htype, 0.45)

            result.append({
                "holder_id": rec.holder_id,
                "holder_name": holder.name,
                "holder_type": htype,
                "shares_held": int(rec.shares_held or 0),
                "pct_float": float(rec.pct_float or 0),
                "exit_prob": base_exit_prob,
                "exit_prob_original": base_exit_prob,
                "partial_exit_factor": partial,
            })

        return result

    def _apply_scenario(self, holders: List[Dict], scenario: str, params: Optional[Dict]) -> List[Dict]:
        """Modify exit probabilities according to scenario."""
        modified = [dict(h) for h in holders]

        if scenario == "vc_dump":
            for h in modified:
                if h["holder_type"] == "vc":
                    h["exit_prob"] = 0.95

        elif scenario == "coordinated":
            for h in modified:
                if h["exit_prob"] >= 0.60:
                    h["exit_prob"] = min(0.95, h["exit_prob"] * 1.5)

        elif scenario == "lockup_burst":
            # Simulate lockup expiry: multiply by timing factor 1.0
            for h in modified:
                if h["holder_type"] in ("vc", "pe", "insider"):
                    h["exit_prob"] = min(0.95, h["exit_prob"] * 1.4)

        elif scenario == "stress":
            for h in modified:
                h["exit_prob"] = min(0.95, h["exit_prob"] * 2.0)

        elif scenario == "bear_market":
            for h in modified:
                h["exit_prob"] = min(0.90, h["exit_prob"] * 1.5)
                h["partial_exit_factor"] = min(0.90, h["partial_exit_factor"] * 1.3)

        elif scenario == "custom" and params:
            for h in modified:
                multiplier = params.get("exit_prob_multiplier", 1.0)
                h["exit_prob"] = min(0.99, h["exit_prob"] * multiplier)

        return modified

    def _get_market_params(self, ipo: IPO, as_of_date: date) -> Dict:
        """Get market parameters for impact computation."""
        data_points = (
            self.session.query(MarketDataPoint)
            .filter(MarketDataPoint.ipo_id == ipo.id, MarketDataPoint.date <= as_of_date)
            .order_by(MarketDataPoint.date.desc())
            .limit(20)
            .all()
        )

        closes = [float(d.close) for d in data_points if d.close]
        volumes = [int(d.volume) for d in data_points if d.volume]

        price = closes[0] if closes else float(ipo.ipo_price or 20)
        adv = sum(volumes) / len(volumes) if volumes else float(ipo.float_shares or 5e6) * 0.01

        # 20-day realized volatility
        vol = 0.03  # default 3% daily
        if len(closes) >= 5:
            log_returns = [math.log(closes[i] / closes[i+1])
                           for i in range(len(closes)-1) if closes[i] and closes[i+1] > 0]
            if log_returns:
                vol = float(np.std(log_returns))

        return {
            "price": price,
            "adv": adv,
            "volatility": vol,
            "float_shares": float(ipo.float_shares or 1e7),
        }

    def _summarize_holders(self, holders: List[Dict]) -> List[Dict]:
        return sorted([
            {
                "name": h["holder_name"],
                "type": h["holder_type"],
                "pct_float": round(h["pct_float"] * 100, 2),
                "exit_prob": round(h["exit_prob"], 3),
            }
            for h in holders
        ], key=lambda x: x["exit_prob"], reverse=True)[:8]

    def run_scenario_comparison(self, ipo_id: str, as_of_date: date) -> Dict:
        """Run all scenarios and compare outcomes side-by-side."""
        scenarios = ["base", "vc_dump", "coordinated", "lockup_burst", "stress", "bear_market"]
        results = {}

        for scenario in scenarios:
            r = self.run_simulation(ipo_id, as_of_date, scenario)
            if "error" not in r:
                results[scenario] = {
                    "expected_impact_pct": r["price_impact"]["mean"],
                    "var95_impact_pct": r["price_impact"]["var_95"],
                    "cvar95_impact_pct": r["price_impact"]["cvar_95"],
                    "p_extreme_shock": r["price_impact"]["p_above_10pct"],
                    "days_absorb_mean": r["days_to_absorb"]["mean"],
                    "tail_risk_score": r["tail_risk_score"],
                }

        # Rank scenarios by severity
        ranking = sorted(
            results.items(),
            key=lambda x: x[1]["var95_impact_pct"],
            reverse=True
        )

        return {
            "ipo_id": ipo_id,
            "as_of_date": str(as_of_date),
            "scenario_results": results,
            "scenario_ranking": [r[0] for r in ranking],
            "worst_case": ranking[0][0] if ranking else None,
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sim = MonteCarloSupplyShockSimulator(n_paths=500)
    from config.database import get_engine, get_session, IPO
    session = get_session(get_engine(True))
    ipo = session.query(IPO).filter(IPO.ticker != "TTEST").first()
    if ipo and ipo.ipo_date:
        from datetime import date, timedelta
        as_of = ipo.ipo_date + timedelta(days=170)
        result = sim.run_simulation(ipo.id, as_of, "base")
        print(f"\nMonte Carlo: {ipo.ticker} | Scenario: base")
        if "error" not in result:
            pi = result["price_impact"]
            print(f"  E[Impact]: {pi['mean']:.2f}%")
            print(f"  VaR(95%): {pi['var_95']:.2f}%")
            print(f"  CVaR(95%): {pi['cvar_95']:.2f}%")
            print(f"  P(>10%): {pi['p_above_10pct']:.2%}")
            print(f"  Days to absorb (mean): {result['days_to_absorb']['mean']:.1f}")
