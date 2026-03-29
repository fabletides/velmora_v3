"""
Velmora — Monte Carlo Stress Engine
=====================================
Full stochastic simulation of supply shocks with contagion cascade.

Per-iteration process:
  1. Sample holder exit decisions (correlated Bernoulli via Gaussian copula)
  2. Propagate cascade through contagion matrix
  3. Compute total shares sold (Q)
  4. Apply square-root market impact: ΔP = σ × √(Q / ADV)
  5. Estimate recovery time via mean-reversion model
  6. Record all path metrics

10,000 iterations by default.

Output metrics:
  - VaR(95%), VaR(99%)   — supply shock value-at-risk
  - CVaR(95%)            — expected shortfall
  - Expected price drop   — mean ΔP across paths
  - Cascade probability   — P(cascade ≥ 1 secondary seller)
  - Recovery time distribution
  - Full histogram for visualization
"""

import logging
import json
import math
import pickle
import numpy as np
import pandas as pd
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config.settings import MODELS_DIR, BACKTESTS_DIR, HPI_WEIGHTS
from config.database import (
    get_engine, get_session, init_db,
    IPO, Holder, OwnershipRecord, MarketDataPoint, LockupEvent
)

logger = logging.getLogger(__name__)


class GaussianCopulaSampler:
    """
    Correlated Bernoulli sampling via Gaussian copula.
    Preserves both marginal exit probabilities and
    inter-holder exit correlation structure.
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

    def build_correlation_matrix(
        self,
        holder_types: List[str],
        contagion_matrix: Optional[np.ndarray] = None,
        base_corr_boost: float = 0.0,
    ) -> np.ndarray:
        """
        Build N×N correlation matrix.
        Base correlations from empirical IPO exit literature
        (Bradley et al. 2001, Field & Hanka 2001):
          VC–VC:   0.48  (same LP base, same lock-up)
          PE–PE:   0.38
          HF–HF:   0.32
          MF–MF:   0.22
          Cross:   0.10
        Contagion matrix adds extra correlation: += 0.30 * C[i,j]
        """
        BASE = {
            ("vc", "vc"): 0.48,
            ("pe", "pe"): 0.38,
            ("hedge_fund", "hedge_fund"): 0.32,
            ("mutual_fund", "mutual_fund"): 0.22,
            ("insider", "insider"): 0.28,
            ("vc", "pe"): 0.35,
            ("vc", "hedge_fund"): 0.25,
            ("pe", "hedge_fund"): 0.28,
        }
        N = len(holder_types)
        C = np.eye(N, dtype=np.float64)
        for i in range(N):
            for j in range(i + 1, N):
                ti, tj = holder_types[i], holder_types[j]
                key  = (min(ti, tj), max(ti, tj))
                base = BASE.get(key, BASE.get((ti, tj), BASE.get((tj, ti), 0.10)))
                base += base_corr_boost
                if contagion_matrix is not None:
                    base += 0.30 * float(contagion_matrix[i, j])
                C[i, j] = C[j, i] = min(0.95, base)
        # Ensure positive semi-definite via eigenvalue clipping
        evals, evecs = np.linalg.eigh(C)
        evals = np.maximum(evals, 1e-8)
        C = evecs @ np.diag(evals) @ evecs.T
        np.fill_diagonal(C, 1.0)
        return C

    def sample(
        self,
        exit_probs: np.ndarray,
        corr_matrix: np.ndarray,
        n_paths: int = 10000,
    ) -> np.ndarray:
        """
        Returns (n_paths, N) binary exit matrix.
        Uses scipy.stats.norm for Φ⁻¹ mapping.
        """
        from scipy.stats import norm

        N = len(exit_probs)
        try:
            L = np.linalg.cholesky(corr_matrix + 1e-8 * np.eye(N))
        except np.linalg.LinAlgError:
            L = np.eye(N)

        # Correlated normals: (n_paths, N)
        Z_ind = self.rng.standard_normal((n_paths, N))
        Z_cor = Z_ind @ L.T

        # Map to uniform [0,1] via Φ
        U = norm.cdf(Z_cor)

        # Bernoulli threshold
        exits = (U < exit_probs[np.newaxis, :]).astype(np.int32)
        return exits


class CascadeSimulator:
    """
    Propagates cascade through the contagion matrix.
    For each path: if holder j exits → each holder i exits with P = C[i,j].
    Uses single-pass propagation (one contagion round per simulation).
    """

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def propagate(
        self,
        initial_exits: np.ndarray,        # (n_paths, N)
        contagion_matrix: np.ndarray,     # (N, N)
        max_rounds: int = 3,
    ) -> np.ndarray:
        """
        Multi-round cascade propagation.
        Returns (n_paths, N) final exit matrix after cascade.
        """
        exits = initial_exits.copy().astype(np.float32)
        N = exits.shape[1]

        for _ in range(max_rounds):
            # For each path: induced_i = 1 - Π_j(1 - C[i,j] * exit_j)
            # Vectorised: probability that at least one j triggers i
            # exits: (n_paths, N), C: (N, N)
            # joint: (n_paths, N) = 1 - prod_j(1 - C[i,j]*exit_j)
            no_trigger = np.prod(
                1 - contagion_matrix[np.newaxis, :, :] * exits[:, np.newaxis, :],
                axis=2,
            )  # (n_paths, N)
            induced_prob = 1 - no_trigger  # (n_paths, N)

            # Sample new exits
            new_exits = (self.rng.random((exits.shape[0], N)) < induced_prob).astype(np.float32)
            # Union with existing
            exits = np.clip(exits + new_exits, 0, 1)

        return exits.astype(np.int32)


class MarketImpactModel:
    """
    Square-root market impact model (Kyle 1985 / Almgren-Chriss 2001):
      ΔP/P = σ × √(Q / ADV)
    where:
      σ   = daily realized volatility
      Q   = total shares sold
      ADV = average daily volume

    Recovery time: Ornstein-Uhlenbeck mean reversion
      dP = κ(μ - P)dt + σ dW
      E[recovery_days] = -ln(0.10) / κ  (to within 90% of gap)
    """

    MEAN_REVERSION_SPEED = 0.05   # κ per day (matches typical post-IPO data)

    def price_impact(
        self,
        shares_sold: np.ndarray,   # (n_paths,)
        adv: float,
        volatility: float,
    ) -> np.ndarray:
        """Returns (n_paths,) fractional price drops (positive = drop)."""
        ratio = shares_sold / max(adv, 1.0)
        impact = volatility * np.sqrt(np.maximum(ratio, 0))
        return np.clip(impact, 0, 0.999)

    def recovery_time(
        self,
        price_impact: np.ndarray,   # (n_paths,) fractional drops
        kappa: float = None,
    ) -> np.ndarray:
        """Expected trading days to recover 90% of the drop."""
        k = kappa or self.MEAN_REVERSION_SPEED
        # From OU: time to recover fraction f = -ln(1-f)/κ
        # For 90% recovery: t = -ln(0.10)/κ
        baseline_days = -math.log(0.10) / k
        # Scale by severity: larger drops take longer (sub-linear)
        scale = 1 + 2 * np.sqrt(np.clip(price_impact, 0, 1))
        return np.clip(baseline_days * scale, 1, 365)


class MonteCarloStressEngine:
    """
    Production Monte Carlo stress testing engine.
    10,000 path simulation with full cascade and impact modeling.
    """

    SCENARIOS = {
        "base":          dict(exit_prob_mult=1.0, corr_boost=0.0,  adv_mult=1.0),
        "vc_dump":       dict(exit_prob_mult=1.0, vc_override=0.95, corr_boost=0.05, adv_mult=1.0),
        "coordinated":   dict(exit_prob_mult=1.4, corr_boost=0.15, adv_mult=0.9),
        "lockup_burst":  dict(exit_prob_mult=1.3, corr_boost=0.10, adv_mult=1.0),
        "bear_market":   dict(exit_prob_mult=1.5, corr_boost=0.12, adv_mult=0.7),
        "stress":        dict(exit_prob_mult=2.0, corr_boost=0.20, adv_mult=0.6),
        "liquidity_crisis": dict(exit_prob_mult=1.6, corr_boost=0.25, adv_mult=0.4),
    }

    def __init__(
        self,
        use_sqlite: bool = True,
        n_iterations: int = 10_000,
        seed: int = 42,
    ):
        self.engine = get_engine(use_sqlite)
        init_db(self.engine)
        self.session = get_session(self.engine)
        self.n_iterations = n_iterations
        self.rng = np.random.default_rng(seed)
        self.sampler  = GaussianCopulaSampler(seed)
        self.cascade  = CascadeSimulator(np.random.default_rng(seed + 1))
        self.impact   = MarketImpactModel()

    def run(
        self,
        ipo_id: str,
        as_of: date,
        scenario: str = "base",
        contagion_matrix_df: Optional[pd.DataFrame] = None,
        custom_params: Optional[Dict] = None,
    ) -> Dict:
        """
        Main simulation entry point.
        Returns full distribution metrics + histogram.
        """
        ipo = self.session.query(IPO).filter_by(id=ipo_id).first()
        if not ipo:
            return {"error": f"IPO {ipo_id} not found"}

        holders_data = self._load_holders(ipo_id, as_of)
        if not holders_data:
            return {"error": "No holder data", "ipo_id": ipo_id}

        mkt = self._load_market_params(ipo, as_of)
        sc  = {**self.SCENARIOS.get(scenario, self.SCENARIOS["base"]),
               **(custom_params or {})}

        # Exit probabilities
        exit_probs = np.array([
            min(0.99, h["exit_prob"] * sc.get("exit_prob_mult", 1.0)
                if h["holder_type"] != "vc" or "vc_override" not in sc
                else sc.get("vc_override", h["exit_prob"]))
            for h in holders_data
        ], dtype=np.float64)

        holder_types = [h["holder_type"] for h in holders_data]
        N = len(holder_types)

        # Contagion matrix (subset to this IPO's holders)
        if contagion_matrix_df is not None and N > 0:
            hids = [h["holder_id"] for h in holders_data]
            valid_ids = [hid for hid in hids if hid in contagion_matrix_df.index]
            if valid_ids:
                sub_C = contagion_matrix_df.loc[valid_ids, valid_ids].values
                C_arr = sub_C.astype(np.float64)
            else:
                C_arr = np.zeros((N, N))
        else:
            C_arr = np.zeros((N, N))

        corr = self.sampler.build_correlation_matrix(
            holder_types, C_arr, sc.get("corr_boost", 0)
        )

        # ── Simulate ──────────────────────────────────────────────────────
        initial_exits = self.sampler.sample(exit_probs, corr, self.n_iterations)
        final_exits   = self.cascade.propagate(initial_exits, C_arr, max_rounds=3)

        # Shares sold per path
        shares_held = np.array([h["shares_held"] for h in holders_data], dtype=np.float64)
        partial_f   = np.array([h["partial_exit_factor"] for h in holders_data])
        shares_sold = (final_exits * shares_held * partial_f).sum(axis=1)

        # ADV with scenario scaling
        adv_adj = mkt["adv"] * sc.get("adv_mult", 1.0)

        # Price impact
        delta_p  = self.impact.price_impact(shares_sold, adv_adj, mkt["volatility"])
        recovery = self.impact.recovery_time(delta_p)

        # Cascade detection: paths with ≥ 1 secondary exit
        n_initial = initial_exits.sum(axis=1)
        n_final   = final_exits.sum(axis=1)
        cascade_flag = ((n_final > n_initial) & (n_final > 1)).astype(int)

        results = self._compute_metrics(
            delta_p, shares_sold, recovery, cascade_flag,
            mkt["price"], ipo, scenario,
        )
        results.update({
            "ipo_id":          ipo_id,
            "ticker":          ipo.ticker,
            "as_of_date":      str(as_of),
            "scenario":        scenario,
            "n_iterations":    self.n_iterations,
            "n_holders":       N,
            "market_params":   mkt,
            "holder_summary":  [{
                "name":       h["holder_name"],
                "type":       h["holder_type"],
                "stake_pct":  round(h["pct_float"] * 100, 2),
                "exit_prob":  round(exit_probs[i], 3),
            } for i, h in enumerate(holders_data)],
        })
        return results

    def run_all_scenarios(self, ipo_id: str, as_of: date,
                          contagion_matrix_df=None) -> Dict:
        """Run all scenarios and return comparison table."""
        out = {}
        for sc in self.SCENARIOS:
            r = self.run(ipo_id, as_of, sc, contagion_matrix_df)
            if "error" not in r:
                out[sc] = {
                    "expected_drop_pct":   r["price_impact"]["expected_pct"],
                    "var95_drop_pct":      r["price_impact"]["var_95_pct"],
                    "cvar95_drop_pct":     r["price_impact"]["cvar_95_pct"],
                    "cascade_prob":        r["cascade_probability"],
                    "recovery_days_mean":  r["recovery_time"]["mean_days"],
                    "tail_risk_score":     r["tail_risk_score"],
                }
        return {
            "ipo_id":    ipo_id,
            "as_of":     str(as_of),
            "scenarios": out,
            "worst":     max(out, key=lambda s: out[s]["var95_drop_pct"], default=None),
        }

    # ── Private helpers ───────────────────────────────────────────────────────

    def _compute_metrics(
        self,
        delta_p: np.ndarray,
        shares_sold: np.ndarray,
        recovery: np.ndarray,
        cascade_flag: np.ndarray,
        price: float,
        ipo,
        scenario: str,
    ) -> Dict:
        pct_drop = delta_p * 100

        # Histogram (50 bins, 0–40%)
        hist_counts, hist_edges = np.histogram(pct_drop, bins=50, range=(0, 40))

        return {
            "price_impact": {
                "expected_pct":    round(float(pct_drop.mean()), 3),
                "median_pct":      round(float(np.median(pct_drop)), 3),
                "std_pct":         round(float(pct_drop.std()), 3),
                "var_95_pct":      round(float(np.percentile(pct_drop, 95)), 3),
                "var_99_pct":      round(float(np.percentile(pct_drop, 99)), 3),
                "cvar_95_pct":     round(float(pct_drop[pct_drop >= np.percentile(pct_drop, 95)].mean()), 3),
                "p_above_3pct":    round(float(np.mean(pct_drop > 3)), 4),
                "p_above_5pct":    round(float(np.mean(pct_drop > 5)), 4),
                "p_above_10pct":   round(float(np.mean(pct_drop > 10)), 4),
                "p_above_15pct":   round(float(np.mean(pct_drop > 15)), 4),
                "max_pct":         round(float(pct_drop.max()), 3),
            },
            "supply_shock": {
                "shares_sold_mean": int(shares_sold.mean()),
                "shares_sold_p95":  int(np.percentile(shares_sold, 95)),
                "value_usd_mean":   round(float(shares_sold.mean()) * price, 0),
                "value_usd_p95":    round(float(np.percentile(shares_sold, 95)) * price, 0),
            },
            "recovery_time": {
                "mean_days":   round(float(recovery.mean()), 1),
                "median_days": round(float(np.median(recovery)), 1),
                "p95_days":    round(float(np.percentile(recovery, 95)), 1),
            },
            "cascade_probability": round(float(cascade_flag.mean()), 4),
            "tail_risk_score":     round(min(100, float(np.mean(pct_drop > 10)) * 500), 1),
            "histogram": {
                "counts":      hist_counts.tolist(),
                "bin_edges":   [round(e, 2) for e in hist_edges.tolist()],
                "bin_centers": [round((hist_edges[i] + hist_edges[i+1]) / 2, 2)
                                for i in range(len(hist_edges) - 1)],
            },
        }

    def _load_holders(self, ipo_id: str, as_of: date) -> List[Dict]:
        latest = (
            self.session.query(OwnershipRecord.report_date)
            .filter(OwnershipRecord.ipo_id == ipo_id,
                    OwnershipRecord.report_date <= as_of)
            .order_by(OwnershipRecord.report_date.desc())
            .first()
        )
        if not latest:
            return []

        recs = self.session.query(OwnershipRecord).filter_by(
            ipo_id=ipo_id, report_date=latest[0]
        ).all()

        result = []
        for r in recs:
            h = self.session.query(Holder).filter_by(id=r.holder_id).first()
            if not h or not r.shares_held:
                continue
            htype = h.holder_type or "unknown"
            partial = {"vc": 0.68, "pe": 0.62, "hedge_fund": 0.55,
                       "mutual_fund": 0.32, "insider": 0.38}.get(htype, 0.45)
            result.append({
                "holder_id":         r.holder_id,
                "holder_name":       h.name,
                "holder_type":       htype,
                "shares_held":       int(r.shares_held),
                "pct_float":         float(r.pct_float or 0),
                "exit_prob":         HPI_WEIGHTS.get(htype, 0.45),
                "partial_exit_factor": partial,
            })
        return result

    def _load_market_params(self, ipo, as_of: date) -> Dict:
        mds = (
            self.session.query(MarketDataPoint)
            .filter(MarketDataPoint.ipo_id == ipo.id,
                    MarketDataPoint.date <= as_of)
            .order_by(MarketDataPoint.date.desc())
            .limit(20)
            .all()
        )
        closes = [float(d.close) for d in mds if d.close]
        vols   = [int(d.volume) for d in mds if d.volume]
        price  = closes[0] if closes else float(ipo.ipo_price or 20)
        adv    = sum(vols) / len(vols) if vols else float(ipo.float_shares or 5e6) * 0.01
        vol    = 0.028
        if len(closes) >= 5:
            lr = [math.log(closes[i] / closes[i+1])
                  for i in range(len(closes) - 1) if closes[i] and closes[i+1] > 0]
            if lr:
                vol = float(np.std(lr))
        return {"price": price, "adv": adv, "volatility": vol}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    engine = MonteCarloStressEngine(n_iterations=5000)
    session = get_session(get_engine(True))
    ipo = session.query(IPO).filter(IPO.ticker != "TTEST").first()
    if ipo and ipo.ipo_date:
        as_of = ipo.ipo_date + timedelta(days=170)
        r = engine.run(ipo.id, as_of, "base")
        if "error" not in r:
            pi = r["price_impact"]
            print(f"\n{ipo.ticker} | base | N={r['n_iterations']}")
            print(f"  E[ΔP]:        {pi['expected_pct']:.2f}%")
            print(f"  VaR(95%):     {pi['var_95_pct']:.2f}%")
            print(f"  CVaR(95%):    {pi['cvar_95_pct']:.2f}%")
            print(f"  P(drop>10%):  {pi['p_above_10pct']:.2%}")
            print(f"  P(cascade):   {r['cascade_probability']:.2%}")
            print(f"  Recovery:     {r['recovery_time']['mean_days']:.1f} days")
