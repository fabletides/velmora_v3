"""
Velmora Economic Metrics Engine
================================

Computes the three core economic metrics:

1. Holder Pressure Index (HPI)
   Estimates aggregate selling pressure from institutional holders.
   HPI = Σ (w_i × p_i × t_i), normalized 0–100.

2. Fragility Index
   Measures stock vulnerability to selling pressure.
   Fragility = weighted composite of concentration, correlation,
               liquidity risk, and lockup clustering.

3. Supply Pressure Metric
   Expected selling volume / average daily liquidity.
   Output: days required for market to absorb supply.

All formulas are grounded in empirical IPO research:
  - Field & Hanka (2001) - lock-up expiration effects
  - Bradley et al. (2001) - VC exit behavior
  - Ofek & Richardson (2003) - stock lockup periods
  - Brav & Gompers (2003) - lockup agreements in IPOs
"""

import math
import logging
from datetime import date, datetime, timedelta
from typing import Optional, Dict, List, Tuple
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config.settings import HPI_WEIGHTS, FRAGILITY_WEIGHTS
from config.database import (
    get_engine, get_session, init_db,
    IPO, Holder, OwnershipRecord, LockupEvent, MarketDataPoint, MacroSnapshot
)
from data_pipeline.lockups.lockup_parser import LockupParser

logger = logging.getLogger(__name__)


class EconomicMetricsEngine:
    """
    Computes Velmora's core economic metrics for IPO pressure analysis.
    """

    def __init__(self, use_sqlite: bool = True):
        self.engine = get_engine(use_sqlite)
        init_db(self.engine)
        self.session = get_session(self.engine)
        self.lockup_parser = LockupParser(use_sqlite)

    # ════════════════════════════════════════════════════════════════
    # 1. HOLDER PRESSURE INDEX (HPI)
    # ════════════════════════════════════════════════════════════════

    def compute_hpi(
        self,
        ipo_id: str,
        as_of_date: date,
        holder_exit_probs: Optional[Dict[str, float]] = None,
    ) -> Dict:
        """
        Compute the Holder Pressure Index for an IPO on a given date.

        HPI = Σ (w_i × p_i × t_i) normalized to 0–100

        Where:
          w_i = holder weight (stake / total float)
          p_i = probability of selling (from ML model or type priors)
          t_i = timing factor (lock-up proximity)

        Args:
            ipo_id: IPO identifier
            as_of_date: Calculation date
            holder_exit_probs: Optional dict of {holder_id: exit_probability}
                               from ML model; falls back to type priors if None.

        Returns:
            {
              "hpi_score": float,        # 0–100
              "hpi_raw": float,          # unnormalized
              "breakdown": List[Dict],   # per-holder contribution
              "dominant_holders": List,  # top contributors
              "metadata": Dict
            }
        """
        ipo = self.session.query(IPO).filter_by(id=ipo_id).first()
        if not ipo:
            return {"hpi_score": 0, "error": f"IPO {ipo_id} not found"}

        # Fetch latest ownership snapshot
        ownership_records = self._get_latest_ownership(ipo_id, as_of_date)
        if not ownership_records:
            return {"hpi_score": 0, "hpi_raw": 0, "breakdown": [], "metadata": {}}

        # Compute total float coverage (sum of all tracked stakes)
        total_tracked_pct = sum(
            float(r.pct_float or 0) for r in ownership_records
        )

        days_until_lockup = self.lockup_parser.compute_days_until_lockup(ipo_id, as_of_date)
        timing_factor = self.lockup_parser.compute_lockup_timing_factor(days_until_lockup)

        breakdown = []
        raw_sum = 0.0

        for record in ownership_records:
            holder = self.session.query(Holder).filter_by(id=record.holder_id).first()
            if not holder:
                continue

            holder_type = holder.holder_type or "unknown"

            # w_i: stake weight
            stake_pct = float(record.pct_float or 0)
            w_i = stake_pct / max(total_tracked_pct, 0.01)

            # p_i: exit probability
            if holder_exit_probs and record.holder_id in holder_exit_probs:
                p_i = holder_exit_probs[record.holder_id]
            else:
                p_i = HPI_WEIGHTS.get(holder_type, 0.50)

            # t_i: timing factor (lock-up based)
            # Insiders have additional constraint from 10b5-1 plans
            if holder.is_insider:
                t_i = timing_factor * 0.70  # insiders slightly less likely to sell immediately
            else:
                t_i = timing_factor

            # Individual contribution
            contribution = w_i * p_i * t_i

            breakdown.append({
                "holder_id": record.holder_id,
                "holder_name": holder.name,
                "holder_type": holder_type,
                "stake_pct_float": stake_pct,
                "weight_w": round(w_i, 4),
                "exit_prob_p": round(p_i, 4),
                "timing_factor_t": round(t_i, 4),
                "hpi_contribution": round(contribution, 4),
            })

            raw_sum += contribution

        # Normalize to 0–100 scale
        # Theoretical max: all holders type VC, timing=1.0 → raw ≈ 0.85
        # We normalize relative to this theoretical max
        THEORETICAL_MAX = 0.85
        hpi_score = min(100, round((raw_sum / THEORETICAL_MAX) * 100, 2))

        # Sort breakdown by contribution
        breakdown.sort(key=lambda x: x["hpi_contribution"], reverse=True)
        dominant = [b["holder_name"] for b in breakdown[:3]]

        return {
            "hpi_score": hpi_score,
            "hpi_raw": round(raw_sum, 4),
            "breakdown": breakdown,
            "dominant_holders": dominant,
            "metadata": {
                "ipo_id": ipo_id,
                "as_of_date": str(as_of_date),
                "days_until_lockup": days_until_lockup,
                "timing_factor": round(timing_factor, 4),
                "n_holders": len(breakdown),
                "total_tracked_pct_float": round(total_tracked_pct, 4),
            },
        }

    # ════════════════════════════════════════════════════════════════
    # 2. FRAGILITY INDEX
    # ════════════════════════════════════════════════════════════════

    def compute_fragility(self, ipo_id: str, as_of_date: date) -> Dict:
        """
        Compute the Fragility Index for an IPO on a given date.

        Fragility = 0.35 × ownership_concentration
                  + 0.25 × holder_correlation
                  + 0.20 × liquidity_risk
                  + 0.20 × lockup_clustering

        Returns:
            {
              "fragility_score": float,      # 0–100
              "components": Dict,             # each component 0–1
              "interpretation": str,
              "metadata": Dict
            }
        """
        ipo = self.session.query(IPO).filter_by(id=ipo_id).first()
        if not ipo:
            return {"fragility_score": 0, "error": "IPO not found"}

        ownership_records = self._get_latest_ownership(ipo_id, as_of_date)

        # Component 1: Ownership Concentration (HHI-based)
        concentration = self._compute_ownership_concentration(ownership_records)

        # Component 2: Holder Correlation (similar holder types → correlated exits)
        holder_correlation = self._compute_holder_correlation(ownership_records)

        # Component 3: Liquidity Risk (selling supply vs market capacity)
        liquidity_risk = self._compute_liquidity_risk(ipo, ownership_records, as_of_date)

        # Component 4: Lock-up Clustering (concurrent expirations = systemic pressure)
        lockup_clustering = self.lockup_parser.compute_lockup_clustering_score(ipo_id)

        # Weighted composite
        w = FRAGILITY_WEIGHTS
        raw_fragility = (
            w["ownership_concentration"] * concentration
            + w["holder_correlation"] * holder_correlation
            + w["liquidity_risk"] * liquidity_risk
            + w["lockup_clustering"] * lockup_clustering
        )

        fragility_score = min(100, round(raw_fragility * 100, 2))

        # Interpretation
        if fragility_score < 25:
            interpretation = "Low — Stock resilient to institutional selling pressure"
        elif fragility_score < 50:
            interpretation = "Moderate — Some vulnerability to coordinated selling"
        elif fragility_score < 75:
            interpretation = "High — Significant fragility; monitor holder behavior"
        else:
            interpretation = "Critical — Extreme fragility; high risk of price dislocation"

        return {
            "fragility_score": fragility_score,
            "components": {
                "ownership_concentration": round(concentration, 4),
                "holder_correlation": round(holder_correlation, 4),
                "liquidity_risk": round(liquidity_risk, 4),
                "lockup_clustering": round(lockup_clustering, 4),
            },
            "weights": w,
            "interpretation": interpretation,
            "metadata": {
                "ipo_id": ipo_id,
                "as_of_date": str(as_of_date),
                "n_holders": len(ownership_records),
            },
        }

    def _compute_ownership_concentration(self, records: List[OwnershipRecord]) -> float:
        """HHI-based concentration: 0=dispersed, 1=single holder owns everything."""
        stakes = [float(r.pct_float or 0) for r in records if r.pct_float]
        if not stakes:
            return 0.5  # unknown = moderate concentration assumed
        hhi = sum(s ** 2 for s in stakes)
        return min(1.0, hhi)

    def _compute_holder_correlation(self, records: List[OwnershipRecord]) -> float:
        """
        Proxy for holder exit correlation:
        More VC/PE/HF holders → higher correlation (they tend to exit together).
        Correlation measured as fraction of high-correlation holder types.
        """
        if not records:
            return 0.5

        holder_types = []
        for r in records:
            holder = self.session.query(Holder).filter_by(id=r.holder_id).first()
            if holder:
                holder_types.append(holder.holder_type or "unknown")

        if not holder_types:
            return 0.5

        # High-correlation types (they tend to exit at the same time)
        high_corr_types = {"vc", "pe", "hedge_fund"}
        high_corr_count = sum(1 for t in holder_types if t in high_corr_types)
        correlation = high_corr_count / len(holder_types)

        # Additional factor: stake-weighted concentration of high-corr holders
        high_corr_stakes = []
        for r, t in zip(records, holder_types):
            if t in high_corr_types:
                high_corr_stakes.append(float(r.pct_float or 0))

        if high_corr_stakes and sum(high_corr_stakes) > 0:
            stake_factor = min(1.0, sum(high_corr_stakes))
            return min(1.0, 0.6 * correlation + 0.4 * stake_factor)

        return correlation

    def _compute_liquidity_risk(
        self,
        ipo: IPO,
        records: List[OwnershipRecord],
        as_of_date: date,
    ) -> float:
        """
        Liquidity risk = (potential selling supply) / (market absorption capacity)
        
        Supply = Σ pct_float held by high-exit-probability holders × float
        Capacity = 20 × ADV (20 trading days to absorb)
        """
        # Get ADV
        market_data = (
            self.session.query(MarketDataPoint)
            .filter(
                MarketDataPoint.ipo_id == ipo.id,
                MarketDataPoint.date <= as_of_date,
            )
            .order_by(MarketDataPoint.date.desc())
            .limit(20)
            .all()
        )

        volumes = [int(d.volume) for d in market_data if d.volume]
        latest_close = float(market_data[0].close) if market_data and market_data[0].close else None
        adv = sum(volumes) / len(volumes) if volumes else None
        adv_usd = adv * latest_close if adv and latest_close else None

        # Estimate potential supply
        high_exit_stake = 0.0
        for r in records:
            holder = self.session.query(Holder).filter_by(id=r.holder_id).first()
            if not holder:
                continue
            exit_prob = HPI_WEIGHTS.get(holder.holder_type or "unknown", 0.5)
            if exit_prob > 0.6:
                high_exit_stake += float(r.pct_float or 0)

        float_shares = float(ipo.float_shares or 1)
        supply_shares = high_exit_stake * float_shares
        supply_usd = supply_shares * (latest_close or float(ipo.ipo_price or 10))

        if adv_usd and adv_usd > 0:
            # Days to absorb = supply / (what market can take per day)
            # We cap at 100 days and normalize
            days_to_absorb = supply_usd / adv_usd
            risk = min(1.0, days_to_absorb / 100.0)
        else:
            # No market data → moderate risk
            risk = 0.5

        return risk

    # ════════════════════════════════════════════════════════════════
    # 3. SUPPLY PRESSURE METRIC
    # ════════════════════════════════════════════════════════════════

    def compute_supply_pressure(
        self,
        ipo_id: str,
        as_of_date: date,
        exit_horizon_days: int = 90,
        holder_exit_probs: Optional[Dict[str, float]] = None,
    ) -> Dict:
        """
        Estimate expected selling supply and market absorption time.

        Supply Pressure = Expected holder selling volume / Average Daily Volume

        Returns:
            {
              "expected_selling_volume_shares": float,
              "expected_selling_value_usd": float,
              "adv_20d_usd": float,
              "days_to_absorb": float,   # key output
              "supply_pressure_score": float,  # 0–100
              "seller_breakdown": List[Dict]
            }
        """
        ipo = self.session.query(IPO).filter_by(id=ipo_id).first()
        if not ipo:
            return {"days_to_absorb": 0, "error": "IPO not found"}

        ownership_records = self._get_latest_ownership(ipo_id, as_of_date)

        # Get current market data
        market_data = (
            self.session.query(MarketDataPoint)
            .filter(
                MarketDataPoint.ipo_id == ipo.id,
                MarketDataPoint.date <= as_of_date,
            )
            .order_by(MarketDataPoint.date.desc())
            .limit(20)
            .all()
        )

        volumes = [int(d.volume) for d in market_data if d.volume]
        latest_close = float(market_data[0].close) if market_data and market_data[0].close else float(ipo.ipo_price or 10)
        adv = sum(volumes) / len(volumes) if volumes else None
        adv_usd = (adv * latest_close) if adv else None

        # Compute expected selling by each holder
        seller_breakdown = []
        total_expected_shares = 0.0

        for record in ownership_records:
            holder = self.session.query(Holder).filter_by(id=record.holder_id).first()
            if not holder:
                continue

            holder_type = holder.holder_type or "unknown"
            shares_held = int(record.shares_held or 0)

            # Exit probability for given horizon
            if holder_exit_probs and record.holder_id in holder_exit_probs:
                exit_prob = holder_exit_probs[record.holder_id]
            else:
                exit_prob = HPI_WEIGHTS.get(holder_type, 0.5)
                # Scale to horizon (90d is reference; adjust for other horizons)
                if exit_horizon_days != 90:
                    exit_prob = 1 - (1 - exit_prob) ** (exit_horizon_days / 90)

            # Timing adjustment
            days_until = self.lockup_parser.compute_days_until_lockup(ipo_id, as_of_date)
            timing = self.lockup_parser.compute_lockup_timing_factor(days_until)

            # Expected shares to sell = shares × exit_prob × timing × partial_sale
            # Partial sale factor: institutions rarely dump 100% at once
            partial_factor = 0.65 if holder_type in ("vc", "pe") else 0.45

            expected_shares = shares_held * exit_prob * timing * partial_factor

            seller_breakdown.append({
                "holder_name": holder.name,
                "holder_type": holder_type,
                "shares_held": shares_held,
                "exit_probability": round(exit_prob, 4),
                "timing_factor": round(timing, 4),
                "partial_sale_factor": partial_factor,
                "expected_shares_selling": round(expected_shares),
                "expected_value_usd": round(expected_shares * latest_close, 2),
            })

            total_expected_shares += expected_shares

        total_expected_value = total_expected_shares * latest_close

        # Days to absorb
        if adv and adv > 0:
            # Assume market can absorb 20% of ADV as "abnormal" selling per day
            # (informed by Kyle's lambda market impact models)
            daily_absorption = adv * 0.20
            days_to_absorb = total_expected_shares / daily_absorption if daily_absorption > 0 else 999
        else:
            days_to_absorb = 30  # default if no volume data

        # Supply pressure score (0–100)
        supply_pressure_score = min(100, round(min(days_to_absorb / 30, 10) * 10, 2))

        seller_breakdown.sort(key=lambda x: x["expected_shares_selling"], reverse=True)

        return {
            "expected_selling_volume_shares": round(total_expected_shares),
            "expected_selling_value_usd": round(total_expected_value, 2),
            "adv_20d_shares": round(adv or 0),
            "adv_20d_usd": round(adv_usd or 0, 2),
            "days_to_absorb": round(days_to_absorb, 1),
            "supply_pressure_score": supply_pressure_score,
            "exit_horizon_days": exit_horizon_days,
            "seller_breakdown": seller_breakdown[:10],  # top 10
            "metadata": {
                "ipo_id": ipo_id,
                "as_of_date": str(as_of_date),
                "latest_price": latest_close,
                "n_sellers_analyzed": len(seller_breakdown),
            },
        }

    # ════════════════════════════════════════════════════════════════
    # COMPOSITE REPORT
    # ════════════════════════════════════════════════════════════════

    def compute_full_metrics(
        self,
        ipo_id: str,
        as_of_date: Optional[date] = None,
        holder_exit_probs: Optional[Dict[str, float]] = None,
    ) -> Dict:
        """
        Compute all three metrics and return a comprehensive report.
        """
        if as_of_date is None:
            as_of_date = date.today()

        hpi = self.compute_hpi(ipo_id, as_of_date, holder_exit_probs)
        fragility = self.compute_fragility(ipo_id, as_of_date)
        supply = self.compute_supply_pressure(ipo_id, as_of_date, 90, holder_exit_probs)

        ipo = self.session.query(IPO).filter_by(id=ipo_id).first()

        return {
            "velmora_report": {
                "ipo_id": ipo_id,
                "ticker": ipo.ticker if ipo else "N/A",
                "company": ipo.company_name if ipo else "N/A",
                "as_of_date": str(as_of_date),
            },
            "holder_pressure_index": hpi,
            "fragility_index": fragility,
            "supply_pressure": supply,
            "summary": {
                "hpi_score": hpi.get("hpi_score", 0),
                "fragility_score": fragility.get("fragility_score", 0),
                "days_to_absorb": supply.get("days_to_absorb", 0),
                "risk_level": self._compute_risk_level(
                    hpi.get("hpi_score", 0),
                    fragility.get("fragility_score", 0),
                    supply.get("days_to_absorb", 0),
                ),
            },
        }

    def _compute_risk_level(self, hpi: float, fragility: float, days: float) -> str:
        composite = (hpi / 100) * 0.40 + (fragility / 100) * 0.35 + min(days / 30, 1) * 0.25
        if composite < 0.25:
            return "LOW"
        if composite < 0.50:
            return "MODERATE"
        if composite < 0.75:
            return "HIGH"
        return "CRITICAL"

    # ── Helpers ─────────────────────────────────────────────────────────────

    def _get_latest_ownership(
        self, ipo_id: str, as_of_date: date
    ) -> List[OwnershipRecord]:
        """Get the most recent ownership snapshot before as_of_date."""
        # Find latest report date
        latest = (
            self.session.query(OwnershipRecord.report_date)
            .filter(
                OwnershipRecord.ipo_id == ipo_id,
                OwnershipRecord.report_date <= as_of_date,
            )
            .order_by(OwnershipRecord.report_date.desc())
            .first()
        )

        if not latest:
            return []

        return (
            self.session.query(OwnershipRecord)
            .filter(
                OwnershipRecord.ipo_id == ipo_id,
                OwnershipRecord.report_date == latest[0],
            )
            .all()
        )


# ── Standalone CLI ────────────────────────────────────────────────────────────

def demonstrate_metrics(ipo_id: str = None, use_sqlite: bool = True):
    """Demonstrate metric computation on a real IPO from the database."""
    engine = EconomicMetricsEngine(use_sqlite)
    session = engine.session

    if not ipo_id:
        ipo = session.query(IPO).first()
        if not ipo:
            print("No IPOs in database. Run the data pipeline first.")
            return
        ipo_id = ipo.id

    ipo = session.query(IPO).filter_by(id=ipo_id).first()
    as_of = ipo.ipo_date + timedelta(days=170) if ipo and ipo.ipo_date else date.today()

    print(f"\n{'='*60}")
    print(f"VELMORA ECONOMIC METRICS REPORT")
    print(f"{'='*60}")
    print(f"IPO: {ipo.company_name} ({ipo.ticker})")
    print(f"As of: {as_of}")
    print()

    report = engine.compute_full_metrics(ipo_id, as_of)

    hpi = report["holder_pressure_index"]
    frag = report["fragility_index"]
    supply = report["supply_pressure"]

    print(f"HOLDER PRESSURE INDEX (HPI): {hpi.get('hpi_score', 'N/A')}/100")
    print(f"  Days until lockup: {hpi.get('metadata', {}).get('days_until_lockup', 'N/A')}")
    print(f"  Dominant holders: {', '.join(hpi.get('dominant_holders', []))}")
    print()
    print(f"FRAGILITY INDEX: {frag.get('fragility_score', 'N/A')}/100")
    print(f"  Interpretation: {frag.get('interpretation', '')}")
    components = frag.get("components", {})
    for k, v in components.items():
        print(f"    {k}: {v:.3f}")
    print()
    print(f"SUPPLY PRESSURE:")
    print(f"  Expected selling: {supply.get('expected_selling_volume_shares', 0):,} shares")
    print(f"  Days to absorb: {supply.get('days_to_absorb', 'N/A')}")
    print(f"  Supply pressure score: {supply.get('supply_pressure_score', 'N/A')}/100")
    print()
    print(f"OVERALL RISK: {report['summary']['risk_level']}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    demonstrate_metrics()
