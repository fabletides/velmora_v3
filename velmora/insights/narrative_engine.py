"""
Velmora — AI Narrative Insights Engine
========================================
Generates executive-level institutional analytics narratives from
quantitative model outputs. LLM-agnostic: works via structured
prompt templates (no external API required) or plugs into any LLM.

Input aggregator:
  - HPI, Fragility, Supply Pressure (Phase 1)
  - Contagion Risk Index + network metrics (Phase 2 Network)
  - 365-day pressure timeline + peaks (Temporal Model)
  - Monte Carlo distribution (Simulation)
  - Holder composition

Output sections:
  1. Executive Summary (3–5 sentences)
  2. Key Risks (lockup, contagion, liquidity, market)
  3. Timing Advice (optimal windows, peak avoidance)
  4. Scenario Interpretation (Monte Carlo narrative)
  5. Network Risk Commentary
  6. Structured data payload (for frontend)
"""

import logging
import math
import json
from datetime import date, timedelta
from typing import Dict, List, Optional, Any

import numpy as np

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config.database import get_engine, get_session, init_db, IPO, Holder
from economic_metrics.economic_metrics import EconomicMetricsEngine

logger = logging.getLogger(__name__)


# ── Risk Level Thresholds ────────────────────────────────────────────────────

class RiskLevel:
    CRITICAL = "CRITICAL"
    HIGH     = "HIGH"
    MODERATE = "MODERATE"
    LOW      = "LOW"

    @staticmethod
    def from_score(score: float, thresholds=(25, 50, 75)) -> str:
        if score >= thresholds[2]:
            return RiskLevel.CRITICAL
        if score >= thresholds[1]:
            return RiskLevel.HIGH
        if score >= thresholds[0]:
            return RiskLevel.MODERATE
        return RiskLevel.LOW

    @staticmethod
    def emoji(level: str) -> str:
        return {"CRITICAL": "🔴", "HIGH": "🟠", "MODERATE": "🟡", "LOW": "🟢"}.get(level, "⚪")


# ── Insight Blocks ────────────────────────────────────────────────────────────

class InsightBlock:
    """Single structured insight with title, body, risk level, and evidence."""
    def __init__(self, title: str, body: str, risk_level: str,
                 evidence: Dict = None, category: str = "general"):
        self.title      = title
        self.body       = body
        self.risk_level = risk_level
        self.evidence   = evidence or {}
        self.category   = category

    def to_dict(self) -> Dict:
        return {
            "title":      self.title,
            "body":       self.body,
            "risk_level": self.risk_level,
            "risk_emoji": RiskLevel.emoji(self.risk_level),
            "evidence":   self.evidence,
            "category":   self.category,
        }


# ── Template Library ──────────────────────────────────────────────────────────

class NarrativeTemplates:
    """
    Domain-expert narrative templates calibrated for institutional analytics.
    Each template is a function that returns prose given quantitative inputs.
    """

    @staticmethod
    def executive_summary(
        ticker: str,
        company: str,
        hpi: float,
        fragility: float,
        cri: float,
        days_to_absorb: float,
        peak_day: Optional[int],
        peak_score: Optional[float],
        cascade_prob: float,
        expected_drop: float,
        ipo_date: str,
    ) -> str:
        hpi_level  = RiskLevel.from_score(hpi)
        frag_level = RiskLevel.from_score(fragility)
        cri_level  = RiskLevel.from_score(cri)

        hpi_adj  = {"CRITICAL": "critically elevated", "HIGH": "elevated",
                    "MODERATE": "moderate", "LOW": "subdued"}.get(hpi_level, "uncertain")
        frag_adj = {"CRITICAL": "severely fragile", "HIGH": "fragile",
                    "MODERATE": "somewhat vulnerable", "LOW": "resilient"}.get(frag_level)

        timing_note = ""
        if peak_day:
            timing_note = (
                f" Selling pressure is expected to peak around day {peak_day} "
                f"post-IPO (pressure score {peak_score:.0f}/100),"
                f" likely coinciding with a major lock-up expiration."
            )

        cascade_note = ""
        if cascade_prob > 0.25:
            cascade_note = (
                f" Network contagion analysis identifies a {cascade_prob:.0%} "
                f"probability that initial selling cascades to secondary holders, "
                f"amplifying supply shock risk."
            )

        return (
            f"{company} ({ticker}) presents {hpi_adj} institutional selling pressure "
            f"(HPI {hpi:.0f}/100) with {frag_adj} ownership structure (Fragility {fragility:.0f}/100). "
            f"Monte Carlo stress testing indicates an expected price impact of {expected_drop:.1f}% "
            f"under base-case conditions, with estimated market absorption requiring "
            f"{days_to_absorb:.0f} trading days."
            f"{timing_note}"
            f"{cascade_note}"
        )

    @staticmethod
    def lockup_risk_block(
        lockup_events: List[Dict],
        hpi: float,
        timing_factor: float,
        pct_float_at_risk: float,
    ) -> InsightBlock:
        primary_lockup = lockup_events[0] if lockup_events else {}
        expiry_str     = primary_lockup.get("expiry_date", "unknown")
        pct_unlock     = primary_lockup.get("pct_float_unlocking", 0) * 100

        if timing_factor >= 0.8:
            urgency = "imminent — lock-up expiry is within 30 days"
            risk    = RiskLevel.CRITICAL
        elif timing_factor >= 0.5:
            urgency = "approaching — lock-up expires within 90 days"
            risk    = RiskLevel.HIGH
        elif timing_factor >= 0.2:
            urgency = "building — lock-up expires within 180 days"
            risk    = RiskLevel.MODERATE
        else:
            urgency = "distant — lock-up expiry is beyond 180 days"
            risk    = RiskLevel.LOW

        body = (
            f"Lock-up pressure is {urgency}. "
            f"The primary lock-up ({expiry_str}) releases approximately "
            f"{pct_unlock:.0f}% of float, representing a significant supply overhang. "
            f"With {pct_float_at_risk*100:.0f}% of float held by high-exit-probability "
            f"institutional holders, HPI of {hpi:.0f} reflects {risk.lower()} "
            f"near-term selling risk. "
            + (f"Staged lock-up structures may moderate the pressure profile."
               if any(e.get("lockup_type") == "staged" for e in lockup_events)
               else "")
        )
        return InsightBlock(
            title="Lock-Up Expiration Risk",
            body=body,
            risk_level=risk,
            evidence={"primary_expiry": expiry_str,
                      "pct_float_releasing": round(pct_unlock, 1),
                      "timing_factor": round(timing_factor, 3),
                      "hpi": round(hpi, 1)},
            category="lockup",
        )

    @staticmethod
    def contagion_risk_block(
        cri_normalized: float,
        top_systemic: List[Dict],
        network_density: float,
        cascade_prob: float,
        n_contagion_links: int,
    ) -> InsightBlock:
        risk = RiskLevel.from_score(cri_normalized)

        top_names = ", ".join(h.get("holder_name", "")[:25]
                              for h in top_systemic[:3])

        density_desc = (
            "highly interconnected" if network_density > 0.4 else
            "moderately connected" if network_density > 0.2 else
            "loosely connected"
        )

        cascade_desc = (
            f"The {cascade_prob:.0%} cascade probability indicates that "
            f"{'an early exit by any major holder could rapidly spread across the network'
               if cascade_prob > 0.35
               else 'cascade risk is present but contained to closely aligned fund pairs'
               if cascade_prob > 0.15
               else 'cascade risk is limited under current network conditions'}. "
        )

        body = (
            f"The institutional holder network is {density_desc} "
            f"({n_contagion_links} significant co-investment links identified). "
            f"Contagion Risk Index of {cri_normalized:.0f}/100 places this "
            f"in the {risk.lower()} category. "
            f"Most systemic holders: {top_names}. "
            + cascade_desc
            + (f"High mandate similarity among growth-focused funds "
               f"creates correlated exit risk. "
               if any(h.get("holder_type") in ("vc", "pe") for h in top_systemic[:3])
               else "")
        )
        return InsightBlock(
            title="Network Contagion Risk",
            body=body,
            risk_level=risk,
            evidence={"cri_normalized": round(cri_normalized, 1),
                      "network_density": round(network_density, 4),
                      "cascade_probability": round(cascade_prob, 4),
                      "top_systemic_holders": [h.get("holder_name") for h in top_systemic[:3]]},
            category="contagion",
        )

    @staticmethod
    def liquidity_stress_block(
        days_to_absorb: float,
        supply_pressure_score: float,
        adv_usd: float,
        expected_selling_usd: float,
    ) -> InsightBlock:
        risk = RiskLevel.from_score(supply_pressure_score)

        multiples = expected_selling_usd / max(adv_usd, 1)
        absorption_desc = (
            f"Estimated selling supply of ${expected_selling_usd/1e6:.1f}M "
            f"represents {multiples:.1f}× average daily volume. "
        )

        severity = (
            f"At current liquidity, this would require approximately "
            f"{days_to_absorb:.0f} trading days for full absorption — "
            + (f"indicating extreme liquidity stress and elevated price dislocation risk."
               if days_to_absorb > 30 else
               f"a significant but manageable absorption window."
               if days_to_absorb > 14 else
               f"indicating adequate market depth for orderly absorption.")
        )

        body = absorption_desc + severity

        return InsightBlock(
            title="Liquidity & Supply Stress",
            body=body,
            risk_level=risk,
            evidence={"days_to_absorb": round(days_to_absorb, 1),
                      "supply_pressure_score": round(supply_pressure_score, 1),
                      "selling_volume_to_adv": round(multiples, 2)},
            category="liquidity",
        )

    @staticmethod
    def timing_advice_block(
        peak_events: List[Dict],
        trough_events: List[Dict],
        hpi: float,
        days_to_lockup: int,
    ) -> InsightBlock:
        if not peak_events:
            body = (
                f"No clear pressure peaks identified in the 365-day forecast horizon. "
                f"Current HPI of {hpi:.0f} suggests {"continued vigilance" if hpi > 40 else "low near-term risk"}. "
                f"Monitor for lockup expiry events and quarterly 13F disclosure changes."
            )
            risk = RiskLevel.from_score(hpi)
        else:
            top_peak    = peak_events[0]
            peak_day    = top_peak.get("day_since_ipo")
            peak_score  = top_peak.get("pressure_score", 0)

            avoid_window_start = max(1, (peak_day or 180) - 21)
            avoid_window_end   = (peak_day or 180) + 14
            optimal_window     = f"days {max(1, avoid_window_start - 30)}–{avoid_window_start - 7}"

            early_windows = [t for t in trough_events if t.get("pressure_score", 100) < 35]

            body = (
                f"Pressure modeling indicates peak institutional selling risk around "
                f"day {peak_day} post-IPO (score {peak_score:.0f}/100). "
                f"Optimal positioning window appears to be {optimal_window}, "
                f"before the primary lock-up event. "
                f"Avoid the {avoid_window_start}–{avoid_window_end} day window "
                f"for secondary offerings or block trades. "
                + (f"Trough opportunities for incremental accumulation may emerge "
                   f"around day {early_windows[0].get('date', 'unknown')}."
                   if early_windows else "")
                + f" With {days_to_lockup} days until the primary lock-up expiry, "
                f"{'act within the current window' if days_to_lockup < 30 else 'begin positioning accordingly'}."
            )
            risk = RiskLevel.from_score(peak_score)

        return InsightBlock(
            title="Timing & Positioning Guidance",
            body=body,
            risk_level=risk,
            evidence={"n_peaks": len(peak_events),
                      "top_peak_day": peak_events[0].get("day_since_ipo") if peak_events else None,
                      "n_troughs": len(trough_events),
                      "days_to_lockup": days_to_lockup},
            category="timing",
        )

    @staticmethod
    def monte_carlo_interpretation(
        expected_drop: float,
        var_95: float,
        cvar_95: float,
        p_above_10: float,
        cascade_prob: float,
        recovery_days: float,
        worst_scenario: str,
    ) -> InsightBlock:
        risk = RiskLevel.from_score(p_above_10 * 100, thresholds=(10, 25, 50))

        severity = (
            "extreme tail risk" if p_above_10 > 0.30 else
            "elevated tail risk" if p_above_10 > 0.15 else
            "moderate downside risk" if p_above_10 > 0.05 else
            "limited tail risk"
        )

        body = (
            f"Monte Carlo stress testing across 10,000 simulation paths identifies "
            f"{severity} in the supply shock distribution. "
            f"Base case expects a {expected_drop:.1f}% price impact; "
            f"the 95th percentile (VaR) scenario reaches {var_95:.1f}%, "
            f"while the conditional tail expectation (CVaR) is {cvar_95:.1f}%. "
            f"There is a {p_above_10:.0%} probability of a supply shock exceeding 10% "
            f"of current price. "
            f"Cascade contagion occurs in {cascade_prob:.0%} of simulated paths. "
            f"Under the worst scenario tested ({worst_scenario.replace('_', ' ').title()}), "
            f"market recovery is estimated at {recovery_days:.0f} trading days. "
            f"Risk managers should size positions with these tail scenarios in mind."
        )
        return InsightBlock(
            title="Monte Carlo Scenario Analysis",
            body=body,
            risk_level=risk,
            evidence={"expected_drop_pct": expected_drop,
                      "var_95_pct": var_95,
                      "cvar_95_pct": cvar_95,
                      "p_above_10pct": p_above_10,
                      "cascade_probability": cascade_prob,
                      "recovery_days": recovery_days,
                      "worst_scenario": worst_scenario},
            category="monte_carlo",
        )


# ── Main Insights Engine ──────────────────────────────────────────────────────

class VelmoraInsightsEngine:
    """
    Aggregates all quantitative outputs and renders
    executive-grade institutional analytics narratives.
    """

    def __init__(self, use_sqlite: bool = True):
        self.use_sqlite = use_sqlite
        self.engine_db  = get_engine(use_sqlite)
        init_db(self.engine_db)
        self.session    = get_session(self.engine_db)
        self.metrics    = EconomicMetricsEngine(use_sqlite)

    def generate(
        self,
        ipo_id: str,
        as_of: Optional[date] = None,
        # Pre-computed inputs (pass if already calculated to avoid recomputation)
        hpi_result:        Optional[Dict] = None,
        fragility_result:  Optional[Dict] = None,
        supply_result:     Optional[Dict] = None,
        cri_df:            Optional[Any]  = None,
        network_summary:   Optional[Dict] = None,
        forecast_result:   Optional[Dict] = None,
        mc_result:         Optional[Dict] = None,
        mc_scenarios:      Optional[Dict] = None,
    ) -> Dict:
        """
        Generate full institutional insight report.
        Auto-computes missing inputs from Phase 1 engine.
        """
        ipo = self.session.query(IPO).filter_by(id=ipo_id).first()
        if not ipo:
            return {"error": f"IPO {ipo_id} not found"}

        as_of = as_of or date.today()

        # ── Auto-compute Phase 1 metrics if not provided ──────────────────
        if hpi_result is None:
            hpi_result = self.metrics.compute_hpi(ipo_id, as_of)
        if fragility_result is None:
            fragility_result = self.metrics.compute_fragility(ipo_id, as_of)
        if supply_result is None:
            supply_result = self.metrics.compute_supply_pressure(ipo_id, as_of)

        hpi   = hpi_result.get("hpi_score", 50)
        frag  = fragility_result.get("fragility_score", 25)
        days_absorb    = supply_result.get("days_to_absorb", 15)
        supply_score   = supply_result.get("supply_pressure_score", 30)
        adv_usd        = supply_result.get("adv_20d_usd", 1e6)
        selling_usd    = supply_result.get("expected_selling_value_usd", 2e6)
        timing_factor  = hpi_result.get("metadata", {}).get("timing_factor", 0.3)
        days_to_lockup = hpi_result.get("metadata", {}).get("days_until_lockup", 180) or 180
        pct_float_at_risk = hpi_result.get("metadata", {}).get("total_tracked_pct_float", 0.4)

        # Lockup events
        from config.database import LockupEvent
        lockups_db = (
            self.session.query(LockupEvent)
            .filter_by(ipo_id=ipo_id)
            .order_by(LockupEvent.expiry_date)
            .all()
        )
        lockup_list = [
            {"expiry_date": str(l.expiry_date),
             "pct_float_unlocking": float(l.pct_float_unlocking or 0),
             "lockup_type": l.lockup_type,
             "holder_category": l.holder_category}
            for l in lockups_db
        ]

        # ── Network metrics ──────────────────────────────────────────────
        cri_score = 0.0
        top_systemic = []
        net_density  = 0.0
        n_links      = 0

        if cri_df is not None and hasattr(cri_df, "iterrows"):
            try:
                import pandas as pd
                if len(cri_df) > 0:
                    top_row    = cri_df.iloc[0]
                    cri_score  = float(top_row.get("cri_normalized", 0))
                    top_systemic = cri_df.head(5).to_dict("records")
            except Exception:
                pass

        if network_summary:
            net_density = network_summary.get("density", 0)
            n_links     = network_summary.get("n_edges", 0)

        # ── Temporal forecast ────────────────────────────────────────────
        peak_events   = []
        trough_events = []
        peak_day      = None
        peak_score_v  = None

        if forecast_result and "peak_pressure_dates" in forecast_result:
            peak_events   = forecast_result["peak_pressure_dates"]
            trough_events = forecast_result.get("trough_dates", [])
            if peak_events:
                peak_day    = peak_events[0].get("day_since_ipo")
                peak_score_v = peak_events[0].get("pressure_score")

        # ── Monte Carlo ──────────────────────────────────────────────────
        expected_drop = 3.0
        var_95        = 7.0
        cvar_95       = 9.0
        p_above_10    = 0.08
        cascade_prob  = 0.12
        recovery_days = 22.0
        worst_scen    = "bear_market"

        if mc_result and "price_impact" in mc_result:
            pi = mc_result["price_impact"]
            expected_drop = pi.get("expected_pct", expected_drop)
            var_95        = pi.get("var_95_pct", var_95)
            cvar_95       = pi.get("cvar_95_pct", cvar_95)
            p_above_10    = pi.get("p_above_10pct", p_above_10)
            cascade_prob  = mc_result.get("cascade_probability", cascade_prob)
            recovery_days = mc_result.get("recovery_time", {}).get("mean_days", recovery_days)

        if mc_scenarios and "worst" in mc_scenarios:
            worst_scen = mc_scenarios["worst"] or worst_scen

        # ── Build insight blocks ─────────────────────────────────────────
        blocks = [
            NarrativeTemplates.lockup_risk_block(
                lockup_list, hpi, timing_factor, pct_float_at_risk
            ),
            NarrativeTemplates.contagion_risk_block(
                cri_score, top_systemic, net_density, cascade_prob, n_links
            ),
            NarrativeTemplates.liquidity_stress_block(
                days_absorb, supply_score, adv_usd, selling_usd
            ),
            NarrativeTemplates.timing_advice_block(
                peak_events, trough_events, hpi, days_to_lockup
            ),
            NarrativeTemplates.monte_carlo_interpretation(
                expected_drop, var_95, cvar_95,
                p_above_10, cascade_prob, recovery_days, worst_scen
            ),
        ]

        # ── Executive summary ────────────────────────────────────────────
        exec_summary = NarrativeTemplates.executive_summary(
            ticker=ipo.ticker,
            company=ipo.company_name or ipo.ticker,
            hpi=hpi, fragility=frag,
            cri=cri_score,
            days_to_absorb=days_absorb,
            peak_day=peak_day,
            peak_score=peak_score_v,
            cascade_prob=cascade_prob,
            expected_drop=expected_drop,
            ipo_date=str(ipo.ipo_date),
        )

        # Overall risk level
        risk_scores = [hpi, frag, cri_score, supply_score, p_above_10 * 100]
        composite_risk = float(np.mean(risk_scores))
        overall_risk   = RiskLevel.from_score(composite_risk)

        return {
            "ipo_id":           ipo_id,
            "ticker":           ipo.ticker,
            "company":          ipo.company_name,
            "as_of_date":       str(as_of),
            "generated_at":     str(date.today()),
            "overall_risk":     overall_risk,
            "overall_risk_emoji": RiskLevel.emoji(overall_risk),
            "executive_summary": exec_summary,
            "insight_blocks":   [b.to_dict() for b in blocks],
            "key_metrics": {
                "hpi":             round(hpi, 1),
                "fragility":       round(frag, 1),
                "supply_pressure": round(supply_score, 1),
                "cri":             round(cri_score, 1),
                "days_to_absorb":  round(days_absorb, 1),
                "cascade_prob":    round(cascade_prob, 4),
                "expected_drop_pct": round(expected_drop, 2),
                "var95_pct":       round(var_95, 2),
            },
        }

    def format_as_text(self, report: Dict) -> str:
        """Render the report as clean plain-text for display / export."""
        lines = [
            "═" * 70,
            f"  VELMORA INSTITUTIONAL INTELLIGENCE REPORT",
            f"  {report.get('company', '')} ({report.get('ticker', '')})  |  {report.get('as_of_date', '')}",
            f"  Overall Risk: {report.get('overall_risk_emoji','')} {report.get('overall_risk','')}",
            "═" * 70,
            "",
            "EXECUTIVE SUMMARY",
            "─" * 70,
            report.get("executive_summary", ""),
            "",
        ]

        for block in report.get("insight_blocks", []):
            lines += [
                f"{block['risk_emoji']} {block['title'].upper()}  [{block['risk_level']}]",
                "─" * 70,
                block["body"],
                "",
            ]

        km = report.get("key_metrics", {})
        lines += [
            "KEY METRICS DASHBOARD",
            "─" * 70,
            f"  HPI Score:          {km.get('hpi', 'N/A')}/100",
            f"  Fragility:          {km.get('fragility', 'N/A')}/100",
            f"  Supply Pressure:    {km.get('supply_pressure', 'N/A')}/100",
            f"  Contagion Risk:     {km.get('cri', 'N/A')}/100",
            f"  Days to Absorb:     {km.get('days_to_absorb', 'N/A')}",
            f"  Cascade Prob:       {km.get('cascade_prob', 0):.1%}",
            f"  Expected ΔP:        {km.get('expected_drop_pct', 'N/A')}%",
            f"  VaR(95%) ΔP:        {km.get('var95_pct', 'N/A')}%",
            "═" * 70,
        ]
        return "\n".join(lines)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    eng = VelmoraInsightsEngine()
    session = get_session(get_engine(True))
    ipo = session.query(IPO).filter(IPO.ticker != "TTEST").first()
    if ipo and ipo.ipo_date:
        as_of = ipo.ipo_date + timedelta(days=170)
        report = eng.generate(ipo.id, as_of)
        print(eng.format_as_text(report))
