"""
Velmora v2 — Full Analytics Pipeline Orchestrator
====================================================
Runs all 4 new analytical layers on top of Phase 1 foundation.

Usage:
  python velmora_v2.py --mode all
  python velmora_v2.py --mode network
  python velmora_v2.py --mode temporal
  python velmora_v2.py --mode montecarlo
  python velmora_v2.py --mode insights
  python velmora_v2.py --mode demo        (quick single-IPO demo)
"""

import argparse
import logging
import sys, os
from datetime import date, timedelta
from typing import Optional

sys.path.insert(0, os.path.dirname(__file__))

LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def setup_logging(level=logging.INFO):
    logging.basicConfig(level=level, format=LOG_FORMAT,
                        handlers=[logging.StreamHandler(sys.stdout)])
    # Quiet noisy deps
    for lib in ("prophet", "cmdstanpy", "lightgbm", "urllib3"):
        logging.getLogger(lib).setLevel(logging.WARNING)


def get_first_ipo():
    from config.database import get_engine, get_session, IPO
    session = get_session(get_engine(True))
    return session.query(IPO).filter(IPO.ticker != "TTEST").first()


# ── Layer 1: Network ──────────────────────────────────────────────────────────

def run_network_layer() -> dict:
    log = logging.getLogger("v2.network")
    log.info("═" * 50)
    log.info("LAYER 1 — HOLDER CONTAGION NETWORK")
    log.info("═" * 50)

    from network.holder_contagion import HolderContagionNetwork
    net = HolderContagionNetwork()
    G   = net.build_graph()
    metrics = net.compute_graph_metrics()
    train_r  = net.train_contagion_model()
    C = net.compute_contagion_matrix()
    cri = net.compute_cri()
    summary = net.get_network_summary()

    log.info(f"Graph: {summary['n_nodes']} nodes | {summary['n_edges']} edges | "
             f"density={summary['density']:.4f}")
    log.info(f"Contagion model: {train_r}")
    log.info(f"\nTop 5 by Contagion Risk Index (CRI):")
    log.info(f"  {'Holder':<35s} {'Type':<14s} {'CRI':>8s} {'PageRank':>10s} {'k-core':>7s}")
    log.info("  " + "─" * 78)
    for _, row in cri.head(5).iterrows():
        log.info(f"  {str(row['holder_name'])[:35]:<35s} "
                 f"{str(row['holder_type'])[:14]:<14s} "
                 f"{row['cri_normalized']:8.1f} "
                 f"{row['pagerank']:10.6f} "
                 f"{int(row['kcore']):7d}")

    return {"summary": summary, "cri_top5": cri.head(5).to_dict("records"),
            "contagion_model": train_r, "network": net, "cri_df": cri}


# ── Layer 2: Temporal Pressure ────────────────────────────────────────────────

def run_temporal_layer(ipo_ids=None) -> dict:
    log = logging.getLogger("v2.temporal")
    log.info("═" * 50)
    log.info("LAYER 2 — TEMPORAL PRESSURE FORECASTING")
    log.info("═" * 50)

    from temporal_models.pressure_model import TemporalPressureModel
    from config.database import get_engine, get_session, IPO
    session = get_session(get_engine(True))

    if not ipo_ids:
        ipo_ids = [ipo.id for ipo in session.query(IPO).filter(IPO.ticker != "TTEST").all()]

    model  = TemporalPressureModel()
    result = model.train(ipo_ids)
    log.info(f"Training result: {result}")

    # Forecast for first IPO
    ipo = get_first_ipo()
    forecast_result = None
    if ipo and ipo.ipo_date:
        as_of = ipo.ipo_date + timedelta(days=90)
        fc = model.forecast(ipo.id, as_of, horizon_days=180)
        forecast_result = fc
        if "error" not in fc:
            tl     = fc.get("pressure_timeline", {})
            scores = tl.get("scores", [])
            peaks  = fc.get("peak_pressure_dates", [])
            stats  = fc.get("summary_stats", {})
            log.info(f"\n{ipo.ticker} 180-day forecast:")
            log.info(f"  Mean pressure:  {stats.get('mean_pressure'):.1f}/100")
            log.info(f"  Peak pressure:  {stats.get('max_pressure'):.1f}/100")
            log.info(f"  Major peaks:    {stats.get('n_major_peaks', 0)}")
            if peaks:
                log.info(f"  Top peak:       day {peaks[0].get('day_since_ipo')} "
                         f"score={peaks[0].get('pressure_score'):.1f}")
            log.info(f"  Residual std:   ±{stats.get('residual_std', 0):.2f}")

    return {"training": result, "model": model, "forecast": forecast_result}


# ── Layer 3: Monte Carlo ──────────────────────────────────────────────────────

def run_monte_carlo_layer(n_iter=10000) -> dict:
    log = logging.getLogger("v2.montecarlo")
    log.info("═" * 50)
    log.info("LAYER 3 — MONTE CARLO STRESS ENGINE")
    log.info("═" * 50)

    from simulation.monte_carlo import MonteCarloStressEngine
    ipo = get_first_ipo()
    if not ipo or not ipo.ipo_date:
        log.warning("No IPO found")
        return {}

    as_of = ipo.ipo_date + timedelta(days=170)
    mc = MonteCarloStressEngine(n_iterations=n_iter)

    # Full scenario comparison
    comparison = mc.run_all_scenarios(ipo.id, as_of)

    log.info(f"\n{ipo.ticker} | Monte Carlo ({n_iter:,} iterations)")
    log.info(f"\n  {'Scenario':<20s} {'E[ΔP]':>8s} {'VaR95':>8s} {'CVaR95':>8s} "
             f"{'P>10%':>8s} {'Cascade':>9s} {'RecvDays':>10s}")
    log.info("  " + "─" * 80)

    for scen, r in comparison.get("scenarios", {}).items():
        log.info(
            f"  {scen:<20s} "
            f"{r['expected_drop_pct']:>7.2f}% "
            f"{r['var95_drop_pct']:>7.2f}% "
            f"{r['cvar95_drop_pct']:>7.2f}% "
            f"{r['cascade_prob']:>7.1%} "
            f"{r['cascade_prob']:>8.1%} "
            f"{r['recovery_days_mean']:>9.1f}"
        )

    log.info(f"\n  Worst scenario: {comparison.get('worst')}")
    return {"comparison": comparison, "engine": mc}


# ── Layer 4: Insights ─────────────────────────────────────────────────────────

def run_insights_layer(
    network_result=None,
    temporal_result=None,
    mc_result=None,
) -> dict:
    log = logging.getLogger("v2.insights")
    log.info("═" * 50)
    log.info("LAYER 4 — AI NARRATIVE INSIGHTS ENGINE")
    log.info("═" * 50)

    from insights.narrative_engine import VelmoraInsightsEngine
    ipo = get_first_ipo()
    if not ipo or not ipo.ipo_date:
        log.warning("No IPO found")
        return {}

    as_of = ipo.ipo_date + timedelta(days=170)

    # Pull pre-computed results if available
    cri_df       = network_result.get("cri_df") if network_result else None
    net_summary  = network_result.get("summary") if network_result else None
    forecast     = temporal_result.get("forecast") if temporal_result else None

    mc_base      = None
    mc_scenarios_data = None
    if mc_result:
        engine = mc_result.get("engine")
        if engine:
            mc_base           = engine.run(ipo.id, as_of, "base")
            mc_scenarios_data = mc_result.get("comparison")

    engine = VelmoraInsightsEngine()
    report = engine.generate(
        ipo_id=ipo.id,
        as_of=as_of,
        cri_df=cri_df,
        network_summary=net_summary,
        forecast_result=forecast,
        mc_result=mc_base,
        mc_scenarios=mc_scenarios_data,
    )

    print("\n" + engine.format_as_text(report))
    return {"report": report}


# ── Full Pipeline ─────────────────────────────────────────────────────────────

def run_full_pipeline(n_mc_iter=10000):
    log = logging.getLogger("v2.pipeline")
    log.info("\n" + "═" * 65)
    log.info("  VELMORA v2 — FULL ANALYTICS PIPELINE")
    log.info("═" * 65)

    results = {}

    steps = [
        ("Network Layer",        lambda: run_network_layer()),
        ("Temporal Forecaster",  lambda: run_temporal_layer()),
        ("Monte Carlo Engine",   lambda: run_monte_carlo_layer(n_mc_iter)),
        ("AI Narrative Insights",lambda: run_insights_layer(
            results.get("Network Layer"),
            results.get("Temporal Forecaster"),
            results.get("Monte Carlo Engine"),
        )),
    ]

    for name, fn in steps:
        try:
            results[name] = fn()
            log.info(f"\n  ✓ {name} complete\n")
        except Exception as e:
            log.error(f"\n  ✗ {name} failed: {e}", exc_info=False)
            results[name] = {"error": str(e)}

    log.info("\n" + "═" * 65)
    log.info("  PIPELINE COMPLETE")
    log.info("═" * 65)
    for name, r in results.items():
        status = "✓" if "error" not in r else "✗"
        log.info(f"  {status}  {name}")

    return results


# ── Demo (quick single-IPO showcase) ─────────────────────────────────────────

def run_demo():
    """Quick 500-iteration demo for showcasing all layers."""
    log = logging.getLogger("v2.demo")
    log.info("Running Velmora v2 Demo (500 MC iterations for speed)…")
    run_full_pipeline(n_mc_iter=500)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    setup_logging()
    parser = argparse.ArgumentParser(description="Velmora v2 Analytics Engine")
    parser.add_argument(
        "--mode",
        choices=["all", "network", "temporal", "montecarlo", "insights", "demo"],
        default="all",
    )
    parser.add_argument("--mc-iterations", type=int, default=10000)
    args = parser.parse_args()

    if args.mode == "all":
        run_full_pipeline(args.mc_iterations)
    elif args.mode == "network":
        run_network_layer()
    elif args.mode == "temporal":
        run_temporal_layer()
    elif args.mode == "montecarlo":
        run_monte_carlo_layer(args.mc_iterations)
    elif args.mode == "insights":
        run_insights_layer()
    elif args.mode == "demo":
        run_demo()


if __name__ == "__main__":
    main()
