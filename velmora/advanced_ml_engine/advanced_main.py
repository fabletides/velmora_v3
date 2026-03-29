"""
Velmora Advanced ML Engine — Main Runner
==========================================
Orchestrates Phase 2 components on top of Phase 1 foundation.

Pipeline:
  Phase 1 data → GNN graph + embeddings → Contagion model
               → Temporal forecaster → Monte Carlo → MAS
               → Scenario engine → SHAP explainability

Run modes:
  python advanced_main.py --mode all
  python advanced_main.py --mode gnn
  python advanced_main.py --mode contagion
  python advanced_main.py --mode temporal
  python advanced_main.py --mode monte_carlo
  python advanced_main.py --mode agents
  python advanced_main.py --mode scenario
  python advanced_main.py --mode explain
  python advanced_main.py --mode demo
"""

import argparse
import json
import logging
import sys
import os
from datetime import date, datetime, timedelta
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

LOG_FORMAT = "%(asctime)s | %(name)s | %(levelname)s | %(message)s"


def setup_logging():
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT,
                        handlers=[logging.StreamHandler(sys.stdout)])


def run_gnn_pipeline() -> dict:
    """Build institutional network graph and train TGAT embeddings."""
    from advanced_ml_engine.gnn_network.network_embeddings import NetworkEmbeddingsManager

    logger = logging.getLogger("advanced.gnn")
    logger.info("Building institutional network graph...")

    mgr = NetworkEmbeddingsManager(use_sqlite=True)
    embeddings = mgr.build_and_train(n_epochs=30, force_rebuild=True)

    G = mgr.builder.graph
    summary = mgr.builder.get_graph_summary()
    logger.info(f"Graph: {summary['n_nodes']} nodes, {summary['n_edges']} edges")
    logger.info(f"Density: {summary['density']:.4f}")

    ranking = mgr.get_influence_ranking()
    logger.info(f"\nTop 5 Influential Holders:")
    for r in ranking[:5]:
        logger.info(f"  #{r['influence_rank']:2d} {r.get('holder_name','?')[:35]:35s} "
                    f"type={r.get('holder_type','?'):12s} score={r['influence_score']:.1f}")

    return {
        "n_nodes": summary["n_nodes"],
        "n_edges": summary["n_edges"],
        "embedding_shape": list(embeddings.shape),
        "top_influencer": ranking[0]["holder_name"] if ranking else None,
    }


def run_contagion_pipeline(embeddings=None, node_ids=None) -> dict:
    """Train contagion cascade classifier."""
    from advanced_ml_engine.gnn_network.network_embeddings import NetworkEmbeddingsManager
    from advanced_ml_engine.contagion.contagion_model import ContagionModel

    logger = logging.getLogger("advanced.contagion")

    mgr = NetworkEmbeddingsManager(use_sqlite=True)
    if embeddings is None:
        embeddings = mgr.build_and_train(n_epochs=20)
        node_ids = mgr._node_ids

    model = ContagionModel(use_sqlite=True)
    metrics = model.train(embeddings, node_ids or [])
    logger.info(f"Contagion model: {metrics}")

    # Compute CRS for all IPO-holder pairs
    from config.database import get_engine, get_session, IPO, OwnershipRecord
    session = get_session(get_engine(True))
    ipos = session.query(IPO).filter(IPO.ticker != "TTEST").all()

    crs_results = []
    for ipo in ipos[:3]:  # Demo first 3
        if not ipo.ipo_date:
            continue
        as_of = ipo.ipo_date + timedelta(days=170)
        recs = session.query(OwnershipRecord).filter_by(ipo_id=ipo.id).all()
        if recs:
            result = model.compute_contagion_risk_score(
                recs[0].holder_id, ipo.id, embeddings, node_ids or []
            )
            crs_results.append({
                "ticker": ipo.ticker,
                "crs": result.get("crs", 0),
                "cascade_probability": result.get("cascade_probability", 0),
            })
            logger.info(f"  {ipo.ticker:8s}: CRS={result.get('crs', 0):.1f}  "
                        f"P(cascade)={result.get('cascade_probability', 0):.1%}")

    return {"contagion_metrics": metrics, "crs_sample": crs_results}


def run_temporal_pipeline() -> dict:
    """Train temporal selling pressure forecaster."""
    from advanced_ml_engine.temporal_models.pressure_forecaster import SellingPressureForecaster
    from config.database import get_engine, get_session, IPO

    logger = logging.getLogger("advanced.temporal")

    forecaster = SellingPressureForecaster(use_sqlite=True)
    session = get_session(get_engine(True))
    ipo_ids = [ipo.id for ipo in session.query(IPO).filter(IPO.ticker != "TTEST").all()]

    metrics = forecaster.train(ipo_ids)
    logger.info(f"Temporal forecaster: {metrics}")

    # Run forecast for first IPO
    ipos = session.query(IPO).filter(IPO.ticker != "TTEST").all()
    forecast_sample = None
    for ipo in ipos:
        if not ipo.ipo_date:
            continue
        as_of = ipo.ipo_date + timedelta(days=100)
        forecast = forecaster.forecast(ipo.id, as_of)
        if "error" not in forecast:
            curve = forecast.get("forecast_curve", {})
            scores = curve.get("pressure_scores", [])
            peaks = forecast.get("pressure_peaks", [])
            logger.info(f"\n  Forecast for {ipo.ticker}:")
            logger.info(f"  Horizon: 90 days | Points: {len(scores)}")
            if scores:
                logger.info(f"  Initial pressure: {scores[0]:.1f}")
                logger.info(f"  Peak: {max(scores):.1f}")
            if peaks:
                logger.info(f"  Peak dates: {[p['date'] for p in peaks[:2]]}")
            forecast_sample = {"ticker": ipo.ticker, "n_points": len(scores),
                               "peak_score": max(scores) if scores else None}
            break

    return {"training": metrics, "forecast_sample": forecast_sample}


def run_monte_carlo_pipeline() -> dict:
    """Run Monte Carlo supply shock simulations."""
    from advanced_ml_engine.monte_carlo.supply_shock_simulator import MonteCarloSupplyShockSimulator
    from config.database import get_engine, get_session, IPO

    logger = logging.getLogger("advanced.montecarlo")

    sim = MonteCarloSupplyShockSimulator(use_sqlite=True, n_paths=1000)
    session = get_session(get_engine(True))
    ipos = session.query(IPO).filter(IPO.ticker != "TTEST").all()

    results_summary = []
    for ipo in ipos[:3]:
        if not ipo.ipo_date:
            continue
        as_of = ipo.ipo_date + timedelta(days=170)

        comparison = sim.run_scenario_comparison(ipo.id, as_of)
        if "error" not in comparison:
            logger.info(f"\n  {ipo.ticker} — Scenario Comparison:")
            for scenario, r in comparison["scenario_results"].items():
                logger.info(
                    f"    {scenario:15s}: E[impact]={r['expected_impact_pct']:.2f}%  "
                    f"VaR95={r['var95_impact_pct']:.2f}%  tail={r['tail_risk_score']:.1f}"
                )
            results_summary.append({
                "ticker": ipo.ticker,
                "worst_scenario": comparison.get("worst_case"),
                "base_var95": comparison.get("scenario_results", {}).get(
                    "base", {}).get("var95_impact_pct"),
            })

    return {"simulations": results_summary}


def run_agents_pipeline() -> dict:
    """Run multi-agent market simulations."""
    from advanced_ml_engine.multi_agent.market_simulator import MultiAgentMarketSimulator
    from config.database import get_engine, get_session, IPO

    logger = logging.getLogger("advanced.agents")

    mas = MultiAgentMarketSimulator(use_sqlite=True)
    session = get_session(get_engine(True))
    ipos = session.query(IPO).filter(IPO.ticker != "TTEST").all()

    results = []
    for ipo in ipos[:2]:
        if not ipo.ipo_date:
            continue
        start = ipo.ipo_date + timedelta(days=175)
        result = mas.run_simulation(ipo.id, start, n_steps=60, n_episodes=5)
        if "error" not in result:
            po = result["price_outcomes"]
            eq = result.get("equilibrium", {})
            logger.info(f"\n  MAS: {ipo.ticker}")
            logger.info(f"    Mean return: {po['mean_return']:.2%}")
            logger.info(f"    Worst return: {po['worst_return']:.2%}")
            logger.info(f"    Mean drawdown: {po['mean_max_drawdown']:.2%}")
            logger.info(f"    Strategy: {eq.get('dominant_strategy')}")
            for ag in result.get("agent_summary", [])[:3]:
                logger.info(f"    {ag['holder_name'][:30]:30s} "
                            f"exited={ag['fraction_exited']:.0%} "
                            f"({ag['holder_type']})")
            results.append({
                "ticker": ipo.ticker,
                "mean_return": po["mean_return"],
                "dominant_strategy": eq.get("dominant_strategy"),
            })

    return {"simulations": results}


def run_scenario_pipeline() -> dict:
    """Run scenario engine on all IPOs."""
    from advanced_ml_engine.scenario_engine.scenario_runner import ScenarioRunner
    from config.database import get_engine, get_session, IPO

    logger = logging.getLogger("advanced.scenario")

    runner = ScenarioRunner(use_sqlite=True)
    session = get_session(get_engine(True))
    ipos = session.query(IPO).filter(IPO.ticker != "TTEST").all()

    results = []
    for ipo in ipos[:2]:
        if not ipo.ipo_date:
            continue
        as_of = ipo.ipo_date + timedelta(days=170)

        for scenario in ["lockup_burst", "coordinated"]:
            result = runner.run_scenario(ipo.id, scenario, as_of)
            if "error" not in result:
                delta = result.get("delta", {})
                logger.info(
                    f"\n  Scenario: {scenario} | {ipo.ticker}"
                    f"\n    Baseline HPI: {result['baseline']['hpi_score']:.1f}"
                    f"\n    Scenario HPI: {result['scenario_impact'].get('hpi_score', '?')}"
                    f"\n    ΔHPI: {delta.get('hpi_score_delta', '?')}"
                    f"\n    MC expected impact: {result['monte_carlo'].get('expected_price_impact_pct', '?')}%"
                )
                results.append({
                    "ticker": ipo.ticker,
                    "scenario": scenario,
                    "hpi_delta": delta.get("hpi_score_delta"),
                })

    return {"scenarios": results}


def run_explainability_pipeline() -> dict:
    """Run SHAP explainability on models."""
    from advanced_ml_engine.explainability.shap_analysis import SHAPAnalyzer, NetworkInfluenceExplainer
    from advanced_ml_engine.gnn_network.network_embeddings import NetworkEmbeddingsManager
    from config.database import get_engine, get_session, IPO
    from config.settings import FEATURES_DIR

    logger = logging.getLogger("advanced.explain")

    analyzer = SHAPAnalyzer(use_sqlite=True)

    # Load a feature vector from the feature store
    try:
        import pandas as pd
        feat_path = FEATURES_DIR / "feature_store.parquet"
        if feat_path.exists():
            df = pd.read_parquet(feat_path)
            feat_cols = [c for c in df.columns if c not in
                         {"ipo_id", "holder_id", "as_of_date"} and
                         pd.api.types.is_numeric_dtype(df[c])]
            X_sample = df[feat_cols].fillna(0).values[0]
            result = analyzer.compute_shap_values(X_sample, horizon_days=90, algo="xgboost")

            logger.info(f"\n  SHAP Analysis (90d XGBoost):")
            logger.info(f"    Prediction: {result.get('prediction', '?'):.2%}")
            logger.info(f"    Interpretation: {result.get('interpretation', '?')}")
            logger.info(f"    Top drivers:")
            for d in result.get("top_positive_drivers", [])[:3]:
                logger.info(f"      {d['feature']:35s}: SHAP={d['shap']:+.4f}")

            # Global importance
            global_imp = analyzer.compute_global_feature_importance(90)
            logger.info(f"\n  Global Feature Importance (top 5):")
            for fi in global_imp[:5]:
                bar = "█" * max(1, int(fi["mean_importance"] * 200))
                logger.info(f"    {fi['feature']:35s}: {fi['mean_importance']:.5f} {bar}")

            # Network explainer
            mgr = NetworkEmbeddingsManager(use_sqlite=True)
            if mgr.EMBED_CACHE.exists():
                mgr.load_embeddings()
                ranking = mgr.get_influence_ranking()
                net_explainer = NetworkInfluenceExplainer()
                explanation = net_explainer.explain_influence_ranking(ranking)
                logger.info(f"\n  Network Influence Explanation:")
                logger.info(f"    {explanation.get('interpretation', '')}")

            return {
                "shap_computed": True,
                "top_feature": global_imp[0]["feature"] if global_imp else None,
                "prediction_sample": result.get("prediction"),
            }
    except Exception as e:
        logger.error(f"[Explain] Error: {e}")
        return {"error": str(e)}


def run_full_advanced_pipeline():
    """Run all Phase 2 components in sequence."""
    logger = logging.getLogger("advanced.full")
    logger.info("\n" + "=" * 60)
    logger.info("VELMORA ADVANCED ML ENGINE — FULL PIPELINE")
    logger.info("=" * 60)

    steps = [
        ("GNN Network", run_gnn_pipeline),
        ("Contagion Model", run_contagion_pipeline),
        ("Temporal Forecaster", run_temporal_pipeline),
        ("Monte Carlo Simulation", run_monte_carlo_pipeline),
        ("Multi-Agent Simulation", run_agents_pipeline),
        ("Scenario Engine", run_scenario_pipeline),
        ("Explainability (SHAP)", run_explainability_pipeline),
    ]

    results = {}
    for name, fn in steps:
        logger.info(f"\n{'─'*50}\n STEP: {name}\n{'─'*50}")
        try:
            result = fn()
            results[name] = {"status": "✓", "result": str(result)[:150]}
        except Exception as e:
            logger.error(f"  Step '{name}' failed: {e}", exc_info=False)
            results[name] = {"status": "✗", "error": str(e)[:100]}

    logger.info("\n" + "=" * 60)
    logger.info("ADVANCED ENGINE COMPLETE")
    logger.info("=" * 60)
    for step, r in results.items():
        logger.info(f"  {r['status']} {step}: {r.get('result', r.get('error', ''))[:80]}")

    return results


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description="Velmora Advanced ML Engine")
    parser.add_argument(
        "--mode",
        choices=["all", "gnn", "contagion", "temporal", "monte_carlo",
                 "agents", "scenario", "explain", "demo"],
        default="all",
    )
    args = parser.parse_args()

    dispatch = {
        "all": run_full_advanced_pipeline,
        "gnn": run_gnn_pipeline,
        "contagion": run_contagion_pipeline,
        "temporal": run_temporal_pipeline,
        "monte_carlo": run_monte_carlo_pipeline,
        "agents": run_agents_pipeline,
        "scenario": run_scenario_pipeline,
        "explain": run_explainability_pipeline,
        "demo": run_full_advanced_pipeline,
    }
    dispatch[args.mode]()


if __name__ == "__main__":
    main()
