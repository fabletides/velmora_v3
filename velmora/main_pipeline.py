"""
Velmora Phase 1 — Main Pipeline Orchestrator
=============================================

End-to-end pipeline runner:
  Raw financial data → Feature store → ML training → Economic metrics → Backtesting

Usage:
  python main_pipeline.py [--mode full|seed|train|backtest|metrics]
  
Modes:
  seed     — Load seed IPO data from SEC EDGAR (fast, ~30 IPOs)
  full     — Download all S-1 filers from SEC EDGAR (slow, 5000+ IPOs)
  train    — Train ML models on existing feature store
  backtest — Run historical backtest
  metrics  — Compute metrics for all IPOs in database
  all      — Run full pipeline end-to-end
"""

import argparse
import logging
import sys
import os
from datetime import date, datetime, timedelta

sys.path.insert(0, os.path.dirname(__file__))
from config.settings import LOG_FORMAT, LOG_LEVEL
from config.database import get_engine, get_session, init_db, IPO, OwnershipRecord, Holder

logger = logging.getLogger("velmora")


def setup_logging():
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL, logging.INFO),
        format=LOG_FORMAT,
        handlers=[
            logging.StreamHandler(sys.stdout),
        ]
    )


def run_data_pipeline(mode: str = "seed"):
    """Stage 1: Download and process real financial data."""
    logger.info(f"[Pipeline] Stage 1: Data Ingestion (mode={mode})")

    from data_pipeline.ipo.ipo_dataset_builder import IPODatasetBuilder
    builder = IPODatasetBuilder(use_sqlite=True)

    if mode == "seed":
        logger.info("[Pipeline] Loading seed IPO dataset...")
        n = builder.build_from_seed()
        logger.info(f"[Pipeline] Loaded {n} seed IPOs")
    elif mode == "full":
        logger.info("[Pipeline] Full EDGAR discovery (this will take several hours)...")
        n = builder.build_from_full_index(2015, 2023)
        logger.info(f"[Pipeline] Loaded {n} IPOs from full index")

    stats = builder.get_stats()
    logger.info(f"[Pipeline] Dataset stats: {stats}")

    # Export to Parquet
    builder.export_to_parquet()

    return stats


def run_lockup_pipeline():
    """Stage 2: Build lock-up event database."""
    logger.info("[Pipeline] Stage 2: Lock-up Event Processing")

    from data_pipeline.lockups.lockup_parser import LockupParser
    parser = LockupParser(use_sqlite=True)
    n = parser.backfill_lockups_for_all_ipos()
    logger.info(f"[Pipeline] Created {n} lock-up events")
    return n


def run_market_data_pipeline():
    """Stage 3: Download market data for all IPOs."""
    logger.info("[Pipeline] Stage 3: Market Data Download")

    from data_pipeline.market.market_data_downloader import MarketDataDownloader
    from config.database import get_engine, get_session, init_db, IPO, MarketDataPoint

    dl = MarketDataDownloader()

    engine = get_engine(use_sqlite=True)
    init_db(engine)
    session = get_session(engine)

    ipos = session.query(IPO).all()
    ticker_list = [
        {"ticker": ipo.ticker, "ipo_date": str(ipo.ipo_date), "ipo_id": ipo.id}
        for ipo in ipos if ipo.ticker and ipo.ipo_date
    ]

    logger.info(f"[Pipeline] Downloading market data for {len(ticker_list)} IPOs...")
    market_data = dl.download_batch(ticker_list)

    # Store in DB
    stored = 0
    for ipo_id, daily_data in market_data.items():
        ipo = session.query(IPO).filter_by(id=ipo_id).first()
        if not ipo:
            continue

        for date_str, row in daily_data.items():
            try:
                dt = datetime.strptime(date_str[:10], "%Y-%m-%d").date()
                existing = session.query(MarketDataPoint).filter_by(
                    ipo_id=ipo_id, date=dt
                ).first()
                if existing:
                    continue

                point = MarketDataPoint(
                    ipo_id=ipo_id,
                    date=dt,
                    open=row.get("open"),
                    high=row.get("high"),
                    low=row.get("low"),
                    close=row.get("close"),
                    adj_close=row.get("adj_close"),
                    volume=row.get("volume"),
                    price_vs_ipo=row.get("price_vs_ipo"),
                )
                session.add(point)
                stored += 1
            except Exception as e:
                pass

        session.commit()

    # Also download macro data
    logger.info("[Pipeline] Downloading macro data (VIX, SPY, etc.)...")
    macro = dl.download_macro_data()
    _store_macro_data(session, macro)

    logger.info(f"[Pipeline] Stored {stored} market data points")
    return stored


def _store_macro_data(session, macro_data: dict):
    """Store macro snapshots in database."""
    from config.database import MacroSnapshot
    from datetime import datetime

    spy = macro_data.get("SPY", {})
    vix = macro_data.get("^VIX", {})

    all_dates = set(spy.keys()) | set(vix.keys())
    stored = 0

    for date_str in sorted(all_dates):
        try:
            dt = datetime.strptime(date_str[:10], "%Y-%m-%d").date()
            existing = session.query(MacroSnapshot).filter_by(date=dt).first()
            if existing:
                continue

            snap = MacroSnapshot(
                date=dt,
                vix_close=vix.get(date_str, {}).get("close"),
                spy_return_1d=None,  # computed later
                spy_return_20d=None,
            )
            session.add(snap)
            stored += 1
        except Exception:
            pass

    if stored > 0:
        session.commit()
        logger.info(f"[Pipeline] Stored {stored} macro snapshots")


def run_feature_pipeline():
    """Stage 4: Build ML feature store."""
    logger.info("[Pipeline] Stage 4: Feature Store Construction")

    from ml_pipeline.feature_builder import FeatureBuilder
    builder = FeatureBuilder(use_sqlite=True)

    features = builder.build_all_features()
    builder.save_feature_store(features)

    logger.info(f"[Pipeline] Feature store: {len(features)} rows")
    return len(features)


def run_training_pipeline():
    """Stage 5: Train ML models."""
    logger.info("[Pipeline] Stage 5: ML Model Training")

    from ml_pipeline.train_exit_model import ExitModelTrainer
    trainer = ExitModelTrainer(use_sqlite=True)
    trainer.train_all_horizons()

    # Print feature importance for primary model
    for horizon in [30, 90, 180]:
        importance = trainer.get_feature_importance(horizon)
        if importance:
            logger.info(f"\nTop 5 Features ({horizon}d model):")
            for feat in importance[:5]:
                logger.info(f"  {feat['feature']}: {feat['importance']:.4f}")

    return trainer.metrics


def run_metrics_pipeline():
    """Stage 6: Compute economic metrics for all IPOs."""
    logger.info("[Pipeline] Stage 6: Economic Metrics Computation")

    from economic_metrics.economic_metrics import EconomicMetricsEngine
    engine = EconomicMetricsEngine(use_sqlite=True)
    session = engine.session

    ipos = session.query(IPO).all()
    reports = []

    for ipo in ipos[:20]:  # Process first 20 as demo
        if not ipo.ipo_date:
            continue

        as_of = ipo.ipo_date + timedelta(days=170)  # ~1 week before standard 180d lockup
        if as_of > date.today():
            continue

        try:
            report = engine.compute_full_metrics(ipo.id, as_of)
            reports.append({
                "ticker": ipo.ticker,
                "hpi": report["summary"].get("hpi_score"),
                "fragility": report["summary"].get("fragility_score"),
                "days_to_absorb": report["summary"].get("days_to_absorb"),
                "risk": report["summary"].get("risk_level"),
            })
            logger.info(
                f"  {ipo.ticker:8s}: HPI={report['summary'].get('hpi_score', 'N/A'):5.1f} "
                f"Fragility={report['summary'].get('fragility_score', 'N/A'):5.1f} "
                f"Risk={report['summary'].get('risk_level', 'N/A')}"
            )
        except Exception as e:
            logger.debug(f"  {ipo.ticker}: error: {e}")

    return reports


def run_backtest_pipeline():
    """Stage 7: Historical backtesting."""
    logger.info("[Pipeline] Stage 7: Backtesting")

    from backtesting.backtesting_engine import BacktestingEngine
    bt_engine = BacktestingEngine(use_sqlite=True)
    report = bt_engine.run_full_backtest("2019-01-01")

    summary = report.get("summary", {})
    logger.info(f"\n[Backtest] ─── Results ───")
    logger.info(f"  Events analyzed: {summary.get('n_lockup_events', 0)}")
    logger.info(f"  HPI ROC-AUC: {summary.get('hpi_roc_auc', 'N/A')}")
    logger.info(f"  Accuracy @HPI=50: {summary.get('hpi_accuracy_at_50', 'N/A')}")
    logger.info(f"  Price correlation: {summary.get('hpi_return_correlation', 'N/A')}")

    return report


def run_full_pipeline():
    """Run the complete end-to-end pipeline."""
    logger.info("\n" + "="*60)
    logger.info("VELMORA PHASE 1 — FULL PIPELINE")
    logger.info("="*60 + "\n")

    steps = [
        ("Data Ingestion", lambda: run_data_pipeline("seed")),
        ("Lock-up Events", run_lockup_pipeline),
        ("Market Data", run_market_data_pipeline),
        ("Feature Store", run_feature_pipeline),
        ("ML Training", run_training_pipeline),
        ("Economic Metrics", run_metrics_pipeline),
        ("Backtesting", run_backtest_pipeline),
    ]

    results = {}
    for step_name, step_fn in steps:
        logger.info(f"\n{'─'*50}")
        logger.info(f"STEP: {step_name}")
        logger.info(f"{'─'*50}")
        try:
            result = step_fn()
            results[step_name] = {"status": "success", "result": str(result)[:200]}
        except Exception as e:
            logger.error(f"[Pipeline] Step '{step_name}' failed: {e}", exc_info=True)
            results[step_name] = {"status": "error", "error": str(e)}

    logger.info("\n" + "="*60)
    logger.info("PIPELINE COMPLETE")
    logger.info("="*60)
    for step, result in results.items():
        status = "✓" if result["status"] == "success" else "✗"
        logger.info(f"  {status} {step}: {result.get('result', result.get('error', ''))[:80]}")

    return results


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description="Velmora Phase 1 Pipeline")
    parser.add_argument(
        "--mode",
        choices=["seed", "full", "lockups", "market", "features", "train", "metrics", "backtest", "all"],
        default="all",
        help="Pipeline stage to run"
    )
    args = parser.parse_args()

    if args.mode == "all":
        run_full_pipeline()
    elif args.mode == "seed":
        run_data_pipeline("seed")
    elif args.mode == "full":
        run_data_pipeline("full")
    elif args.mode == "lockups":
        run_lockup_pipeline()
    elif args.mode == "market":
        run_market_data_pipeline()
    elif args.mode == "features":
        run_feature_pipeline()
    elif args.mode == "train":
        run_training_pipeline()
    elif args.mode == "metrics":
        run_metrics_pipeline()
    elif args.mode == "backtest":
        run_backtest_pipeline()


if __name__ == "__main__":
    main()
