"""
Velmora Backtesting Engine
===========================

Simulates historical predictions and evaluates the accuracy of:
  1. Holder Pressure Index vs actual selling events
  2. Exit probability predictions vs realized exits
  3. Supply pressure forecasts vs actual price impact

Methodology:
  - Walk-forward simulation: for each historical lock-up event,
    compute Velmora metrics 30 days before expiry
  - Compare predicted pressure to actual post-expiry price action
    and volume anomalies (as proxy for selling)
  - Avoid look-ahead bias via strict temporal splits

Output:
  - Calibration curves
  - Prediction accuracy metrics
  - HPI vs actual selling pressure correlation
  - Stability analysis across time periods
"""

import json
import logging
import math
import os
import pickle
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional, Dict, List, Tuple
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from config.settings import BACKTESTS_DIR, MODELS_DIR, EXIT_HORIZONS
from config.database import (
    get_engine, get_session, init_db,
    IPO, LockupEvent, MarketDataPoint, OwnershipRecord, Holder, PredictionRecord
)
from economic_metrics.economic_metrics import EconomicMetricsEngine

logger = logging.getLogger(__name__)


class BacktestingEngine:
    """
    Historical backtesting of Velmora's pressure predictions.
    """

    # Thresholds for "actual selling pressure" detection
    VOLUME_SPIKE_THRESHOLD = 2.0       # 2x ADV = abnormal volume
    PRICE_DROP_THRESHOLD = -0.05       # -5% drop = significant selling pressure
    EXIT_DETECTION_WINDOW = 30         # days after lock-up expiry to measure

    def __init__(self, use_sqlite: bool = True):
        self.engine = get_engine(use_sqlite)
        init_db(self.engine)
        self.session = get_session(self.engine)
        self.metrics_engine = EconomicMetricsEngine(use_sqlite)
        self.backtest_dir = BACKTESTS_DIR
        self.backtest_dir.mkdir(parents=True, exist_ok=True)

    # ── Main Backtest Loop ──────────────────────────────────────────────────

    def run_full_backtest(self, start_date: str = "2019-01-01") -> Dict:
        """
        Run the full historical backtest across all lock-up events.
        
        For each lock-up event:
          1. Compute Velmora metrics 30 days before expiry
          2. Record the prediction
          3. After expiry, measure actual selling pressure from market data
          4. Compare predicted vs actual
        
        Returns comprehensive backtest report.
        """
        logger.info(f"[Backtest] Starting backtest from {start_date}")

        # Get all lock-up events (non-quiet-period, after start_date)
        lockup_events = (
            self.session.query(LockupEvent)
            .filter(
                LockupEvent.expiry_date >= start_date,
                LockupEvent.holder_category != "underwriter",
            )
            .order_by(LockupEvent.expiry_date)
            .all()
        )

        logger.info(f"[Backtest] Processing {len(lockup_events)} lock-up events")

        predictions = []
        actuals = []
        hpi_scores = []
        fragility_scores = []

        for i, lockup in enumerate(lockup_events):
            try:
                result = self._backtest_single_lockup(lockup)
                if result:
                    predictions.append(result["predicted_hpi"])
                    actuals.append(result["actual_pressure_indicator"])
                    hpi_scores.append(result)

                    if i % 10 == 0:
                        logger.info(f"[Backtest] Progress: {i}/{len(lockup_events)}")

            except Exception as e:
                logger.debug(f"[Backtest] Error for lockup {lockup.id}: {e}")
                continue

        # Compute aggregate metrics
        report = self._compute_backtest_report(hpi_scores)
        self._save_backtest_report(report)

        return report

    def _backtest_single_lockup(self, lockup: LockupEvent) -> Optional[Dict]:
        """
        Run backtest for a single lock-up event.
        Returns prediction vs actual comparison dict.
        """
        ipo = self.session.query(IPO).filter_by(id=lockup.ipo_id).first()
        if not ipo or not lockup.expiry_date:
            return None

        # Prediction date: 30 days before lock-up expiry
        expiry = lockup.expiry_date
        prediction_date = expiry - timedelta(days=30)

        if ipo.ipo_date and prediction_date < ipo.ipo_date:
            return None

        # Compute Velmora metrics at prediction date
        hpi_result = self.metrics_engine.compute_hpi(lockup.ipo_id, prediction_date)
        fragility_result = self.metrics_engine.compute_fragility(lockup.ipo_id, prediction_date)
        supply_result = self.metrics_engine.compute_supply_pressure(lockup.ipo_id, prediction_date)

        # Measure actual post-expiry pressure
        actual = self._measure_actual_selling_pressure(
            lockup.ipo_id,
            expiry,
            window_days=self.EXIT_DETECTION_WINDOW,
        )

        if not actual:
            return None

        return {
            "ipo_id": lockup.ipo_id,
            "ticker": ipo.ticker,
            "lockup_expiry": str(expiry),
            "prediction_date": str(prediction_date),
            # Predictions
            "predicted_hpi": hpi_result.get("hpi_score", 0),
            "predicted_fragility": fragility_result.get("fragility_score", 0),
            "predicted_days_to_absorb": supply_result.get("days_to_absorb", 0),
            # Actuals
            "actual_price_return_30d": actual.get("price_return_30d"),
            "actual_volume_spike": actual.get("volume_spike"),
            "actual_pressure_indicator": actual.get("pressure_detected"),
            "actual_max_drawdown": actual.get("max_drawdown"),
        }

    def _measure_actual_selling_pressure(
        self,
        ipo_id: str,
        expiry_date: date,
        window_days: int = 30,
    ) -> Optional[Dict]:
        """
        Detect actual selling pressure after lock-up expiry using market data.
        
        Indicators:
          1. Volume spike: average volume in [0, 30] days vs prior 30 days
          2. Price return: return over the window
          3. Max drawdown: worst intraday drop
        
        "Pressure detected" = volume > 2x ADV AND price return < -3%
        """
        # Pre-expiry window (baseline)
        pre_start = expiry_date - timedelta(days=60)
        pre_data = (
            self.session.query(MarketDataPoint)
            .filter(
                MarketDataPoint.ipo_id == ipo_id,
                MarketDataPoint.date >= pre_start,
                MarketDataPoint.date < expiry_date,
            )
            .order_by(MarketDataPoint.date)
            .all()
        )

        # Post-expiry window
        post_end = expiry_date + timedelta(days=window_days)
        post_data = (
            self.session.query(MarketDataPoint)
            .filter(
                MarketDataPoint.ipo_id == ipo_id,
                MarketDataPoint.date >= expiry_date,
                MarketDataPoint.date <= post_end,
            )
            .order_by(MarketDataPoint.date)
            .all()
        )

        if not post_data:
            return None

        # Compute baseline ADV
        pre_volumes = [int(d.volume) for d in pre_data if d.volume]
        adv_baseline = sum(pre_volumes) / len(pre_volumes) if pre_volumes else None

        # Post-expiry metrics
        post_volumes = [int(d.volume) for d in post_data if d.volume]
        avg_post_volume = sum(post_volumes) / len(post_volumes) if post_volumes else None

        volume_spike = (
            avg_post_volume / adv_baseline
            if adv_baseline and avg_post_volume
            else None
        )

        # Price return
        price_start = float(post_data[0].close) if post_data[0].close else None
        price_end = float(post_data[-1].close) if post_data[-1].close else None
        price_return_30d = (
            (price_end - price_start) / price_start
            if price_start and price_end and price_start > 0
            else None
        )

        # Max drawdown
        closes = [float(d.close) for d in post_data if d.close]
        max_drawdown = 0.0
        if closes:
            peak = closes[0]
            for c in closes:
                if c > peak:
                    peak = c
                dd = (c - peak) / peak
                if dd < max_drawdown:
                    max_drawdown = dd

        # Pressure detected flag
        pressure_detected = 0
        if volume_spike and price_return_30d:
            if volume_spike >= self.VOLUME_SPIKE_THRESHOLD and price_return_30d <= self.PRICE_DROP_THRESHOLD:
                pressure_detected = 1

        return {
            "price_return_30d": round(price_return_30d, 4) if price_return_30d else None,
            "volume_spike": round(volume_spike, 3) if volume_spike else None,
            "max_drawdown": round(max_drawdown, 4),
            "pressure_detected": pressure_detected,
            "n_pre_days": len(pre_data),
            "n_post_days": len(post_data),
        }

    # ── Aggregate Metrics ────────────────────────────────────────────────────

    def _compute_backtest_report(self, backtest_results: List[Dict]) -> Dict:
        """Compute aggregate backtest metrics."""
        if not backtest_results:
            return {"error": "No backtest results"}

        valid = [r for r in backtest_results if r.get("actual_pressure_indicator") is not None]

        if not valid:
            return {"n_events": 0, "error": "No valid results"}

        # HPI discrimination ability
        # Does high HPI → pressure_detected?
        hpi_scores_pos = [r["predicted_hpi"] for r in valid if r["actual_pressure_indicator"] == 1]
        hpi_scores_neg = [r["predicted_hpi"] for r in valid if r["actual_pressure_indicator"] == 0]

        avg_hpi_when_pressure = (
            sum(hpi_scores_pos) / len(hpi_scores_pos) if hpi_scores_pos else 0
        )
        avg_hpi_no_pressure = (
            sum(hpi_scores_neg) / len(hpi_scores_neg) if hpi_scores_neg else 0
        )

        # Compute AUC manually (rank-order statistic)
        auc = self._compute_auc(
            [r["predicted_hpi"] for r in valid],
            [r["actual_pressure_indicator"] for r in valid],
        )

        # Accuracy at HPI threshold 50
        threshold = 50
        correct = sum(
            1 for r in valid
            if (r["predicted_hpi"] >= threshold) == (r["actual_pressure_indicator"] == 1)
        )
        accuracy = correct / len(valid)

        # Price return correlation
        returns = [r["actual_price_return_30d"] for r in valid if r["actual_price_return_30d"] is not None]
        hpis = [r["predicted_hpi"] for r in valid if r["actual_price_return_30d"] is not None]
        correlation = self._compute_correlation(hpis, returns)

        # Calibration: group by HPI decile
        calibration = self._compute_calibration(valid)

        # Model stability across years
        stability = self._compute_stability_by_year(valid)

        n_positive = sum(1 for r in valid if r["actual_pressure_indicator"] == 1)
        n_total = len(valid)

        report = {
            "summary": {
                "n_lockup_events": n_total,
                "n_pressure_detected": n_positive,
                "prevalence": round(n_positive / max(n_total, 1), 4),
                "hpi_roc_auc": round(auc, 4),
                "hpi_accuracy_at_50": round(accuracy, 4),
                "hpi_return_correlation": round(correlation, 4),
                "avg_hpi_when_pressure": round(avg_hpi_when_pressure, 2),
                "avg_hpi_no_pressure": round(avg_hpi_no_pressure, 2),
                "hpi_discriminative_lift": round(avg_hpi_when_pressure - avg_hpi_no_pressure, 2),
            },
            "calibration": calibration,
            "stability_by_year": stability,
            "raw_results_count": len(backtest_results),
        }

        logger.info(f"\n[Backtest] ═══ RESULTS ═══")
        logger.info(f"  Events evaluated: {n_total}")
        logger.info(f"  HPI ROC-AUC: {auc:.4f}")
        logger.info(f"  HPI Accuracy (@50): {accuracy:.4f}")
        logger.info(f"  Return correlation: {correlation:.4f}")
        logger.info(f"  HPI lift (pressure vs no-pressure): {avg_hpi_when_pressure - avg_hpi_no_pressure:.2f}")

        return report

    def _compute_auc(self, scores: List[float], labels: List[int]) -> float:
        """Compute ROC-AUC using rank-order method."""
        if len(set(labels)) < 2:
            return 0.5

        pos = [(s, 1) for s, l in zip(scores, labels) if l == 1]
        neg = [(s, 0) for s, l in zip(scores, labels) if l == 0]

        if not pos or not neg:
            return 0.5

        concordant = sum(1 for p in pos for n in neg if p[0] > n[0])
        ties = sum(1 for p in pos for n in neg if p[0] == n[0])
        total = len(pos) * len(neg)

        return (concordant + 0.5 * ties) / total

    def _compute_correlation(self, x: List[float], y: List[float]) -> float:
        """Pearson correlation coefficient."""
        n = len(x)
        if n < 2:
            return 0.0

        mean_x = sum(x) / n
        mean_y = sum(y) / n

        cov = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y)) / n
        std_x = math.sqrt(sum((xi - mean_x) ** 2 for xi in x) / n)
        std_y = math.sqrt(sum((yi - mean_y) ** 2 for yi in y) / n)

        if std_x == 0 or std_y == 0:
            return 0.0
        return cov / (std_x * std_y)

    def _compute_calibration(self, results: List[Dict]) -> List[Dict]:
        """
        Compute calibration by HPI decile.
        For each decile bucket: mean HPI vs actual pressure rate.
        """
        # Sort by HPI
        sorted_results = sorted(results, key=lambda r: r["predicted_hpi"])
        n = len(sorted_results)
        bucket_size = max(1, n // 10)

        calibration = []
        for i in range(0, n, bucket_size):
            bucket = sorted_results[i:i + bucket_size]
            if not bucket:
                continue

            avg_hpi = sum(r["predicted_hpi"] for r in bucket) / len(bucket)
            pressure_rate = sum(r["actual_pressure_indicator"] for r in bucket) / len(bucket)

            calibration.append({
                "hpi_mean": round(avg_hpi, 2),
                "pressure_rate": round(pressure_rate, 4),
                "n": len(bucket),
            })

        return calibration

    def _compute_stability_by_year(self, results: List[Dict]) -> Dict:
        """Compute AUC separately for each year (tests temporal stability)."""
        by_year = {}
        for r in results:
            year = r.get("lockup_expiry", "")[:4]
            if year:
                by_year.setdefault(year, []).append(r)

        stability = {}
        for year, year_results in sorted(by_year.items()):
            auc = self._compute_auc(
                [r["predicted_hpi"] for r in year_results],
                [r["actual_pressure_indicator"] for r in year_results],
            )
            n_pos = sum(1 for r in year_results if r["actual_pressure_indicator"] == 1)
            stability[year] = {
                "n": len(year_results),
                "n_positive": n_pos,
                "auc": round(auc, 4),
            }

        return stability

    def _save_backtest_report(self, report: Dict) -> Path:
        """Save backtest report to disk."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.backtest_dir / f"backtest_{timestamp}.json"
        with open(path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        logger.info(f"[Backtest] Report saved: {path}")
        return path

    # ── Single IPO Backtest ──────────────────────────────────────────────────

    def run_ipo_trace(self, ipo_id: str) -> Dict:
        """
        Run detailed trace for a single IPO:
        - HPI evolution over time
        - Fragility evolution
        - Lockup expiry events
        - Actual market behavior
        """
        ipo = self.session.query(IPO).filter_by(id=ipo_id).first()
        if not ipo or not ipo.ipo_date:
            return {"error": f"IPO {ipo_id} not found or missing ipo_date"}

        lockups = (
            self.session.query(LockupEvent)
            .filter(
                LockupEvent.ipo_id == ipo_id,
                LockupEvent.holder_category != "underwriter",
            )
            .order_by(LockupEvent.expiry_date)
            .all()
        )

        timeline = []
        current_date = ipo.ipo_date
        end_date = current_date + timedelta(days=365)

        # Sample HPI at weekly intervals
        while current_date <= end_date:
            try:
                hpi = self.metrics_engine.compute_hpi(ipo_id, current_date)
                frag = self.metrics_engine.compute_fragility(ipo_id, current_date)

                # Check for lockup event on this date
                lockup_event = next(
                    (l for l in lockups if abs((l.expiry_date - current_date).days) <= 3),
                    None,
                )

                timeline.append({
                    "date": str(current_date),
                    "hpi_score": hpi.get("hpi_score", 0),
                    "fragility_score": frag.get("fragility_score", 0),
                    "lockup_event": lockup_event is not None,
                    "lockup_expiry_date": str(lockup_event.expiry_date) if lockup_event else None,
                })
            except Exception as e:
                pass

            current_date += timedelta(days=7)

        return {
            "ipo_id": ipo_id,
            "ticker": ipo.ticker,
            "company": ipo.company_name,
            "ipo_date": str(ipo.ipo_date),
            "timeline": timeline,
            "lockup_events": [
                {
                    "expiry_date": str(l.expiry_date),
                    "days_after_ipo": l.days_after_ipo,
                    "pct_float": l.pct_float_unlocking,
                }
                for l in lockups
            ],
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    engine = BacktestingEngine(use_sqlite=True)
    print("Backtesting Engine initialized.")
    print("Running backtest from 2019-01-01...")
    report = engine.run_full_backtest("2019-01-01")

    summary = report.get("summary", {})
    print(f"\nBacktest Summary:")
    print(f"  Events: {summary.get('n_lockup_events', 0)}")
    print(f"  HPI ROC-AUC: {summary.get('hpi_roc_auc', 'N/A')}")
    print(f"  Accuracy @ 50: {summary.get('hpi_accuracy_at_50', 'N/A')}")
    print(f"  Return Correlation: {summary.get('hpi_return_correlation', 'N/A')}")
