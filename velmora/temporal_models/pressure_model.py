"""
Velmora — Temporal Pressure Model
===================================
Dual-model architecture for 365-day selling pressure forecasting:

Model 1 — Facebook Prophet (structural decomposition)
  Regressors: lockup_share_unlocking, vix, liquidity_ratio,
              earnings_flag, institutional_concentration
  Components: trend + seasonality + regressors

Model 2 — LightGBM (ML residual learner)
  Features: time_since_ipo, lockup_pct, institutional_concentration,
            HPI, Fragility, sector_momentum, vix, rolling_pressure
  Target: daily normalized selling pressure

Final output = 0.5 * Prophet_forecast + 0.5 * LightGBM_forecast (blend)
Peak detection via scipy.signal.find_peaks with prominence tuning.

Output:
  - pressure_timeline: dict(date → pressure_score 0–100)
  - peak_pressure_dates: sorted list of peak event dates
  - decomposition: trend / lockup_component / market_component
"""

import logging
import json
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.signal import find_peaks
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Tuple

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config.settings import MODELS_DIR, PROCESSED_DIR, HPI_WEIGHTS
from config.database import (
    get_engine, get_session, init_db,
    IPO, Holder, OwnershipRecord, LockupEvent, MarketDataPoint, MacroSnapshot
)
from economic_metrics.economic_metrics import EconomicMetricsEngine

logger = logging.getLogger(__name__)


class TemporalPressureDataset:
    """
    Builds the time-indexed feature dataset from Phase 1 data.
    One row per (ipo_id, date) for all dates from IPO to +365d.
    """

    def __init__(self, use_sqlite: bool = True):
        self.engine = get_engine(use_sqlite)
        init_db(self.engine)
        self.session = get_session(self.engine)
        self.metrics = EconomicMetricsEngine(use_sqlite)

    def build_for_ipo(self, ipo_id: str, step_days: int = 3) -> Optional[pd.DataFrame]:
        """
        Build daily feature table for a single IPO, stepping every `step_days`.
        Returns DataFrame with columns:
          ds, ipo_id, time_since_ipo, lockup_share_unlocking,
          institutional_concentration, hpi, fragility,
          vix, sector_momentum, volume_adv_ratio, days_to_lockup,
          pressure_score (target, if historical)
        """
        ipo = self.session.query(IPO).filter_by(id=ipo_id).first()
        if not ipo or not ipo.ipo_date:
            return None

        start = ipo.ipo_date
        end   = start + timedelta(days=365)
        rows  = []

        # Pre-load lockup events
        lockups = (self.session.query(LockupEvent)
                   .filter_by(ipo_id=ipo_id)
                   .all())

        current = start
        while current <= min(end, date.today()):
            row = self._build_row(ipo, current, lockups)
            rows.append(row)
            current += timedelta(days=step_days)

        if not rows:
            return None

        df = pd.DataFrame(rows)
        df["ds"] = pd.to_datetime(df["ds"])
        df = df.sort_values("ds").reset_index(drop=True)
        return df

    def _build_row(self, ipo: IPO, as_of: date, lockups: List) -> Dict:
        t = (as_of - ipo.ipo_date).days

        # Lock-up share unlocking: sum of pct_float_unlocking for lockups
        # expiring in the next 30 days
        lockup_unlock = sum(
            float(l.pct_float_unlocking or 0)
            for l in lockups
            if l.expiry_date and 0 <= (l.expiry_date - as_of).days <= 30
        )
        days_to_lockup = min(
            ((l.expiry_date - as_of).days for l in lockups
             if l.expiry_date and (l.expiry_date - as_of).days >= 0),
            default=999,
        )

        # Macro
        macro = (self.session.query(MacroSnapshot)
                 .filter(MacroSnapshot.date <= as_of)
                 .order_by(MacroSnapshot.date.desc())
                 .first())
        vix   = float(macro.vix_close or 20.0) if macro else 20.0
        regime = {"bull": -0.3, "neutral": 0.0, "bear": 0.5}.get(
            macro.market_regime or "neutral" if macro else "neutral", 0.0
        )

        # Ownership concentration (latest snapshot)
        recs = (self.session.query(OwnershipRecord)
                .filter(OwnershipRecord.ipo_id == ipo.id,
                        OwnershipRecord.report_date <= as_of)
                .order_by(OwnershipRecord.report_date.desc())
                .limit(20)
                .all())
        stakes = [float(r.pct_float or 0) for r in recs]
        hhi = sum(s**2 for s in stakes) if stakes else 0.5

        # Market
        md = (self.session.query(MarketDataPoint)
              .filter(MarketDataPoint.ipo_id == ipo.id,
                      MarketDataPoint.date <= as_of)
              .order_by(MarketDataPoint.date.desc())
              .limit(20)
              .all())
        vols   = [int(d.volume) for d in md if d.volume]
        adv    = sum(vols) / len(vols) if vols else 1.0
        vol_ratio = (vols[0] / adv) if vols else 1.0

        # HPI and Fragility from Phase 1 economic engine
        try:
            hpi_r  = self.metrics.compute_hpi(ipo.id, as_of)
            frag_r = self.metrics.compute_fragility(ipo.id, as_of)
            hpi    = hpi_r.get("hpi_score", 50.0)
            frag   = frag_r.get("fragility_score", 25.0)
        except Exception:
            hpi, frag = 50.0, 25.0

        # Synthetic pressure target:
        # Near lockup expiry + high HPI + high vix → pressure rises
        timing_pressure = max(0, 1 - days_to_lockup / 180) if days_to_lockup < 180 else 0
        pressure_raw = (
            0.35 * hpi / 100
            + 0.25 * timing_pressure
            + 0.20 * frag / 100
            + 0.10 * min(1, vix / 40)
            + 0.10 * lockup_unlock
        )
        pressure_score = min(100, round(pressure_raw * 100, 2))

        return {
            "ds":                        str(as_of),
            "ipo_id":                    ipo.id,
            "ticker":                    ipo.ticker,
            "time_since_ipo":            t,
            "lockup_share_unlocking":    round(lockup_unlock, 4),
            "days_to_lockup":            days_to_lockup,
            "institutional_concentration": round(hhi, 4),
            "hpi":                       round(hpi, 2),
            "fragility":                 round(frag, 2),
            "vix":                       round(vix, 2),
            "market_regime":             regime,
            "volume_adv_ratio":          round(vol_ratio, 3),
            "pressure_score":            pressure_score,
        }


class ProphetForecaster:
    """
    Facebook Prophet forecaster with custom regressors.
    Handles trend decomposition and lockup event spikes.
    """

    def __init__(self):
        self._model = None
        self._fitted = False

    def fit(self, df: pd.DataFrame) -> None:
        """
        df must contain: ds (datetime), y (pressure_score),
        plus regressor columns.
        """
        from prophet import Prophet

        model = Prophet(
            changepoint_prior_scale=0.05,
            seasonality_mode="additive",
            yearly_seasonality=False,
            weekly_seasonality=False,
            daily_seasonality=False,
            interval_width=0.80,
        )
        # Add regressors
        for reg in ["vix", "lockup_share_unlocking",
                    "institutional_concentration", "market_regime"]:
            if reg in df.columns:
                model.add_regressor(reg, standardize=True)

        train = df[["ds", "y"] +
                   [c for c in ["vix", "lockup_share_unlocking",
                                "institutional_concentration", "market_regime"]
                    if c in df.columns]].copy()
        train["ds"] = pd.to_datetime(train["ds"])

        model.fit(train)
        self._model = model
        self._fitted = True

    def predict(self, future_df: pd.DataFrame) -> pd.DataFrame:
        """
        future_df: df with ds + regressor columns for future dates.
        Returns Prophet forecast df.
        """
        if not self._fitted or self._model is None:
            raise RuntimeError("Prophet model not fitted")
        future_df = future_df.copy()
        future_df["ds"] = pd.to_datetime(future_df["ds"])
        return self._model.predict(future_df)


class LightGBMForecaster:
    """
    LightGBM gradient boosting for temporal selling pressure.
    Uses lag features and rolling statistics.
    """

    FEATURE_COLS = [
        "time_since_ipo", "lockup_share_unlocking", "days_to_lockup",
        "institutional_concentration", "hpi", "fragility",
        "vix", "market_regime", "volume_adv_ratio",
        "pressure_lag1", "pressure_lag3", "pressure_lag7",
        "pressure_roll7_mean", "pressure_roll7_std",
    ]

    def __init__(self):
        self._model = None
        self._fitted = False

    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add lag and rolling features."""
        df = df.copy().sort_values("ds")
        p = df["pressure_score"]
        df["pressure_lag1"]      = p.shift(1)
        df["pressure_lag3"]      = p.shift(3)
        df["pressure_lag7"]      = p.shift(7)
        df["pressure_roll7_mean"] = p.rolling(7, min_periods=1).mean()
        df["pressure_roll7_std"]  = p.rolling(7, min_periods=1).std().fillna(0)
        return df.dropna(subset=["pressure_lag1"]).reset_index(drop=True)

    def fit(self, df: pd.DataFrame) -> Dict:
        """Train LightGBM on prepared feature set."""
        df_feat = self.prepare_features(df)
        feat_cols = [c for c in self.FEATURE_COLS if c in df_feat.columns]

        if len(df_feat) < 10:
            logger.warning("[LightGBM] Insufficient training rows")
            self._fitted = False
            return {"status": "insufficient_data"}

        X = df_feat[feat_cols].fillna(0).values
        y = df_feat["pressure_score"].values

        # Temporal CV: train on first 80%, validate on last 20%
        split = int(len(X) * 0.8)
        X_tr, X_val = X[:split], X[split:]
        y_tr, y_val = y[:split], y[split:]

        model = lgb.LGBMRegressor(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.02,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=5,
            reg_alpha=0.1,
            reg_lambda=0.1,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False),
                       lgb.log_evaluation(-1)],
        )

        val_pred = model.predict(X_val)
        mae  = float(np.mean(np.abs(val_pred - y_val)))
        rmse = float(np.sqrt(np.mean((val_pred - y_val) ** 2)))

        self._model = model
        self._feat_cols = feat_cols
        self._fitted = True

        logger.info(f"[LightGBM] Fitted | MAE={mae:.3f} RMSE={rmse:.3f}")
        return {"status": "fitted", "val_mae": round(mae, 3), "val_rmse": round(rmse, 3)}

    def predict_recursive(self, seed_df: pd.DataFrame, horizon_days: int = 365) -> np.ndarray:
        """
        Recursively generate horizon_days predictions using the last known window.
        Each step: predict next, append to history, slide window.
        """
        if not self._fitted or self._model is None:
            # Fallback: return smooth curve based on heuristics
            return self._heuristic_forecast(seed_df, horizon_days)

        history = self.prepare_features(seed_df).copy()
        preds = []
        feat_cols = getattr(self, "_feat_cols", self.FEATURE_COLS)

        for step in range(horizon_days):
            last_row = history.iloc[-1].copy()

            # Build next-step feature row
            future_row = {}
            for col in feat_cols:
                future_row[col] = float(last_row.get(col, 0))

            # Update time-based features
            future_row["time_since_ipo"] = float(last_row.get("time_since_ipo", 0)) + 1
            future_row["pressure_lag1"]  = float(last_row.get("pressure_score", 50))
            future_row["pressure_lag3"]  = float(history["pressure_score"].iloc[-3]
                                                  if len(history) >= 3 else 50)
            future_row["pressure_lag7"]  = float(history["pressure_score"].iloc[-7]
                                                  if len(history) >= 7 else 50)
            future_row["pressure_roll7_mean"] = float(
                history["pressure_score"].tail(7).mean()
            )
            future_row["pressure_roll7_std"] = float(
                history["pressure_score"].tail(7).std() or 0
            )

            X_pred = np.array([[future_row.get(c, 0) for c in feat_cols]])
            pred   = float(self._model.predict(X_pred)[0])
            pred   = np.clip(pred, 0, 100)
            preds.append(pred)

            # Append to history
            new_row = {**future_row, "pressure_score": pred,
                       "ds": pd.Timestamp.now() + pd.Timedelta(days=step)}
            history = pd.concat([history,
                                  pd.DataFrame([new_row])],
                                 ignore_index=True)
        return np.array(preds)

    def _heuristic_forecast(self, seed_df: pd.DataFrame, horizon: int) -> np.ndarray:
        """Heuristic fallback when model not available."""
        last_pressure = float(seed_df["pressure_score"].iloc[-1]) if len(seed_df) else 50
        t = np.linspace(0, horizon, horizon)
        base = last_pressure * np.exp(-0.002 * t)
        noise = np.random.default_rng(42).normal(0, 3, horizon)
        return np.clip(base + noise, 0, 100)


class TemporalPressureModel:
    """
    Orchestrator: builds dataset → fits Prophet + LightGBM →
    blends forecasts → detects peaks.
    """

    def __init__(self, use_sqlite: bool = True):
        self.use_sqlite = use_sqlite
        self.dataset_builder = TemporalPressureDataset(use_sqlite)
        self.prophet = ProphetForecaster()
        self.lgbm    = LightGBMForecaster()
        self._multi_ipo_df: Optional[pd.DataFrame] = None

    def train(self, ipo_ids: Optional[List[str]] = None) -> Dict:
        """Train both models on historical IPO pressure data."""
        session = get_session(get_engine(self.use_sqlite))
        if not ipo_ids:
            ipo_ids = [ipo.id for ipo in session.query(IPO).all()]

        all_dfs = []
        for ipo_id in ipo_ids:
            df = self.dataset_builder.build_for_ipo(ipo_id, step_days=1)
            if df is not None and len(df) >= 30:
                all_dfs.append(df)

        if not all_dfs:
            return {"status": "no_data"}

        combined = pd.concat(all_dfs, ignore_index=True)
        combined["y"] = combined["pressure_score"]
        self._multi_ipo_df = combined

        # Prophet: train on concatenated (multi-ipo)
        prophet_status = "skipped"
        try:
            self.prophet.fit(combined)
            prophet_status = "fitted"
        except Exception as e:
            logger.warning(f"[Prophet] Fit error: {e}")

        # LightGBM: train on full combined dataset
        lgbm_result = self.lgbm.fit(combined)

        # Save models
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        with open(MODELS_DIR / "temporal_lgbm.pkl", "wb") as f:
            pickle.dump(self.lgbm, f)

        return {
            "n_ipos": len(all_dfs),
            "n_rows": len(combined),
            "prophet_status": prophet_status,
            "lgbm": lgbm_result,
        }

    def forecast(
        self,
        ipo_id: str,
        as_of: Optional[date] = None,
        horizon_days: int = 365,
        prophet_weight: float = 0.45,
        lgbm_weight: float = 0.55,
    ) -> Dict:
        """
        Generate blended 365-day pressure forecast.
        Returns timeline dict + peak dates + decomposition.
        """
        session = get_session(get_engine(self.use_sqlite))
        ipo = session.query(IPO).filter_by(id=ipo_id).first()
        if not ipo or not ipo.ipo_date:
            return {"error": "IPO not found"}

        as_of = as_of or date.today()

        # Build historical seed (last 60 days)
        seed_start = as_of - timedelta(days=60)
        seed_df = self.dataset_builder.build_for_ipo(ipo_id, step_days=1)
        if seed_df is None or len(seed_df) < 10:
            return {"error": "Insufficient historical data"}

        seed_df = seed_df[seed_df["ds"] <= pd.Timestamp(as_of)].tail(90)

        # ── LightGBM forecast ─────────────────────────────────────────────
        lgbm_curve = self.lgbm.predict_recursive(seed_df, horizon_days)

        # ── Prophet forecast ──────────────────────────────────────────────
        future_dates = pd.date_range(
            start=as_of + timedelta(days=1),
            periods=horizon_days, freq="D"
        )
        future_df = self._build_future_regressors(ipo, as_of, future_dates)

        prophet_curve = np.full(horizon_days, 50.0)
        if self.prophet._fitted:
            try:
                prophet_pred = self.prophet.predict(future_df)
                yhat = prophet_pred["yhat"].values[:horizon_days]
                prophet_curve = np.clip(yhat, 0, 100)
            except Exception as e:
                logger.warning(f"[Prophet] Predict error: {e}")

        # ── Blend ─────────────────────────────────────────────────────────
        blended = prophet_weight * prophet_curve + lgbm_weight * lgbm_curve
        blended = np.clip(blended, 0, 100)

        # ── Peak detection via scipy ──────────────────────────────────────
        peaks, peak_props = find_peaks(
            blended,
            height=55,
            prominence=8,
            distance=14,         # minimum 14 days between peaks
            width=3,
        )
        troughs, _ = find_peaks(-blended, distance=14, prominence=5)

        dates = [str((as_of + timedelta(days=i + 1))) for i in range(horizon_days)]

        peak_events = sorted([
            {
                "date":           dates[i] if i < len(dates) else "",
                "day_since_ipo":  (as_of - ipo.ipo_date).days + i + 1,
                "pressure_score": round(float(blended[i]), 2),
                "prominence":     round(float(peak_props.get("prominences", [0]*len(peaks))[k]), 2),
                "peak_type":      "major" if blended[i] >= 70 else "minor",
            }
            for k, i in enumerate(peaks) if i < len(dates)
        ], key=lambda x: x["pressure_score"], reverse=True)

        trough_events = [
            {
                "date":           dates[i],
                "pressure_score": round(float(blended[i]), 2),
                "trough_type":    "buying_opportunity",
            }
            for i in troughs if i < len(dates) and blended[i] < 35
        ]

        # Confidence band (±1 std of residuals over seed period)
        seed_pred = self.lgbm.predict_recursive(seed_df.head(int(len(seed_df)*0.7)),
                                                  int(len(seed_df)*0.3) + 1)
        residual_std = float(np.std(seed_pred - seed_df["pressure_score"].tail(
            min(len(seed_pred), len(seed_df))).values[:len(seed_pred)])) if len(seed_pred) else 8.0

        return {
            "ipo_id":           ipo_id,
            "ticker":           ipo.ticker,
            "as_of_date":       str(as_of),
            "horizon_days":     horizon_days,
            "pressure_timeline": {
                "dates":   dates,
                "scores":  [round(float(v), 2) for v in blended],
                "lower":   [round(max(0.0, float(v) - residual_std * 1.96), 2) for v in blended],
                "upper":   [round(min(100.0, float(v) + residual_std * 1.96), 2) for v in blended],
                "lgbm_component":   [round(float(v), 2) for v in lgbm_curve],
                "prophet_component":[round(float(v), 2) for v in prophet_curve],
            },
            "peak_pressure_dates": peak_events,
            "trough_dates":       trough_events[:5],
            "summary_stats": {
                "mean_pressure":   round(float(blended.mean()), 2),
                "max_pressure":    round(float(blended.max()), 2),
                "n_major_peaks":   sum(1 for p in peak_events if p["peak_type"] == "major"),
                "peak_day":        peak_events[0]["day_since_ipo"] if peak_events else None,
                "residual_std":    round(residual_std, 3),
            },
        }

    def _build_future_regressors(
        self, ipo: IPO, as_of: date, dates: pd.DatetimeIndex
    ) -> pd.DataFrame:
        """Build regressor DataFrame for future Prophet predictions."""
        session = get_session(get_engine(self.use_sqlite))
        lockups = session.query(LockupEvent).filter_by(ipo_id=ipo.id).all()

        rows = []
        for d in dates:
            d_date = d.date()
            lockup_unlock = sum(
                float(l.pct_float_unlocking or 0) for l in lockups
                if l.expiry_date and 0 <= (l.expiry_date - d_date).days <= 30
            )
            rows.append({
                "ds": d,
                "vix": 22.0,       # forward assumption: moderate VIX
                "lockup_share_unlocking": lockup_unlock,
                "institutional_concentration": 0.3,
                "market_regime": 0.0,
            })
        return pd.DataFrame(rows)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    model = TemporalPressureModel()
    result = model.train()
    print("Training result:", result)

    session = get_session(get_engine(True))
    ipo = session.query(IPO).filter(IPO.ticker != "TTEST").first()
    if ipo and ipo.ipo_date:
        as_of = ipo.ipo_date + timedelta(days=90)
        fc = model.forecast(ipo.id, as_of, horizon_days=180)
        tl = fc.get("pressure_timeline", {})
        scores = tl.get("scores", [])
        peaks  = fc.get("peak_pressure_dates", [])
        print(f"\n{ipo.ticker} forecast: {len(scores)} days")
        print(f"Max pressure: {fc['summary_stats']['max_pressure']}")
        print(f"Peaks: {len(peaks)}")
        if peaks:
            print(f"Biggest peak: day {peaks[0]['day_since_ipo']} score={peaks[0]['pressure_score']}")
