"""
Holder Exit Prediction Model — Training Pipeline
==================================================

Trains XGBoost / LightGBM / Logistic Regression models to predict
the probability that an institutional holder will exit an IPO position
within 30 / 90 / 180 days of a given observation date.

Training data:
  - Historical 13F ownership records (real observations)
  - Lock-up expiry events
  - Market data features
  - Macro regime features

Ground truth labels:
  - holder reduced position by >25% in subsequent quarters → exit = 1
  - holder maintained or increased → exit = 0

Model outputs:
  - exit_prob_30d
  - exit_prob_90d
  - exit_prob_180d

Temporal split:
  - Train: 2010–2021
  - Val: 2022
  - Test: 2023+
"""

import os
import json
import pickle
import logging
import math
from pathlib import Path
from datetime import date, datetime
from typing import Optional, Dict, List, Tuple

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config.settings import (
    MODELS_DIR, FEATURES_DIR, DATA_DIR, TRAIN_CUTOFF, VAL_CUTOFF, TEST_START,
    RANDOM_SEED, EXIT_HORIZONS
)
from config.database import get_engine, get_session, init_db, OwnershipRecord, IPO, Holder

logger = logging.getLogger(__name__)


# ── Leakage Guard ─────────────────────────────────────────────────────────────
#
# These columns are derived from — or ARE — the target variable.
# They must NEVER appear in the feature matrix, regardless of how
# the dataset was assembled.
#
# Rule of thumb: if a column was computed AFTER the label was defined,
# or encodes the same information as the label, it belongs here.
#
LEAKAGE_COLS = [
    # Direct targets
    "exit_flag_synthetic",
    "exit_intensity",
    # Future return family — these ARE the causal path to exit_flag
    "future_return_30d",
    "future_return_90d",
    "future_return_180d",
    # Aggregated pressure outputs (derived from p_exit → total_pressure → label)
    "total_pressure",
    "avg_exit_probability",
    "exit_label_30d",
    "exit_label_90d",
    "exit_label_180d",
    # Original dataset targets (may coincide with or predict exit_flag)
    "target_return_90d",
    "target_exit_signal",
    # Per-type pressure decompositions (derived from same p_exit signal)
    "pressure_hedge_fund",
    "pressure_mutual_fund",
    "pressure_long_only",
    "pressure_insider",
    "pressure_vc_pe",
]


def assert_no_leakage(feat_cols: List[str], context: str = "") -> None:
    """
    Hard assertion: raise immediately if any leakage column made it into
    the feature list.  Call this right before fitting any model.
    """
    found = [c for c in LEAKAGE_COLS if c in feat_cols]
    if found:
        raise ValueError(
            f"[LEAKAGE] Leaked columns detected{' (' + context + ')' if context else ''}: "
            f"{found}\n"
            f"Remove them from the feature matrix before training."
        )


def safe_feature_cols(df, label_col: str, extra_drop: List[str] = None) -> List[str]:
    """
    Return a clean list of numeric feature column names:
      - drops label column
      - drops all LEAKAGE_COLS
      - drops any additional admin columns passed in extra_drop
      - keeps only numeric dtypes
    Always call this instead of building feat_cols by hand.
    """
    import pandas as pd

    admin = {"ipo_id", "holder_id", "as_of_date", "quarter", label_col}
    if extra_drop:
        admin.update(extra_drop)

    blocked = set(LEAKAGE_COLS) | admin

    feat_cols = [
        c for c in df.columns
        if c not in blocked
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    # Hard check — belt-and-suspenders
    assert_no_leakage(feat_cols, context=f"label={label_col}")
    return feat_cols


# ── Label Generation ──────────────────────────────────────────────────────────

class LabelGenerator:
    """
    Generates exit labels from ownership history.

    Label logic:
      For each (ipo_id, holder_id, date) observation:
        Look forward N days to next available 13F filing
        If shares decreased > 25% → exit_label = 1
        If position closed       → exit_label = 1
        Else                     → exit_label = 0
    """

    REDUCTION_THRESHOLD = 0.25

    def __init__(self, use_sqlite: bool = True):
        engine = get_engine(use_sqlite)
        self.session = get_session(engine)

    def generate_labels(self, horizon_days: int) -> List[Dict]:
        records = (
            self.session.query(OwnershipRecord)
            .order_by(
                OwnershipRecord.ipo_id,
                OwnershipRecord.holder_id,
                OwnershipRecord.report_date,
            )
            .all()
        )

        labeled = []

        from itertools import groupby
        from operator import attrgetter

        key_fn = lambda r: (r.ipo_id, r.holder_id)
        for key, group in groupby(records, key=key_fn):
            sorted_records = sorted(group, key=attrgetter("report_date"))
            ipo_id, holder_id = key

            for i, rec in enumerate(sorted_records):
                if rec.report_date is None:
                    continue

                rec_date = (
                    rec.report_date if isinstance(rec.report_date, date)
                    else datetime.strptime(str(rec.report_date)[:10], "%Y-%m-%d").date()
                )

                future_label  = None
                future_shares = None

                for future_rec in sorted_records[i+1:]:
                    if future_rec.report_date is None:
                        continue

                    fut_date = (
                        future_rec.report_date if isinstance(future_rec.report_date, date)
                        else datetime.strptime(str(future_rec.report_date)[:10], "%Y-%m-%d").date()
                    )

                    delta_days = (fut_date - rec_date).days
                    if delta_days <= horizon_days:
                        future_shares   = int(future_rec.shares_held or 0)
                        current_shares  = int(rec.shares_held or 0)

                        if future_rec.is_closed_position:
                            future_label = 1
                        elif current_shares > 0:
                            reduction    = (current_shares - future_shares) / current_shares
                            future_label = 1 if reduction >= self.REDUCTION_THRESHOLD else 0
                        else:
                            future_label = 0
                        break

                if future_label is not None:
                    labeled.append({
                        "ipo_id":       ipo_id,
                        "holder_id":    holder_id,
                        "as_of_date":   str(rec_date),
                        f"exit_label_{horizon_days}d": future_label,
                        "current_shares": int(rec.shares_held or 0),
                        "future_shares":  future_shares,
                        "quarter":        rec.quarter,
                    })

        logger.info(
            f"[Labels] Generated {len(labeled)} labeled samples "
            f"for {horizon_days}d horizon"
        )
        return labeled


# ── Dataset Builder ────────────────────────────────────────────────────────────

class DatasetBuilder:
    """
    Merges feature store with labels to create ML-ready datasets.
    All paths through this class use safe_feature_cols() so leakage
    columns are structurally impossible to reach model training.
    """

    def __init__(self, use_sqlite: bool = True):
        self.use_sqlite  = use_sqlite
        engine           = get_engine(use_sqlite)
        self.session     = get_session(engine)

    # ── Public API ─────────────────────────────────────────────────────────────

    def build_dataset(self, horizon_days: int = 90) -> Tuple:
        """
        Build train/val/test split.
        Returns: (X_train, y_train, X_val, y_val, X_test, y_test, feature_names)
        """
        feature_path      = FEATURES_DIR / "feature_store.parquet"
        feature_path_json = FEATURES_DIR / "feature_store.json"
        csv_only_path     = DATA_DIR      / "Velmora_Synthetic_Dataset.csv"

        use_csv_data = os.getenv("VELMORA_USE_CSV_DATA", "0") == "1"

        if use_csv_data:
            features_df = self._load_csv_only(csv_only_path)
            if features_df is None or features_df.empty:
                logger.error(
                    "[Dataset] VELMORA_USE_CSV_DATA=1 but "
                    f"{csv_only_path} is missing or empty."
                )
                return None, None, None, None, None, None, []
        elif feature_path.exists():
            try:
                import pandas as pd
                features_df = pd.read_parquet(feature_path)
            except ImportError:
                features_df = self._load_json_as_df(feature_path_json)
        elif feature_path_json.exists():
            features_df = self._load_json_as_df(feature_path_json)
        else:
            features_df = self._load_csv_only(csv_only_path)
            if features_df is None or features_df.empty:
                logger.error(
                    "[Dataset] No feature store found. Expected parquet/json in "
                    f"{FEATURES_DIR} or CSV at {csv_only_path}."
                )
                return None, None, None, None, None, None, []

        features_df = self._normalize_csv_schema(features_df)

        csv_label_col = self._infer_csv_label_column(features_df, horizon_days)
        if csv_label_col:
            logger.info(
                f"[Dataset] Using CSV label column '{csv_label_col}' "
                f"for horizon={horizon_days}d"
            )
            return self._build_from_labeled_features_df(
                features_df=features_df,
                label_col=csv_label_col,
                horizon_days=horizon_days,
            )

        label_gen = LabelGenerator(self.use_sqlite)
        labels    = label_gen.generate_labels(horizon_days)

        if not labels:
            logger.warning("[Dataset] No labeled samples. Building synthetic from features.")
            return self._build_from_features_only(features_df, horizon_days)

        try:
            import pandas as pd

            labels_df = pd.DataFrame(labels)
            label_col = f"exit_label_{horizon_days}d"

            if label_col not in labels_df.columns:
                return None, None, None, None, None, None, []

            merged = features_df.merge(
                labels_df[["ipo_id", "holder_id", "as_of_date", label_col]],
                on=["ipo_id", "holder_id", "as_of_date"],
                how="inner",
            )

            if merged.empty:
                logger.warning(
                    "[Dataset] Merge produced no rows. "
                    "Check feature/label alignment."
                )
                return self._build_from_features_only(features_df, horizon_days)

            merged["as_of_date"] = pd.to_datetime(merged["as_of_date"])
            train = merged[merged["as_of_date"] <= TRAIN_CUTOFF]
            val   = merged[(merged["as_of_date"] > TRAIN_CUTOFF) & (merged["as_of_date"] <= VAL_CUTOFF)]
            test  = merged[merged["as_of_date"] > VAL_CUTOFF]

            # ── Leakage-safe feature selection ───────────────────────────────
            feat_cols = safe_feature_cols(merged, label_col)

            for df_split in (train, val, test):
                df_split[feat_cols] = df_split[feat_cols].fillna(0)

            X_train = train[feat_cols].values if not train.empty else None
            y_train = train[label_col].values if not train.empty else None
            X_val   = val[feat_cols].values   if not val.empty   else None
            y_val   = val[label_col].values   if not val.empty   else None
            X_test  = test[feat_cols].values  if not test.empty  else None
            y_test  = test[label_col].values  if not test.empty  else None

            logger.info(
                f"[Dataset] horizon={horizon_days}d | "
                f"train={len(train)}, val={len(val)}, test={len(test)} | "
                f"features={len(feat_cols)}"
            )
            return X_train, y_train, X_val, y_val, X_test, y_test, feat_cols

        except ImportError:
            logger.error("pandas not available. Install: pip install pandas")
            return None, None, None, None, None, None, []

    # ── Private helpers ────────────────────────────────────────────────────────

    def _build_from_labeled_features_df(
        self,
        features_df,
        label_col: str,
        horizon_days: int,
    ) -> Tuple:
        """
        Build train/val/test directly from a feature dataframe that already
        contains labels (e.g. Velmora_Synthetic_Dataset.csv).

        Leakage columns are stripped via safe_feature_cols() before any
        data reaches the model.
        """
        try:
            import pandas as pd

            df             = features_df.copy()
            df[label_col]  = df[label_col].fillna(0).astype(int)

            if "as_of_date" not in df.columns:
                if "ipo_date" in df.columns:
                    df["as_of_date"] = df["ipo_date"]
                else:
                    # No date available → deterministic 70/15/15 row-order split
                    n  = len(df)
                    t1 = int(n * 0.70)
                    t2 = int(n * 0.85)

                    feat_cols = safe_feature_cols(df, label_col)

                    X = df[feat_cols].fillna(0).values
                    y = df[label_col].values

                    logger.info(
                        f"[Dataset] No date column — deterministic 70/15/15 split | "
                        f"horizon={horizon_days}d | features={len(feat_cols)}"
                    )
                    return (
                        X[:t1], y[:t1],
                        X[t1:t2], y[t1:t2],
                        X[t2:], y[t2:],
                        feat_cols,
                    )

            df["as_of_date"] = pd.to_datetime(df["as_of_date"], errors="coerce")
            df = df[df["as_of_date"].notna()].copy()

            train = df[df["as_of_date"] <= TRAIN_CUTOFF]
            val   = df[(df["as_of_date"] > TRAIN_CUTOFF) & (df["as_of_date"] <= VAL_CUTOFF)]
            test  = df[df["as_of_date"] > VAL_CUTOFF]

            # ── Leakage-safe feature selection ───────────────────────────────
            feat_cols = safe_feature_cols(df, label_col)

            for split_df in (train, val, test):
                split_df.loc[:, feat_cols] = split_df[feat_cols].fillna(0)

            X_train = train[feat_cols].values if not train.empty else None
            y_train = train[label_col].values if not train.empty else None
            X_val   = val[feat_cols].values   if not val.empty   else None
            y_val   = val[label_col].values   if not val.empty   else None
            X_test  = test[feat_cols].values  if not test.empty  else None
            y_test  = test[label_col].values  if not test.empty  else None

            logger.info(
                f"[Dataset] CSV-labeled split | horizon={horizon_days}d | "
                f"train={len(train)}, val={len(val)}, test={len(test)} | "
                f"features={len(feat_cols)}"
            )
            return X_train, y_train, X_val, y_val, X_test, y_test, feat_cols

        except ImportError:
            return None, None, None, None, None, None, []

    def _build_from_features_only(self, features_df, horizon_days: int) -> Tuple:
        """
        Bootstrap path: no labels available — generate soft prior-based labels.
        """
        try:
            import pandas as pd
            import numpy as np
            from config.settings import HPI_WEIGHTS

            logger.info(
                "[Dataset] Using prior-based soft labels "
                "(no historical labels available)"
            )

            type_exit_probs  = HPI_WEIGHTS
            holder_type_cols = [c for c in features_df.columns if c.startswith("holder_type_")]

            if holder_type_cols:
                exit_prob = features_df[holder_type_cols].apply(
                    lambda row: sum(
                        row[col] * type_exit_probs.get(col.replace("holder_type_", ""), 0.45)
                        for col in holder_type_cols
                    ),
                    axis=1,
                )
            else:
                exit_prob = pd.Series([0.45] * len(features_df))

            if "lockup_timing_factor" in features_df.columns:
                exit_prob = exit_prob * features_df["lockup_timing_factor"]

            np.random.seed(RANDOM_SEED)
            labels    = (exit_prob > np.random.uniform(0, 1, len(exit_prob))).astype(int)
            label_col = f"exit_label_{horizon_days}d"

            # Attach labels temporarily so safe_feature_cols can exclude them
            features_df = features_df.copy()
            features_df[label_col] = labels.values

            feat_cols = safe_feature_cols(features_df, label_col)

            X = features_df[feat_cols].fillna(0).values
            y = labels.values

            n  = len(X)
            t1 = int(n * 0.70)
            t2 = int(n * 0.85)

            return (
                X[:t1], y[:t1],
                X[t1:t2], y[t1:t2],
                X[t2:], y[t2:],
                feat_cols,
            )

        except ImportError:
            return None, None, None, None, None, None, []

    def _load_json_as_df(self, path: Path):
        try:
            import pandas as pd
            with open(path) as f:
                data = json.load(f)
            return pd.DataFrame(data)
        except Exception:
            return None

    def _load_csv_only(self, path: Path):
        try:
            import pandas as pd
            if path.exists():
                logger.info(f"[Dataset] Loading CSV feature source: {path}")
                return pd.read_csv(path, low_memory=False)
            return None
        except Exception as exc:
            logger.error(f"[Dataset] Failed to load CSV source {path}: {exc}")
            return None

    def _normalize_csv_schema(self, features_df):
        try:
            df = features_df.copy()
            if "ipo_id" not in df.columns and "cik" in df.columns:
                df["ipo_id"] = df["cik"].astype(str)
            if "holder_id" not in df.columns:
                df["holder_id"] = "csv_holder_aggregate"
            if "as_of_date" not in df.columns and "ipo_date" in df.columns:
                df["as_of_date"] = df["ipo_date"]
            return df
        except Exception:
            return features_df

    def _infer_csv_label_column(self, features_df, horizon_days: int) -> Optional[str]:
        """
        Pick best available label column from prepared CSV.
        Note: target_return_90d and target_exit_signal are in LEAKAGE_COLS
        and will be stripped from features — but they can still serve as
        the label column itself.  We only block them from being features.
        Priority:
          1) explicit horizon labels
          2) synthetic classification target
        """
        candidates = [
            f"exit_label_{horizon_days}d",
            "exit_flag_synthetic",
            # target_exit_signal intentionally excluded here:
            # it's an original dataset column whose derivation is unknown
            # and may itself be a leaky proxy.
        ]
        for c in candidates:
            if c in features_df.columns:
                return c
        return None


# ── Model Training ─────────────────────────────────────────────────────────────

class ExitModelTrainer:
    """
    Trains and evaluates holder exit prediction models.
    Supports XGBoost, LightGBM, and Logistic Regression.
    """

    def __init__(self, use_sqlite: bool = True):
        self.use_sqlite   = use_sqlite
        self.models       = {}
        self.feature_names = {}
        self.metrics      = {}

    def train_all_horizons(self):
        for horizon in EXIT_HORIZONS:
            logger.info(f"\n{'='*50}")
            logger.info(f"Training exit model: horizon={horizon}d")
            logger.info(f"{'='*50}")
            self.train_horizon(horizon)

    def train_horizon(self, horizon_days: int):
        builder = DatasetBuilder(self.use_sqlite)
        X_train, y_train, X_val, y_val, X_test, y_test, feat_names = \
            builder.build_dataset(horizon_days)

        if X_train is None or len(X_train) == 0:
            logger.error(f"[Train] No training data for {horizon_days}d horizon")
            return

        # ── Final leakage gate before any model sees data ─────────────────────
        assert_no_leakage(feat_names, context=f"horizon={horizon_days}d pre-fit")

        self.feature_names[horizon_days] = feat_names

        models = {}

        lr_model = self._train_logistic(X_train, y_train)
        if lr_model:
            models["logistic_regression"] = lr_model

        xgb_model = self._train_xgboost(X_train, y_train)
        if xgb_model:
            models["xgboost"] = xgb_model

        lgb_model = self._train_lightgbm(X_train, y_train)
        if lgb_model:
            models["lightgbm"] = lgb_model

        self.models[horizon_days] = models

        if X_val is not None and len(X_val) > 0:
            self._evaluate(models, X_val, y_val, horizon_days, "validation")
        if X_test is not None and len(X_test) > 0:
            self._evaluate(models, X_test, y_test, horizon_days, "test")

        self._save_models(models, feat_names, horizon_days)

    def _train_logistic(self, X, y):
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler
            from sklearn.pipeline import Pipeline

            pipeline = Pipeline([
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(
                    max_iter=500,
                    random_state=RANDOM_SEED,
                    class_weight="balanced",
                    C=0.1,
                )),
            ])
            pipeline.fit(X, y)
            logger.info("[Train] Logistic Regression trained")
            return pipeline
        except ImportError:
            logger.warning("[Train] sklearn not available")
            return None

    def _train_xgboost(self, X, y):
        try:
            import xgboost as xgb
            model = xgb.XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=10,
                scale_pos_weight=sum(y == 0) / max(sum(y == 1), 1),
                eval_metric="logloss",
                random_state=RANDOM_SEED,
                n_jobs=-1,
            )
            model.fit(X, y, eval_set=[(X, y)], verbose=False)
            logger.info("[Train] XGBoost trained")
            return model
        except ImportError:
            logger.warning("[Train] xgboost not installed. Run: pip install xgboost")
            return None

    def _train_lightgbm(self, X, y):
        try:
            import lightgbm as lgb
            model = lgb.LGBMClassifier(
                n_estimators=400,
                max_depth=8,
                learning_rate=0.03,
                num_leaves=63,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_samples=20,
                is_unbalance=True,
                random_state=RANDOM_SEED,
                n_jobs=-1,
                verbose=-1,
            )
            model.fit(X, y)
            logger.info("[Train] LightGBM trained")
            return model
        except ImportError:
            logger.warning("[Train] lightgbm not installed. Run: pip install lightgbm")
            return None

    def _evaluate(self, models: Dict, X, y, horizon: int, split_name: str):
        logger.info(f"\n[Eval] {split_name} | horizon={horizon}d")

        for model_name, model in models.items():
            try:
                y_pred_proba = model.predict_proba(X)[:, 1]
                y_pred       = (y_pred_proba >= 0.5).astype(int)
                metrics      = self._compute_metrics(y, y_pred, y_pred_proba)
                key          = f"{model_name}_{horizon}d_{split_name}"
                self.metrics[key] = metrics

                logger.info(
                    f"  {model_name:20s}: "
                    f"ROC-AUC={metrics['roc_auc']:.4f} | "
                    f"LogLoss={metrics['log_loss']:.4f} | "
                    f"Accuracy={metrics['accuracy']:.4f} | "
                    f"Precision={metrics['precision']:.4f} | "
                    f"Recall={metrics['recall']:.4f}"
                )
            except Exception as e:
                logger.error(f"  [Eval] {model_name} failed: {e}")

    def _compute_metrics(self, y_true, y_pred, y_proba) -> Dict:
        try:
            from sklearn.metrics import (
                roc_auc_score, log_loss, accuracy_score,
                precision_score, recall_score, f1_score,
            )
            eps             = 1e-7
            y_proba_clipped = [max(eps, min(1 - eps, float(p))) for p in y_proba]

            return {
                "roc_auc":       float(roc_auc_score(y_true, y_proba)) if len(set(y_true)) > 1 else 0.5,
                "log_loss":      float(log_loss(y_true, y_proba_clipped)),
                "accuracy":      float(accuracy_score(y_true, y_pred)),
                "precision":     float(precision_score(y_true, y_pred, zero_division=0)),
                "recall":        float(recall_score(y_true, y_pred, zero_division=0)),
                "f1":            float(f1_score(y_true, y_pred, zero_division=0)),
                "n_samples":     len(y_true),
                "n_positive":    int(sum(y_true)),
                "positive_rate": float(sum(y_true)) / max(len(y_true), 1),
            }
        except ImportError:
            tp       = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)
            tn       = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 0)
            accuracy = (tp + tn) / max(len(y_true), 1)
            return {"accuracy": accuracy, "n_samples": len(y_true)}

    def _save_models(self, models: Dict, feat_names: List[str], horizon: int):
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

        for model_name, model in models.items():
            model_path = MODELS_DIR / f"exit_model_{horizon}d_{model_name}.pkl"
            with open(model_path, "wb") as f:
                pickle.dump(model, f)
            logger.info(f"[Save] Model saved: {model_path}")

        feat_path = MODELS_DIR / f"feature_names_{horizon}d.json"
        with open(feat_path, "w") as f:
            json.dump(feat_names, f)

        metrics_path = MODELS_DIR / f"metrics_{horizon}d.json"
        with open(metrics_path, "w") as f:
            json.dump(self.metrics, f, indent=2)

    def predict(self, X, horizon_days: int, model_name: str = "xgboost"):
        model = self.models.get(horizon_days, {}).get(model_name)
        if model is None:
            model_path = MODELS_DIR / f"exit_model_{horizon_days}d_{model_name}.pkl"
            if model_path.exists():
                with open(model_path, "rb") as f:
                    model = pickle.load(f)
            else:
                raise ValueError(f"No model found for {horizon_days}d / {model_name}")
        return model.predict_proba(X)[:, 1]

    def get_feature_importance(self, horizon_days: int, model_name: str = "xgboost") -> List[Dict]:
        model      = self.models.get(horizon_days, {}).get(model_name)
        feat_names = self.feature_names.get(horizon_days, [])

        if model is None or not feat_names:
            return []

        try:
            if hasattr(model, "feature_importances_"):
                importances = model.feature_importances_
            elif hasattr(model, "named_steps") and hasattr(
                model.named_steps.get("lr"), "coef_"
            ):
                importances = abs(model.named_steps["lr"].coef_[0])
            else:
                return []

            return sorted(
                [{"feature": n, "importance": float(v)}
                 for n, v in zip(feat_names, importances)],
                key=lambda x: x["importance"],
                reverse=True,
            )
        except Exception as e:
            logger.error(f"[Importance] Error: {e}")
            return []


# ── Unit test ─────────────────────────────────────────────────────────────────

def test_no_leakage_columns(feat_cols: List[str]) -> None:
    """
    Standalone unit test — call after building any feature list.
    Raises AssertionError immediately if a forbidden column is present.
    """
    forbidden = [
        "future_return_30d", "future_return_90d", "future_return_180d",
        "exit_intensity", "exit_flag_synthetic",
        "total_pressure", "avg_exit_probability",
        "target_return_90d", "target_exit_signal",
    ]
    for col in forbidden:
        assert col not in feat_cols, (
            f"[test_no_leakage_columns] Found leaked column: '{col}'\n"
            f"This column encodes the target and must never appear in features."
        )
    print("[test_no_leakage_columns] ✅ Passed — no leakage columns found.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    trainer = ExitModelTrainer(use_sqlite=True)
    trainer.train_all_horizons()

    importance = trainer.get_feature_importance(90, "xgboost")
    if importance:
        print("\nTop 10 Feature Importances (90d model):")
        for item in importance[:10]:
            print(f"  {item['feature']:35s}: {item['importance']:.4f}")