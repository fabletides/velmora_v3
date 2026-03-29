"""
Model Explainability — SHAP Analysis & Network Visualization
=============================================================
Explains ALL Velmora model outputs:
  1. Exit probability model (SHAP TreeExplainer)
  2. HPI decomposition (already built-in per-holder breakdown)
  3. Network influence explanation (PageRank + betweenness contribution)
  4. Contagion risk explanation (edge feature importances)

Outputs:
  • shap_values per feature for any prediction
  • waterfall decomposition: "why is HPI = 72.4?"
  • network influence paths: "Sequoia → Tiger Global → cascade"
  • feature importance rankings
"""

import logging
import json
import pickle
import numpy as np
from typing import Dict, List, Optional, Any
from pathlib import Path
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from config.settings import MODELS_DIR, FEATURES_DIR

logger = logging.getLogger(__name__)


class SHAPAnalyzer:
    """
    SHAP-based explainability for Velmora's ML models.
    Supports TreeExplainer (XGBoost/LightGBM) and LinearExplainer (Logistic).
    """

    def __init__(self, use_sqlite: bool = True):
        self.use_sqlite = use_sqlite
        self._models: Dict[str, Any] = {}
        self._feature_names: Dict[str, List[str]] = {}
        self._explainers: Dict[str, Any] = {}
        self._load_models()

    def _load_models(self) -> None:
        """Load trained Phase 1 models."""
        import json as json_mod
        for horizon in [30, 90, 180]:
            for algo in ["xgboost", "lightgbm", "logistic_regression"]:
                key = f"{algo}_{horizon}d"
                model_path = MODELS_DIR / f"exit_model_{horizon}d_{algo}.pkl"
                feat_path = MODELS_DIR / f"feature_names_{horizon}d.json"

                if model_path.exists():
                    with open(model_path, "rb") as f:
                        self._models[key] = pickle.load(f)
                if feat_path.exists():
                    with open(feat_path) as f:
                        self._feature_names[f"{horizon}d"] = json_mod.load(f)

    def compute_shap_values(
        self,
        feature_vector: np.ndarray,
        horizon_days: int = 90,
        algo: str = "xgboost",
    ) -> Dict:
        """
        Compute SHAP values for a single prediction.
        Returns sorted feature contributions.

        Args:
            feature_vector: (F,) numpy array of feature values
            horizon_days: exit horizon (30, 90, or 180)
            algo: model algorithm to explain

        Returns:
            {
              "prediction": float,
              "base_value": float,
              "shap_contributions": [{"feature": str, "value": float, "shap": float}, ...],
              "top_positive": [...],   # features pushing toward exit
              "top_negative": [...],   # features pushing toward hold
            }
        """
        try:
            import shap
        except ImportError:
            logger.error("shap not installed: pip install shap")
            return {"error": "shap not installed"}

        key = f"{algo}_{horizon_days}d"
        model = self._models.get(key)
        feat_names = self._feature_names.get(f"{horizon_days}d", [])

        if model is None:
            return {"error": f"Model {key} not loaded"}

        X = feature_vector.reshape(1, -1)
        if len(feat_names) != X.shape[1]:
            feat_names = [f"feature_{i}" for i in range(X.shape[1])]

        try:
            # Choose appropriate explainer
            if algo in ("xgboost", "lightgbm"):
                # Get the underlying model from pipeline if needed
                actual_model = model
                if hasattr(model, "named_steps"):
                    for name, step in model.named_steps.items():
                        if hasattr(step, "predict_proba") and name != "scaler":
                            actual_model = step
                            break
                explainer = shap.TreeExplainer(actual_model)
                # Transform if pipeline has scaler
                X_transformed = X
                if hasattr(model, "named_steps") and "scaler" in model.named_steps:
                    X_transformed = model.named_steps["scaler"].transform(X)
                shap_vals = explainer.shap_values(X_transformed)
                # For binary classification, take class 1 SHAP values
                if isinstance(shap_vals, list):
                    shap_vals = shap_vals[1]
                shap_vals = shap_vals[0]  # first (only) sample
                base_val = float(explainer.expected_value[1] if isinstance(explainer.expected_value, list)
                                 else explainer.expected_value)
            else:
                # Logistic regression: use linear explainer
                if hasattr(model, "named_steps"):
                    lr = model.named_steps.get("lr")
                    scaler = model.named_steps.get("scaler")
                    X_transformed = scaler.transform(X) if scaler else X
                    coef = lr.coef_[0] if lr else np.zeros(X.shape[1])
                    shap_vals = coef * X_transformed[0]
                    base_val = float(lr.intercept_[0]) if lr else 0.0
                else:
                    coef = model.coef_[0] if hasattr(model, "coef_") else np.zeros(X.shape[1])
                    shap_vals = coef * X[0]
                    base_val = 0.0

            # Get prediction
            try:
                prediction = float(model.predict_proba(X)[0][1])
            except Exception:
                prediction = float(1 / (1 + np.exp(-float(sum(shap_vals) + base_val))))

            # Build contributions
            contributions = [
                {
                    "feature": feat_names[i] if i < len(feat_names) else f"f{i}",
                    "value": round(float(X[0][i]), 4),
                    "shap": round(float(shap_vals[i]), 6),
                    "abs_shap": round(abs(float(shap_vals[i])), 6),
                }
                for i in range(len(shap_vals))
            ]
            contributions.sort(key=lambda x: x["abs_shap"], reverse=True)

            top_positive = [c for c in contributions if c["shap"] > 0][:5]
            top_negative = [c for c in contributions if c["shap"] < 0][:5]

            return {
                "prediction": round(prediction, 4),
                "base_value": round(base_val, 4),
                "shap_sum": round(float(np.sum(shap_vals)), 4),
                "shap_contributions": contributions[:20],
                "top_positive_drivers": top_positive,
                "top_negative_drivers": top_negative,
                "interpretation": self._interpret_prediction(prediction, top_positive),
            }

        except Exception as e:
            logger.error(f"[SHAP] Error computing SHAP values: {e}")
            return {"error": str(e)}

    def _interpret_prediction(self, prob: float, top_positive: List[Dict]) -> str:
        """Generate natural-language interpretation."""
        level = "HIGH" if prob > 0.7 else "MODERATE" if prob > 0.4 else "LOW"
        top_feat = top_positive[0]["feature"] if top_positive else "unknown features"
        return (
            f"{level} exit probability ({prob:.1%}). "
            f"Primary driver: '{top_feat}' "
            f"(SHAP={top_positive[0]['shap']:+.3f})" if top_positive
            else f"{level} exit probability ({prob:.1%})"
        )

    def explain_hpi(self, hpi_result: Dict) -> Dict:
        """
        Natural-language explanation of HPI score.
        Uses the built-in per-holder breakdown from Phase 1.
        """
        score = hpi_result.get("hpi_score", 0)
        breakdown = hpi_result.get("breakdown", [])
        metadata = hpi_result.get("metadata", {})

        if not breakdown:
            return {"hpi_score": score, "explanation": "No holder data available"}

        # Top contributors
        top3 = breakdown[:3]

        components = []
        for b in top3:
            driver = "lock-up imminent" if b["timing_factor_t"] > 0.8 else \
                     "high exit probability" if b["exit_prob_p"] > 0.70 else \
                     "large stake"
            components.append({
                "holder": b["holder_name"],
                "type": b["holder_type"],
                "contribution": b["hpi_contribution"],
                "key_driver": driver,
                "stake_pct": b["stake_pct_float"],
                "exit_prob": b["exit_prob_p"],
                "timing_factor": b["timing_factor_t"],
            })

        timing = metadata.get("timing_factor", 0)
        days_til = metadata.get("days_until_lockup")
        timing_phrase = (
            "lock-up has expired" if timing == 1.0 else
            f"lock-up expires in {days_til} days" if days_til else
            "no imminent lock-up"
        )

        level_desc = (
            "Critical — extreme selling pressure expected" if score >= 75 else
            "High — significant selling pressure from institutional holders" if score >= 50 else
            "Moderate — watch lock-up timing" if score >= 25 else
            "Low — limited near-term selling pressure"
        )

        return {
            "hpi_score": score,
            "level": level_desc,
            "timing_context": timing_phrase,
            "top_contributors": components,
            "full_explanation": (
                f"HPI={score:.1f}: {level_desc}. "
                f"Context: {timing_phrase}. "
                f"Leading sellers: {', '.join(b['holder'] for b in top3[:2])}."
            ),
        }

    def compute_global_feature_importance(self, horizon: int = 90) -> List[Dict]:
        """Global feature importance across all features for a model."""
        importance_results = []

        for algo in ["xgboost", "lightgbm"]:
            key = f"{algo}_{horizon}d"
            model = self._models.get(key)
            feat_names = self._feature_names.get(f"{horizon}d", [])

            if model is None:
                continue

            try:
                actual_model = model
                if hasattr(model, "named_steps"):
                    for name, step in model.named_steps.items():
                        if hasattr(step, "feature_importances_"):
                            actual_model = step
                            break

                if hasattr(actual_model, "feature_importances_"):
                    importances = actual_model.feature_importances_
                    for i, (feat, imp) in enumerate(zip(feat_names, importances)):
                        importance_results.append({
                            "model": algo,
                            "feature": feat,
                            "importance": round(float(imp), 6),
                        })
            except Exception as e:
                logger.warning(f"[SHAP] Could not get importances for {key}: {e}")

        # Aggregate across models
        from collections import defaultdict
        agg = defaultdict(list)
        for r in importance_results:
            agg[r["feature"]].append(r["importance"])

        aggregated = [
            {"feature": feat, "mean_importance": round(float(np.mean(vals)), 6),
             "std_importance": round(float(np.std(vals)), 6)}
            for feat, vals in agg.items()
        ]
        aggregated.sort(key=lambda x: x["mean_importance"], reverse=True)
        return aggregated[:30]


class NetworkInfluenceExplainer:
    """
    Explains network influence scores and contagion pathways.
    """

    def explain_influence_ranking(self, ranking: List[Dict]) -> Dict:
        """Explain why holders are ranked as they are."""
        if not ranking:
            return {"explanation": "No influence data"}

        top = ranking[:5]
        explanations = []
        for r in top:
            reason_parts = []
            if r.get("n_connections", 0) > 3:
                reason_parts.append(f"highly connected ({r['n_connections']} links)")
            if r.get("pagerank", 0) > 0.1:
                reason_parts.append("high network centrality (PageRank)")
            if r.get("betweenness", 0) > 0.05:
                reason_parts.append("bridges network clusters (betweenness centrality)")
            if r.get("holder_type") in ("vc", "pe"):
                reason_parts.append(f"{r['holder_type'].upper()} with high exit motivation")

            explanations.append({
                "rank": r["influence_rank"],
                "holder": r.get("holder_name", r["holder_id"]),
                "type": r.get("holder_type"),
                "influence_score": r.get("influence_score"),
                "reasons": reason_parts or ["network position and embedding norm"],
            })

        return {
            "top_influencers": explanations,
            "interpretation": (
                f"The most influential holder is {top[0].get('holder_name', 'unknown')} "
                f"(score={top[0].get('influence_score', 0):.1f}/100). "
                f"Selling by this holder would most likely trigger cascade behavior."
            ),
        }

    def explain_contagion_risk(self, crs_result: Dict) -> Dict:
        """Explain contagion risk score."""
        crs = crs_result.get("crs", 0)
        at_risk = crs_result.get("at_risk_holders", [])

        level = "Critical" if crs > 75 else "High" if crs > 50 else \
                "Moderate" if crs > 25 else "Low"

        highest_risk = at_risk[0] if at_risk else None

        return {
            "crs": crs,
            "level": level,
            "n_at_risk": len(at_risk),
            "most_likely_cascade_target": highest_risk["holder_name"] if highest_risk else None,
            "explanation": (
                f"CRS={crs:.1f}: {level} contagion risk. "
                f"Selling by '{crs_result.get('trigger_holder_name', 'this holder')}' "
                f"could cascade to {len(at_risk)} connected holders "
                f"(P={crs_result.get('cascade_probability', 0):.1%})."
                if at_risk else
                f"CRS={crs:.1f}: {level} contagion risk. Limited network connections detected."
            ),
        }
