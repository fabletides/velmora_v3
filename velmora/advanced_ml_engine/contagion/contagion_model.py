"""
Contagion Model & Cascade Detector
=====================================
Predicts the probability that selling by one institutional holder
triggers additional selling by connected holders.

Two-stage approach:
  Stage 1: Historical co-selling detection (did holder B sell when holder A sold?)
  Stage 2: XGBoost classifier: [embeddings + network features] → cascade_prob

Contagion Risk Score (CRS) = 0–100
  High CRS = high probability that a single exit cascades to others.

Academic grounding:
  - Greenwood et al. (2015) — asset fire sales and institutional contagion
  - Jotikasthira et al. (2012) — asset fire sales and their consequences
  - Shleifer & Vishny (1997) — limits of arbitrage (forced selling contagion)
"""

import logging
import math
import pickle
import numpy as np
from typing import Dict, List, Optional, Tuple
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from config.settings import MODELS_DIR
from config.database import get_engine, get_session, init_db, OwnershipRecord, Holder
from advanced_ml_engine.gnn_network.network_embeddings import NetworkEmbeddingsManager

logger = logging.getLogger(__name__)


class ContagionModel:
    """
    Models institutional selling contagion across the holder network.
    """

    # Threshold for defining a "selling event" (ownership reduction)
    SELL_THRESHOLD = 0.15    # 15% reduction = selling event
    CASCADE_WINDOW_DAYS = 90 # look for cascade within 90 days

    def __init__(self, use_sqlite: bool = True):
        self.engine = get_engine(use_sqlite)
        init_db(self.engine)
        self.session = get_session(self.engine)
        self.embed_manager = NetworkEmbeddingsManager(use_sqlite)
        self._classifier = None

    # ── Stage 1: Detect Historical Co-Selling ─────────────────────────────

    def detect_co_selling_events(self) -> List[Dict]:
        """
        Identify historical pairs where holder B sold within 90 days of holder A
        for the same IPO.  Returns labeled pairs for classifier training.
        """
        records = self.session.query(OwnershipRecord).all()

        # Group by (ipo_id, holder_id) with date-sorted records
        from collections import defaultdict
        holder_ipo_timeline: Dict[Tuple, List] = defaultdict(list)

        for rec in records:
            key = (rec.ipo_id, rec.holder_id)
            holder_ipo_timeline[key].append({
                "date": rec.report_date,
                "shares": int(rec.shares_held or 0),
                "change_pct": float(rec.change_pct or 0),
                "is_closed": bool(rec.is_closed_position),
            })

        for key in holder_ipo_timeline:
            holder_ipo_timeline[key].sort(
                key=lambda x: str(x["date"]) if x["date"] else ""
            )

        # Detect selling events per (ipo, holder)
        selling_events = {}
        for (ipo_id, holder_id), timeline in holder_ipo_timeline.items():
            for rec in timeline:
                if rec["is_closed"] or rec["change_pct"] <= -self.SELL_THRESHOLD:
                    selling_events[(ipo_id, holder_id)] = rec["date"]
                    break

        # Find cascades: for each selling event, did other holders sell within 90d?
        cascade_pairs = []
        ipos = set(k[0] for k in selling_events.keys())

        for ipo_id in ipos:
            sellers = {
                k[1]: v for k, v in selling_events.items() if k[0] == ipo_id
            }
            if len(sellers) < 2:
                continue

            sorted_sellers = sorted(sellers.items(), key=lambda x: str(x[1]))

            for i, (h1, date1) in enumerate(sorted_sellers):
                for h2, date2 in sorted_sellers[i + 1:]:
                    if date1 is None or date2 is None:
                        continue
                    delta = self._date_delta(date1, date2)
                    label = 1 if 0 <= delta <= self.CASCADE_WINDOW_DAYS else 0
                    cascade_pairs.append({
                        "ipo_id": ipo_id,
                        "holder_1": h1,
                        "holder_2": h2,
                        "date_1": str(date1),
                        "date_2": str(date2),
                        "delta_days": delta,
                        "is_cascade": label,
                    })

        logger.info(
            f"[Contagion] Found {len(cascade_pairs)} co-selling pairs "
            f"({sum(p['is_cascade'] for p in cascade_pairs)} cascades)"
        )
        return cascade_pairs

    # ── Stage 2: Cascade Classifier ───────────────────────────────────────

    def build_cascade_features(
        self,
        cascade_pairs: List[Dict],
        embeddings: np.ndarray,
        node_ids: List[str],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build feature matrix for cascade prediction.
        Features = [embedding_h1 || embedding_h2 || network_similarity_features]
        """
        node_index = {nid: i for i, nid in enumerate(node_ids)}
        X_rows, y = [], []

        for pair in cascade_pairs:
            h1, h2 = pair["holder_1"], pair["holder_2"]
            if h1 not in node_index or h2 not in node_index:
                continue

            e1 = embeddings[node_index[h1]]
            e2 = embeddings[node_index[h2]]

            # Pairwise features
            cosine_sim = float(e1 @ e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-8)
            diff = np.abs(e1 - e2)
            product = e1 * e2

            # Network graph features
            G = self.embed_manager.builder.graph
            h1_data = G.nodes.get(h1, {}) if G else {}
            h2_data = G.nodes.get(h2, {}) if G else {}
            edge_data = G.edges.get((h1, h2), {}) if G else {}

            extra_feats = np.array([
                cosine_sim,
                float(np.linalg.norm(e1)),
                float(np.linalg.norm(e2)),
                float(np.linalg.norm(diff)),
                float(edge_data.get("co_invest_freq", 0)),
                float(edge_data.get("co_selling_corr", 0)),
                float(edge_data.get("portfolio_overlap", 0)),
                float(h1_data.get("pagerank", 0)),
                float(h2_data.get("pagerank", 0)),
                float(h1_data.get("exit_speed", 0.45)),
                float(h2_data.get("exit_speed", 0.45)),
                float(abs(pair.get("delta_days", 45)) / 90),
            ], dtype=np.float32)

            row = np.concatenate([e1[:16], e2[:16], diff[:8], product[:8], extra_feats])
            X_rows.append(row)
            y.append(pair["is_cascade"])

        if not X_rows:
            return np.zeros((0, 64)), np.zeros(0)

        return np.stack(X_rows, axis=0), np.array(y, dtype=np.int32)

    def train(self, embeddings: np.ndarray, node_ids: List[str]) -> Dict:
        """Train cascade classifier and return evaluation metrics."""
        cascade_pairs = self.detect_co_selling_events()

        if not cascade_pairs:
            logger.warning("[Contagion] No cascade pairs found — using prior-based model")
            self._classifier = self._build_prior_classifier()
            return {"status": "prior_based", "n_pairs": 0}

        X, y = self.build_cascade_features(cascade_pairs, embeddings, node_ids)

        if len(X) < 4:
            self._classifier = self._build_prior_classifier()
            return {"status": "insufficient_data", "n_pairs": len(cascade_pairs)}

        try:
            import xgboost as xgb
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import roc_auc_score

            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
            clf = xgb.XGBClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                subsample=0.8, random_state=42, eval_metric="logloss",
                scale_pos_weight=max(1, sum(y == 0) / max(sum(y == 1), 1)),
            )
            clf.fit(X_tr, y_tr, verbose=False)
            y_proba = clf.predict_proba(X_te)[:, 1]
            auc = roc_auc_score(y_te, y_proba) if len(set(y_te)) > 1 else 0.5

            self._classifier = clf
            model_path = MODELS_DIR / "cascade_classifier.pkl"
            with open(model_path, "wb") as f:
                pickle.dump(clf, f)

            metrics = {
                "status": "trained",
                "n_pairs": len(cascade_pairs),
                "n_cascade": int(sum(y)),
                "roc_auc": round(auc, 4),
                "feature_dim": X.shape[1],
            }
            logger.info(f"[Contagion] Classifier trained | AUC={auc:.4f}")
            return metrics

        except Exception as e:
            logger.error(f"[Contagion] Training failed: {e}")
            self._classifier = self._build_prior_classifier()
            return {"status": "error", "error": str(e)}

    def _build_prior_classifier(self):
        """Fallback: logistic regression on embedding similarity."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
        return Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(C=0.1, random_state=42))
        ])

    def compute_contagion_risk_score(
        self,
        trigger_holder_id: str,
        ipo_id: str,
        embeddings: np.ndarray,
        node_ids: List[str],
    ) -> Dict:
        """
        Compute Contagion Risk Score (CRS) for a specific holder/IPO.
        CRS = probability that this holder's selling cascades to others × 100.

        Returns:
          {
            "crs": float (0–100),
            "trigger_holder": str,
            "at_risk_holders": List[Dict],
            "cascade_probability": float,
          }
        """
        node_index = {nid: i for i, nid in enumerate(node_ids)}

        if trigger_holder_id not in node_index:
            return {"crs": 0, "error": "holder not in graph"}

        G = self.embed_manager.builder.graph
        e_trigger = embeddings[node_index[trigger_holder_id]]

        # Get neighbors in the graph
        neighbors = list(G.neighbors(trigger_holder_id)) if G and trigger_holder_id in G else []

        at_risk = []
        cascade_probs = []

        for neighbor in neighbors:
            if neighbor not in node_index:
                continue

            e_neighbor = embeddings[node_index[neighbor]]
            edge_data = G.edges.get((trigger_holder_id, neighbor), {})

            # Build feature vector for this pair
            cosine_sim = float(e_trigger @ e_neighbor) / (
                np.linalg.norm(e_trigger) * np.linalg.norm(e_neighbor) + 1e-8
            )
            diff = np.abs(e_trigger - e_neighbor)
            product = e_trigger * e_neighbor

            extra = np.array([
                cosine_sim,
                float(np.linalg.norm(e_trigger)),
                float(np.linalg.norm(e_neighbor)),
                float(np.linalg.norm(diff)),
                float(edge_data.get("co_invest_freq", 0)),
                float(edge_data.get("co_selling_corr", 0)),
                float(edge_data.get("portfolio_overlap", 0)),
                float(G.nodes.get(trigger_holder_id, {}).get("pagerank", 0)),
                float(G.nodes.get(neighbor, {}).get("pagerank", 0)),
                float(G.nodes.get(trigger_holder_id, {}).get("exit_speed", 0.45)),
                float(G.nodes.get(neighbor, {}).get("exit_speed", 0.45)),
                0.5,  # delta_days normalized placeholder
            ], dtype=np.float32)

            feat = np.concatenate([e_trigger[:16], e_neighbor[:16], diff[:8], product[:8], extra])

            # Predict cascade probability
            if self._classifier is not None:
                try:
                    prob = float(self._classifier.predict_proba(feat.reshape(1, -1))[0][1])
                except Exception:
                    # Fallback: use embedding similarity as proxy
                    prob = (cosine_sim + 1) / 2 * float(
                        G.nodes.get(neighbor, {}).get("exit_speed", 0.45)
                    )
            else:
                # Prior: based on co-selling correlation and exit speed
                prob = (
                    0.4 * float(edge_data.get("co_selling_corr", 0) + 1) / 2
                    + 0.4 * float(G.nodes.get(neighbor, {}).get("exit_speed", 0.45))
                    + 0.2 * float(edge_data.get("portfolio_overlap", 0))
                )

            neighbor_data = G.nodes.get(neighbor, {})
            at_risk.append({
                "holder_id": neighbor,
                "holder_name": neighbor_data.get("name", neighbor),
                "holder_type": neighbor_data.get("holder_type", "unknown"),
                "cascade_probability": round(prob, 4),
                "co_invest_freq": round(edge_data.get("co_invest_freq", 0), 3),
                "portfolio_overlap": round(edge_data.get("portfolio_overlap", 0), 3),
            })
            cascade_probs.append(prob)

        # CRS = probability that at least one neighbor cascades
        if cascade_probs:
            p_no_cascade = math.prod(1 - p for p in cascade_probs)
            cascade_probability = 1 - p_no_cascade
        else:
            cascade_probability = 0.0

        crs = min(100, round(cascade_probability * 100, 2))
        at_risk.sort(key=lambda x: x["cascade_probability"], reverse=True)

        return {
            "crs": crs,
            "trigger_holder": trigger_holder_id,
            "trigger_holder_name": G.nodes.get(trigger_holder_id, {}).get("name", trigger_holder_id) if G else trigger_holder_id,
            "cascade_probability": round(cascade_probability, 4),
            "n_at_risk_holders": len(at_risk),
            "at_risk_holders": at_risk[:10],
            "metadata": {
                "ipo_id": ipo_id,
                "n_neighbors_analyzed": len(neighbors),
            },
        }

    def _date_delta(self, d1, d2) -> int:
        """Days between two dates."""
        try:
            from datetime import date, datetime
            if isinstance(d1, str):
                d1 = datetime.strptime(d1[:10], "%Y-%m-%d").date()
            if isinstance(d2, str):
                d2 = datetime.strptime(d2[:10], "%Y-%m-%d").date()
            return (d2 - d1).days
        except Exception:
            return 999


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    mgr = NetworkEmbeddingsManager()
    embeddings = mgr.build_and_train(n_epochs=20)
    node_ids = mgr._node_ids

    model = ContagionModel()
    metrics = model.train(embeddings, node_ids)
    print("Contagion model metrics:", metrics)
