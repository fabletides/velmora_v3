"""
Network Embeddings Manager
Orchestrates graph construction → GNN training → embedding storage.
Provides fast lookup of holder embeddings for downstream models.
"""

import json
import logging
import pickle
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config.settings import MODELS_DIR
from advanced_ml_engine.gnn_network.graph_builder import InstitutionalGraphBuilder
from advanced_ml_engine.gnn_network.gnn_model import TemporalGraphAttentionNetwork, GNNTrainer

logger = logging.getLogger(__name__)


class NetworkEmbeddingsManager:
    """
    End-to-end: build graph → train GNN → store embeddings → serve lookups.
    """

    EMBED_CACHE = MODELS_DIR / "gnn_embeddings.pkl"
    NODE_IDS_CACHE = MODELS_DIR / "gnn_node_ids.json"

    def __init__(self, use_sqlite: bool = True):
        self.use_sqlite = use_sqlite
        self.builder = InstitutionalGraphBuilder(use_sqlite)
        self.model: Optional[TemporalGraphAttentionNetwork] = None
        self._embeddings: Optional[np.ndarray] = None
        self._node_ids: Optional[List[str]] = None
        self._node_index: Optional[Dict[str, int]] = None

    def build_and_train(
        self,
        n_epochs: int = 50,
        force_rebuild: bool = False,
    ) -> np.ndarray:
        """
        Full pipeline: build graph → extract features → train TGAT → cache.
        """
        if not force_rebuild and self.EMBED_CACHE.exists():
            return self.load_embeddings()

        # Build graph
        G = self.builder.build_graph()
        X, node_ids = self.builder.get_node_feature_matrix()
        A = self.builder.get_adjacency_matrix(weighted=True)

        logger.info(f"[Embeddings] Graph: {len(node_ids)} nodes, feature dim={X.shape[1]}")

        if len(node_ids) < 2:
            logger.warning("[Embeddings] Graph too small — using raw features as embeddings")
            pad = np.zeros((len(node_ids), 64), dtype=np.float32)
            pad[:, :X.shape[1]] = X
            self._store(pad, node_ids)
            return pad

        # Time deltas: days since the holder's first recorded position
        time_deltas = self._compute_time_deltas(node_ids)

        # Train TGAT
        model = TemporalGraphAttentionNetwork(in_features=X.shape[1])
        trainer = GNNTrainer(model)
        embeddings = trainer.train(X, A, time_deltas, n_epochs=n_epochs)

        self.model = model
        self._store(embeddings, node_ids)

        # Save model
        model_path = MODELS_DIR / "gnn_model.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        logger.info(f"[Embeddings] Model saved: {model_path}")

        return embeddings

    def _compute_time_deltas(self, node_ids: List[str]) -> np.ndarray:
        """Get age-of-investor proxy (days since first 13F position)."""
        from config.database import get_session, get_engine, OwnershipRecord
        session = get_session(get_engine(self.use_sqlite))
        deltas = []
        for nid in node_ids:
            first_rec = (
                session.query(OwnershipRecord)
                .filter_by(holder_id=nid)
                .order_by(OwnershipRecord.report_date)
                .first()
            )
            if first_rec and first_rec.report_date:
                from datetime import date
                rd = first_rec.report_date
                if hasattr(rd, 'toordinal'):
                    delta = (date.today() - rd).days
                else:
                    delta = 365
            else:
                delta = 365
            deltas.append(float(delta))
        return np.array(deltas, dtype=np.float32)

    def _store(self, embeddings: np.ndarray, node_ids: List[str]) -> None:
        self._embeddings = embeddings
        self._node_ids = node_ids
        self._node_index = {nid: i for i, nid in enumerate(node_ids)}

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        with open(self.EMBED_CACHE, "wb") as f:
            pickle.dump({"embeddings": embeddings, "node_ids": node_ids}, f)
        with open(self.NODE_IDS_CACHE, "w") as f:
            json.dump(node_ids, f)
        logger.info(f"[Embeddings] Cached {len(node_ids)} embeddings ({embeddings.shape})")

    def load_embeddings(self) -> np.ndarray:
        with open(self.EMBED_CACHE, "rb") as f:
            data = pickle.load(f)
        self._embeddings = data["embeddings"]
        self._node_ids = data["node_ids"]
        self._node_index = {nid: i for i, nid in enumerate(self._node_ids)}
        logger.info(f"[Embeddings] Loaded {len(self._node_ids)} embeddings from cache")
        return self._embeddings

    def get_embedding(self, holder_id: str) -> Optional[np.ndarray]:
        if self._embeddings is None:
            if self.EMBED_CACHE.exists():
                self.load_embeddings()
            else:
                return None
        idx = self._node_index.get(holder_id)
        return self._embeddings[idx] if idx is not None else None

    def get_influence_ranking(self) -> List[Dict]:
        """Rank all holders by network influence score."""
        if self._embeddings is None:
            self.load_embeddings()

        G = self.builder.graph or self.builder.build_graph()
        results = []

        for i, nid in enumerate(self._node_ids):
            node_data = G.nodes.get(nid, {})
            emb = self._embeddings[i]
            influence = float(np.linalg.norm(emb))
            results.append({
                "holder_id": nid,
                "holder_name": node_data.get("name", nid),
                "holder_type": node_data.get("holder_type", "unknown"),
                "embedding_norm": round(influence, 4),
                "pagerank": round(node_data.get("pagerank", 0), 6),
                "betweenness": round(node_data.get("betweenness", 0), 6),
                "n_connections": G.degree(nid) if nid in G else 0,
            })

        results.sort(key=lambda x: x["embedding_norm"], reverse=True)
        for i, r in enumerate(results):
            r["influence_rank"] = i + 1
            r["influence_score"] = round(
                100 * r["embedding_norm"] / max(results[0]["embedding_norm"], 1e-8), 2
            )
        return results
