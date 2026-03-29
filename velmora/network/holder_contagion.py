"""
Velmora — Network Layer: Holder Contagion Engine
=================================================
Models selling contagion propagation between institutional holders
using a weighted multi-attribute graph.

Node = institutional holder
Edge weight:
  w = 0.35 * co_investment_score
    + 0.25 * historical_co_selling
    + 0.20 * mandate_similarity
    + 0.10 * board_overlap
    + 0.10 * sector_overlap

Graph metrics computed per node:
  - eigenvector centrality
  - PageRank
  - clustering coefficient
  - k-core decomposition

Contagion model:
  P(sell_i | sell_j) via GradientBoosting on network features

Output:
  - N×N contagion matrix C where C[i,j] = P(i sells | j sells)
  - Contagion Risk Index (CRI) per holder
  - Most systemic holders (contagion hubs)
"""

import logging
import math
import json
import pickle
import hashlib
from collections import defaultdict
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import networkx as nx
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config.settings import MODELS_DIR, PROCESSED_DIR, HPI_WEIGHTS
from config.database import (
    get_engine, get_session, init_db,
    IPO, Holder, OwnershipRecord, LockupEvent
)

logger = logging.getLogger(__name__)

# ── Mandate category mapping by holder type ───────────────────────────────────
MANDATE_SIMILARITY = {
    ("vc", "vc"): 0.85,
    ("pe", "pe"): 0.80,
    ("hedge_fund", "hedge_fund"): 0.65,
    ("mutual_fund", "mutual_fund"): 0.60,
    ("vc", "pe"): 0.55,
    ("vc", "hedge_fund"): 0.35,
    ("pe", "hedge_fund"): 0.40,
    ("hedge_fund", "mutual_fund"): 0.25,
    ("vc", "mutual_fund"): 0.20,
    ("pe", "mutual_fund"): 0.20,
}

SECTOR_AFFINITY = {
    "Technology": {"Technology": 1.0, "Healthcare": 0.3, "Finance": 0.2},
    "Healthcare":  {"Healthcare": 1.0, "Technology": 0.3, "Finance": 0.15},
    "Finance":     {"Finance": 1.0, "Technology": 0.2, "Healthcare": 0.15},
}


class HolderContagionNetwork:
    """
    Production-grade institutional holder contagion network.
    Builds, analyses, and produces contagion predictions.
    """

    # Edge weight formula coefficients
    EDGE_WEIGHTS = dict(
        co_investment=0.35,
        co_selling=0.25,
        mandate_similarity=0.20,
        board_overlap=0.10,
        sector_overlap=0.10,
    )

    def __init__(self, use_sqlite: bool = True):
        self.engine = get_engine(use_sqlite)
        init_db(self.engine)
        self.session = get_session(self.engine)

        self.G: Optional[nx.DiGraph] = None
        self.node_metrics: Dict[str, Dict] = {}
        self.contagion_matrix: Optional[pd.DataFrame] = None
        self._contagion_model = None
        self._scaler = None

    # ══════════════════════════════════════════════════════════════════════════
    # GRAPH CONSTRUCTION
    # ══════════════════════════════════════════════════════════════════════════

    def build_graph(self) -> nx.DiGraph:
        """
        Build the institutional holder graph from Phase 1 ownership data.
        Directed graph: edge (i→j) means i co-invested / co-sold with j.
        """
        logger.info("[Network] Building institutional holder graph…")
        G = nx.DiGraph()

        holders = self.session.query(Holder).all()
        if not holders:
            logger.warning("[Network] No holders in database")
            return G

        # ── Add nodes ──────────────────────────────────────────────────────
        for h in holders:
            positions = (
                self.session.query(OwnershipRecord)
                .filter_by(holder_id=h.id)
                .all()
            )
            ipo_ids = list({r.ipo_id for r in positions})
            sectors = self._get_holder_sectors(ipo_ids)
            avg_stake = (
                float(np.mean([r.pct_float for r in positions if r.pct_float]))
                if positions else 0.0
            )
            G.add_node(
                h.id,
                name=h.name,
                holder_type=h.holder_type or "unknown",
                exit_speed=float(h.exit_speed_score or 0.45),
                avg_holding_days=float(h.avg_holding_days or 360),
                n_ipo_positions=len(ipo_ids),
                avg_stake=avg_stake,
                sectors=sectors,
                is_insider=bool(h.is_insider),
            )

        logger.info(f"[Network] {G.number_of_nodes()} holder nodes added")

        # ── Build co-investment index ──────────────────────────────────────
        co_invest: Dict[Tuple, List[str]] = defaultdict(list)
        all_records = self.session.query(OwnershipRecord).all()
        ipo_holders: Dict[str, List[str]] = defaultdict(list)
        for rec in all_records:
            ipo_holders[rec.ipo_id].append(rec.holder_id)

        for ipo_id, hlist in ipo_holders.items():
            uniq = list(set(hlist))
            for i in range(len(uniq)):
                for j in range(i + 1, len(uniq)):
                    co_invest[(uniq[i], uniq[j])].append(ipo_id)
                    co_invest[(uniq[j], uniq[i])].append(ipo_id)

        # ── Add edges ──────────────────────────────────────────────────────
        max_co_invest = max((len(v) for v in co_invest.values()), default=1)
        edge_count = 0

        for (hi, hj), shared_ipos in co_invest.items():
            if hi not in G or hj not in G:
                continue
            if not shared_ipos:
                continue

            co_invest_score = len(shared_ipos) / max_co_invest
            co_selling_score = self._compute_co_selling_score(hi, hj, shared_ipos)

            ti = G.nodes[hi].get("holder_type", "unknown")
            tj = G.nodes[hj].get("holder_type", "unknown")
            mandate_sim = MANDATE_SIMILARITY.get(
                (ti, tj), MANDATE_SIMILARITY.get((tj, ti), 0.10)
            )

            # Board overlap proxy: insiders from same company
            board_ov = 0.30 if (G.nodes[hi].get("is_insider") and
                                  G.nodes[hj].get("is_insider")) else 0.0

            # Sector overlap: Jaccard over sector sets
            si = set(G.nodes[hi].get("sectors", []))
            sj = set(G.nodes[hj].get("sectors", []))
            sector_ov = len(si & sj) / len(si | sj) if si | sj else 0.0

            weight = (
                self.EDGE_WEIGHTS["co_investment"]      * co_invest_score
                + self.EDGE_WEIGHTS["co_selling"]       * co_selling_score
                + self.EDGE_WEIGHTS["mandate_similarity"] * mandate_sim
                + self.EDGE_WEIGHTS["board_overlap"]    * board_ov
                + self.EDGE_WEIGHTS["sector_overlap"]   * sector_ov
            )

            G.add_edge(hi, hj,
                       weight=weight,
                       co_invest_score=co_invest_score,
                       co_selling_score=co_selling_score,
                       mandate_similarity=mandate_sim,
                       board_overlap=board_ov,
                       sector_overlap=sector_ov,
                       n_shared_ipos=len(shared_ipos))
            edge_count += 1

        logger.info(f"[Network] {edge_count} directed edges added")
        self.G = G
        return G

    # ══════════════════════════════════════════════════════════════════════════
    # GRAPH METRICS
    # ══════════════════════════════════════════════════════════════════════════

    def compute_graph_metrics(self) -> Dict[str, Dict]:
        """
        Compute per-node graph metrics:
          - eigenvector centrality
          - PageRank
          - clustering coefficient
          - k-core number
          - betweenness centrality
        """
        if self.G is None:
            self.build_graph()
        G = self.G
        if G.number_of_nodes() == 0:
            return {}

        logger.info("[Network] Computing graph metrics…")

        # Undirected copy for clustering + k-core
        G_undir = G.to_undirected()

        # PageRank (directed, weight-aware)
        pr = nx.pagerank(G, alpha=0.85, weight="weight", max_iter=200)

        # Eigenvector centrality (undirected for stability)
        try:
            ec = nx.eigenvector_centrality_numpy(G_undir, weight="weight")
        except Exception:
            ec = {n: 0.0 for n in G.nodes()}

        # Clustering coefficient (undirected)
        cc = nx.clustering(G_undir, weight="weight")

        # k-core decomposition (integer, ignore weights)
        try:
            kcore = nx.core_number(G_undir)
        except Exception:
            kcore = {n: 0 for n in G.nodes()}

        # Betweenness centrality (sample for large graphs)
        if G.number_of_nodes() <= 1000:
            bc = nx.betweenness_centrality(G, weight="weight", normalized=True)
        else:
            bc = nx.betweenness_centrality(G, weight="weight",
                                            normalized=True, k=min(100, G.number_of_nodes()))

        # In-degree and out-degree (weighted)
        in_deg  = dict(G.in_degree(weight="weight"))
        out_deg = dict(G.out_degree(weight="weight"))

        metrics = {}
        for node in G.nodes():
            metrics[node] = {
                "holder_name":       G.nodes[node].get("name", node),
                "holder_type":       G.nodes[node].get("holder_type", "unknown"),
                "pagerank":          round(pr.get(node, 0.0), 6),
                "eigenvector_cent":  round(ec.get(node, 0.0), 6),
                "clustering_coef":   round(cc.get(node, 0.0), 6),
                "kcore":             kcore.get(node, 0),
                "betweenness":       round(bc.get(node, 0.0), 6),
                "in_degree_w":       round(in_deg.get(node, 0.0), 4),
                "out_degree_w":      round(out_deg.get(node, 0.0), 4),
                "exit_speed":        G.nodes[node].get("exit_speed", 0.45),
                "n_ipo_positions":   G.nodes[node].get("n_ipo_positions", 0),
            }

        # Annotate nodes in graph
        for node, m in metrics.items():
            G.nodes[node].update(m)

        self.node_metrics = metrics
        logger.info(f"[Network] Metrics computed for {len(metrics)} nodes")
        return metrics

    # ══════════════════════════════════════════════════════════════════════════
    # CONTAGION MODEL: P(sell_i | sell_j)
    # ══════════════════════════════════════════════════════════════════════════

    def train_contagion_model(self) -> Dict:
        """
        Train P(sell_i | sell_j) using Gradient Boosting on pairwise features.
        Features:
          - network_distance (shortest path, inv weighted)
          - edge_weight
          - holder_type_same
          - mandate_similarity
          - co_selling_score
          - pagerank_i, pagerank_j
          - exit_speed_i, exit_speed_j
          - historical_co_selling_freq
          - market_volatility_proxy (avg VIX at time of co-sell)
        """
        if self.G is None:
            self.build_graph()
        if not self.node_metrics:
            self.compute_graph_metrics()

        logger.info("[Network] Building contagion training dataset…")
        X_rows, y = [], []

        # Generate positive examples: pairs that actually co-sold
        pos_pairs = self._detect_co_selling_pairs()

        # Generate negative examples: connected pairs that did NOT co-sell
        all_edges = list(self.G.edges())
        neg_pairs = [(u, v, 0) for u, v in all_edges
                     if (u, v) not in {(p[0], p[1]) for p in pos_pairs}]

        all_pairs = [(p[0], p[1], 1) for p in pos_pairs] + neg_pairs[:len(pos_pairs) * 3]

        for (ni, nj, label) in all_pairs:
            if ni not in self.G or nj not in self.G:
                continue
            feat = self._build_pair_features(ni, nj)
            if feat is not None:
                X_rows.append(feat)
                y.append(label)

        if len(X_rows) < 6:
            logger.warning("[Network] Insufficient training data — using prior-based model")
            self._contagion_model = self._build_prior_contagion_model()
            return {"status": "prior_based", "n_samples": len(X_rows)}

        X = np.array(X_rows, dtype=np.float64)
        y_arr = np.array(y, dtype=np.int32)

        # Gradient Boosting classifier
        model = GradientBoostingClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            min_samples_leaf=2,
            random_state=42,
        )

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Cross-validated AUC
        if len(set(y_arr)) > 1 and len(y_arr) >= 6:
            cv_scores = cross_val_score(model, X_scaled, y_arr, cv=3, scoring="roc_auc")
            cv_auc = float(np.mean(cv_scores))
        else:
            cv_auc = 0.5

        model.fit(X_scaled, y_arr)
        self._contagion_model = model
        self._scaler = scaler

        # Save
        path = MODELS_DIR / "contagion_gb_model.pkl"
        with open(path, "wb") as f:
            pickle.dump({"model": model, "scaler": scaler}, f)

        logger.info(f"[Network] Contagion model trained | CV-AUC={cv_auc:.4f}")
        return {
            "status": "trained",
            "n_samples": len(X_rows),
            "n_positive": int(sum(y_arr)),
            "cv_auc": round(cv_auc, 4),
        }

    def compute_contagion_matrix(self) -> pd.DataFrame:
        """
        Build full N×N contagion matrix.
        C[i,j] = P(holder_i sells | holder_j sells)
        """
        if self.G is None:
            self.build_graph()
        if not self.node_metrics:
            self.compute_graph_metrics()
        if self._contagion_model is None:
            self.train_contagion_model()

        logger.info("[Network] Computing full contagion matrix…")
        nodes = list(self.G.nodes())
        n = len(nodes)
        C = np.zeros((n, n), dtype=np.float32)

        for j_idx, nj in enumerate(nodes):
            for i_idx, ni in enumerate(nodes):
                if ni == nj:
                    C[i_idx, j_idx] = 0.0
                    continue
                feat = self._build_pair_features(ni, nj)
                if feat is None:
                    C[i_idx, j_idx] = 0.0
                else:
                    X = np.array([feat], dtype=np.float64)
                    if self._scaler is not None:
                        X = self._scaler.transform(X)
                    prob = float(self._contagion_model.predict_proba(X)[0][1])
                    C[i_idx, j_idx] = prob

        self.contagion_matrix = pd.DataFrame(
            C, index=nodes, columns=nodes
        )
        logger.info(f"[Network] Contagion matrix: {n}×{n}")
        return self.contagion_matrix

    # ══════════════════════════════════════════════════════════════════════════
    # CONTAGION RISK INDEX (CRI)
    # ══════════════════════════════════════════════════════════════════════════

    def compute_cri(self) -> pd.DataFrame:
        """
        CRI_i = Σ_j (centrality_i × exit_probability_i × contagion_degree_i)

        contagion_degree_i = Σ_j C[j, i]  (sum of column = how much i gets triggered)

        Returns DataFrame sorted by CRI descending.
        """
        if self.contagion_matrix is None:
            self.compute_contagion_matrix()
        if not self.node_metrics:
            self.compute_graph_metrics()

        rows = []
        C = self.contagion_matrix
        nodes = list(C.index)

        for node in nodes:
            m = self.node_metrics.get(node, {})
            centrality = m.get("eigenvector_cent", 0.0) + m.get("pagerank", 0.0)
            exit_prob  = HPI_WEIGHTS.get(m.get("holder_type", "unknown"), 0.45)
            # Contagion degree: how strongly this node infects others (sum of row)
            # + how strongly others infect this node (sum of column)
            if node in C.index:
                outgoing  = float(C.loc[node].sum())        # I can trigger others
                incoming  = float(C[node].sum())            # Others can trigger me
                contagion_degree = outgoing + incoming
            else:
                contagion_degree = 0.0

            cri = centrality * exit_prob * contagion_degree

            rows.append({
                "holder_id":         node,
                "holder_name":       m.get("holder_name", node),
                "holder_type":       m.get("holder_type", "unknown"),
                "pagerank":          m.get("pagerank", 0),
                "eigenvector_cent":  m.get("eigenvector_cent", 0),
                "kcore":             m.get("kcore", 0),
                "exit_probability":  round(exit_prob, 4),
                "contagion_degree":  round(contagion_degree, 4),
                "cri_score":         round(cri, 6),
                "outgoing_contagion": round(outgoing if node in C.index else 0, 4),
                "incoming_contagion": round(incoming if node in C.index else 0, 4),
                "is_systemic":       cri > np.percentile(
                    [CRIv for CRIv in [0] + [r.get("cri_score", 0) for r in rows]], 75
                ),
            })

        df = pd.DataFrame(rows).sort_values("cri_score", ascending=False).reset_index(drop=True)
        df["cri_rank"] = range(1, len(df) + 1)

        # Normalise CRI to 0–100
        max_cri = df["cri_score"].max()
        df["cri_normalized"] = (df["cri_score"] / max_cri * 100).round(2) if max_cri > 0 else 0

        logger.info(f"[Network] CRI computed for {len(df)} holders")
        return df

    def get_network_summary(self) -> Dict:
        if self.G is None:
            self.build_graph()
        if not self.node_metrics:
            self.compute_graph_metrics()
        G = self.G
        return {
            "n_nodes":              G.number_of_nodes(),
            "n_edges":              G.number_of_edges(),
            "density":              round(nx.density(G), 4),
            "avg_clustering":       round(nx.average_clustering(G.to_undirected(),
                                                                 weight="weight"), 4),
            "n_strongly_connected": nx.number_strongly_connected_components(G),
            "top_pagerank":         sorted(
                [(d["pagerank"], d["holder_name"])
                 for n, d in G.nodes(data=True)],
                reverse=True
            )[:5],
            "top_eigenvector":      sorted(
                [(d["eigenvector_cent"], d["holder_name"])
                 for n, d in G.nodes(data=True)],
                reverse=True
            )[:5],
        }

    # ══════════════════════════════════════════════════════════════════════════
    # PRIVATE HELPERS
    # ══════════════════════════════════════════════════════════════════════════

    def _compute_co_selling_score(self, hi: str, hj: str, shared_ipos: List[str]) -> float:
        """Fraction of shared IPOs where both holders reduced position."""
        if not shared_ipos:
            return 0.0
        co_sell = 0
        for ipo_id in shared_ipos:
            ri = (self.session.query(OwnershipRecord)
                  .filter_by(holder_id=hi, ipo_id=ipo_id)
                  .order_by(OwnershipRecord.report_date)
                  .first())
            rj = (self.session.query(OwnershipRecord)
                  .filter_by(holder_id=hj, ipo_id=ipo_id)
                  .order_by(OwnershipRecord.report_date)
                  .first())
            if ri and rj:
                ci = float(ri.change_pct or 0)
                cj = float(rj.change_pct or 0)
                if ci < -0.10 and cj < -0.10:
                    co_sell += 1
        return co_sell / len(shared_ipos)

    def _get_holder_sectors(self, ipo_ids: List[str]) -> List[str]:
        sectors = []
        for ipo_id in ipo_ids:
            ipo = self.session.query(IPO).filter_by(id=ipo_id).first()
            if ipo and ipo.sector:
                sectors.append(ipo.sector)
        return list(set(sectors))

    def _detect_co_selling_pairs(self) -> List[Tuple]:
        """Find (holder_i, holder_j, ipo_id) tuples where both sold."""
        pairs = []
        all_recs = self.session.query(OwnershipRecord).all()
        by_ipo: Dict[str, List] = defaultdict(list)
        for r in all_recs:
            by_ipo[r.ipo_id].append(r)

        for ipo_id, recs in by_ipo.items():
            sellers = [r.holder_id for r in recs
                       if (r.change_pct or 0) < -0.15 or r.is_closed_position]
            for i in range(len(sellers)):
                for j in range(len(sellers)):
                    if i != j:
                        pairs.append((sellers[i], sellers[j], ipo_id))
        return pairs

    def _build_pair_features(self, ni: str, nj: str) -> Optional[np.ndarray]:
        """
        Build feature vector for (ni, nj) contagion prediction.
        Returns None if either node is missing critical data.
        """
        G = self.G
        if ni not in G or nj not in G:
            return None

        m_i = self.node_metrics.get(ni, {})
        m_j = self.node_metrics.get(nj, {})

        # Network distance (use 1/weight-path length)
        try:
            path_len = nx.shortest_path_length(G, ni, nj, weight="weight")
        except nx.NetworkXNoPath:
            path_len = 10.0

        edge_weight = G[ni][nj]["weight"] if G.has_edge(ni, nj) else 0.0
        edge_co_sell = G[ni][nj].get("co_selling_score", 0.0) if G.has_edge(ni, nj) else 0.0
        edge_mandate = G[ni][nj].get("mandate_similarity", 0.0) if G.has_edge(ni, nj) else 0.0

        ti = G.nodes[ni].get("holder_type", "unknown")
        tj = G.nodes[nj].get("holder_type", "unknown")
        type_same = 1.0 if ti == tj else 0.0

        return np.array([
            1.0 / (1.0 + path_len),                     # network proximity
            edge_weight,
            edge_co_sell,
            edge_mandate,
            type_same,
            m_i.get("pagerank", 0.0),
            m_j.get("pagerank", 0.0),
            m_i.get("eigenvector_cent", 0.0),
            m_j.get("eigenvector_cent", 0.0),
            m_i.get("exit_speed", 0.45),
            m_j.get("exit_speed", 0.45),
            m_i.get("clustering_coef", 0.0),
            m_j.get("clustering_coef", 0.0),
            float(m_i.get("kcore", 0)) / 10.0,
            float(m_j.get("kcore", 0)) / 10.0,
            G.nodes[ni].get("avg_stake", 0.0),
            G.nodes[nj].get("avg_stake", 0.0),
        ], dtype=np.float64)

    def _build_prior_contagion_model(self):
        """Fallback: logistic regression on hand-crafted priors."""
        # We manually fit based on domain knowledge
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(C=0.5, random_state=42, max_iter=300)),
        ])
        # Create synthetic representative pairs for fitting
        rng = np.random.default_rng(42)
        n_pos, n_neg = 50, 150
        X_pos = rng.normal([0.7, 0.6, 0.5, 0.5, 1.0,
                            0.12, 0.12, 0.15, 0.15, 0.7,
                            0.7, 0.5, 0.5, 0.4, 0.4, 0.1, 0.1], 0.1, (n_pos, 17))
        X_neg = rng.normal([0.2, 0.1, 0.05, 0.1, 0.3,
                            0.05, 0.05, 0.04, 0.04, 0.3,
                            0.3, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05], 0.1, (n_neg, 17))
        X = np.clip(np.vstack([X_pos, X_neg]), 0, 1)
        y = np.array([1]*n_pos + [0]*n_neg)
        pipe.fit(X, y)
        return pipe


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    net = HolderContagionNetwork()
    net.build_graph()
    net.compute_graph_metrics()
    net.train_contagion_model()
    C = net.compute_contagion_matrix()
    cri = net.compute_cri()

    print(f"\nNetwork: {net.G.number_of_nodes()} nodes, {net.G.number_of_edges()} edges")
    print("\nTop 5 by CRI:")
    print(cri[["holder_name", "holder_type", "cri_normalized",
               "outgoing_contagion", "incoming_contagion"]].head())
