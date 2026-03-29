"""
Institutional Network Graph Builder
=====================================
Constructs the directed weighted graph of institutional holder relationships
from Phase 1 ownership data (13F records, co-investment history).

Nodes  — institutional holders (VC, PE, HF, MF, Insider)
Edges  — co-investment relationships weighted by:
          • co-investment frequency (same IPO, same quarter)
          • co-selling correlation (both reduced positions simultaneously)
          • portfolio overlap index (Jaccard similarity of IPO portfolios)

The graph is the foundation for:
  • GNN message-passing (network_embeddings.py)
  • Contagion propagation (contagion_model.py)
  • Influence scoring
"""

import math
import logging
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import networkx as nx
import numpy as np

from config.database import get_engine, get_session, init_db
from config.database import IPO, Holder, OwnershipRecord, LockupEvent
from config.settings import HPI_WEIGHTS

logger = logging.getLogger(__name__)


class InstitutionalGraphBuilder:
    """
    Builds and maintains the institutional co-investment network graph.

    Node features (per holder):
      [0]  holder_type_encoded    (0–6 ordinal)
      [1]  exit_speed_score       (0–1)
      [2]  avg_holding_days_norm  (0–1, normalized to max 1000d)
      [3]  portfolio_size         (log-normalized # of IPO positions)
      [4]  avg_stake_pct          (mean stake across holdings)
      [5]  ownership_concentration (HHI of holder's own portfolio)
      [6]  is_insider             (0/1)
      [7]  historical_ipo_count_norm

    Edge features (per co-investment pair):
      [0]  co_investment_count    (raw count of shared IPOs)
      [1]  co_investment_freq     (normalized 0–1)
      [2]  co_selling_correlation (Pearson r of ownership change series)
      [3]  portfolio_overlap      (Jaccard similarity)
      [4]  avg_time_delta_days    (mean days between their entry dates)
    """

    HOLDER_TYPE_ENCODING = {
        "vc": 0, "pe": 1, "hedge_fund": 2,
        "mutual_fund": 3, "insider": 4, "corporate": 5, "unknown": 6,
    }

    def __init__(self, use_sqlite: bool = True):
        self.engine = get_engine(use_sqlite)
        init_db(self.engine)
        self.session = get_session(self.engine)
        self.graph: Optional[nx.DiGraph] = None

    # ── Graph Construction ─────────────────────────────────────────────────

    def build_graph(self) -> nx.DiGraph:
        """
        Main entry point. Constructs the full institutional network graph.
        Returns a NetworkX DiGraph with node/edge attributes.
        """
        logger.info("[GraphBuilder] Building institutional network graph...")

        G = nx.DiGraph()

        # 1. Add all holders as nodes
        holders = self.session.query(Holder).all()
        for holder in holders:
            features = self._compute_node_features(holder)
            G.add_node(holder.id, **features, name=holder.name,
                       holder_type=holder.holder_type or "unknown")

        logger.info(f"[GraphBuilder] Added {G.number_of_nodes()} holder nodes")

        # 2. Build co-investment index
        co_invest = self._build_co_investment_index()

        # 3. Add edges based on co-investment relationships
        edge_count = 0
        for (h1, h2), shared_ipos in co_invest.items():
            if len(shared_ipos) == 0:
                continue
            if h1 not in G or h2 not in G:
                continue

            edge_features = self._compute_edge_features(h1, h2, shared_ipos)

            # Directed edges in both directions (with same weight for now)
            G.add_edge(h1, h2, **edge_features)
            G.add_edge(h2, h1, **edge_features)
            edge_count += 2

        logger.info(f"[GraphBuilder] Added {edge_count} directed edges")

        # 4. Compute graph-level centrality metrics
        self._annotate_centrality(G)

        self.graph = G
        return G

    def _compute_node_features(self, holder: Holder) -> Dict:
        """Compute normalized node feature vector for a holder."""
        htype = holder.holder_type or "unknown"
        type_enc = self.HOLDER_TYPE_ENCODING.get(htype, 6)

        # Count their IPO positions
        positions = (
            self.session.query(OwnershipRecord)
            .filter_by(holder_id=holder.id)
            .all()
        )
        unique_ipos = len(set(r.ipo_id for r in positions))
        stakes = [float(r.pct_float or 0) for r in positions if r.pct_float]
        avg_stake = sum(stakes) / len(stakes) if stakes else 0

        # Concentration of their own portfolio (HHI across IPOs)
        if stakes:
            portfolio_hhi = sum(s ** 2 for s in stakes) / len(stakes)
        else:
            portfolio_hhi = 0.5

        feature_vec = np.array([
            type_enc / 6.0,
            float(holder.exit_speed_score or 0.45),
            min(1.0, float(holder.avg_holding_days or 360) / 1000.0),
            math.log1p(unique_ipos) / math.log1p(100),
            min(1.0, avg_stake * 5),           # scale 20% → 1.0
            min(1.0, portfolio_hhi),
            float(holder.is_insider or 0),
            min(1.0, float(holder.historical_ipo_count or 0) / 50.0),
        ], dtype=np.float32)

        return {
            "feature_vec": feature_vec,
            "type_encoding": type_enc,
            "exit_speed": float(holder.exit_speed_score or 0.45),
            "n_ipo_positions": unique_ipos,
            "avg_stake": avg_stake,
        }

    def _build_co_investment_index(self) -> Dict[Tuple[str, str], List[str]]:
        """
        Build mapping of (holder_pair) → [shared_ipo_ids].
        Two holders co-invest if they both appear in the same IPO's ownership records.
        """
        # Get all ownership records grouped by IPO
        all_records = self.session.query(OwnershipRecord).all()

        ipo_to_holders: Dict[str, List[str]] = defaultdict(list)
        for rec in all_records:
            ipo_to_holders[rec.ipo_id].append(rec.holder_id)

        # Build co-investment pairs
        co_invest: Dict[Tuple[str, str], List[str]] = defaultdict(list)
        for ipo_id, holder_list in ipo_to_holders.items():
            unique_holders = list(set(holder_list))
            for i in range(len(unique_holders)):
                for j in range(i + 1, len(unique_holders)):
                    h1, h2 = unique_holders[i], unique_holders[j]
                    # Canonical order
                    key = (min(h1, h2), max(h1, h2))
                    co_invest[key].append(ipo_id)

        return co_invest

    def _compute_edge_features(
        self,
        h1: str,
        h2: str,
        shared_ipos: List[str],
    ) -> Dict:
        """
        Compute edge feature vector between two co-investing holders.
        """
        n_shared = len(shared_ipos)

        # Portfolio overlap (Jaccard)
        recs_h1 = set(
            r.ipo_id for r in
            self.session.query(OwnershipRecord).filter_by(holder_id=h1).all()
        )
        recs_h2 = set(
            r.ipo_id for r in
            self.session.query(OwnershipRecord).filter_by(holder_id=h2).all()
        )
        union = len(recs_h1 | recs_h2)
        jaccard = n_shared / union if union > 0 else 0

        # Co-selling correlation
        # Compare ownership change_pct series for shared IPOs
        changes_h1, changes_h2 = [], []
        for ipo_id in shared_ipos:
            r1 = (
                self.session.query(OwnershipRecord)
                .filter_by(holder_id=h1, ipo_id=ipo_id)
                .order_by(OwnershipRecord.report_date)
                .first()
            )
            r2 = (
                self.session.query(OwnershipRecord)
                .filter_by(holder_id=h2, ipo_id=ipo_id)
                .order_by(OwnershipRecord.report_date)
                .first()
            )
            if r1 and r2:
                changes_h1.append(float(r1.change_pct or 0))
                changes_h2.append(float(r2.change_pct or 0))

        co_sell_corr = self._pearson(changes_h1, changes_h2)

        # Normalize co-investment count (relative to max observed)
        co_invest_freq = min(1.0, n_shared / 10.0)

        edge_vec = np.array([
            float(n_shared),
            co_invest_freq,
            (co_sell_corr + 1) / 2,    # shift to 0–1
            jaccard,
            0.5,                        # avg_time_delta placeholder (no entry date yet)
        ], dtype=np.float32)

        return {
            "edge_vec": edge_vec,
            "co_invest_count": n_shared,
            "co_invest_freq": co_invest_freq,
            "co_selling_corr": co_sell_corr,
            "portfolio_overlap": jaccard,
            "weight": co_invest_freq * 0.5 + jaccard * 0.5,  # composite weight
        }

    def _annotate_centrality(self, G: nx.DiGraph) -> None:
        """Compute and attach centrality metrics to all nodes."""
        if G.number_of_nodes() < 2:
            return

        try:
            # PageRank — captures influence propagation
            pagerank = nx.pagerank(G, alpha=0.85, weight="weight", max_iter=100)

            # Betweenness centrality — identifies bridge nodes (contagion hubs)
            if G.number_of_nodes() <= 500:
                betweenness = nx.betweenness_centrality(G, weight="weight", normalized=True)
            else:
                betweenness = {n: 0.0 for n in G.nodes()}

            # Degree centrality
            in_degree = dict(G.in_degree(weight="weight"))
            out_degree = dict(G.out_degree(weight="weight"))

            for node in G.nodes():
                G.nodes[node]["pagerank"] = pagerank.get(node, 0)
                G.nodes[node]["betweenness"] = betweenness.get(node, 0)
                G.nodes[node]["in_degree_weighted"] = in_degree.get(node, 0)
                G.nodes[node]["out_degree_weighted"] = out_degree.get(node, 0)

        except Exception as e:
            logger.warning(f"[GraphBuilder] Centrality computation failed: {e}")

    # ── Utility ────────────────────────────────────────────────────────────

    def _pearson(self, x: List[float], y: List[float]) -> float:
        """Safe Pearson correlation."""
        n = len(x)
        if n < 2:
            return 0.0
        mx, my = sum(x) / n, sum(y) / n
        cov = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
        sx = math.sqrt(sum((xi - mx) ** 2 for xi in x))
        sy = math.sqrt(sum((yi - my) ** 2 for yi in y))
        return cov / (sx * sy) if sx * sy > 0 else 0.0

    def get_node_feature_matrix(self) -> Tuple[np.ndarray, List[str]]:
        """
        Return (N × F) feature matrix and ordered list of node IDs.
        Used by GNN message-passing layers.
        """
        if self.graph is None:
            self.build_graph()

        nodes = list(self.graph.nodes())
        feats = []
        for n in nodes:
            fv = self.graph.nodes[n].get("feature_vec", np.zeros(8, dtype=np.float32))
            feats.append(fv)
        return np.stack(feats, axis=0), nodes

    def get_adjacency_matrix(self, weighted: bool = True) -> np.ndarray:
        """Return (N × N) adjacency matrix."""
        if self.graph is None:
            self.build_graph()
        nodes = list(self.graph.nodes())
        n = len(nodes)
        idx = {node: i for i, node in enumerate(nodes)}
        A = np.zeros((n, n), dtype=np.float32)
        for u, v, data in self.graph.edges(data=True):
            w = data.get("weight", 1.0) if weighted else 1.0
            A[idx[u]][idx[v]] = w
        return A

    def get_graph_summary(self) -> Dict:
        if self.graph is None:
            self.build_graph()
        G = self.graph
        return {
            "n_nodes": G.number_of_nodes(),
            "n_edges": G.number_of_edges(),
            "avg_degree": (
                sum(d for _, d in G.degree()) / max(G.number_of_nodes(), 1)
            ),
            "density": nx.density(G),
            "n_weakly_connected_components": nx.number_weakly_connected_components(G),
            "top_pagerank_holders": sorted(
                [(G.nodes[n].get("pagerank", 0), G.nodes[n].get("name", n))
                 for n in G.nodes()],
                reverse=True,
            )[:5],
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    builder = InstitutionalGraphBuilder()
    G = builder.build_graph()
    summary = builder.get_graph_summary()
    print("\nGraph Summary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
