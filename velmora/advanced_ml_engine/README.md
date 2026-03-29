# Velmora Phase 2 — Advanced ML Intelligence Engine

**Institutional Network Contagion, Temporal Forecasting & Stochastic Simulation**

---

## Overview

Phase 2 extends Phase 1's economic metrics (HPI, Fragility, Supply Pressure) with:

| Module | What it does |
|--------|-------------|
| **GNN Network** | Models institutional co-investment relationships as a graph; trains a Temporal Graph Attention Network to produce 64-dim holder embeddings |
| **Contagion Model** | Uses GNN embeddings to predict cascade probability — does selling by holder A trigger holder B? |
| **Temporal Forecaster** | LSTM with Bahdanau attention predicts 90-day selling pressure curve |
| **Monte Carlo Simulation** | 2,000-path correlated stochastic simulation of supply shocks using Gaussian copula + Kyle-Wang market impact |
| **Multi-Agent Simulation** | Q-learning agents (one per institutional holder) play a market game, reaching Nash equilibrium via fictitious play |
| **Scenario Engine** | Unified interface for what-if analysis: holder_exit, market_shock, lockup_burst, coordinated, custom |
| **SHAP Explainability** | TreeExplainer SHAP values for all ML predictions + natural-language HPI explanations |

---

## Run the Full Pipeline

```bash
# From velmora/ root
python advanced_ml_engine/advanced_main.py --mode all
```

Individual modules:
```bash
python advanced_ml_engine/advanced_main.py --mode gnn
python advanced_ml_engine/advanced_main.py --mode contagion
python advanced_ml_engine/advanced_main.py --mode temporal
python advanced_ml_engine/advanced_main.py --mode monte_carlo
python advanced_ml_engine/advanced_main.py --mode agents
python advanced_ml_engine/advanced_main.py --mode scenario
python advanced_ml_engine/advanced_main.py --mode explain
```

---

## Model Architecture Details

### Graph Attention Network (TGAT)

Pure-NumPy implementation mathematically equivalent to PyTorch Geometric's `GATConv`:

```
Input: N×8 node features, N×N adjacency
Layer 1: GAT(8→32, 4 heads) + LayerNorm + temporal encoding
Layer 2: GAT(32→64, 4 heads) + LayerNorm
Output: N×64 node embeddings
```

**Temporal encoding**: sinusoidal positional encoding applied to "age" (days since first position), injected into node features at each layer.

**Training**: Unsupervised link prediction loss (maximize similarity of connected nodes, push apart non-connected ones).

### Monte Carlo: Gaussian Copula Correlated Sampling

```
1. Build N×N correlation matrix from holder types + co-investment
   VC-VC: 0.45, PE-PE: 0.35, HF-HF: 0.30, MF-MF: 0.20
2. Cholesky decomposition: Σ = LL^T
3. Sample Z ~ N(0, I), apply L: correlated Z
4. Map to uniform: U = Φ(Z)
5. Exit decision: Bernoulli(U_i < p_i)
```

**Market impact**: Kyle-Wang square-root model  
`ΔP/P = λ × (Volume/ADV)^γ`  where λ=0.15, γ=0.6

### Multi-Agent Simulation

Each holder is a Q-learning agent:
- **State**: price_vs_entry, days_until_lockup, peer_selling_signal, remaining_position
- **Actions**: {0%, 10%, 25%, 50%, 100%} of position
- **Reward**: proceeds - market_impact_cost - opportunity_cost
- **Equilibrium**: Fictitious play — agents observe opponent actions across episodes

### LSTM with Bahdanau Attention

```
Input sequence: (T, 7) — 60-day lookback, 7 features per step
LSTM hidden: 64 dims
Attention: additive (Bahdanau), 32-dim projection
Output: 90-day pressure forecast
```

---

## Advanced Output Metrics

| Metric | Type | Description |
|--------|------|-------------|
| `crs` | 0–100 | Contagion Risk Score — cascade probability × 100 |
| `influence_score` | 0–100 | Network influence (embedding norm normalized) |
| `forecast_curve` | List[float] | 90 daily pressure scores |
| `pressure_peaks` | List[Dict] | Expected peak selling dates |
| `var_95_impact_pct` | % | 95th-percentile price impact from Monte Carlo |
| `cvar_95_impact_pct` | % | Expected shortfall beyond VaR |
| `days_to_absorb_mean` | days | Expected supply absorption time |
| `dominant_strategy` | str | Nash equilibrium exit strategy |

---

## Integration with Phase 1

Phase 2 consumes Phase 1 outputs directly:

```
Phase 1 DB (SQLite/PostgreSQL)
  └── ipos, holders, ownership_history, lockups, market_data
       ↓
  GNN graph construction (graph_builder.py)
       ↓
  TGAT embeddings (gnn_model.py) ─────────────────────────┐
       ↓                                                   │
  Contagion classifier                                     │
  (uses Phase 1 ownership changes as co-selling labels)    │
       ↓                                                   ↓
  Phase 1 HPI/Fragility/Supply ──→ Scenario Engine ──→ Full Report
       ↓                                ↑
  LSTM sequences (from HPI time series) │
       ↓                                │
  Monte Carlo (uses Phase 1 holder probs + ADV)
       ↓
  SHAP (explains Phase 1 + Phase 2 predictions)
```

---

## Academic References

| Paper | Application |
|-------|-------------|
| Veličković et al. (2018) — Graph Attention Networks | TGAT architecture |
| Xu et al. (2020) — TGAT | Temporal encoding in GNN |
| Greenwood, Landier & Thesmar (2015) — Vulnerable Banks | Contagion modeling |
| Kyle (1985) — Continuous Auctions | Market impact model |
| Brunnermeier & Pedersen (2009) — Market and Funding Liquidity | Liquidity risk in supply shock |
| Bahdanau et al. (2015) — Neural Machine Translation | Attention mechanism |
| Nash (1951) — Non-Cooperative Games | Equilibrium concept in MAS |
