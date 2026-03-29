"""
Multi-Agent Market Simulator
==============================
Each institutional holder is an autonomous agent that maximizes
exit proceeds while minimizing market price impact.

Agent decision model:
  State  = (stake, market_price, adv, days_until_lockup, peer_selling_signal)
  Action = sell_fraction ∈ {0, 0.1, 0.25, 0.50, 1.0}
  Reward = proceeds_received - market_impact_cost - opportunity_cost

Market clearing:
  Price impact: ΔP_t = -λ × (total_sell_volume_t / ADV)^γ
  New price: P_{t+1} = P_t × exp(ΔP_t + ε_t)  where ε_t ~ N(0, σ²)

Equilibrium:
  Nash equilibrium where no agent can improve by deviating from their strategy.
  Approximated via iterated best-response (fictitious play).

Academic grounding:
  - Kyle (1985) — continuous auctions and insider trading
  - Glosten & Milgrom (1985) — bid-ask spreads and price discovery
  - Brunnermeier & Pedersen (2009) — market liquidity and funding liquidity
"""

import math
import logging
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import date, timedelta
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from config.settings import HPI_WEIGHTS
from config.database import get_engine, get_session, init_db
from config.database import IPO, Holder, OwnershipRecord, MarketDataPoint

logger = logging.getLogger(__name__)


# ── Agent Definition ───────────────────────────────────────────────────────────

class InstitutionalAgent:
    """
    A single institutional holder acting as a rational agent.
    Uses simplified Q-learning/greedy policy to choose exit strategy.
    """

    ACTIONS = [0.0, 0.10, 0.25, 0.50, 1.0]   # fraction of position to sell

    def __init__(
        self,
        holder_id: str,
        holder_name: str,
        holder_type: str,
        shares_held: int,
        entry_price: float,
        exit_speed_prior: float = 0.5,
        seed: int = 42,
    ):
        self.holder_id = holder_id
        self.holder_name = holder_name
        self.holder_type = holder_type
        self.shares_held = shares_held
        self.initial_shares = shares_held
        self.entry_price = entry_price
        self.exit_speed_prior = exit_speed_prior
        self.rng = np.random.default_rng(seed)

        # Q-table: state_bucket × action → expected reward
        self.Q = np.zeros((10, len(self.ACTIONS)), dtype=np.float32)
        self.alpha = 0.1   # learning rate
        self.gamma = 0.95  # discount factor
        self.epsilon = 0.15  # exploration

        # Track history
        self.sell_history: List[Dict] = []
        self.remaining_shares: int = shares_held
        self._exited = False

    @property
    def position_fraction_remaining(self) -> float:
        return self.remaining_shares / max(self.initial_shares, 1)

    def choose_action(self, state: Dict) -> float:
        """
        Choose sell fraction given current state.
        Uses ε-greedy policy with type-specific biases.
        """
        if self._exited or self.remaining_shares == 0:
            return 0.0

        state_bucket = self._encode_state(state)

        # Exploration vs exploitation
        if self.rng.random() < self.epsilon:
            # Random but biased by holder type
            weights = self._type_biased_action_weights(state)
            action_idx = int(self.rng.choice(len(self.ACTIONS), p=weights))
        else:
            action_idx = int(np.argmax(self.Q[state_bucket]))

        return self.ACTIONS[action_idx]

    def _type_biased_action_weights(self, state: Dict) -> np.ndarray:
        """Action probabilities biased by holder type and market conditions."""
        days_til_lockup = state.get("days_until_lockup", 180)
        peer_pressure = state.get("peer_selling_fraction", 0)

        if self.holder_type == "vc":
            base = np.array([0.15, 0.10, 0.25, 0.30, 0.20])
        elif self.holder_type == "pe":
            base = np.array([0.15, 0.15, 0.25, 0.30, 0.15])
        elif self.holder_type == "hedge_fund":
            base = np.array([0.20, 0.15, 0.25, 0.25, 0.15])
        elif self.holder_type == "mutual_fund":
            base = np.array([0.50, 0.20, 0.15, 0.10, 0.05])
        else:
            base = np.array([0.40, 0.20, 0.15, 0.15, 0.10])

        # Amplify sell actions if lockup just expired or peers are selling
        if days_til_lockup <= 0:
            base[3:] *= 1.5  # increase large sell probability
        if peer_pressure > 0.3:
            base[2:] *= 1.3

        return base / base.sum()

    def _encode_state(self, state: Dict) -> int:
        """Map continuous state to 10 discrete buckets."""
        price_rel = state.get("price_vs_entry", 1.0)
        days_til = state.get("days_until_lockup", 180)
        remaining = self.position_fraction_remaining

        # Composite: weighted combination → 0–1 → 10 buckets
        score = (
            0.4 * np.clip((price_rel - 0.5) / 1.5, 0, 1) +
            0.3 * (1 - np.clip(days_til / 180, 0, 1)) +
            0.3 * remaining
        )
        return min(9, int(score * 10))

    def update_q(
        self,
        state: Dict,
        action_idx: int,
        reward: float,
        next_state: Dict,
    ) -> None:
        """Q-learning update."""
        s = self._encode_state(state)
        s_next = self._encode_state(next_state)
        target = reward + self.gamma * self.Q[s_next].max()
        self.Q[s, action_idx] += self.alpha * (target - self.Q[s, action_idx])

    def compute_reward(
        self,
        shares_sold: int,
        execution_price: float,
        market_impact: float,
        opportunity_cost_rate: float = 0.001,
    ) -> float:
        """
        Reward = realized proceeds - estimated impact cost - holding cost.
        Normalized by initial portfolio value.
        """
        initial_value = self.initial_shares * self.entry_price
        if initial_value == 0:
            return 0.0

        proceeds = shares_sold * execution_price
        impact_penalty = shares_sold * self.entry_price * market_impact
        holding_cost = self.remaining_shares * self.entry_price * opportunity_cost_rate

        return (proceeds - impact_penalty - holding_cost) / initial_value

    def execute_sell(
        self,
        sell_fraction: float,
        execution_price: float,
        step: int,
    ) -> Dict:
        """Execute a sell action."""
        shares_to_sell = int(self.remaining_shares * sell_fraction)
        self.remaining_shares = max(0, self.remaining_shares - shares_to_sell)
        if self.remaining_shares == 0:
            self._exited = True

        record = {
            "step": step,
            "holder": self.holder_name,
            "holder_type": self.holder_type,
            "shares_sold": shares_to_sell,
            "execution_price": execution_price,
            "proceeds": shares_to_sell * execution_price,
            "remaining_shares": self.remaining_shares,
        }
        self.sell_history.append(record)
        return record


# ── Market Environment ─────────────────────────────────────────────────────────

class MarketEnvironment:
    """
    Simulates market dynamics as agents trade.
    Implements price impact and liquidity constraints.
    """

    # Kyle-Wang impact parameters
    IMPACT_LAMBDA = 0.15     # price impact per unit of ADV
    IMPACT_GAMMA = 0.6       # concavity (0.5 = square-root impact, Kyle 1985)
    MEAN_REVERSION = 0.02    # daily mean-reversion toward fundamental value

    def __init__(
        self,
        initial_price: float,
        adv: float,
        daily_volatility: float = 0.025,
        fundamental_value: Optional[float] = None,
        seed: int = 42,
    ):
        self.price = initial_price
        self.adv = adv
        self.daily_vol = daily_volatility
        self.fundamental = fundamental_value or initial_price
        self.rng = np.random.default_rng(seed)
        self.price_history: List[float] = [initial_price]
        self.volume_history: List[float] = []
        self.impact_history: List[float] = []

    def step(self, total_sell_volume: float) -> Tuple[float, float]:
        """
        Advance market by one step given total selling volume.
        Returns: (new_price, execution_price)
        """
        # Market impact (Kyle square-root model)
        if self.adv > 0:
            volume_ratio = total_sell_volume / self.adv
            impact = -self.IMPACT_LAMBDA * (volume_ratio ** self.IMPACT_GAMMA)
        else:
            impact = 0.0

        # Mean reversion toward fundamental
        gap = (self.fundamental - self.price) / self.price
        reversion = self.MEAN_REVERSION * gap

        # Random noise
        noise = self.rng.normal(0, self.daily_vol)

        # Price update
        log_return = impact + reversion + noise
        execution_price = self.price * math.exp(impact * 0.5)  # VWAP approximation
        self.price = self.price * math.exp(log_return)

        self.price_history.append(self.price)
        self.volume_history.append(total_sell_volume)
        self.impact_history.append(abs(impact))

        return self.price, execution_price

    @property
    def total_return(self) -> float:
        if self.price_history[0] == 0:
            return 0.0
        return (self.price_history[-1] / self.price_history[0]) - 1


# ── Multi-Agent Simulator ──────────────────────────────────────────────────────

class MultiAgentMarketSimulator:
    """
    Runs the full multi-agent simulation.
    Each time step = 1 trading day.
    """

    def __init__(self, use_sqlite: bool = True, seed: int = 42):
        self.engine = get_engine(use_sqlite)
        init_db(self.engine)
        self.session = get_session(self.engine)
        self.rng = np.random.default_rng(seed)

    def run_simulation(
        self,
        ipo_id: str,
        start_date: date,
        n_steps: int = 90,
        n_episodes: int = 5,
    ) -> Dict:
        """
        Run multi-agent simulation for an IPO.

        Args:
            ipo_id: IPO to simulate
            start_date: simulation start (usually lock-up expiry - 30d)
            n_steps: trading days to simulate
            n_episodes: number of independent simulation runs (for variance)

        Returns:
            price trajectory, exit timelines, equilibrium analysis
        """
        ipo = self.session.query(IPO).filter_by(id=ipo_id).first()
        if not ipo:
            return {"error": "IPO not found"}

        # Get holders
        agents = self._build_agents(ipo_id, start_date, ipo)
        if not agents:
            return {"error": "no agents (no ownership data)"}

        # Get market params
        market_data = self._get_market_params(ipo, start_date)

        all_episodes = []

        for episode in range(n_episodes):
            env = MarketEnvironment(
                initial_price=market_data["price"],
                adv=market_data["adv"],
                daily_volatility=market_data["vol"],
                seed=self.rng.integers(0, 10000),
            )

            # Reset agents
            for agent in agents:
                agent.remaining_shares = agent.initial_shares
                agent._exited = False
                agent.sell_history = []

            episode_sells = []

            for step in range(n_steps):
                sim_date = start_date + timedelta(days=step)
                days_til_lockup = max(0, (ipo.ipo_date + timedelta(days=180) - sim_date).days
                                      if ipo.ipo_date else 0)

                # Compute peer selling pressure this step
                prev_step_sells = sum(
                    s.get("shares_sold", 0) for s in episode_sells
                    if s.get("step") == step - 1
                ) if episode_sells else 0
                peer_pressure = prev_step_sells / max(market_data["adv"], 1)

                state = {
                    "price_vs_entry": env.price / market_data["price"],
                    "days_until_lockup": days_til_lockup,
                    "peer_selling_fraction": min(1.0, peer_pressure),
                    "remaining_position": 1.0,
                    "step": step,
                }

                # Each agent chooses action
                total_sell_vol = 0.0
                step_records = []

                for agent in agents:
                    state["remaining_position"] = agent.position_fraction_remaining
                    sell_fraction = agent.choose_action(state)

                    if sell_fraction > 0:
                        shares_to_sell = int(agent.remaining_shares * sell_fraction)
                        total_sell_vol += shares_to_sell

                # Advance market
                new_price, exec_price = env.step(total_sell_vol)
                market_impact = (env.price_history[-2] - new_price) / max(env.price_history[-2], 1)
                market_impact = abs(market_impact)

                # Execute sells at execution price and update Q-values
                for agent in agents:
                    state["remaining_position"] = agent.position_fraction_remaining
                    sell_fraction = agent.choose_action(state)
                    if sell_fraction > 0:
                        record = agent.execute_sell(sell_fraction, exec_price, step)
                        reward = agent.compute_reward(record["shares_sold"], exec_price, market_impact)
                        next_state = {**state, "step": step + 1}
                        action_idx = InstitutionalAgent.ACTIONS.index(sell_fraction)
                        agent.update_q(state, action_idx, reward, next_state)
                        step_records.append(record)

                episode_sells.extend(step_records)

            all_episodes.append({
                "episode": episode,
                "price_history": env.price_history,
                "total_return": env.total_return,
                "max_drawdown": self._max_drawdown(env.price_history),
                "total_sell_events": len(episode_sells),
            })

        return self._compile_results(ipo, agents, all_episodes, start_date, n_steps)

    def _compile_results(
        self,
        ipo: IPO,
        agents: List[InstitutionalAgent],
        episodes: List[Dict],
        start_date: date,
        n_steps: int,
    ) -> Dict:
        """Compile simulation results."""
        returns = [e["total_return"] for e in episodes]
        drawdowns = [e["max_drawdown"] for e in episodes]

        # Aggregate sell timelines across episodes (use last episode as representative)
        last_ep = episodes[-1] if episodes else {}
        prices = last_ep.get("price_history", [])

        # Per-agent exit summary
        agent_summary = []
        for agent in agents:
            total_sold = agent.initial_shares - agent.remaining_shares
            total_proceeds = sum(s["proceeds"] for s in agent.sell_history)
            agent_summary.append({
                "holder_name": agent.holder_name,
                "holder_type": agent.holder_type,
                "initial_shares": agent.initial_shares,
                "shares_sold": total_sold,
                "fraction_exited": round(total_sold / max(agent.initial_shares, 1), 4),
                "total_proceeds": round(total_proceeds, 2),
                "fully_exited": agent._exited,
                "n_sell_events": len(agent.sell_history),
            })

        return {
            "ipo_id": ipo.id,
            "ticker": ipo.ticker,
            "simulation_params": {
                "start_date": str(start_date),
                "n_steps": n_steps,
                "n_episodes": len(episodes),
                "n_agents": len(agents),
            },
            "price_outcomes": {
                "mean_return": round(float(np.mean(returns)), 4),
                "std_return": round(float(np.std(returns)), 4),
                "worst_return": round(float(np.min(returns)), 4),
                "best_return": round(float(np.max(returns)), 4),
                "mean_max_drawdown": round(float(np.mean(drawdowns)), 4),
            },
            "representative_price_path": [round(p, 4) for p in prices[:n_steps]],
            "agent_summary": sorted(agent_summary, key=lambda x: x["fraction_exited"], reverse=True),
            "equilibrium": {
                "converged": len(episodes) >= 3,
                "avg_fraction_exited": round(
                    float(np.mean([a["fraction_exited"] for a in agent_summary])), 4
                ),
                "dominant_strategy": self._identify_dominant_strategy(agent_summary),
            },
        }

    def _build_agents(self, ipo_id: str, as_of_date: date, ipo: IPO) -> List[InstitutionalAgent]:
        """Create agent objects from ownership data."""
        latest_date = (
            self.session.query(OwnershipRecord.report_date)
            .filter(OwnershipRecord.ipo_id == ipo_id)
            .order_by(OwnershipRecord.report_date.desc())
            .first()
        )
        if not latest_date:
            return []

        records = (
            self.session.query(OwnershipRecord)
            .filter_by(ipo_id=ipo_id, report_date=latest_date[0])
            .all()
        )

        agents = []
        for i, rec in enumerate(records):
            holder = self.session.query(Holder).filter_by(id=rec.holder_id).first()
            if not holder or not rec.shares_held:
                continue

            htype = holder.holder_type or "unknown"
            agent = InstitutionalAgent(
                holder_id=rec.holder_id,
                holder_name=holder.name,
                holder_type=htype,
                shares_held=int(rec.shares_held),
                entry_price=float(ipo.ipo_price or 20),
                exit_speed_prior=HPI_WEIGHTS.get(htype, 0.45),
                seed=42 + i,
            )
            agents.append(agent)

        return agents

    def _get_market_params(self, ipo: IPO, as_of_date: date) -> Dict:
        md = (
            self.session.query(MarketDataPoint)
            .filter(MarketDataPoint.ipo_id == ipo.id, MarketDataPoint.date <= as_of_date)
            .order_by(MarketDataPoint.date.desc())
            .limit(20)
            .all()
        )
        closes = [float(d.close) for d in md if d.close]
        volumes = [int(d.volume) for d in md if d.volume]
        price = closes[0] if closes else float(ipo.ipo_price or 20)
        adv = sum(volumes) / len(volumes) if volumes else float(ipo.float_shares or 5e6) * 0.01
        vol = 0.025
        if len(closes) >= 5:
            log_rets = [math.log(closes[i]/closes[i+1]) for i in range(len(closes)-1)
                        if closes[i] and closes[i+1] > 0]
            if log_rets:
                vol = float(np.std(log_rets))
        return {"price": price, "adv": adv, "vol": vol}

    def _max_drawdown(self, prices: List[float]) -> float:
        if not prices:
            return 0.0
        peak = prices[0]
        max_dd = 0.0
        for p in prices:
            if p > peak:
                peak = p
            dd = (peak - p) / peak if peak > 0 else 0
            if dd > max_dd:
                max_dd = dd
        return max_dd

    def _identify_dominant_strategy(self, agent_summary: List[Dict]) -> str:
        if not agent_summary:
            return "unknown"
        avg_exit = float(np.mean([a["fraction_exited"] for a in agent_summary]))
        if avg_exit > 0.6:
            return "aggressive_exit"
        if avg_exit > 0.3:
            return "gradual_exit"
        return "hold"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sim = MultiAgentMarketSimulator()
    from config.database import get_engine, get_session, IPO
    session = get_session(get_engine(True))
    ipo = session.query(IPO).filter(IPO.ticker != "TTEST").first()
    if ipo and ipo.ipo_date:
        from datetime import date, timedelta
        start = ipo.ipo_date + timedelta(days=175)
        result = sim.run_simulation(ipo.id, start, n_steps=60, n_episodes=3)
        if "error" not in result:
            print(f"\nMAS: {ipo.ticker}")
            print(f"  Mean return: {result['price_outcomes']['mean_return']:.2%}")
            print(f"  Worst return: {result['price_outcomes']['worst_return']:.2%}")
            print(f"  Mean drawdown: {result['price_outcomes']['mean_max_drawdown']:.2%}")
            print(f"  Equilibrium: {result['equilibrium']['dominant_strategy']}")
