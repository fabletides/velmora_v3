"""
Feature Builder
Constructs the ML feature store from raw database records.

Feature Groups:
1. ISSUER FEATURES     — IPO characteristics
2. HOLDER FEATURES     — Institutional holder attributes
3. OWNERSHIP FEATURES  — Stake, concentration, turnover
4. LOCKUP FEATURES     — Timing, clustering, pct unlocking
5. MARKET FEATURES     — Price action, volatility, liquidity
6. MACRO FEATURES      — VIX, market regime, sector momentum
"""

import logging
import math
from datetime import date, datetime, timedelta
from typing import Optional, Dict, List, Tuple
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config.settings import FEATURES_DIR
from config.database import (
    get_engine, get_session, init_db,
    IPO, Holder, OwnershipRecord, LockupEvent, MarketDataPoint, MacroSnapshot
)
from data_pipeline.lockups.lockup_parser import LockupParser

logger = logging.getLogger(__name__)


class FeatureBuilder:
    """
    Builds feature vectors for ML models.
    Each feature vector is keyed by (ipo_id, holder_id, as_of_date).
    """

    def __init__(self, use_sqlite: bool = True):
        self.engine = get_engine(use_sqlite)
        init_db(self.engine)
        self.session = get_session(self.engine)
        self.lockup_parser = LockupParser(use_sqlite)

    # ── Issuer Features ─────────────────────────────────────────────────────

    def build_issuer_features(self, ipo: IPO, as_of_date: date) -> Dict:
        """Compute issuer-level features for a given date."""
        days_since_ipo = (as_of_date - ipo.ipo_date).days if ipo.ipo_date else None

        # Market cap bin (encoded)
        mktcap = float(ipo.market_cap_ipo or 0)
        mktcap_bucket = (
            0 if mktcap < 300e6 else
            1 if mktcap < 1e9 else
            2 if mktcap < 5e9 else
            3 if mktcap < 20e9 else 4
        )

        sector_encoding = self._encode_sector(ipo.sector or "Unknown")

        return {
            "ipo_price": float(ipo.ipo_price or 0),
            "shares_outstanding": float(ipo.shares_outstanding or 0),
            "float_shares": float(ipo.float_shares or 0),
            "market_cap_usd": mktcap,
            "market_cap_bucket": mktcap_bucket,
            "proceeds_usd": float(ipo.proceeds_usd or 0),
            "days_since_ipo": days_since_ipo or 0,
            "is_spac": int(ipo.is_spac or False),
            **sector_encoding,
        }

    def _encode_sector(self, sector: str) -> Dict:
        """One-hot encode sector."""
        sectors = [
            "Technology", "Healthcare", "Finance", "Consumer",
            "Industrial", "Energy", "Real Estate", "Unknown"
        ]
        encoded = {f"sector_{s.lower()}": 0 for s in sectors}
        key = f"sector_{sector.lower()}"
        if key in encoded:
            encoded[key] = 1
        else:
            encoded["sector_unknown"] = 1
        return encoded

    # ── Holder Features ─────────────────────────────────────────────────────

    def build_holder_features(self, holder: Holder) -> Dict:
        """Compute holder-level features."""
        holder_type_encoding = self._encode_holder_type(holder.holder_type or "unknown")

        return {
            "holder_exit_speed": float(holder.exit_speed_score or 0.45),
            "holder_avg_holding_days": float(holder.avg_holding_days or 360),
            "holder_ipo_participation_count": int(holder.historical_ipo_count or 0),
            "is_insider": int(holder.is_insider or False),
            "holder_aum_usd": math.log1p(float(holder.aum_usd or 0)),
            **holder_type_encoding,
        }

    def _encode_holder_type(self, holder_type: str) -> Dict:
        """One-hot encode holder type."""
        types = ["vc", "pe", "hedge_fund", "mutual_fund", "insider", "corporate", "unknown"]
        encoded = {f"holder_type_{t}": 0 for t in types}
        key = f"holder_type_{holder_type}"
        if key in encoded:
            encoded[key] = 1
        else:
            encoded["holder_type_unknown"] = 1
        return encoded

    # ── Ownership Features ───────────────────────────────────────────────────

    def build_ownership_features(
        self,
        ownership: OwnershipRecord,
        ipo: IPO,
        all_ownership_records: List[OwnershipRecord],
    ) -> Dict:
        """Compute ownership stake and concentration features."""

        # Current stake features
        stake_pct_float = float(ownership.pct_float or 0)
        stake_pct_outstanding = float(ownership.pct_shares_outstanding or 0)
        shares = int(ownership.shares_held or 0)
        value = float(ownership.value_usd or 0)

        # Ownership change
        change_pct = float(ownership.change_pct or 0)
        is_new_position = int(ownership.is_new_position or False)
        is_closed = int(ownership.is_closed_position or False)

        # Concentration metrics
        hhi, top5_pct = self._compute_concentration(all_ownership_records, ipo)

        return {
            "stake_pct_float": stake_pct_float,
            "stake_pct_outstanding": stake_pct_outstanding,
            "log_shares_held": math.log1p(shares),
            "log_value_usd": math.log1p(value),
            "ownership_change_pct": change_pct,
            "is_new_position": is_new_position,
            "is_closed_position": is_closed,
            "herfindahl_index": hhi,
            "top5_ownership_pct": top5_pct,
            "ownership_concentration_bucket": self._concentration_bucket(hhi),
        }

    def _compute_concentration(
        self,
        ownership_records: List[OwnershipRecord],
        ipo: IPO,
    ) -> Tuple[float, float]:
        """
        Compute Herfindahl-Hirschman Index (HHI) of ownership concentration
        and top-5 holder ownership percentage.

        HHI = Σ(share_i)² where share_i = fraction of float held by holder i
        """
        stakes = [float(r.pct_float or 0) for r in ownership_records if r.pct_float]

        if not stakes:
            return 0.0, 0.0

        # HHI (sum of squared market shares)
        hhi = sum(s ** 2 for s in stakes)

        # Top 5 concentration
        top5_pct = sum(sorted(stakes, reverse=True)[:5])

        return min(hhi, 1.0), min(top5_pct, 1.0)

    def _concentration_bucket(self, hhi: float) -> int:
        """Bucket HHI into 0-3 (low to very high concentration)."""
        if hhi < 0.10:
            return 0
        if hhi < 0.25:
            return 1
        if hhi < 0.50:
            return 2
        return 3

    # ── Lock-up Features ────────────────────────────────────────────────────

    def build_lockup_features(self, ipo_id: str, as_of_date: date) -> Dict:
        """Compute lock-up proximity and structure features."""
        days_until = self.lockup_parser.compute_days_until_lockup(ipo_id, as_of_date)
        timing_factor = self.lockup_parser.compute_lockup_timing_factor(days_until)
        clustering = self.lockup_parser.compute_lockup_clustering_score(ipo_id)

        # Get primary lockup event
        lockup = (
            self.session.query(LockupEvent)
            .filter(
                LockupEvent.ipo_id == ipo_id,
                LockupEvent.holder_category != "underwriter",
            )
            .order_by(LockupEvent.expiry_date)
            .first()
        )

        lockup_days_total = lockup.days_after_ipo if lockup else 180
        pct_float_unlocking = float(lockup.pct_float_unlocking or 0.8) if lockup else 0.8
        is_staged = int(lockup.lockup_type == "staged") if lockup else 0

        return {
            "days_until_lockup_expiry": days_until or 999,
            "lockup_timing_factor": timing_factor,
            "lockup_clustering_score": clustering,
            "lockup_days_total": lockup_days_total,
            "pct_float_unlocking": pct_float_unlocking,
            "is_staged_lockup": is_staged,
            "post_lockup": int((days_until or 999) <= 0),
        }

    # ── Market Features ─────────────────────────────────────────────────────

    def build_market_features(self, ipo_id: str, as_of_date: date) -> Dict:
        """Compute market/price features."""
        # Get recent market data
        data_points = (
            self.session.query(MarketDataPoint)
            .filter(
                MarketDataPoint.ipo_id == ipo_id,
                MarketDataPoint.date <= as_of_date,
            )
            .order_by(MarketDataPoint.date.desc())
            .limit(30)
            .all()
        )

        if not data_points:
            return self._empty_market_features()

        latest = data_points[0]
        closes = [float(d.close) for d in data_points if d.close]
        volumes = [int(d.volume) for d in data_points if d.volume]

        # Realized volatility
        realized_vol = 0.0
        if len(closes) >= 5:
            log_returns = [math.log(closes[i] / closes[i+1])
                           for i in range(len(closes)-1)
                           if closes[i] and closes[i+1] and closes[i+1] > 0]
            if log_returns:
                mean_ret = sum(log_returns) / len(log_returns)
                variance = sum((r - mean_ret) ** 2 for r in log_returns) / len(log_returns)
                realized_vol = math.sqrt(variance * 252)

        # Average daily volume
        adv = sum(volumes) / len(volumes) if volumes else 0

        # Price performance
        price_vs_ipo = float(latest.price_vs_ipo or 0)

        # Momentum
        momentum_5d = 0.0
        if len(closes) >= 5:
            momentum_5d = (closes[0] - closes[4]) / closes[4] if closes[4] else 0

        return {
            "close_price": float(latest.close or 0),
            "volume_latest": int(latest.volume or 0),
            "adv_20d": adv,
            "log_adv": math.log1p(adv),
            "realized_vol_20d": realized_vol,
            "price_vs_ipo": price_vs_ipo,
            "momentum_5d": momentum_5d,
            "turnover_pct": float(latest.turnover_pct or 0),
            "is_below_ipo_price": int(price_vs_ipo < 0),
        }

    def _empty_market_features(self) -> Dict:
        return {
            "close_price": 0, "volume_latest": 0, "adv_20d": 0,
            "log_adv": 0, "realized_vol_20d": 0, "price_vs_ipo": 0,
            "momentum_5d": 0, "turnover_pct": 0, "is_below_ipo_price": 0,
        }

    # ── Macro Features ───────────────────────────────────────────────────────

    def build_macro_features(self, as_of_date: date) -> Dict:
        """Extract macro regime features for a date."""
        macro = (
            self.session.query(MacroSnapshot)
            .filter(MacroSnapshot.date <= as_of_date)
            .order_by(MacroSnapshot.date.desc())
            .first()
        )

        if not macro:
            return {
                "vix": 20.0, "spy_return_20d": 0, "qqq_return_20d": 0,
                "yield_10y": 2.5, "market_regime_bull": 0,
                "market_regime_bear": 0, "market_regime_neutral": 1,
            }

        regime = macro.market_regime or "neutral"
        return {
            "vix": float(macro.vix_close or 20),
            "spy_return_20d": float(macro.spy_return_20d or 0),
            "qqq_return_20d": float(macro.qqq_return_20d or 0),
            "yield_10y": float(macro.yield_10y or 2.5),
            "market_regime_bull": int(regime == "bull"),
            "market_regime_bear": int(regime == "bear"),
            "market_regime_neutral": int(regime == "neutral"),
        }

    # ── Full Feature Vector ───────────────────────────────────────────────────

    def build_feature_vector(
        self,
        ipo: IPO,
        holder: Holder,
        ownership: OwnershipRecord,
        all_ownership: List[OwnershipRecord],
        as_of_date: date,
    ) -> Dict:
        """
        Build the complete feature vector for ML models.
        """
        features = {}
        features["ipo_id"] = ipo.id
        features["holder_id"] = holder.id
        features["as_of_date"] = str(as_of_date)

        # Merge all feature groups
        features.update(self.build_issuer_features(ipo, as_of_date))
        features.update(self.build_holder_features(holder))
        features.update(self.build_ownership_features(ownership, ipo, all_ownership))
        features.update(self.build_lockup_features(ipo.id, as_of_date))
        features.update(self.build_market_features(ipo.id, as_of_date))
        features.update(self.build_macro_features(as_of_date))

        return features

    def build_all_features(
        self,
        as_of_dates: Optional[List[date]] = None,
        limit_ipos: int = None,
    ) -> List[Dict]:
        """
        Build feature store for all IPO-holder-date combinations.
        """
        ipos = self.session.query(IPO).all()
        if limit_ipos:
            ipos = ipos[:limit_ipos]

        all_features = []

        for ipo in ipos:
            # Get all ownership records for this IPO
            ownership_records = (
                self.session.query(OwnershipRecord)
                .filter_by(ipo_id=ipo.id)
                .all()
            )

            if not ownership_records:
                continue

            # Group by report date
            from itertools import groupby
            from operator import attrgetter

            sorted_records = sorted(ownership_records, key=lambda r: str(r.report_date))
            by_date = {}
            for r in sorted_records:
                d = str(r.report_date)
                by_date.setdefault(d, []).append(r)

            for date_str, date_records in by_date.items():
                try:
                    as_of = datetime.strptime(date_str[:10], "%Y-%m-%d").date()
                except ValueError:
                    continue

                for record in date_records:
                    holder = (
                        self.session.query(Holder)
                        .filter_by(id=record.holder_id)
                        .first()
                    )
                    if not holder:
                        continue

                    fv = self.build_feature_vector(
                        ipo, holder, record, date_records, as_of
                    )
                    all_features.append(fv)

        logger.info(f"[FeatureBuilder] Built {len(all_features)} feature vectors")
        return all_features

    def save_feature_store(self, features: List[Dict]) -> None:
        """Save feature store to Parquet."""
        try:
            import pandas as pd
            df = pd.DataFrame(features)
            out_path = FEATURES_DIR / "feature_store.parquet"
            df.to_parquet(out_path, index=False)
            logger.info(f"[FeatureBuilder] Saved {len(df)} rows to {out_path}")
        except ImportError:
            import json
            out_path = FEATURES_DIR / "feature_store.json"
            with open(out_path, "w") as f:
                json.dump(features, f, default=str)
            logger.info(f"[FeatureBuilder] Saved {len(features)} rows to {out_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    builder = FeatureBuilder()
    print("[FeatureBuilder] Ready. Call build_all_features() to construct feature store.")
