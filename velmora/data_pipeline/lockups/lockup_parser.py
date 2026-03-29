"""
Lock-up Event Parser
Parses and normalizes lock-up expiration events from:
1. SEC S-1 filings (already extracted by s1_parser)
2. Prospectus supplements
3. Known lock-up databases

Computes:
- Lock-up expiry dates
- Volume unlocking per tranche
- Clustering of lock-up events
"""

import logging
import re
from datetime import date, datetime, timedelta
from typing import Optional, Dict, List, Tuple
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config.settings import PROCESSED_DIR
from config.database import get_engine, get_session, init_db, IPO, LockupEvent

logger = logging.getLogger(__name__)


class LockupParser:
    """
    Builds lock-up event database from IPO records and S-1 parsed data.
    """

    # Standard lock-up periods (in days) by holder category
    # Based on typical IPO structure in US markets
    STANDARD_LOCKUPS = {
        "insider": 180,       # SEC Rule 144 compliance
        "vc": 180,
        "pe": 180,
        "employee": 180,
        "underwriter": 25,    # Quiet period
        "early_investor": 180,
    }

    # Distribution of how much is released at each tranche (staged lockup)
    STAGED_LOCKUP_TEMPLATES = {
        "standard_180": [
            {"days": 180, "pct": 1.0},
        ],
        "staged_2tranche": [
            {"days": 90, "pct": 0.25},
            {"days": 180, "pct": 0.75},
        ],
        "staged_3tranche": [
            {"days": 90, "pct": 0.20},
            {"days": 180, "pct": 0.40},
            {"days": 365, "pct": 0.40},
        ],
        "spac": [
            {"days": 180, "pct": 1.0},
        ],
    }

    def __init__(self, use_sqlite: bool = True):
        self.engine = get_engine(use_sqlite)
        init_db(self.engine)
        self.session = get_session(self.engine)

    def compute_lockup_expiry(self, ipo_date: date, lockup_days: int) -> date:
        """Compute lockup expiry accounting for weekends/holidays (simplified)."""
        expiry = ipo_date + timedelta(days=lockup_days)
        # If expiry falls on a weekend, move to next Monday
        if expiry.weekday() == 5:  # Saturday
            expiry += timedelta(days=2)
        elif expiry.weekday() == 6:  # Sunday
            expiry += timedelta(days=1)
        return expiry

    def build_lockup_events_for_ipo(
        self,
        ipo: IPO,
        lockup_days: Optional[int] = None,
        lockup_pct: Optional[float] = None,
        lockup_type: str = "uniform",
        staged_tranches: Optional[List[Dict]] = None,
    ) -> List[LockupEvent]:
        """
        Create lock-up event records for a single IPO.
        """
        events = []
        ipo_date = ipo.ipo_date

        if not ipo_date:
            return events

        # Default lock-up if not specified
        if lockup_days is None:
            lockup_days = 180

        if lockup_type == "staged" and staged_tranches:
            # Build events for each tranche
            for tranche in staged_tranches:
                expiry = self.compute_lockup_expiry(ipo_date, tranche["days"])
                shares_unlocking = None
                if ipo.float_shares and tranche.get("pct"):
                    shares_unlocking = int(ipo.float_shares * (lockup_pct or 0.80) * tranche["pct"])

                event = LockupEvent(
                    ipo_id=ipo.id,
                    lockup_type="staged",
                    expiry_date=expiry,
                    shares_unlocking=shares_unlocking,
                    pct_float_unlocking=(lockup_pct or 0.80) * tranche["pct"],
                    holder_category="insider_vc",
                    source="S-1 filing (staged)",
                    days_after_ipo=tranche["days"],
                )
                events.append(event)
        else:
            # Standard uniform lock-up
            expiry = self.compute_lockup_expiry(ipo_date, lockup_days)
            shares_unlocking = None
            if ipo.float_shares:
                shares_unlocking = int(ipo.float_shares * (lockup_pct or 0.80))

            event = LockupEvent(
                ipo_id=ipo.id,
                lockup_type="uniform",
                expiry_date=expiry,
                shares_unlocking=shares_unlocking,
                pct_float_unlocking=lockup_pct or 0.80,
                holder_category="insider_vc",
                source="S-1 filing",
                days_after_ipo=lockup_days,
            )
            events.append(event)

        # Always add a short underwriter lockup (quiet period)
        quiet_period = LockupEvent(
            ipo_id=ipo.id,
            lockup_type="uniform",
            expiry_date=self.compute_lockup_expiry(ipo_date, 25),
            shares_unlocking=None,
            pct_float_unlocking=0.0,
            holder_category="underwriter",
            source="Regulatory (quiet period)",
            days_after_ipo=25,
        )
        events.append(quiet_period)

        return events

    def backfill_lockups_for_all_ipos(self) -> int:
        """
        For all IPOs in DB that don't have lockup events, create default ones.
        """
        ipos = self.session.query(IPO).all()
        total = 0

        for ipo in ipos:
            existing = self.session.query(LockupEvent).filter_by(ipo_id=ipo.id).count()
            if existing > 0:
                continue

            events = self.build_lockup_events_for_ipo(ipo)
            for e in events:
                self.session.add(e)
            total += len(events)

        self.session.commit()
        logger.info(f"[Lockup] Created {total} lockup events for {len(ipos)} IPOs")
        return total

    def compute_lockup_clustering_score(
        self, ipo_id: str, window_days: int = 30
    ) -> float:
        """
        Compute lockup clustering score for an IPO.
        Measures how many other IPOs have lock-ups expiring in the same window.
        High clustering = more supply pressure from multiple IPOs simultaneously.

        Returns: 0–1 (1 = maximum clustering)
        """
        lockup = (
            self.session.query(LockupEvent)
            .filter_by(ipo_id=ipo_id)
            .filter(LockupEvent.holder_category != "underwriter")
            .first()
        )
        if not lockup or not lockup.expiry_date:
            return 0.0

        expiry = lockup.expiry_date
        window_start = expiry - timedelta(days=window_days // 2)
        window_end = expiry + timedelta(days=window_days // 2)

        # Count concurrent lock-up expirations
        concurrent = (
            self.session.query(LockupEvent)
            .filter(LockupEvent.expiry_date.between(window_start, window_end))
            .filter(LockupEvent.ipo_id != ipo_id)
            .filter(LockupEvent.holder_category != "underwriter")
            .count()
        )

        # Normalize: 0 concurrent → 0, 10+ concurrent → 1.0
        return min(1.0, concurrent / 10.0)

    def compute_days_until_lockup(self, ipo_id: str, as_of_date: date) -> Optional[int]:
        """Days until the next lockup expiry for an IPO."""
        next_lockup = (
            self.session.query(LockupEvent)
            .filter(
                LockupEvent.ipo_id == ipo_id,
                LockupEvent.expiry_date >= as_of_date,
                LockupEvent.holder_category != "underwriter",
            )
            .order_by(LockupEvent.expiry_date)
            .first()
        )
        if next_lockup and next_lockup.expiry_date:
            return (next_lockup.expiry_date - as_of_date).days
        return None

    def compute_lockup_timing_factor(self, days_until_expiry: Optional[int]) -> float:
        """
        Timing factor t_i for HPI calculation.
        Pressure is highest just before lock-up expiry.

        Returns 0–1:
          1.0 = expiry today or past
          0.8 = within 30 days
          0.5 = 30–90 days
          0.2 = 90–180 days
          0.1 = >180 days
        """
        if days_until_expiry is None:
            return 0.2
        if days_until_expiry <= 0:
            return 1.0
        if days_until_expiry <= 30:
            return 0.80 + 0.20 * (1 - days_until_expiry / 30)
        if days_until_expiry <= 90:
            return 0.50 + 0.30 * (1 - (days_until_expiry - 30) / 60)
        if days_until_expiry <= 180:
            return 0.20 + 0.30 * (1 - (days_until_expiry - 90) / 90)
        return 0.10

    def get_lockup_summary(self, ipo_id: str) -> Dict:
        """Summarize lock-up events for an IPO."""
        lockups = (
            self.session.query(LockupEvent)
            .filter_by(ipo_id=ipo_id)
            .all()
        )
        if not lockups:
            return {"ipo_id": ipo_id, "count": 0}

        return {
            "ipo_id": ipo_id,
            "count": len(lockups),
            "events": [
                {
                    "expiry_date": str(l.expiry_date),
                    "days_after_ipo": l.days_after_ipo,
                    "pct_float": l.pct_float_unlocking,
                    "holder_category": l.holder_category,
                    "lockup_type": l.lockup_type,
                }
                for l in lockups
            ],
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = LockupParser()
    n = parser.backfill_lockups_for_all_ipos()
    print(f"Created {n} lockup events")
