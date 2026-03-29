"""
Velmora Database Models — SQLAlchemy ORM
Supports PostgreSQL (production) and SQLite (development)
"""

from datetime import datetime
from sqlalchemy import (
    create_engine, Column, String, Float, Integer, Boolean,
    DateTime, Date, Text, ForeignKey, Index, UniqueConstraint,
    Numeric, BigInteger, Enum
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy import JSON
import enum
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config.settings import SQLITE_URL, DATABASE_URL

Base = declarative_base()


class HolderType(enum.Enum):
    vc = "vc"
    pe = "pe"
    hedge_fund = "hedge_fund"
    mutual_fund = "mutual_fund"
    insider = "insider"
    corporate = "corporate"
    unknown = "unknown"


class LockupType(enum.Enum):
    uniform = "uniform"
    staged = "staged"
    custom = "custom"
    none = "none"


# ─── Core Tables ─────────────────────────────────────────────────────────────

class IPO(Base):
    __tablename__ = "ipos"

    id = Column(String(20), primary_key=True)              # CIK or internal ID
    ticker = Column(String(12), nullable=False, index=True)
    company_name = Column(String(256))
    exchange = Column(String(16))                           # NASDAQ, NYSE, etc.
    ipo_date = Column(Date, nullable=False, index=True)
    ipo_price = Column(Numeric(12, 4))
    shares_offered = Column(BigInteger)
    shares_outstanding = Column(BigInteger)
    float_shares = Column(BigInteger)
    market_cap_ipo = Column(Numeric(20, 2))
    proceeds_usd = Column(Numeric(20, 2))
    sector = Column(String(64), index=True)
    industry = Column(String(128))
    sic_code = Column(String(8))
    cik = Column(String(16), unique=True, index=True)
    s1_filing_date = Column(Date)
    underwriter = Column(String(256))
    is_spac = Column(Boolean, default=False)
    country = Column(String(64))
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    holders = relationship("OwnershipRecord", back_populates="ipo")
    lockups = relationship("LockupEvent", back_populates="ipo")
    market_data = relationship("MarketDataPoint", back_populates="ipo")

    __table_args__ = (
        Index("ix_ipos_date_sector", "ipo_date", "sector"),
    )


class Holder(Base):
    __tablename__ = "holders"

    id = Column(String(32), primary_key=True)              # CIK or normalized name hash
    name = Column(String(256), nullable=False, index=True)
    holder_type = Column(String(32), index=True)
    cik = Column(String(16), index=True)                   # SEC CIK if institutional
    aum_usd = Column(Numeric(20, 2))
    founded_year = Column(Integer)
    headquarters = Column(String(128))
    is_insider = Column(Boolean, default=False)
    historical_ipo_count = Column(Integer, default=0)
    avg_holding_days = Column(Float)
    exit_speed_score = Column(Float)                       # 0-1, higher = faster exits
    created_at = Column(DateTime, default=datetime.utcnow)

    ownership_records = relationship("OwnershipRecord", back_populates="holder")

    __table_args__ = (
        Index("ix_holders_type", "holder_type"),
    )


class OwnershipRecord(Base):
    __tablename__ = "ownership_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ipo_id = Column(String(20), ForeignKey("ipos.id"), nullable=False, index=True)
    holder_id = Column(String(32), ForeignKey("holders.id"), nullable=False, index=True)
    report_date = Column(Date, nullable=False, index=True)
    filing_type = Column(String(16))                       # 13F, S-1, etc.
    shares_held = Column(BigInteger)
    value_usd = Column(Numeric(20, 2))
    pct_shares_outstanding = Column(Float)
    pct_float = Column(Float)
    change_shares = Column(BigInteger)                     # vs prior quarter
    change_pct = Column(Float)
    is_new_position = Column(Boolean, default=False)
    is_closed_position = Column(Boolean, default=False)
    quarter = Column(String(8))                            # e.g., "2023Q1"
    created_at = Column(DateTime, default=datetime.utcnow)

    ipo = relationship("IPO", back_populates="holders")
    holder = relationship("Holder", back_populates="ownership_records")

    __table_args__ = (
        Index("ix_ownership_ipo_holder_date", "ipo_id", "holder_id", "report_date"),
        UniqueConstraint("ipo_id", "holder_id", "report_date", name="uq_ownership_snapshot"),
    )


class LockupEvent(Base):
    __tablename__ = "lockups"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ipo_id = Column(String(20), ForeignKey("ipos.id"), nullable=False, index=True)
    lockup_type = Column(String(16))
    expiry_date = Column(Date, nullable=False, index=True)
    shares_unlocking = Column(BigInteger)
    pct_float_unlocking = Column(Float)
    holder_category = Column(String(32))                   # insider, vc, pe, etc.
    source = Column(String(64))                            # S-1, prospectus, filing
    actual_selling_detected = Column(Boolean)              # post-hoc ground truth
    days_after_ipo = Column(Integer)
    created_at = Column(DateTime, default=datetime.utcnow)

    ipo = relationship("IPO", back_populates="lockups")

    __table_args__ = (
        Index("ix_lockups_expiry", "expiry_date"),
        Index("ix_lockups_ipo_expiry", "ipo_id", "expiry_date"),
    )


class MarketDataPoint(Base):
    __tablename__ = "market_data"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ipo_id = Column(String(20), ForeignKey("ipos.id"), nullable=False, index=True)
    date = Column(Date, nullable=False, index=True)
    open = Column(Numeric(12, 4))
    high = Column(Numeric(12, 4))
    low = Column(Numeric(12, 4))
    close = Column(Numeric(12, 4))
    adj_close = Column(Numeric(12, 4))
    volume = Column(BigInteger)
    vwap = Column(Numeric(12, 4))
    turnover_pct = Column(Float)                           # volume / float
    price_vs_ipo = Column(Float)                           # (close - ipo_price) / ipo_price

    ipo = relationship("IPO", back_populates="market_data")

    __table_args__ = (
        UniqueConstraint("ipo_id", "date", name="uq_market_ipo_date"),
        Index("ix_market_date", "date"),
    )


class MacroSnapshot(Base):
    """Daily macro regime features (VIX, SPY returns, etc.)"""
    __tablename__ = "macro_snapshots"

    date = Column(Date, primary_key=True)
    vix_close = Column(Float)
    spy_return_1d = Column(Float)
    spy_return_5d = Column(Float)
    spy_return_20d = Column(Float)
    qqq_return_20d = Column(Float)
    russell_return_20d = Column(Float)
    fed_funds_rate = Column(Float)
    yield_10y = Column(Float)
    credit_spread_hy = Column(Float)
    market_regime = Column(String(16))                     # bull / bear / neutral
    created_at = Column(DateTime, default=datetime.utcnow)


class PredictionRecord(Base):
    """Stores model predictions for backtesting and monitoring"""
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ipo_id = Column(String(20), ForeignKey("ipos.id"), nullable=False)
    holder_id = Column(String(32), ForeignKey("holders.id"))
    prediction_date = Column(Date, nullable=False)
    model_version = Column(String(32))
    horizon_days = Column(Integer)
    exit_prob_30d = Column(Float)
    exit_prob_90d = Column(Float)
    exit_prob_180d = Column(Float)
    hpi_score = Column(Float)
    fragility_score = Column(Float)
    supply_pressure_days = Column(Float)
    actual_exit_30d = Column(Boolean)
    actual_exit_90d = Column(Boolean)
    actual_exit_180d = Column(Boolean)
    created_at = Column(DateTime, default=datetime.utcnow)


# ─── DB Engine Factory ────────────────────────────────────────────────────────

def get_engine(use_sqlite: bool = True):
    """Return SQLAlchemy engine. SQLite by default for portability."""
    url = SQLITE_URL if use_sqlite else DATABASE_URL
    engine = create_engine(
        url,
        echo=False,
        pool_pre_ping=True,
        connect_args={"check_same_thread": False} if use_sqlite else {},
    )
    return engine


def get_session(engine=None):
    if engine is None:
        engine = get_engine()
    Session = sessionmaker(bind=engine)
    return Session()


def init_db(engine=None):
    """Create all tables."""
    if engine is None:
        engine = get_engine()
    Base.metadata.create_all(engine)
    print(f"[DB] Tables initialized on: {engine.url}")
    return engine
