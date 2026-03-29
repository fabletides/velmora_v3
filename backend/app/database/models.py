from datetime import datetime
from sqlalchemy import (
    Column, String, Integer, Float, Boolean, DateTime,
    ForeignKey, JSON, Text, Enum as SAEnum
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship
import uuid
import enum

from app.database.database import Base


def gen_uuid():
    return str(uuid.uuid4())


class IPOStatus(str, enum.Enum):
    PENDING = "pending"
    ACTIVE = "active"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class SessionStatus(str, enum.Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class SimulationType(str, enum.Enum):
    MONTE_CARLO = "monte_carlo"
    AGENT = "agent"


class IPO(Base):
    __tablename__ = "ipos"

    id = Column(String, primary_key=True, default=gen_uuid)
    ticker = Column(String(20), nullable=False, unique=True, index=True)
    company_name = Column(String(255), nullable=False)
    ipo_date = Column(DateTime, nullable=False)
    offer_price = Column(Float, nullable=False)
    shares_offered = Column(Integer, nullable=False)
    exchange = Column(String(50))
    sector = Column(String(100))
    status = Column(SAEnum(IPOStatus), default=IPOStatus.ACTIVE, nullable=False)
    metadata_ = Column("metadata", JSON, default=dict)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    holders = relationship("Holder", back_populates="ipo", cascade="all, delete-orphan")
    analysis_sessions = relationship("AnalysisSession", back_populates="ipo", cascade="all, delete-orphan")
    scenarios = relationship("Scenario", back_populates="ipo", cascade="all, delete-orphan")


class Holder(Base):
    __tablename__ = "holders"

    id = Column(String, primary_key=True, default=gen_uuid)
    ipo_id = Column(String, ForeignKey("ipos.id", ondelete="CASCADE"), nullable=False, index=True)
    institution_name = Column(String(255), nullable=False)
    shares_held = Column(Integer, nullable=False, default=0)
    percent_ownership = Column(Float, default=0.0)
    avg_cost_basis = Column(Float)
    lockup_expiry = Column(DateTime)
    holder_type = Column(String(50))  # e.g. hedge_fund, mutual_fund, pension
    is_insider = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    ipo = relationship("IPO", back_populates="holders")


class AnalysisSession(Base):
    __tablename__ = "analysis_sessions"

    id = Column(String, primary_key=True, default=gen_uuid)
    ipo_id = Column(String, ForeignKey("ipos.id", ondelete="CASCADE"), nullable=False, index=True)
    status = Column(SAEnum(SessionStatus), default=SessionStatus.PENDING, nullable=False)
    triggered_by = Column(String(100))  # user id or system
    error_message = Column(Text)
    started_at = Column(DateTime)
    completed_at = Column(DateTime)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    ipo = relationship("IPO", back_populates="analysis_sessions")
    results = relationship("AnalysisResult", back_populates="session", cascade="all, delete-orphan")


class AnalysisResult(Base):
    __tablename__ = "analysis_results"

    id = Column(String, primary_key=True, default=gen_uuid)
    session_id = Column(String, ForeignKey("analysis_sessions.id", ondelete="CASCADE"), nullable=False, index=True)
    ipo_id = Column(String, ForeignKey("ipos.id", ondelete="CASCADE"), nullable=False, index=True)

    # Core ML metrics
    hpi = Column(Float)                    # Holder Pressure Index
    fragility_index = Column(Float)        # Fragility / exit probability
    contagion_risk = Column(Float)         # Contagion risk score
    supply_shock_index = Column(Float)     # Supply shock estimate
    temporal_forecast = Column(JSON)       # Time-series forecast data

    # Raw ML responses stored for auditability
    raw_holder_pressure = Column(JSON)
    raw_fragility = Column(JSON)
    raw_contagion = Column(JSON)

    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    session = relationship("AnalysisSession", back_populates="results")


class SimulationResult(Base):
    __tablename__ = "simulation_results"

    id = Column(String, primary_key=True, default=gen_uuid)
    ipo_id = Column(String, ForeignKey("ipos.id", ondelete="CASCADE"), nullable=False, index=True)
    simulation_type = Column(SAEnum(SimulationType), nullable=False)
    status = Column(SAEnum(SessionStatus), default=SessionStatus.PENDING, nullable=False)
    celery_task_id = Column(String(255))
    parameters = Column(JSON, default=dict)
    summary = Column(JSON, default=dict)
    paths = Column(JSON, default=list)    # Simulation paths/trajectories
    percentiles = Column(JSON, default=dict)
    error_message = Column(Text)
    started_at = Column(DateTime)
    completed_at = Column(DateTime)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class Scenario(Base):
    __tablename__ = "scenarios"

    id = Column(String, primary_key=True, default=gen_uuid)
    ipo_id = Column(String, ForeignKey("ipos.id", ondelete="CASCADE"), nullable=False, index=True)
    name = Column(String(255), nullable=False)
    description = Column(Text)
    scenario_type = Column(String(50), nullable=False)  # holder_exit, lockup_expiry, etc.
    parameters = Column(JSON, default=dict)
    result_metrics = Column(JSON, default=dict)
    status = Column(SAEnum(SessionStatus), default=SessionStatus.PENDING)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    ipo = relationship("IPO", back_populates="scenarios")
