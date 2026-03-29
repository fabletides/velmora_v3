from datetime import datetime
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from enum import Enum


class IPOStatusEnum(str, Enum):
    PENDING = "pending"
    ACTIVE = "active"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class HolderBase(BaseModel):
    institution_name: str
    shares_held: int
    percent_ownership: float = 0.0
    avg_cost_basis: Optional[float] = None
    lockup_expiry: Optional[datetime] = None
    holder_type: Optional[str] = None
    is_insider: bool = False


class HolderCreate(HolderBase):
    ipo_id: str


class HolderResponse(HolderBase):
    id: str
    ipo_id: str
    created_at: datetime

    class Config:
        from_attributes = True


class IPOBase(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=20)
    company_name: str = Field(..., min_length=1, max_length=255)
    ipo_date: datetime
    offer_price: float = Field(..., gt=0)
    shares_offered: int = Field(..., gt=0)
    exchange: Optional[str] = None
    sector: Optional[str] = None


class IPOCreate(IPOBase):
    metadata: Optional[Dict[str, Any]] = None


class IPOUpdate(BaseModel):
    company_name: Optional[str] = None
    offer_price: Optional[float] = None
    exchange: Optional[str] = None
    sector: Optional[str] = None
    status: Optional[IPOStatusEnum] = None


class IPOListItem(BaseModel):
    id: str
    ticker: str
    company_name: str
    ipo_date: datetime
    offer_price: float
    exchange: Optional[str]
    sector: Optional[str]
    status: str
    created_at: datetime

    class Config:
        from_attributes = True


class IPOResponse(IPOListItem):
    shares_offered: int
    metadata_: Optional[Dict[str, Any]] = Field(None, alias="metadata_")
    holders: List[HolderResponse] = []
    updated_at: Optional[datetime] = None

    class Config:
        from_attributes = True
        populate_by_name = True
