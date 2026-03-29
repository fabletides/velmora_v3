from typing import List
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.database import get_db
from app.services.ipo_service import IPOService
from app.schemas.ipo_schema import (
    IPOCreate, IPOUpdate, IPOListItem, IPOResponse, HolderCreate, HolderResponse
)

router = APIRouter(prefix="/api/ipos", tags=["IPOs"])


@router.get("", response_model=List[IPOListItem], summary="List all IPOs")
async def list_ipos(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
):
    """Return a paginated list of all tracked IPOs."""
    service = IPOService(db)
    return await service.list_ipos(skip=skip, limit=limit)


@router.get("/{ipo_id}", response_model=IPOResponse, summary="Get IPO details")
async def get_ipo(ipo_id: str, db: AsyncSession = Depends(get_db)):
    """Return full IPO details including institutional holders."""
    service = IPOService(db)
    ipo = await service.get_ipo(ipo_id)
    if not ipo:
        raise HTTPException(status_code=404, detail=f"IPO '{ipo_id}' not found")
    return ipo


@router.post("", response_model=IPOResponse, status_code=201, summary="Create IPO")
async def create_ipo(payload: IPOCreate, db: AsyncSession = Depends(get_db)):
    """Register a new IPO for tracking."""
    service = IPOService(db)
    return await service.create_ipo(payload)


@router.patch("/{ipo_id}", response_model=IPOResponse, summary="Update IPO")
async def update_ipo(ipo_id: str, payload: IPOUpdate, db: AsyncSession = Depends(get_db)):
    """Update IPO metadata."""
    service = IPOService(db)
    ipo = await service.update_ipo(ipo_id, payload)
    if not ipo:
        raise HTTPException(status_code=404, detail=f"IPO '{ipo_id}' not found")
    return ipo


@router.get("/{ipo_id}/holders", response_model=List[HolderResponse], summary="List holders")
async def get_holders(ipo_id: str, db: AsyncSession = Depends(get_db)):
    """Return all institutional holders for an IPO."""
    service = IPOService(db)
    return await service.get_holders(ipo_id)


@router.post("/{ipo_id}/holders", response_model=HolderResponse, status_code=201,
             summary="Add holder")
async def add_holder(ipo_id: str, payload: HolderCreate, db: AsyncSession = Depends(get_db)):
    """Add an institutional holder record to an IPO."""
    payload.ipo_id = ipo_id
    service = IPOService(db)
    return await service.add_holder(payload)
