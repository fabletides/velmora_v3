from typing import Optional, List
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update
from sqlalchemy.orm import selectinload

from app.database.models import IPO, Holder


class IPORepository:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def get_all(self, skip: int = 0, limit: int = 50) -> List[IPO]:
        result = await self.db.execute(
            select(IPO).offset(skip).limit(limit).order_by(IPO.created_at.desc())
        )
        return list(result.scalars().all())

    async def get_by_id(self, ipo_id: str) -> Optional[IPO]:
        result = await self.db.execute(
            select(IPO)
            .options(selectinload(IPO.holders))
            .where(IPO.id == ipo_id)
        )
        return result.scalar_one_or_none()

    async def get_by_ticker(self, ticker: str) -> Optional[IPO]:
        result = await self.db.execute(
            select(IPO).where(IPO.ticker == ticker.upper())
        )
        return result.scalar_one_or_none()

    async def create(self, ipo_data: dict) -> IPO:
        ipo = IPO(**ipo_data)
        self.db.add(ipo)
        await self.db.flush()
        await self.db.refresh(ipo)
        return ipo

    async def update(self, ipo_id: str, update_data: dict) -> Optional[IPO]:
        await self.db.execute(
            update(IPO).where(IPO.id == ipo_id).values(**update_data)
        )
        return await self.get_by_id(ipo_id)

    async def get_holders(self, ipo_id: str) -> List[Holder]:
        result = await self.db.execute(
            select(Holder).where(Holder.ipo_id == ipo_id).order_by(Holder.shares_held.desc())
        )
        return list(result.scalars().all())

    async def create_holder(self, holder_data: dict) -> Holder:
        holder = Holder(**holder_data)
        self.db.add(holder)
        await self.db.flush()
        await self.db.refresh(holder)
        return holder
