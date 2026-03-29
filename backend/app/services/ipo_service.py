from typing import List, Optional
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.repositories import IPORepository
from app.database.models import IPO, Holder
from app.schemas.ipo_schema import IPOCreate, IPOUpdate, HolderCreate
from app.utils.logger import get_logger

logger = get_logger(__name__)


class IPOService:
    def __init__(self, db: AsyncSession):
        self.repo = IPORepository(db)

    async def list_ipos(self, skip: int = 0, limit: int = 50) -> List[IPO]:
        return await self.repo.get_all(skip=skip, limit=limit)

    async def get_ipo(self, ipo_id: str) -> Optional[IPO]:
        return await self.repo.get_by_id(ipo_id)

    async def create_ipo(self, payload: IPOCreate) -> IPO:
        data = payload.model_dump(exclude_none=True)
        metadata = data.pop("metadata", {})
        data["metadata_"] = metadata
        data["ticker"] = data["ticker"].upper()
        logger.info("ipo_service.create", ticker=data["ticker"])
        return await self.repo.create(data)

    async def update_ipo(self, ipo_id: str, payload: IPOUpdate) -> Optional[IPO]:
        data = payload.model_dump(exclude_none=True)
        return await self.repo.update(ipo_id, data)

    async def get_holders(self, ipo_id: str) -> List[Holder]:
        return await self.repo.get_holders(ipo_id)

    async def add_holder(self, payload: HolderCreate) -> Holder:
        data = payload.model_dump(exclude_none=True)
        return await self.repo.create_holder(data)
