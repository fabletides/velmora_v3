from typing import Optional, List
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update
from datetime import datetime

from app.database.models import SimulationResult, SessionStatus, SimulationType


class SimulationRepository:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def create(self, ipo_id: str, sim_type: SimulationType, parameters: dict = None) -> SimulationResult:
        sim = SimulationResult(
            ipo_id=ipo_id,
            simulation_type=sim_type,
            parameters=parameters or {},
        )
        self.db.add(sim)
        await self.db.flush()
        await self.db.refresh(sim)
        return sim

    async def get_by_id(self, sim_id: str) -> Optional[SimulationResult]:
        result = await self.db.execute(
            select(SimulationResult).where(SimulationResult.id == sim_id)
        )
        return result.scalar_one_or_none()

    async def get_by_task_id(self, task_id: str) -> Optional[SimulationResult]:
        result = await self.db.execute(
            select(SimulationResult).where(SimulationResult.celery_task_id == task_id)
        )
        return result.scalar_one_or_none()

    async def get_for_ipo(self, ipo_id: str, sim_type: SimulationType = None) -> List[SimulationResult]:
        q = select(SimulationResult).where(SimulationResult.ipo_id == ipo_id)
        if sim_type:
            q = q.where(SimulationResult.simulation_type == sim_type)
        result = await self.db.execute(q.order_by(SimulationResult.created_at.desc()))
        return list(result.scalars().all())

    async def update_status(self, sim_id: str, status: SessionStatus, **kwargs) -> None:
        values = {"status": status, **kwargs}
        if status == SessionStatus.RUNNING:
            values["started_at"] = datetime.utcnow()
        elif status in (SessionStatus.COMPLETED, SessionStatus.FAILED):
            values["completed_at"] = datetime.utcnow()
        await self.db.execute(
            update(SimulationResult).where(SimulationResult.id == sim_id).values(**values)
        )

    async def save_results(self, sim_id: str, summary: dict, paths: list, percentiles: dict) -> None:
        await self.db.execute(
            update(SimulationResult)
            .where(SimulationResult.id == sim_id)
            .values(
                summary=summary,
                paths=paths,
                percentiles=percentiles,
                status=SessionStatus.COMPLETED,
                completed_at=datetime.utcnow(),
            )
        )
