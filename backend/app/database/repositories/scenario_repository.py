from typing import Optional, List
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update

from app.database.models import Scenario, SessionStatus


class ScenarioRepository:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def create(self, scenario_data: dict) -> Scenario:
        scenario = Scenario(**scenario_data)
        self.db.add(scenario)
        await self.db.flush()
        await self.db.refresh(scenario)
        return scenario

    async def get_by_id(self, scenario_id: str) -> Optional[Scenario]:
        result = await self.db.execute(
            select(Scenario).where(Scenario.id == scenario_id)
        )
        return result.scalar_one_or_none()

    async def get_for_ipo(self, ipo_id: str) -> List[Scenario]:
        result = await self.db.execute(
            select(Scenario)
            .where(Scenario.ipo_id == ipo_id)
            .order_by(Scenario.created_at.desc())
        )
        return list(result.scalars().all())

    async def save_result(self, scenario_id: str, result_metrics: dict) -> None:
        await self.db.execute(
            update(Scenario)
            .where(Scenario.id == scenario_id)
            .values(result_metrics=result_metrics, status=SessionStatus.COMPLETED)
        )

    async def update_status(self, scenario_id: str, status: SessionStatus, **kwargs) -> None:
        await self.db.execute(
            update(Scenario)
            .where(Scenario.id == scenario_id)
            .values(status=status, **kwargs)
        )
