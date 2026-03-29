from typing import Optional, List
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update
from sqlalchemy.orm import selectinload

from app.database.models import AnalysisSession, AnalysisResult, SessionStatus


class AnalysisRepository:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def create_session(self, ipo_id: str, triggered_by: str = "api") -> AnalysisSession:
        session = AnalysisSession(ipo_id=ipo_id, triggered_by=triggered_by)
        self.db.add(session)
        await self.db.flush()
        await self.db.refresh(session)
        return session

    async def get_session(self, session_id: str) -> Optional[AnalysisSession]:
        result = await self.db.execute(
            select(AnalysisSession)
            .options(selectinload(AnalysisSession.results))
            .where(AnalysisSession.id == session_id)
        )
        return result.scalar_one_or_none()

    async def get_sessions_for_ipo(self, ipo_id: str) -> List[AnalysisSession]:
        result = await self.db.execute(
            select(AnalysisSession)
            .where(AnalysisSession.ipo_id == ipo_id)
            .order_by(AnalysisSession.created_at.desc())
        )
        return list(result.scalars().all())

    async def update_session_status(
        self, session_id: str, status: SessionStatus, error_message: str = None
    ) -> None:
        values = {"status": status}
        if error_message:
            values["error_message"] = error_message
        await self.db.execute(
            update(AnalysisSession).where(AnalysisSession.id == session_id).values(**values)
        )

    async def save_result(self, result_data: dict) -> AnalysisResult:
        result = AnalysisResult(**result_data)
        self.db.add(result)
        await self.db.flush()
        await self.db.refresh(result)
        return result

    async def get_latest_result(self, ipo_id: str) -> Optional[AnalysisResult]:
        result = await self.db.execute(
            select(AnalysisResult)
            .where(AnalysisResult.ipo_id == ipo_id)
            .order_by(AnalysisResult.created_at.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()
