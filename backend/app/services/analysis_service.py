from datetime import datetime
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.repositories import AnalysisRepository
from app.database.models import SessionStatus
from app.ml_client import ml_service_client as ml
from app.schemas.analysis_schema import RunAnalysisRequest, AnalysisResultResponse
from app.utils.logger import get_logger

logger = get_logger(__name__)


class AnalysisService:
    def __init__(self, db: AsyncSession):
        self.repo = AnalysisRepository(db)

    async def run_analysis(self, request: RunAnalysisRequest) -> AnalysisResultResponse:
        # 1. Create analysis session record
        session = await self.repo.create_session(
            ipo_id=request.ipo_id, triggered_by="api"
        )
        await self.repo.update_session_status(session.id, SessionStatus.RUNNING)

        try:
            # 2. Call ML service in parallel (or sequentially for now)
            logger.info("analysis_service.run", session_id=session.id, ipo_id=request.ipo_id)

            holder_pressure = await ml.get_holder_pressure(request.ipo_id)
            fragility = await ml.get_fragility_score(request.ipo_id)
            contagion = await ml.get_contagion_risk(request.ipo_id)

            temporal_forecast = None
            if request.include_forecast:
                forecast = await ml.get_temporal_forecast(
                    request.ipo_id, horizon_days=request.forecast_horizon_days
                )
                temporal_forecast = forecast.forecast_points

            # 3. Store results
            result = await self.repo.save_result({
                "session_id": session.id,
                "ipo_id": request.ipo_id,
                "hpi": holder_pressure.hpi,
                "fragility_index": fragility.fragility_index,
                "contagion_risk": contagion.contagion_risk,
                "supply_shock_index": contagion.supply_shock_index,
                "temporal_forecast": temporal_forecast,
                "raw_holder_pressure": holder_pressure.raw,
                "raw_fragility": fragility.raw,
                "raw_contagion": contagion.raw,
            })

            # 4. Mark session complete
            await self.repo.update_session_status(session.id, SessionStatus.COMPLETED)

            return AnalysisResultResponse(
                session_id=session.id,
                ipo_id=request.ipo_id,
                status=SessionStatus.COMPLETED,
                hpi=result.hpi,
                fragility_index=result.fragility_index,
                contagion_risk=result.contagion_risk,
                supply_shock_index=result.supply_shock_index,
                temporal_forecast=result.temporal_forecast,
                created_at=result.created_at,
            )

        except Exception as exc:
            logger.error("analysis_service.failed", session_id=session.id, error=str(exc))
            await self.repo.update_session_status(
                session.id, SessionStatus.FAILED, error_message=str(exc)
            )
            raise

    async def get_session(self, session_id: str):
        return await self.repo.get_session(session_id)

    async def get_latest_result(self, ipo_id: str):
        return await self.repo.get_latest_result(ipo_id)
