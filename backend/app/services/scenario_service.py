from sqlalchemy.ext.asyncio import AsyncSession

from app.database.repositories import ScenarioRepository
from app.database.models import SessionStatus
from app.ml_client import ml_service_client as ml
from app.schemas.simulation_schema import ScenarioRequest
from app.utils.logger import get_logger

logger = get_logger(__name__)

SUPPORTED_SCENARIO_TYPES = {"holder_exit", "lockup_expiry"}


class ScenarioService:
    def __init__(self, db: AsyncSession):
        self.repo = ScenarioRepository(db)

    async def run_scenario(self, request: ScenarioRequest):
        if request.scenario_type not in SUPPORTED_SCENARIO_TYPES:
            raise ValueError(
                f"Unsupported scenario_type '{request.scenario_type}'. "
                f"Supported: {sorted(SUPPORTED_SCENARIO_TYPES)}"
            )

        scenario = await self.repo.create({
            "ipo_id": request.ipo_id,
            "name": request.name,
            "description": request.description,
            "scenario_type": request.scenario_type,
            "parameters": request.parameters,
            "status": SessionStatus.RUNNING,
        })

        logger.info("scenario_service.run", scenario_id=scenario.id, type=request.scenario_type)

        try:
            result = await ml.run_scenario(
                ipo_id=request.ipo_id,
                scenario_type=request.scenario_type,
                parameters=request.parameters,
            )

            metrics = {
                "hpi": result.updated_hpi,
                "fragility_index": result.updated_fragility,
                "contagion_risk": result.updated_contagion,
                "delta_metrics": result.delta_metrics,
                "narrative": result.narrative,
            }
            await self.repo.save_result(scenario.id, metrics)

            return {
                "scenario_id": scenario.id,
                "ipo_id": request.ipo_id,
                "scenario_type": request.scenario_type,
                "status": "completed",
                "result_metrics": metrics,
            }
        except Exception as exc:
            logger.error("scenario_service.failed", scenario_id=scenario.id, error=str(exc))
            await self.repo.update_status(scenario.id, SessionStatus.FAILED)
            raise

    async def get_scenario(self, scenario_id: str):
        return await self.repo.get_by_id(scenario_id)

    async def list_scenarios(self, ipo_id: str):
        return await self.repo.get_for_ipo(ipo_id)
