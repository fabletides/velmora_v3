from sqlalchemy.ext.asyncio import AsyncSession

from app.database.repositories import SimulationRepository
from app.database.models import SessionStatus, SimulationType
from app.ml_client import ml_service_client as ml
from app.schemas.simulation_schema import MonteCarloRequest, AgentSimulationRequest
from app.utils.logger import get_logger

logger = get_logger(__name__)


class SimulationService:
    def __init__(self, db: AsyncSession):
        self.repo = SimulationRepository(db)

    async def run_montecarlo(self, request: MonteCarloRequest):
        sim = await self.repo.create(
            ipo_id=request.ipo_id,
            sim_type=SimulationType.MONTE_CARLO,
            parameters=request.model_dump(exclude={"ipo_id", "run_async"}),
        )

        if request.run_async:
            from app.tasks.celery_tasks import run_montecarlo_task
            task = run_montecarlo_task.delay(
                sim_id=sim.id,
                ipo_id=request.ipo_id,
                num_simulations=request.num_simulations,
                horizon_days=request.horizon_days,
                extra_params=request.extra_params,
            )
            await self.repo.update_status(sim.id, SessionStatus.PENDING, celery_task_id=task.id)
            return {"simulation_id": sim.id, "task_id": task.id, "status": "queued"}

        # Synchronous path
        await self.repo.update_status(sim.id, SessionStatus.RUNNING)
        try:
            result = await ml.run_monte_carlo_simulation(
                ipo_id=request.ipo_id,
                num_simulations=request.num_simulations,
                horizon_days=request.horizon_days,
                extra_params=request.extra_params,
            )
            await self.repo.save_results(
                sim.id,
                summary=result.summary,
                paths=result.paths,
                percentiles=result.percentiles,
            )
            return {
                "simulation_id": sim.id,
                "status": "completed",
                "summary": result.summary,
                "percentiles": result.percentiles,
            }
        except Exception as exc:
            await self.repo.update_status(sim.id, SessionStatus.FAILED, error_message=str(exc))
            raise

    async def run_agents(self, request: AgentSimulationRequest):
        sim = await self.repo.create(
            ipo_id=request.ipo_id,
            sim_type=SimulationType.AGENT,
            parameters=request.model_dump(exclude={"ipo_id", "run_async"}),
        )

        if request.run_async:
            from app.tasks.celery_tasks import run_agent_simulation_task
            task = run_agent_simulation_task.delay(
                sim_id=sim.id,
                ipo_id=request.ipo_id,
                num_agents=request.num_agents,
                extra_params=request.extra_params,
            )
            await self.repo.update_status(sim.id, SessionStatus.PENDING, celery_task_id=task.id)
            return {"simulation_id": sim.id, "task_id": task.id, "status": "queued"}

        # Synchronous path
        await self.repo.update_status(sim.id, SessionStatus.RUNNING)
        try:
            result = await ml.run_agent_simulation(
                ipo_id=request.ipo_id,
                num_agents=request.num_agents,
                extra_params=request.extra_params,
            )
            await self.repo.save_results(
                sim.id,
                summary=result.final_state,
                paths=result.selling_timeline,
                percentiles={},
            )
            return {
                "simulation_id": sim.id,
                "status": "completed",
                "selling_timeline": result.selling_timeline,
                "final_state": result.final_state,
            }
        except Exception as exc:
            await self.repo.update_status(sim.id, SessionStatus.FAILED, error_message=str(exc))
            raise

    async def get_simulation(self, sim_id: str):
        return await self.repo.get_by_id(sim_id)

    async def list_simulations(self, ipo_id: str, sim_type: SimulationType = None):
        return await self.repo.get_for_ipo(ipo_id, sim_type)
