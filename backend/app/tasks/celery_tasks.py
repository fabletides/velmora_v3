"""
Celery background workers for heavy ML tasks.

Workers run asynchronously so the API can return immediately.
Results are persisted to PostgreSQL when complete.
"""
import asyncio
from celery import Celery
from sqlalchemy.orm import Session
from sqlalchemy import create_engine, update

from app.config import get_settings

settings = get_settings()

celery_app = Celery(
    "ipo_analytics",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
)

# Synchronous DB engine for Celery workers (no asyncpg in worker threads)
sync_engine = create_engine(settings.SYNC_DATABASE_URL)


def _run_async(coro):
    """Run an async coroutine in a synchronous Celery task."""
    return asyncio.get_event_loop().run_until_complete(coro)


@celery_app.task(bind=True, name="tasks.run_montecarlo", max_retries=2)
def run_montecarlo_task(self, sim_id: str, ipo_id: str, num_simulations: int,
                        horizon_days: int, extra_params: dict = None):
    from app.ml_client import ml_service_client as ml
    from app.database.models import SimulationResult, SessionStatus
    from datetime import datetime

    try:
        with Session(sync_engine) as db:
            db.execute(
                update(SimulationResult)
                .where(SimulationResult.id == sim_id)
                .values(status=SessionStatus.RUNNING, started_at=datetime.utcnow())
            )
            db.commit()

        result = _run_async(
            ml.run_monte_carlo_simulation(
                ipo_id=ipo_id,
                num_simulations=num_simulations,
                horizon_days=horizon_days,
                extra_params=extra_params,
            )
        )

        with Session(sync_engine) as db:
            db.execute(
                update(SimulationResult)
                .where(SimulationResult.id == sim_id)
                .values(
                    status=SessionStatus.COMPLETED,
                    summary=result.summary,
                    paths=result.paths,
                    percentiles=result.percentiles,
                    completed_at=datetime.utcnow(),
                )
            )
            db.commit()

        return {"sim_id": sim_id, "status": "completed"}

    except Exception as exc:
        from app.database.models import SimulationResult, SessionStatus
        with Session(sync_engine) as db:
            db.execute(
                update(SimulationResult)
                .where(SimulationResult.id == sim_id)
                .values(status=SessionStatus.FAILED, error_message=str(exc))
            )
            db.commit()
        raise self.retry(exc=exc, countdown=5)


@celery_app.task(bind=True, name="tasks.run_agent_simulation", max_retries=2)
def run_agent_simulation_task(self, sim_id: str, ipo_id: str,
                               num_agents: int, extra_params: dict = None):
    from app.ml_client import ml_service_client as ml
    from app.database.models import SimulationResult, SessionStatus
    from datetime import datetime

    try:
        with Session(sync_engine) as db:
            db.execute(
                update(SimulationResult)
                .where(SimulationResult.id == sim_id)
                .values(status=SessionStatus.RUNNING, started_at=datetime.utcnow())
            )
            db.commit()

        result = _run_async(
            ml.run_agent_simulation(
                ipo_id=ipo_id,
                num_agents=num_agents,
                extra_params=extra_params,
            )
        )

        with Session(sync_engine) as db:
            db.execute(
                update(SimulationResult)
                .where(SimulationResult.id == sim_id)
                .values(
                    status=SessionStatus.COMPLETED,
                    summary=result.final_state,
                    paths=result.selling_timeline,
                    percentiles={},
                    completed_at=datetime.utcnow(),
                )
            )
            db.commit()

        return {"sim_id": sim_id, "status": "completed"}

    except Exception as exc:
        from app.database.models import SimulationResult, SessionStatus
        with Session(sync_engine) as db:
            db.execute(
                update(SimulationResult)
                .where(SimulationResult.id == sim_id)
                .values(status=SessionStatus.FAILED, error_message=str(exc))
            )
            db.commit()
        raise self.retry(exc=exc, countdown=5)


@celery_app.task(bind=True, name="tasks.run_temporal_forecast")
def run_temporal_forecast_task(self, ipo_id: str, horizon_days: int = 90):
    """
    Background task for temporal forecasting.
    Results are stored in analysis_results table linked to a session.
    """
    from app.ml_client import ml_service_client as ml

    result = _run_async(ml.get_temporal_forecast(ipo_id=ipo_id, horizon_days=horizon_days))
    return {
        "ipo_id": ipo_id,
        "forecast_points": result.forecast_points,
        "model_version": result.model_version,
    }
