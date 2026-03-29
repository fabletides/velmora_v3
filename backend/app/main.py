from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import time

from app.config import get_settings
from app.database.database import init_db
from app.utils.logger import configure_logging, get_logger
from app.api.routes import ipo_routes, analysis_routes, simulation_routes, scenario_routes

settings = get_settings()
configure_logging(debug=settings.APP_DEBUG)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("startup.begin", env=settings.APP_ENV)
    await init_db()
    logger.info("startup.db_ready")
    yield
    logger.info("shutdown")


app = FastAPI(
    title="IPO Analytics Platform — Backend API",
    description=(
        "Backend API for analysing institutional ownership behaviour after IPOs. "
        "Computes selling pressure, institutional exit probability, contagion risk, "
        "and supply shocks via an external ML engine."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ── Middleware ────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_timing(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = round((time.perf_counter() - start) * 1000, 1)
    response.headers["X-Response-Time-Ms"] = str(elapsed)
    logger.debug("http.request", method=request.method, path=request.url.path, ms=elapsed,
                 status=response.status_code)
    return response


# ── Global error handler ──────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error("unhandled_exception", path=request.url.path, error=str(exc))
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "message": str(exc)},
    )


# ── Routes ────────────────────────────────────────────────────

app.include_router(ipo_routes.router)
app.include_router(analysis_routes.router)
app.include_router(simulation_routes.router)
app.include_router(scenario_routes.router)


@app.get("/health", tags=["Health"])
async def health():
    return {"status": "ok", "env": settings.APP_ENV}


@app.get("/", tags=["Root"])
async def root():
    return {
        "service": "IPO Analytics Backend",
        "docs": "/docs",
        "health": "/health",
    }
