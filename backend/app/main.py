"""
Earthquake Guard - FastAPI Backend Entry Point
==============================================
This is the main application file. It initialises the FastAPI app,
registers all route groups (routers), and provides a health-check
endpoint so we can confirm the server is running.

Architecture note
-----------------
We intentionally keep this file thin. All business logic lives in
sub-modules (seismic/, ml/, utils/) so each concern stays isolated
and easy to swap out as the project grows.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.seismic import router as seismic_router

# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Earthquake Guard API",
    description=(
        "Experimental seismic-analysis backend. "
        "Provides endpoints for waveform ingestion, preprocessing, "
        "and (in future stages) ML-based event classification."
    ),
    version="0.1.0",
)

# ---------------------------------------------------------------------------
# CORS - allow all origins during development.
# Tighten this to specific origins before any production deployment.
# ---------------------------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Routers
# Each feature area exposes its own APIRouter and is mounted here with a
# path prefix so URLs stay organised, e.g. /seismic/process
# ---------------------------------------------------------------------------

app.include_router(seismic_router.router, prefix="/seismic", tags=["Seismic"])


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.get("/", tags=["Health"])
async def root() -> dict:
    """
    Root health-check endpoint.
    Returns a simple JSON object confirming the API is alive.
    """
    return {
        "status": "ok",
        "project": "Earthquake Guard",
        "version": app.version,
        "message": (
            "Seismic analysis backend is running. "
            "Visit /docs for the interactive API reference."
        ),
    }


@app.get("/health", tags=["Health"])
async def health() -> dict:
    """Detailed health check - can be extended to ping databases, etc."""
    return {"status": "healthy"}
