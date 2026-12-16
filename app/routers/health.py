"""Probes (not versioned: orchestrators and the Docker health check call these paths).

Liveness asks "is the process alive?" and a failure means restart it. Readiness asks "can it serve traffic?"
and a failure only means stop sending requests (for example while the models are missing).
"""
from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from ..core import EmotionPredictor
from ..dependencies import get_predictor

router = APIRouter()


@router.get("/livez", tags=["service"], summary="Is the process alive? (does not look at the models)")
def liveness():
    return {"status": "alive"}


@router.get("/readyz", tags=["service"], summary="Are the models loaded and the service ready for traffic?")
@router.get("/health", tags=["service"], summary="Same as /readyz (kept for the Docker health check)")
def readiness(p: EmotionPredictor = Depends(get_predictor)):
    return JSONResponse({"status": "ok" if p.ready else "no_models", "available_modes": p.available_modes()},
                        status_code=200 if p.ready else 503)
