"""Service health (not versioned: orchestrators and the Docker health check call this path)."""
from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from ..core import EmotionPredictor
from ..dependencies import get_predictor

router = APIRouter()


@router.get("/health", tags=["service"], summary="Is the service able to answer?")
def health(p: EmotionPredictor = Depends(get_predictor)):
    return JSONResponse({"status": "ok" if p.ready else "no_models", "available_modes": p.available_modes()},
                        status_code=200 if p.ready else 503)
