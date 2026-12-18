"""The prediction API. It is mounted under /v1 and, marked deprecated, at the root for older clients."""
import time

from fastapi import APIRouter, Depends, Request

from .. import __version__
from ..config import Settings, get_settings
from ..core import EmotionPredictor
from ..dependencies import get_metrics, get_predictor
from ..metrics import Metrics
from ..schemas import BatchRequest, BatchResponse, ErrorResponse, PredictRequest, PredictResponse

router = APIRouter()

ERRORS = {
    422: {"model": ErrorResponse, "description": "The request is not valid, or the text is empty after cleaning (for example only a link)."},
    503: {"model": ErrorResponse, "description": "The requested mode is not available because its model is not loaded."},
}


@router.get("/model-info", tags=["service"], summary="Versions, modes and test-set metrics")
def model_info(request: Request, p: EmotionPredictor = Depends(get_predictor),
               settings: Settings = Depends(get_settings)):
    """The app version and git commit, when the process started, and which modes are loaded with their labels."""
    return {"app_version": __version__, "git_commit": settings.git_commit,
            "started_at": request.app.state.started_at, **p.info()}


@router.post("/predict", response_model=PredictResponse, tags=["prediction"], responses=ERRORS,
             summary="Classify one text")
def predict(body: PredictRequest, p: EmotionPredictor = Depends(get_predictor),
            metrics: Metrics = Depends(get_metrics)):
    """Returns the most probable emotion, all seven probabilities and any `warnings` about the input.

    The text is never logged or stored."""
    t0 = time.perf_counter()
    results = p.predict([body.text], body.mode)
    seconds = time.perf_counter() - t0
    metrics.observe_predictions(body.mode, results, seconds)
    return PredictResponse(**results[0], latency_ms=round(1000 * seconds, 2))


@router.post("/predict/batch", response_model=BatchResponse, tags=["prediction"], responses=ERRORS,
             summary="Classify up to 32 texts at once")
def predict_batch(body: BatchRequest, p: EmotionPredictor = Depends(get_predictor),
                  metrics: Metrics = Depends(get_metrics)):
    """Same as `/predict` for a list of texts; one invalid text rejects the whole request."""
    t0 = time.perf_counter()
    results = p.predict(body.texts, body.mode)
    seconds = time.perf_counter() - t0
    metrics.observe_predictions(body.mode, results, seconds)
    return BatchResponse(predictions=results, mode=body.mode, latency_ms=round(1000 * seconds, 2))
