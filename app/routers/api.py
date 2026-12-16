"""The prediction API. It is mounted under /v1 and, marked deprecated, at the root for older clients."""
import time

from fastapi import APIRouter, Depends, Request

from .. import __version__
from ..config import Settings, get_settings
from ..core import EmotionPredictor
from ..dependencies import get_metrics, get_predictor
from ..metrics import Metrics
from ..schemas import BatchRequest, BatchResponse, PredictRequest, PredictResponse

router = APIRouter()


@router.get("/model-info", tags=["service"])
def model_info(request: Request, p: EmotionPredictor = Depends(get_predictor),
               settings: Settings = Depends(get_settings)):
    return {"app_version": __version__, "git_commit": settings.git_commit,
            "started_at": request.app.state.started_at, **p.info()}


@router.post("/predict", response_model=PredictResponse, tags=["prediction"])
def predict(body: PredictRequest, p: EmotionPredictor = Depends(get_predictor),
            metrics: Metrics = Depends(get_metrics)):
    t0 = time.perf_counter()
    results = p.predict([body.text], body.mode)
    seconds = time.perf_counter() - t0
    metrics.observe_predictions(body.mode, results, seconds)
    return PredictResponse(**results[0], latency_ms=round(1000 * seconds, 2))


@router.post("/predict/batch", response_model=BatchResponse, tags=["prediction"])
def predict_batch(body: BatchRequest, p: EmotionPredictor = Depends(get_predictor),
                  metrics: Metrics = Depends(get_metrics)):
    t0 = time.perf_counter()
    results = p.predict(body.texts, body.mode)
    seconds = time.perf_counter() - t0
    metrics.observe_predictions(body.mode, results, seconds)
    return BatchResponse(predictions=results, mode=body.mode, latency_ms=round(1000 * seconds, 2))
