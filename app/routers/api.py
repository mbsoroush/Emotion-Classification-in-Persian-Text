"""The prediction API. It is mounted under /v1 and, marked deprecated, at the root for older clients."""
import time

from fastapi import APIRouter, Depends

from .. import __version__
from ..core import EmotionPredictor
from ..dependencies import get_predictor
from ..schemas import BatchRequest, BatchResponse, PredictRequest, PredictResponse

router = APIRouter()


def _ms(start: float) -> float:
    return round(1000 * (time.perf_counter() - start), 2)


@router.get("/model-info", tags=["service"])
def model_info(p: EmotionPredictor = Depends(get_predictor)):
    return {"app_version": __version__, **p.info()}


@router.post("/predict", response_model=PredictResponse, tags=["prediction"])
def predict(body: PredictRequest, p: EmotionPredictor = Depends(get_predictor)):
    t0 = time.perf_counter()
    result = p.predict([body.text], body.mode)[0]
    return PredictResponse(**result, latency_ms=_ms(t0))


@router.post("/predict/batch", response_model=BatchResponse, tags=["prediction"])
def predict_batch(body: BatchRequest, p: EmotionPredictor = Depends(get_predictor)):
    t0 = time.perf_counter()
    results = p.predict(body.texts, body.mode)
    return BatchResponse(predictions=results, mode=body.mode, latency_ms=_ms(t0))
