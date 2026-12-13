"""FastAPI application: JSON API plus a small right-to-left web page."""
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import get_settings
from .core import EmotionPredictor, EmptyAfterPreprocessing, ModeNotAvailable
from .dependencies import get_predictor
from .loader import load_default_predictor
from .schemas import BatchRequest, BatchResponse, PredictRequest, PredictResponse

STATIC_DIR = Path(__file__).parent / "static"


def create_app(predictor: Optional[EmotionPredictor] = None) -> FastAPI:
    """`predictor` can be injected (tests use a fake one); otherwise the models are loaded at start-up."""

    settings = get_settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = (predictor if predictor is not None
                               else load_default_predictor(settings.models_dir, settings.max_len))
        yield

    app = FastAPI(title="Persian emotion classification API", version=__version__, lifespan=lifespan,
                  description="Seven-class emotion classification of short Persian texts. Request texts are not logged.")
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    def run(predictor: EmotionPredictor, texts: list, mode: str) -> list:
        try:
            return predictor.predict(texts, mode)
        except ModeNotAvailable:
            raise HTTPException(status_code=503, detail=f"mode '{mode}' is not available: its model is not loaded")
        except EmptyAfterPreprocessing as exc:
            raise HTTPException(status_code=422, detail=str(exc))

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    def health(p: EmotionPredictor = Depends(get_predictor)):
        return JSONResponse({"status": "ok" if p.ready else "no_models", "available_modes": p.available_modes()},
                            status_code=200 if p.ready else 503)

    @app.get("/model-info")
    def model_info(p: EmotionPredictor = Depends(get_predictor)):
        return {"app_version": __version__, **p.info()}

    @app.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest, p: EmotionPredictor = Depends(get_predictor)):
        t0 = time.perf_counter()
        result = run(p, [body.text], body.mode)[0]
        return PredictResponse(**result, latency_ms=round(1000 * (time.perf_counter() - t0), 2))

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(body: BatchRequest, p: EmotionPredictor = Depends(get_predictor)):
        t0 = time.perf_counter()
        results = run(p, body.texts, body.mode)
        return BatchResponse(predictions=results, mode=body.mode, latency_ms=round(1000 * (time.perf_counter() - t0), 2))

    return app


app = create_app()
