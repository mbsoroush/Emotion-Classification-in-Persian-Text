"""FastAPI application: JSON API plus a small right-to-left web page."""
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import get_settings
from .core import EmotionPredictor
from .errors import register_error_handlers
from .loader import load_default_predictor
from .logging_config import configure_logging
from .metrics import Metrics
from .middleware import RequestContextMiddleware, UploadLimitMiddleware, known_paths
from .routers.api import router as api_router
from .routers.files import router as files_router
from .routers.health import router as health_router
from .routers.metrics import router as metrics_router

STATIC_DIR = Path(__file__).parent / "static"
log = logging.getLogger("app")


def warm_up(predictor: EmotionPredictor) -> None:
    """A failed warm-up must not stop the service: it only means the first request is slower."""
    try:
        log.info("warm-up done in %.1f s", predictor.warm_up())
    except Exception:
        log.exception("warm-up failed; the first request will be slower")

DESCRIPTION = """
Classifies short Persian texts into seven emotions: ANGRY, FEAR, HAPPY, HATE, OTHER, SAD, SURPRISE.

* **fast** mode uses FaBERT; **accurate** mode averages FaBERT and TookaBERT-Large.
* Request texts are never logged or stored.
* Every response has an `X-Request-ID` header; errors share one format and carry the same ID.
* The API is versioned under `/v1`; the unversioned paths are deprecated aliases.
"""

TAGS = [
    {"name": "prediction", "description": "Classify one text or a batch of texts."},
    {"name": "service", "description": "Health probes and version information."},
]


def create_app(predictor: EmotionPredictor | None = None) -> FastAPI:
    """`predictor` can be injected (tests use a fake one); otherwise the models are loaded at start-up."""

    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    metrics = Metrics(__version__, settings.git_commit)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if predictor is not None:                       # an injected predictor (tests) is used as it is
            app.state.predictor = predictor
        else:
            app.state.predictor = load_default_predictor(settings.models_dir, settings.max_len)
            if settings.warm_up:
                warm_up(app.state.predictor)
        yield

    app = FastAPI(
        title="Persian emotion classification API", version=__version__, lifespan=lifespan,
        summary="Seven-class emotion classification of short Persian texts.",
        description=DESCRIPTION, openapi_tags=TAGS,
        contact={"name": "mbsoroush", "url": "https://github.com/mbsoroush/Emotion-Classification-in-Persian-Text"},
        license_info={"name": "AGPL-3.0", "url": "https://www.gnu.org/licenses/agpl-3.0.html"})
    app.state.metrics = metrics
    app.state.started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    app.include_router(health_router)
    app.include_router(metrics_router)
    app.include_router(api_router, prefix="/v1")
    app.include_router(files_router, prefix="/v1")      # new in v1: no old-path alias
    app.include_router(api_router, deprecated=True)       # the same endpoints at the old paths, shown as deprecated
    register_error_handlers(app)
    app.add_middleware(UploadLimitMiddleware, max_bytes=settings.upload_max_bytes)   # innermost of ours
    app.add_middleware(GZipMiddleware, minimum_size=1000)      # added first = inner
    app.add_middleware(RequestContextMiddleware, metrics=metrics,
                       known_paths=known_paths(app))           # added last = outermost: it sees every request

    return app


app = create_app()
