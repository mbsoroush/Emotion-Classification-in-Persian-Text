"""FastAPI application: JSON API plus a small right-to-left web page."""
from contextlib import asynccontextmanager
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
from .middleware import RequestContextMiddleware
from .routers.api import router as api_router
from .routers.health import router as health_router

STATIC_DIR = Path(__file__).parent / "static"


def create_app(predictor: EmotionPredictor | None = None) -> FastAPI:
    """`predictor` can be injected (tests use a fake one); otherwise the models are loaded at start-up."""

    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = (predictor if predictor is not None
                               else load_default_predictor(settings.models_dir, settings.max_len))
        yield

    app = FastAPI(title="Persian emotion classification API", version=__version__, lifespan=lifespan,
                  description="Seven-class emotion classification of short Persian texts. Request texts are not logged.")
    app.add_middleware(GZipMiddleware, minimum_size=1000)      # added first = inner
    app.add_middleware(RequestContextMiddleware)               # added last = outermost: it sees every request
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    app.include_router(health_router)
    app.include_router(api_router, prefix="/v1")
    app.include_router(api_router, deprecated=True)       # the same endpoints at the old paths, shown as deprecated
    register_error_handlers(app)

    return app


app = create_app()
