"""Dependencies that endpoints ask for with Depends(...)."""
from fastapi import Request

from .core import EmotionPredictor
from .metrics import Metrics


def get_predictor(request: Request) -> EmotionPredictor:
    """The predictor that was loaded at start-up. Tests replace it with app.dependency_overrides."""
    return request.app.state.predictor


def get_metrics(request: Request) -> Metrics:
    return request.app.state.metrics
