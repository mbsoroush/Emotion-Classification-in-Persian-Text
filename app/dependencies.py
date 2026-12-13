"""Dependencies that endpoints ask for with Depends(...)."""
from fastapi import Request

from .core import EmotionPredictor


def get_predictor(request: Request) -> EmotionPredictor:
    """The predictor that was loaded at start-up. Tests replace it with app.dependency_overrides."""
    return request.app.state.predictor
