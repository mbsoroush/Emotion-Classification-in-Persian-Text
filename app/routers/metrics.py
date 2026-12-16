"""Prometheus scrape endpoint. Keep it on an internal network in production: it is not meant for the public."""
from fastapi import APIRouter, Depends, Response

from ..dependencies import get_metrics
from ..metrics import CONTENT_TYPE_LATEST, Metrics

router = APIRouter()


@router.get("/metrics", include_in_schema=False)
def metrics_endpoint(metrics: Metrics = Depends(get_metrics)):
    return Response(content=metrics.render(), media_type=CONTENT_TYPE_LATEST)
