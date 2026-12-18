"""Classify the texts of an uploaded CSV or TXT file."""
import time
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, Query, Response, UploadFile
from starlette.concurrency import run_in_threadpool

from ..batchfile import UploadError, parse_rows, results_csv, split_rows
from ..config import Settings, get_settings
from ..core import EmotionPredictor
from ..dependencies import get_metrics, get_predictor
from ..metrics import Metrics
from ..schemas import MAX_BATCH, MAX_CHARS, ErrorResponse, FileResult, FileRow, Mode, SkippedRow

router = APIRouter(tags=["prediction"])

RESPONSES = {
    200: {"content": {"text/csv": {}}, "description": "JSON by default; a CSV file to download when output=csv."},
    413: {"model": ErrorResponse, "description": "The file is bigger than the upload limit."},
    415: {"model": ErrorResponse, "description": "The file is not a .csv or .txt file."},
    422: {"model": ErrorResponse, "description": "The file cannot be read, has too many rows or no usable text."},
    503: {"model": ErrorResponse, "description": "The requested mode is not available because its model is not loaded."},
}


@router.post("/predict/file", response_model=FileResult, responses=RESPONSES,
             summary="Classify the texts of a CSV or TXT file")
async def predict_file(
    file: UploadFile = File(description="A .csv file with a text column, or a .txt file with one text per line."),
    mode: Mode = Form("fast"),
    output: Literal["json", "csv"] = Query("json", description="json for the page, csv for a file to download"),
    p: EmotionPredictor = Depends(get_predictor),
    metrics: Metrics = Depends(get_metrics),
    settings: Settings = Depends(get_settings),
):
    """Reads the file into memory (nothing is written to disk), classifies every usable row in chunks and
    returns the results. Empty rows and rows over the text limit are skipped and listed. The file's contents
    are never logged or stored."""
    data = await file.read(settings.upload_max_bytes + 1)
    if len(data) > settings.upload_max_bytes:
        raise UploadError(413, "file_too_large", f"the file is bigger than {settings.upload_max_bytes} bytes")
    parsed = parse_rows(data, file.filename or "", settings.upload_max_rows)
    rows, skipped = split_rows(parsed, p.preprocess, MAX_CHARS)
    if not rows:
        raise UploadError(422, "no_texts", "the file has no usable texts")

    start = time.perf_counter()
    results = []
    for first in range(0, len(rows), MAX_BATCH):
        chunk = rows[first:first + MAX_BATCH]
        t0 = time.perf_counter()
        # the model is CPU-bound and synchronous: run it in the thread pool so the event loop stays free
        chunk_results = await run_in_threadpool(p.predict, [row.text for row in chunk], mode)
        metrics.observe_predictions(mode, chunk_results, time.perf_counter() - t0)
        results.extend(chunk_results)

    if output == "csv":
        return Response(results_csv(rows, results, p.labels), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": 'attachment; filename="emotions.csv"'})
    return FileResult(
        mode=mode, rows_read=len(parsed),
        predictions=[FileRow(**result, row=row.number) for row, result in zip(rows, results)],
        skipped=[SkippedRow(row=number, reason=reason) for number, reason in skipped],
        latency_ms=round(1000 * (time.perf_counter() - start), 2))
