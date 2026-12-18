"""Request and response models of the HTTP API."""
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_CHARS = 2000      # longest accepted text; the models read at most 128 tokens anyway
MAX_BATCH = 32        # most texts accepted in one batch request

Mode = Literal["fast", "accurate"]
WarningCode = Literal["not_persian", "truncated"]

EXAMPLE_PREDICTION = {
    "label": "HAPPY",
    "confidence": 0.93,
    "probabilities": {"ANGRY": 0.01, "FEAR": 0.01, "HAPPY": 0.93, "HATE": 0.01, "OTHER": 0.02, "SAD": 0.01, "SURPRISE": 0.01},
    "processed_text": "امروز خیلی خوشحالم",
    "mode": "fast",
    "warnings": [],
}


def _not_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("text must not be empty")
    return value


class PredictRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"text": "امروز خیلی خوشحالم", "mode": "fast"}]})

    text: str = Field(..., max_length=MAX_CHARS, description="Persian text to classify")
    mode: Mode = Field("fast", description="'fast' = FaBERT; 'accurate' = FaBERT + TookaBERT-Large, probabilities averaged")

    @field_validator("text")
    @classmethod
    def _check_text(cls, value: str) -> str:
        return _not_blank(value)


class BatchRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"texts": ["امروز خیلی خوشحالم", "از این اتفاق خیلی ناراحتم"], "mode": "fast"}]})

    texts: list[str] = Field(..., min_length=1, max_length=MAX_BATCH)
    mode: Mode = "fast"

    @field_validator("texts")
    @classmethod
    def _check_texts(cls, values: list[str]) -> list[str]:
        for value in values:
            if len(value) > MAX_CHARS:
                raise ValueError(f"each text must have at most {MAX_CHARS} characters")
            _not_blank(value)
        return values


class Prediction(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [EXAMPLE_PREDICTION]})

    label: str = Field(description="the most probable emotion")
    confidence: float = Field(description="probability of that emotion")
    probabilities: dict[str, float] = Field(description="probability of every emotion (they add up to 1)")
    processed_text: str = Field(description="the text after the same normalisation the models were trained with")
    mode: Mode
    warnings: list[WarningCode] = Field(
        default_factory=list,
        description="advice, never an error: 'not_persian' = the text is mostly not Persian; "
                    "'truncated' = the text is longer than the models read, so its end was ignored")


class PredictResponse(Prediction):
    model_config = ConfigDict(json_schema_extra={"examples": [{**EXAMPLE_PREDICTION, "latency_ms": 41.2}]})

    latency_ms: float = Field(description="time spent inside the predictor, in milliseconds")


class BatchResponse(BaseModel):
    predictions: list[Prediction] = Field(description="one result per text, in the order of the request")
    mode: Mode
    latency_ms: float


class FieldError(BaseModel):
    where: str = Field(description="which part of the request, for example body.text")
    message: str


class ErrorDetail(BaseModel):
    code: str = Field(description="stable machine-readable code, for example validation_error")
    message: str
    request_id: str = Field(description="the same value as the X-Request-ID response header")
    fields: Optional[list[FieldError]] = Field(None, description="only for validation errors")


class ErrorResponse(BaseModel):
    """The one error format of the whole API (the request text is never repeated in it)."""
    model_config = ConfigDict(json_schema_extra={"examples": [{"error": {
        "code": "validation_error", "message": "the request is not valid",
        "request_id": "a2b175b940844a9fabf926f1cd911ee8",
        "fields": [{"where": "body.text", "message": "Value error, text must not be empty"}]}}]})

    error: ErrorDetail


class FileRow(Prediction):
    row: int = Field(description="CSV: the data row (the header is not counted). TXT: the line number.")


class SkippedRow(BaseModel):
    row: int
    reason: Literal["empty", "too_long"] = Field(
        description="empty = nothing left after cleaning (blank line, only a link ...); too_long = over the text limit")


class FileResult(BaseModel):
    mode: Mode
    rows_read: int = Field(description="rows found in the file, including the skipped ones")
    predictions: list[FileRow]
    skipped: list[SkippedRow]
    latency_ms: float
