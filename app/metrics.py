"""Prometheus metrics. Each app gets its own registry, so create_app() can run many times (tests).

Labels hold only small, fixed sets of values (route templates, status codes, mode, emotion label).
Request texts never reach a metric.
"""
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest

TIME_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)
CONFIDENCE_BUCKETS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0)

__all__ = ["CONTENT_TYPE_LATEST", "Metrics"]


class Metrics:
    def __init__(self, version: str, git_commit: str) -> None:
        self.registry = CollectorRegistry()
        r = self.registry
        self.requests = Counter("http_requests", "HTTP requests handled", ["method", "route", "status"], registry=r)
        self.request_seconds = Histogram("http_request_duration_seconds", "HTTP request duration",
                                         ["method", "route"], buckets=TIME_BUCKETS, registry=r)
        self.predictions = Counter("emotion_predictions", "Predictions by mode and predicted class",
                                   ["mode", "label"], registry=r)
        self.warnings = Counter("emotion_input_warnings", "Advisory notices given for input texts", ["code"], registry=r)
        self.confidence = Histogram("emotion_confidence", "Probability of the predicted class",
                                    ["mode"], buckets=CONFIDENCE_BUCKETS, registry=r)
        self.predict_seconds = Histogram("emotion_predict_seconds",
                                         "Time in the predictor per call (includes waiting for the model lock)",
                                         ["mode"], buckets=TIME_BUCKETS, registry=r)
        Gauge("app_info", "Application version and commit", ["version", "git_commit"], registry=r).labels(
            version, git_commit).set(1)

    def observe_request(self, method: str, route: str, status: int, seconds: float) -> None:
        self.requests.labels(method, route, str(status)).inc()
        self.request_seconds.labels(method, route).observe(seconds)

    def observe_predictions(self, mode: str, results: list, seconds: float) -> None:
        self.predict_seconds.labels(mode).observe(seconds)
        for result in results:
            self.predictions.labels(mode, result["label"]).inc()
            self.confidence.labels(mode).observe(result["confidence"])
            for code in result.get("warnings", []):
                self.warnings.labels(code).inc()

    def render(self) -> bytes:
        return generate_latest(self.registry)
