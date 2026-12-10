
import contextvars
import json
import logging
import re
import time
import uuid
from datetime import datetime, timezone

from prometheus_client import Counter, Gauge, Histogram


# --------------------------------------------------
# Request context
# --------------------------------------------------

REQUEST_ID_CONTEXT = contextvars.ContextVar(
    "request_id",
    default="-"
)

REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def get_request_id(scope):
    """Read a valid request ID or generate a new one."""
    headers = dict(scope.get("headers", []))
    incoming_id = headers.get(b"x-request-id", b"").decode(
        "utf-8", errors="ignore"
    )

    if REQUEST_ID_PATTERN.fullmatch(incoming_id):
        return incoming_id

    return uuid.uuid4().hex


# --------------------------------------------------
# Prometheus metrics
# --------------------------------------------------

HTTP_REQUESTS = Counter(
    "ragops_http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"]
)

HTTP_REQUEST_DURATION = Histogram(
    "ragops_http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["method", "endpoint"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, float("inf"))
)

RAG_QUERIES = Counter(
    "ragops_rag_queries_total",
    "Total RAG queries",
    ["outcome"]
)

RAG_QUERY_DURATION = Histogram(
    "ragops_rag_query_duration_seconds",
    "Total RAG query processing duration in seconds"
)

QDRANT_RETRIEVAL_DURATION = Histogram(
    "ragops_qdrant_retrieval_duration_seconds",
    "Qdrant retrieval duration in seconds"
)

GEMINI_GENERATION_DURATION = Histogram(
    "ragops_gemini_generation_duration_seconds",
    "Gemini answer generation duration in seconds"
)

GEMINI_REQUESTS = Counter(
    "ragops_gemini_requests_total",
    "Total Gemini requests",
    ["outcome"]
)

QDRANT_UP = Gauge(
    "ragops_qdrant_up",
    "Whether Qdrant is available (1 = up, 0 = down)"
)


# --------------------------------------------------
# JSON logging
# --------------------------------------------------

class JsonLogFormatter(logging.Formatter):
    """Format application logs as structured JSON."""

    def format(self, record):
        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(
                record,
                "request_id",
                REQUEST_ID_CONTEXT.get()
            ),
        }

        optional_fields = (
            "http_method",
            "endpoint",
            "status_code",
            "duration_seconds",
        )

        for field in optional_fields:
            value = getattr(record, field, None)
            if value is not None:
                log_entry[field] = value

        if record.exc_info:
            log_entry["exception"] = self.formatException(
                record.exc_info
            )

        return json.dumps(log_entry, default=str)


def configure_logging():
    """Configure JSON logging for the application and Uvicorn."""

    handler = logging.StreamHandler()
    handler.setFormatter(JsonLogFormatter())

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(logging.INFO)

    for logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logger = logging.getLogger(logger_name)
        logger.handlers.clear()
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False


# --------------------------------------------------
# HTTP request observability middleware
# --------------------------------------------------

class RequestObservabilityMiddleware:
    """Track HTTP requests, response status, duration and request ID."""

    def __init__(self, app):
        self.app = app
        self.logger = logging.getLogger("ragops.http")

    async def __call__(self, scope, receive, send):

        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "/")

        # Do not count Prometheus metric scraping as application traffic.
        if path == "/metrics" or path.startswith("/metrics/"):
            await self.app(scope, receive, send)
            return

        method = scope.get("method", "GET")
        request_id = get_request_id(scope)

        token = REQUEST_ID_CONTEXT.set(request_id)

        status_code = 500
        start_time = time.perf_counter()

        async def send_with_request_id(message):
            nonlocal status_code

            if message["type"] == "http.response.start":
                status_code = message["status"]

                headers = list(message.get("headers", []))

                # Avoid duplicate request ID headers.
                if not any(
                    name.lower() == b"x-request-id"
                    for name, _ in headers
                ):
                    headers.append(
                        (b"x-request-id", request_id.encode("utf-8"))
                    )

                message = dict(message)
                message["headers"] = headers

            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)

        except Exception:
            self.logger.exception(
                "http_request_failed",
                extra={
                    "request_id": request_id,
                    "http_method": method,
                    "endpoint": path,
                    "status_code": status_code,
                },
            )
            raise

        finally:
            duration = time.perf_counter() - start_time

            # Use the registered FastAPI route as the metric label.
            # This avoids creating a separate metric for every URL.
            route = scope.get("route")
            endpoint = getattr(route, "path", None) or "unmatched"

            HTTP_REQUESTS.labels(
                method=method,
                endpoint=endpoint,
                status=str(status_code),
            ).inc()

            HTTP_REQUEST_DURATION.labels(
                method=method,
                endpoint=endpoint,
            ).observe(duration)

            self.logger.info(
                "http_request_completed",
                extra={
                    "request_id": request_id,
                    "http_method": method,
                    "endpoint": endpoint,
                    "status_code": status_code,
                    "duration_seconds": round(duration, 6),
                },
            )

            REQUEST_ID_CONTEXT.reset(token)
