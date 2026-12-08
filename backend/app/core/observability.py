"""Structured logging, request IDs and a small in-process rate limiter."""
from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from collections import defaultdict, deque
from threading import Lock

from fastapi import HTTPException, Request
from starlette.middleware.base import BaseHTTPMiddleware

from app.core.config import get_settings


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        data = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)), "level": record.levelname,
                "logger": record.name, "msg": record.getMessage()}
        for key in ("request_id", "path", "method", "status", "duration_ms", "user_id"):
            if hasattr(record, key):
                data[key] = getattr(record, key)
        if record.exc_info:
            data["exc"] = self.formatException(record.exc_info)
        return json.dumps(data)


def configure_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(get_settings().log_level)
    logging.getLogger("uvicorn.access").disabled = True


log = logging.getLogger("cineverse")


class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        request.state.request_id = rid
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("unhandled error", extra={"request_id": rid, "path": request.url.path,
                                                    "method": request.method})
            raise
        dur = round((time.perf_counter() - start) * 1000, 1)
        response.headers["x-request-id"] = rid
        response.headers["x-content-type-options"] = "nosniff"
        response.headers["referrer-policy"] = "strict-origin-when-cross-origin"
        response.headers["x-frame-options"] = "DENY"
        if request.url.path != "/api/v1/health":
            log.info("request", extra={"request_id": rid, "path": request.url.path, "method": request.method,
                                       "status": response.status_code, "duration_ms": dur})
        return response


class SlidingWindowLimiter:
    """Per-key sliding window.  In-process only: behind several API replicas use a shared
    store (e.g. Redis) instead - documented in README > Production."""

    def __init__(self):
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = Lock()

    def hit(self, key: str, limit: int, window: float = 60.0) -> bool:
        now = time.monotonic()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] > window:
                q.popleft()
            if len(q) >= limit:
                return False
            q.append(now)
            return True

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


limiter = SlidingWindowLimiter()


def rate_limit(bucket: str):
    def dep(request: Request) -> None:
        s = get_settings()
        if s.environment == "test" and not request.headers.get("x-test-rate-limit"):
            return
        limit = {"auth": s.rate_limit_auth_per_minute, "search": s.rate_limit_search_per_minute}.get(
            bucket, s.rate_limit_default_per_minute)
        ip = request.client.host if request.client else "unknown"
        if not limiter.hit(f"{bucket}:{ip}", limit):
            raise HTTPException(status_code=429, detail="Too many requests. Please wait a moment and try again.",
                                headers={"Retry-After": "60"})
    return dep
