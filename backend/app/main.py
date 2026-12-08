"""CINEVERSE API - FastAPI application factory."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.api.v1 import auth, discover, dna, movies, users
from app.core.config import get_settings
from app.core.observability import RequestContextMiddleware, configure_logging
from app.db.session import get_engine
from app.services.model_store import init_models, store
from cineverse_ml.data.tmdb import ATTRIBUTION

log = logging.getLogger("cineverse")


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    init_models()
    yield


def create_app() -> FastAPI:
    s = get_settings()
    app = FastAPI(title="CINEVERSE API", version="1.0.0", lifespan=lifespan,
                  description="Entertainment discovery, Movie DNA and explainable recommendations. "
                              "All endpoints are versioned under /api/v1.",
                  docs_url="/api/docs", redoc_url="/api/redoc", openapi_url="/api/openapi.json")
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(CORSMiddleware, allow_origins=s.cors_origins, allow_credentials=True,
                       allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
                       allow_headers=["Authorization", "Content-Type", "X-Request-ID"])

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        errors = [{"field": ".".join(str(p) for p in e["loc"][1:]), "message": e["msg"].removeprefix("Value error, ")}
                  for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors[0]["message"] if errors else "Invalid request",
                                                      "errors": errors})

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        # never leak stack traces or SQL to clients
        log.exception("unhandled", extra={"request_id": getattr(request.state, "request_id", None)})
        return JSONResponse(status_code=500, content={"detail": "Something went wrong on our side.",
                                                      "request_id": getattr(request.state, "request_id", None)})

    api = APIRouter(prefix="/api/v1")

    @api.get("/health", tags=["meta"])
    def health():
        return {"status": "ok"}

    @api.get("/health/ready", tags=["meta"])
    def ready():
        try:
            with get_engine().connect() as c:
                c.execute(text("SELECT 1"))
            db_ok = True
        except Exception:  # noqa: BLE001
            db_ok = False
        body = {"database": db_ok, "models": store.ready, "model_error": store.error}
        if not (db_ok and store.ready):
            raise HTTPException(503, body)
        return body

    @api.get("/meta", tags=["meta"])
    def meta():
        b = store.bundle if store.ready else None
        card = b.model_card if b else {}
        return {
            "model_version": b.version if b else None, "dataset_version": b.dataset_version if b else None,
            "data_mode": ("synthetic" if b.synthetic else "movielens") if b else "unavailable",
            "catalog_size": card.get("catalog_size"), "training_ratings": card.get("training_ratings"),
            "metadata_coverage": card.get("feature_availability", {}),
            "tmdb_enriched": bool(card.get("feature_availability", {}).get("plot", 0) > 0.2),
            "attribution": {
                "movielens": "Ratings, tags and tag genome: MovieLens (GroupLens Research, University of Minnesota). "
                             "F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and "
                             "Context. ACM TiiS 5(4). Not endorsed by the University of Minnesota or GroupLens.",
                "tmdb": ATTRIBUTION},
        }

    for r in (auth.router, users.router, movies.router, discover.router, dna.router):
        api.include_router(r)
    app.include_router(api)
    return app


app = create_app()
