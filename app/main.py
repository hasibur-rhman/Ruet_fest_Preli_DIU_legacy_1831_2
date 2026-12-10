"""FastAPI entrypoint exposing GET /health and POST /decide."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.rule_compiler import RuleCompiler
from app.session_manager import SessionManager
from app.validation import ValidationError, parse_raw_json_object, validate_event_schema

settings = get_settings()
logging.basicConfig(
    level=getattr(logging, settings.log_level, logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)


def create_app(manager: SessionManager | None = None) -> FastAPI:
    """Construct the FastAPI app with isolated SessionManager state."""
    session_manager = manager or SessionManager(compiler=RuleCompiler(settings=settings))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.session_manager = session_manager
        yield
        await session_manager.shutdown()

    app = FastAPI(title="Night Watch API", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.session_manager = session_manager

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logging.getLogger(__name__).exception("Unhandled error during request: %s", exc)
        return JSONResponse(status_code=500, content={"error": "INTERNAL_ERROR"})

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse(status_code=200, content={"status": "ok"})

    @app.post("/decide")
    async def decide(request: Request) -> JSONResponse:
        raw_body = await request.body()
        try:
            event = parse_raw_json_object(raw_body)
            validate_event_schema(event)
        except ValidationError as exc:
            return JSONResponse(status_code=exc.status_code, content={"error": exc.error_code})

        status_code, body = await app.state.session_manager.handle_event(event)
        return JSONResponse(status_code=status_code, content=body)

    return app


app = create_app()
