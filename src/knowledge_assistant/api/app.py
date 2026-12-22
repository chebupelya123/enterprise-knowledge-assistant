from __future__ import annotations

import hmac
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

from fastapi import Depends, FastAPI, HTTPException, Request, Security, status
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles

from knowledge_assistant.api.schemas import AskRequest, AskResponse, SourceResponse
from knowledge_assistant.core.config import Settings, settings

if TYPE_CHECKING:
    from knowledge_assistant.generation.service import RAGService

logger = logging.getLogger(__name__)
bearer_scheme = HTTPBearer(auto_error=False)
FRONTEND_DIR = Path(__file__).resolve().parent / "static"


def create_app(
    service: RAGService | None = None,
    config: Settings = settings,
) -> FastAPI:
    if config.app_env.lower() == "production":
        if config.debug:
            raise ValueError("DEBUG must be false in production")
        if not config.API_BEARER_TOKEN or not config.API_BEARER_TOKEN.get_secret_value():
            raise ValueError("API_BEARER_TOKEN is required in production")

    current_service = service

    def get_service() -> RAGService:
        nonlocal current_service
        if current_service is None:
            from knowledge_assistant.generation.factory import create_rag_service

            current_service = create_rag_service()
        return current_service

    app = FastAPI(
        title=config.app_name,
        version="0.1.0",
        debug=config.debug and config.app_env.lower() != "production",
    )
    app.state.get_rag_service = get_service

    if config.CORS_ORIGINS:
        from fastapi.middleware.cors import CORSMiddleware

        app.add_middleware(
            CORSMiddleware,
            allow_origins=config.CORS_ORIGINS,
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["Authorization", "Content-Type"],
        )

    @app.middleware("http")
    async def security_and_timing_headers(request: Request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - started
        response.headers["X-Process-Time"] = f"{elapsed:.3f}"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; "
            "base-uri 'self'; form-action 'self'"
        )
        logger.info(
            "http_request method=%s path=%s status=%s duration_ms=%.1f",
            request.method,
            request.url.path,
            response.status_code,
            elapsed * 1000,
        )
        return response

    def authorize(
        credentials: HTTPAuthorizationCredentials | None = Security(bearer_scheme),
    ) -> None:
        token_setting = config.API_BEARER_TOKEN
        expected = token_setting.get_secret_value() if token_setting else ""
        if not expected:
            return
        supplied = credentials.credentials if credentials else ""
        if not hmac.compare_digest(supplied, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing bearer token",
                headers={"WWW-Authenticate": "Bearer"},
            )

    @app.get("/api/health", tags=["system"])
    def health() -> dict[str, str]:
        return {"status": "ok", "environment": config.app_env}

    @app.post(
        "/api/ask",
        response_model=AskResponse,
        tags=["assistant"],
        dependencies=[Depends(authorize)],
    )
    def ask(payload: AskRequest, request: Request) -> AskResponse:
        started = time.perf_counter()
        try:
            result = request.app.state.get_rag_service().ask(payload.question)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("RAG request failed")
            raise HTTPException(
                status_code=503,
                detail="The assistant is temporarily unable to process the request.",
            ) from exc

        return AskResponse(
            answer=result.response.content,
            model=result.response.model,
            sources=[SourceResponse(path=Path(source).name) for source in result.sources],
            latency_ms=round((time.perf_counter() - started) * 1000),
        )

    app.mount("/assets", StaticFiles(directory=FRONTEND_DIR), name="assets")

    @app.get("/", include_in_schema=False)
    def frontend() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")

    return app


app = create_app()
