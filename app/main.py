"""FastAPI entrypoint."""

from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from app.api.dependencies import build_runtime
from app.api.routes_chat import router as chat_router
from app.api.routes_eval import router as eval_router
from app.api.routes_health import router as health_router
from app.api.routes_ingest import router as ingest_router
from app.core.config import AppSettings
from psychology_rag_monolith import WEB_UI_HTML


def create_app(settings: Optional[AppSettings] = None) -> FastAPI:
    runtime = build_runtime(settings)
    app = FastAPI(title=runtime.settings.app_name, version="1.0.0")
    app.state.runtime = runtime

    origins = [origin.strip() for origin in runtime.settings.cors_origins.split(",") if origin.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins or ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health_router)
    app.include_router(chat_router)
    app.include_router(ingest_router)
    app.include_router(eval_router)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return WEB_UI_HTML

    return app


app = create_app()
