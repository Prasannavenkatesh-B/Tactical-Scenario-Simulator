"""FastAPI application factory, lifespan management, and middleware configuration."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.api.config import API_VERSION
from src.api.model_registry import ModelRegistry
from src.api.routes import router
from src.api.routes_data import router as data_router
from src.api.routes_sim import router as sim_router
from src.api.session_manager import SimSessionManager
from src.database.config import DB_PATH
from src.database.db import Database
from src.database.migrations import SchemaManager
from src.database.seed import seed_all


def create_app(
    registry: ModelRegistry | None = None,
    db: Database | None = None,
    mount_static: bool = True,
) -> FastAPI:
    """Factory creating and configuring the FastAPI inference & C4ISR application instance."""
    active_registry = registry if registry is not None else ModelRegistry()

    if db is None:
        db_path = Path(DB_PATH)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        active_db = Database(str(db_path))
    else:
        active_db = db

    SchemaManager(active_db).apply_migrations()
    seed_all(active_db)

    sim_manager = SimSessionManager(registry=active_registry, db=active_db)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        reg: ModelRegistry = app.state.registry
        reg.load_all_from_dir()
        if not reg.is_ready:
            reg.init_random_policies()
        yield

    app = FastAPI(
        title="Tactical MARL Inference & C4ISR API (DRDO)",
        description=(
            "High-performance HTTP/WebSocket server for hierarchical tactical scenario "
            "policies, live simulation sessions, border/NFZ painting, War/Peace ROE, "
            "agent attribute catalogs, and AAR replays."
        ),
        version=API_VERSION,
        lifespan=lifespan,
    )

    app.state.registry = active_registry
    app.state.db = active_db
    app.state.sim_manager = sim_manager

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost", "http://127.0.0.1", "*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)
    app.include_router(sim_router)
    app.include_router(data_router)

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Any:
        from fastapi.responses import Response
        return Response(status_code=204)

    if mount_static:
        dist_dir = Path(__file__).resolve().parent.parent.parent / "web" / "dist"
        if dist_dir.exists() and (dist_dir / "index.html").exists():
            app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="web")

    return app
