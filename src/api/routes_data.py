"""FastAPI routes for SQLite scenarios, agent catalog, metrics, audits, and AAR replays."""

import json
from pathlib import Path
from typing import Any
from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from src.database.agent_repo import AgentRepository
from src.database.db import Database
from src.database.metrics_repo import MetricsRepository
from src.database.replay_repo import ReplayRepository
from src.database.scenario_repo import ScenarioRepository

router = APIRouter(tags=["data"])


class ScenarioCreateRequest(BaseModel):
    name: str
    level: int = Field(5, ge=1, le=5)
    map_size_km: float = 50.0
    episode_horizon: int = 350
    weather: str = "clear"
    roe_mode: str = "war"
    border_polygon: list[list[float]] | None = None
    nfz_polygons: list[list[list[float]]] | None = None
    blue_entities: list[dict[str, Any]] = Field(default_factory=list)
    red_entities: list[dict[str, Any]] = Field(default_factory=list)
    notes: str = ""


class AgentParamUpdate(BaseModel):
    max_speed: float
    min_speed: float = 0.0
    turn_rate_max: float
    sensor_range_km: float
    weapon_range_km: float
    hit_probability: float
    ammo_cannon: int = 0
    ammo_rocket: int = 0


def _get_db(request: Request) -> Database:
    db = getattr(request.app.state, "db", None)
    if db is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database is not configured on application state.",
        )
    return db


@router.get("/scenarios")
async def list_scenarios(
    request: Request,
    level: int | None = None,
    roe_mode: str | None = None,
) -> dict[str, Any]:
    repo = ScenarioRepository(_get_db(request))
    return {"scenarios": repo.list_all(level=level, roe_mode=roe_mode)}


@router.post("/scenarios")
async def create_scenario(req: ScenarioCreateRequest, request: Request) -> dict[str, Any]:
    repo = ScenarioRepository(_get_db(request))
    existing = repo.get_by_name(req.name)
    if existing:
        repo.update(
            existing["scenario_id"],
            level=req.level,
            map_size_km=req.map_size_km,
            episode_horizon=req.episode_horizon,
            weather=req.weather,
            roe_mode=req.roe_mode,
            border_polygon=req.border_polygon,
            nfz_polygons=req.nfz_polygons,
            blue_entities=req.blue_entities,
            red_entities=req.red_entities,
            notes=req.notes,
        )
        return {"scenario": repo.get(existing["scenario_id"])}

    sid = repo.create(
        name=req.name,
        level=req.level,
        map_size_km=req.map_size_km,
        episode_horizon=req.episode_horizon,
        blue_entities=req.blue_entities,
        red_entities=req.red_entities,
        weather=req.weather,
        notes=req.notes,
        roe_mode=req.roe_mode,
        border_polygon=req.border_polygon,
        nfz_polygons=req.nfz_polygons,
    )
    return {"scenario": repo.get(sid)}


@router.get("/scenarios/{scenario_id}")
async def get_scenario(scenario_id: int, request: Request) -> dict[str, Any]:
    rec = ScenarioRepository(_get_db(request)).get(scenario_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Scenario {scenario_id} not found.")
    return {"scenario": rec}


@router.delete("/scenarios/{scenario_id}")
async def delete_scenario(scenario_id: int, request: Request) -> dict[str, Any]:
    ScenarioRepository(_get_db(request)).delete(scenario_id)
    return {"status": "deleted", "scenario_id": scenario_id}


@router.get("/agents/catalog")
async def get_agent_catalog(request: Request) -> dict[str, Any]:
    return {"agents": AgentRepository(_get_db(request)).list_all()}


@router.put("/agents/catalog/{domain}/{variant}")
async def update_agent_catalog(
    domain: str,
    variant: str,
    req: AgentParamUpdate,
    request: Request,
) -> dict[str, Any]:
    repo = AgentRepository(_get_db(request))
    repo.upsert(
        domain=domain,
        variant=variant,
        max_speed=req.max_speed,
        min_speed=req.min_speed,
        turn_rate_max=req.turn_rate_max,
        sensor_range_km=req.sensor_range_km,
        weapon_range_km=req.weapon_range_km,
        hit_probability=req.hit_probability,
        ammo_cannon=req.ammo_cannon,
        ammo_rocket=req.ammo_rocket,
    )
    return {"agent": repo.get(domain, variant)}


@router.get("/metrics/training")
async def get_training_metrics(request: Request, run_id: int | None = None) -> dict[str, Any]:
    db = _get_db(request)
    repo = MetricsRepository(db)
    if run_id is None:
        rows = db.fetch_all("SELECT * FROM metrics_history ORDER BY run_id DESC, iteration ASC LIMIT 500;")
    else:
        rows = repo.get_run_metrics(run_id)
    return {"metrics": rows}


@router.get("/audits/latest")
async def get_latest_audits() -> dict[str, Any]:
    root = Path(__file__).resolve().parent.parent.parent
    out: dict[str, Any] = {"non_determinism": None, "realism": None, "realism_stage_b": None}
    for key, rel in [
        ("non_determinism", "reports/non_determinism/report.json"),
        ("realism", "reports/realism/report.json"),
        ("realism_stage_b", "reports/realism_stage_b/report.json"),
    ]:
        p = root / rel
        if p.exists():
            try:
                out[key] = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                out[key] = None
    return out


@router.get("/replays")
async def list_replays(request: Request, limit: int = 50) -> dict[str, Any]:
    return {"replays": ReplayRepository(_get_db(request)).list_replays(limit=limit)}


@router.get("/replays/{replay_id}")
async def get_replay(replay_id: int, request: Request) -> dict[str, Any]:
    rec = ReplayRepository(_get_db(request)).get_replay(replay_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Replay {replay_id} not found.")
    return {"replay": rec}
