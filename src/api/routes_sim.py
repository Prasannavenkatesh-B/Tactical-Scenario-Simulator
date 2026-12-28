"""FastAPI routes for live simulation sessions, borders/NFZs, ROE, and WebSocket streaming."""

import asyncio
from typing import Any
from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect, status
from pydantic import BaseModel, Field

from src.api.session_manager import SimSessionManager

router = APIRouter(tags=["simulation"])


class CreateSessionRequest(BaseModel):
    level: int = Field(5, ge=1, le=5)
    scenario_id: int | None = None
    seed: int | None = None
    roe_mode: str = "war"
    terrain: str = "archipelago"
    border_polygon: list[list[float]] | None = None
    nfz_polygons: list[list[list[float]]] | None = None
    fleet_config: dict[str, dict[str, int]] | None = None


class StepSessionRequest(BaseModel):
    steps: int = Field(1, ge=1, le=20)
    manual_actions: dict[str, dict[str, Any]] | None = None


class EntityMutationRequest(BaseModel):
    action: str = Field(..., pattern="^(add|delete)$")
    entity: dict[str, Any]


class BorderRoeUpdateRequest(BaseModel):
    border_polygon: list[list[float]] | None = None
    nfz_polygons: list[list[list[float]]] | None = None
    roe_mode: str | None = None


def _get_manager(request: Request) -> SimSessionManager:
    mgr = getattr(request.app.state, "sim_manager", None)
    if mgr is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="SimSessionManager is not configured.",
        )
    return mgr


@router.post("/sim/sessions")
async def create_sim_session(req: CreateSessionRequest, request: Request) -> dict[str, Any]:
    mgr = _get_manager(request)
    try:
        session = mgr.create_session(
            level=req.level,
            scenario_id=req.scenario_id,
            seed=req.seed,
            roe_mode=req.roe_mode,
            terrain=req.terrain,
            border_polygon=req.border_polygon,
            nfz_polygons=req.nfz_polygons,
            fleet_config=req.fleet_config,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    return {"session_id": session.session_id, "state": mgr.build_snapshot(session)}


@router.get("/sim/sessions/{session_id}")
async def get_sim_session(session_id: str, request: Request) -> dict[str, Any]:
    mgr = _get_manager(request)
    try:
        session = mgr.get_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    return mgr.build_snapshot(session)


@router.post("/sim/sessions/{session_id}/step")
async def step_sim_session(
    session_id: str,
    req: StepSessionRequest,
    request: Request,
) -> dict[str, Any]:
    mgr = _get_manager(request)
    try:
        return mgr.step_session(session_id, steps=req.steps, manual_actions=req.manual_actions)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))


@router.post("/sim/sessions/{session_id}/entities")
async def mutate_sim_entity(
    session_id: str,
    req: EntityMutationRequest,
    request: Request,
) -> dict[str, Any]:
    mgr = _get_manager(request)
    try:
        return mgr.mutate_entity(session_id, action=req.action, entity_spec=req.entity)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))


@router.patch("/sim/sessions/{session_id}/borders")
async def update_sim_borders(
    session_id: str,
    req: BorderRoeUpdateRequest,
    request: Request,
) -> dict[str, Any]:
    mgr = _get_manager(request)
    try:
        return mgr.update_borders_and_roe(
            session_id,
            border_polygon=req.border_polygon,
            nfz_polygons=req.nfz_polygons,
            roe_mode=req.roe_mode,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))


@router.websocket("/ws/sim/{session_id}")
async def ws_sim_stream(websocket: WebSocket, session_id: str) -> None:
    """Real-time bidirectional WebSocket streaming H-MARL simulation snapshots."""
    mgr: SimSessionManager | None = getattr(websocket.app.state, "sim_manager", None)
    if mgr is None:
        await websocket.close(code=1011)
        return
    try:
        session = mgr.get_session(session_id)
    except KeyError:
        await websocket.close(code=1008)
        return

    await websocket.accept()
    pending_manual: dict[str, dict[str, Any]] = {}
    await websocket.send_json(mgr.build_snapshot(session))

    async def _recv_loop() -> None:
        while True:
            msg = await websocket.receive_json()
            cmd = msg.get("cmd")
            if cmd == "play":
                session.is_playing = True
            elif cmd == "pause":
                session.is_playing = False
            elif cmd == "speed":
                session.speed_multiplier = max(0.5, min(8.0, float(msg.get("value", 1.0))))
            elif cmd == "manual":
                eid = msg.get("entity_id")
                if eid and isinstance(msg.get("action"), dict):
                    pending_manual[str(eid)] = msg["action"]
            elif cmd == "step":
                snap = mgr.step_session(session_id, steps=1, manual_actions=pending_manual or None)
                pending_manual.clear()
                await websocket.send_json(snap)

    recv_task = asyncio.create_task(_recv_loop())
    try:
        while True:
            if session.is_playing and not session.env.global_done:
                steps = max(1, int(round(session.speed_multiplier)))
                snap = mgr.step_session(session_id, steps=steps, manual_actions=pending_manual or None)
                pending_manual.clear()
                await websocket.send_json(snap)
                if session.env.global_done:
                    session.is_playing = False
            await asyncio.sleep(0.1)
    except WebSocketDisconnect:
        pass
    finally:
        recv_task.cancel()
