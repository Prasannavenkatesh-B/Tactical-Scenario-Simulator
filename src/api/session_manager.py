"""Live simulation session manager bridging TacticalEnv, H-MARL policies, and SQLite."""

import math
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from src.api.model_registry import ModelRegistry
from src.core.actions import AirAction, GroundAction, SeaAction
from src.core.interfaces import AgentStatus, DomainType, TeamSide, WeaponType
from src.database.agent_repo import AgentRepository
from src.database.db import Database
from src.database.replay_repo import ReplayRepository
from src.database.scenario_repo import ScenarioRepository
from src.marl.policies.base_policy import BaseLowLevelPolicy
from src.simulator.config import (
    AC1_AMMO_CANNON,
    AC1_AMMO_ROCKET,
    AC2_AMMO_CANNON,
    GROUND_AMMO,
    SEA_AMMO,
)
from src.simulator.entities.air import AirEntity
from src.simulator.entities.base import SimEntity
from src.simulator.entities.ground import GroundEntity
from src.simulator.entities.sea import SeaEntity
from src.simulator.env import TacticalEnv
from src.simulator.scenarios import ScenarioConfig, generate_scenario

_WEAPON_LABELS: dict[WeaponType, str] = {
    WeaponType.CANNON: "30mm Cannon",
    WeaponType.ROCKET: "Astra BVR / Rocket",
    WeaponType.SAM: "Akash SAM",
    WeaponType.MISSILE: "BrahMos SSM",
    WeaponType.ARTILLERY: "155mm Artillery",
}


def _default_max_ammo(entity: SimEntity, wtype: WeaponType) -> int:
    if entity.domain == DomainType.AIR:
        if wtype == WeaponType.CANNON:
            return AC1_AMMO_CANNON if entity.aircraft_type.upper() == "AC1" else AC2_AMMO_CANNON
        return AC1_AMMO_ROCKET
    if entity.domain == DomainType.GROUND:
        return int(GROUND_AMMO)
    if entity.domain == DomainType.SEA:
        return int(SEA_AMMO)
    return 100


def _serialize_entity(env: TacticalEnv, entity: SimEntity, last_intents: dict[str, str]) -> dict[str, Any]:
    weapons_out: list[dict[str, Any]] = []
    total_ammo = 0
    for w in env.weapons.get(entity.entity_id, []):
        wtype = w.weapon_type
        qty = int(entity.ammo.get(wtype, 0))
        total_ammo += qty
        max_qty = max(qty, _default_max_ammo(entity, wtype))
        last_fire = getattr(w, "_last_fire_time", -999.0)
        if not isinstance(last_fire, (int, float)):
            last_fire = getattr(entity, "last_fire_time", {}).get(wtype, -999.0)
        elapsed = env.sim_time - float(last_fire)
        cooldown_left = max(0.0, round(w.cooldown_seconds - elapsed, 2))
        weapons_out.append({
            "type": wtype.value,
            "label": _WEAPON_LABELS.get(wtype, wtype.value),
            "ammo": qty,
            "max_ammo": max_qty,
            "range_km": round(w.max_range_km, 1),
            "wez_angle_deg": round(w.wez_angle_deg, 1),
            "base_pk": round(w.base_pk, 2),
            "cooldown_s": cooldown_left,
            "ready": qty > 0 and cooldown_left <= 0.0,
        })

    # Also include any ammo entries not represented by Weapon objects
    covered = {w["type"] for w in weapons_out}
    for wtype, qty in entity.ammo.items():
        if wtype.value not in covered and qty > 0:
            total_ammo += int(qty)
            weapons_out.append({
                "type": wtype.value,
                "label": _WEAPON_LABELS.get(wtype, wtype.value),
                "ammo": int(qty),
                "max_ammo": max(int(qty), _default_max_ammo(entity, wtype)),
                "range_km": 0.0,
                "wez_angle_deg": 0.0,
                "base_pk": 0.0,
                "cooldown_s": 0.0,
                "ready": True,
            })

    sensor = env.sensors.get(entity.entity_id)
    sensor_range = round(sensor.max_range_km, 1) if sensor else 25.0
    health_val = float(getattr(entity, "health", 100.0 if entity.is_alive() else 0.0))
    heading_deg = float((math.degrees(entity.heading)) % 360.0)

    return {
        "id": entity.entity_id,
        "team": entity.team.value.lower(),
        "domain": entity.domain.value.lower(),
        "variant": entity.aircraft_type,
        "status": entity.status.value,
        "alive": entity.is_alive(),
        "x": round(float(entity.position[0]), 3),
        "y": round(float(entity.position[1]), 3),
        "z": round(float(entity.position[2]), 3) if len(entity.position) > 2 else 0.0,
        "heading_deg": round(heading_deg, 2),
        "speed": round(float(entity.speed), 2),
        "health": round(health_val, 1),
        "max_health": 100.0,
        "sensor_range_km": sensor_range,
        "doctrine_intent": last_intents.get(entity.entity_id, "PATROL"),
        "winchester": entity.is_alive() and total_ammo == 0,
        "in_nfz": env.map.is_in_nfz(entity.position),
        "weapons": weapons_out,
    }


@dataclass
class SimSession:
    session_id: str
    env: TacticalEnv
    seed: int
    terrain: str = "archipelago"
    scenario_id: int | None = None
    last_obs: dict[str, np.ndarray] = field(default_factory=dict)
    last_intents: dict[str, str] = field(default_factory=dict)
    last_latencies_ms: dict[str, float] = field(default_factory=dict)
    trails: dict[str, list[list[float]]] = field(default_factory=dict)
    recorded_frames: list[dict[str, Any]] = field(default_factory=list)
    saved_replay_id: int | None = None
    is_playing: bool = False
    speed_multiplier: float = 1.0


class SimSessionManager:
    """Thread-safe container for live TacticalEnv sessions backed by ModelRegistry & SQLite."""

    def __init__(self, registry: ModelRegistry, db: Database | None = None) -> None:
        self.registry = registry
        self.db = db
        self.sessions: dict[str, SimSession] = {}

    def _load_agent_overrides(self) -> dict[tuple[str, str], dict[str, Any]]:
        if self.db is None:
            return {}
        try:
            rows = AgentRepository(self.db).list_all()
            return {(r["domain"].lower(), r["variant"].upper()): r for r in rows}
        except Exception:
            return {}

    def create_session(
        self,
        level: int = 5,
        scenario_id: int | None = None,
        seed: int | None = None,
        roe_mode: str = "war",
        terrain: str = "archipelago",
        border_polygon: list[list[float]] | None = None,
        nfz_polygons: list[list[list[float]]] | None = None,
        fleet_config: dict[str, dict[str, int]] | None = None,
    ) -> SimSession:
        use_seed = int(seed) if seed is not None else int(time.time() * 1000) % 100000
        rng = np.random.default_rng(use_seed)

        sc: ScenarioConfig
        if scenario_id is not None and self.db is not None:
            sc = ScenarioRepository(self.db).to_scenario_config(scenario_id)
            sc.seed = use_seed
            db_row = ScenarioRepository(self.db).get(scenario_id)
            if db_row:
                sc.roe_mode = db_row.get("roe_mode", roe_mode)
                if db_row.get("border_polygon") and not border_polygon:
                    border_polygon = db_row["border_polygon"]
                if db_row.get("nfz_polygons") and not nfz_polygons:
                    nfz_polygons = db_row["nfz_polygons"]
        elif fleet_config is not None:
            blue_cfg = fleet_config.get("blue", {})
            red_cfg = fleet_config.get("red", {})
            blue_list: list[dict[str, Any]] = [
                {"domain": DomainType.AIR, "type": "AC1", "count": int(blue_cfg.get("ac1", 2))},
                {"domain": DomainType.AIR, "type": "AC2", "count": int(blue_cfg.get("ac2", 1))},
                {"domain": DomainType.GROUND, "type": "SAM", "count": int(blue_cfg.get("tank", 2))},
                {"domain": DomainType.SEA, "type": "FRIGATE", "count": int(blue_cfg.get("ship", 1))},
            ]
            red_list: list[dict[str, Any]] = [
                {"domain": DomainType.AIR, "type": "AC1", "count": int(red_cfg.get("ac1", 2))},
                {"domain": DomainType.AIR, "type": "AC2", "count": int(red_cfg.get("ac2", 1))},
                {"domain": DomainType.GROUND, "type": "SAM", "count": int(red_cfg.get("tank", 2))},
                {"domain": DomainType.SEA, "type": "FRIGATE", "count": int(red_cfg.get("ship", 1))},
            ]
            sc = ScenarioConfig(
                name=f"Custom_TSS_L{level}",
                map_size_km=50.0,
                episode_horizon=350,
                blue_entities=[e for e in blue_list if int(e["count"]) > 0],
                red_entities=[e for e in red_list if int(e["count"]) > 0],
                randomize_positions=True,
                randomize_team_zones=False,
                seed=use_seed,
                roe_mode=roe_mode,
            )
        else:
            sc = generate_scenario(level=max(1, min(5, int(level))), rng=rng, seed=use_seed)

        sc.roe_mode = roe_mode
        if border_polygon:
            sc.border_polygon = border_polygon
        if nfz_polygons:
            sc.nfz_polygons = nfz_polygons

        overrides = self._load_agent_overrides()
        env = TacticalEnv(
            scenario_config=sc,
            mode="interactive",
            seed=use_seed,
            agent_params_override=overrides,
        )
        obs = env.reset(sc)

        session_id = uuid.uuid4().hex[:12]
        session = SimSession(
            session_id=session_id,
            env=env,
            seed=use_seed,
            terrain=terrain,
            scenario_id=scenario_id,
            last_obs=obs,
        )
        self._record_frame(session)
        self.sessions[session_id] = session
        return session

    def get_session(self, session_id: str) -> SimSession:
        if session_id not in self.sessions:
            raise KeyError(f"Simulation session '{session_id}' not found.")
        return self.sessions[session_id]

    def _infer_action(self, session: SimSession, entity: SimEntity, obs: np.ndarray) -> Any:
        dom = entity.domain
        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                if dom == DomainType.AIR:
                    pname = "air_fight_AC2" if "2" in entity.aircraft_type else "air_fight_AC1"
                    pol = self.registry.get(pname)
                    assert isinstance(pol, BaseLowLevelPolicy)
                    arr, _, _ = pol.act(obs[:13], deterministic=False)
                    sub = arr.astype(int)
                    h_step = int(sub[0]) - 6 if len(sub) > 0 else 0
                    v_cmd = int(sub[1]) if len(sub) > 1 else 4
                    f_c = int(sub[2]) if len(sub) > 2 else 0
                    f_r = int(sub[3]) if len(sub) > 3 else 0
                    session.last_latencies_ms["air"] = round((time.perf_counter() - t0) * 1000.0, 3)
                    if session.env.roe_mode == "peace_patrol":
                        f_c, f_r = 0, 0
                        session.last_intents[entity.entity_id] = "PEACE_PATROL_ESCORT"
                    elif f_r:
                        session.last_intents[entity.entity_id] = "BVR_MISSILE_ENGAGE"
                    elif f_c:
                        session.last_intents[entity.entity_id] = "WVR_CANNON_PURSUIT"
                    else:
                        session.last_intents[entity.entity_id] = "LEAD_PURSUIT_MANEUVER"
                    return AirAction.from_discrete(h_step, v_cmd, f_c, f_r)

                if dom == DomainType.GROUND:
                    pol = self.registry.get("ground_engage")
                    assert isinstance(pol, BaseLowLevelPolicy)
                    arr, _, _ = pol.act(obs[:9], deterministic=False)
                    session.last_latencies_ms["ground"] = round((time.perf_counter() - t0) * 1000.0, 3)
                    fire = 0 if session.env.roe_mode == "peace_patrol" else int(round(float(arr[3])))
                    session.last_intents[entity.entity_id] = (
                        "SAM_AIR_DEFENSE_FIRE" if fire else "SECTOR_AIR_DEFENSE"
                    )
                    return GroundAction(
                        heading_delta=float(arr[0]),
                        velocity_cmd=int(round(float(arr[1]))),
                        weapon_select=int(round(float(arr[2]))),
                        fire=fire,
                    )

                if dom == DomainType.SEA:
                    pol = self.registry.get("sea_engage")
                    assert isinstance(pol, BaseLowLevelPolicy)
                    arr, _, _ = pol.act(obs[:9], deterministic=False)
                    session.last_latencies_ms["sea"] = round((time.perf_counter() - t0) * 1000.0, 3)
                    fire = 0 if session.env.roe_mode == "peace_patrol" else int(round(float(arr[3])))
                    session.last_intents[entity.entity_id] = (
                        "STANDOFF_SSM_STRIKE" if fire else "FLEET_ESCORT_SCREEN"
                    )
                    return SeaAction(
                        heading_delta=float(arr[0]),
                        velocity_cmd=int(round(float(arr[1]))),
                        weapon_select=int(round(float(arr[2]))),
                        fire=fire,
                    )
        except Exception:
            return None
        return None

    def _decode_manual_action(self, entity: SimEntity, payload: dict[str, Any]) -> Any:
        if entity.domain == DomainType.AIR:
            return AirAction(
                heading_delta=float(payload.get("heading_delta", 0.0)),
                velocity_cmd=int(payload.get("velocity_cmd", 4)),
                fire_cannon=int(payload.get("fire_cannon", 0)),
                fire_rocket=int(payload.get("fire_rocket", 0)),
            )
        if entity.domain == DomainType.GROUND:
            return GroundAction(
                heading_delta=float(payload.get("heading_delta", 0.0)),
                velocity_cmd=int(payload.get("velocity_cmd", 0)),
                weapon_select=int(payload.get("weapon_select", 0)),
                fire=int(payload.get("fire", 0)),
            )
        return SeaAction(
            heading_delta=float(payload.get("heading_delta", 0.0)),
            velocity_cmd=int(payload.get("velocity_cmd", 2)),
            weapon_select=int(payload.get("weapon_select", 0)),
            fire=int(payload.get("fire", 0)),
        )

    def _record_frame(self, session: SimSession) -> None:
        if len(session.recorded_frames) >= 400:
            return
        frame = {
            "step": session.env.current_step,
            "time_s": round(session.env.sim_time, 2),
            "entities": [
                {
                    "id": e.entity_id,
                    "team": e.team.value.lower(),
                    "domain": e.domain.value.lower(),
                    "x": round(float(e.position[0]), 2),
                    "y": round(float(e.position[1]), 2),
                    "heading_deg": round(math.degrees(e.heading) % 360.0, 1),
                    "alive": e.is_alive(),
                }
                for e in session.env.entities.values()
            ],
        }
        session.recorded_frames.append(frame)

    def step_session(
        self,
        session_id: str,
        steps: int = 1,
        manual_actions: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        session = self.get_session(session_id)
        env = session.env

        for _ in range(max(1, min(20, int(steps)))):
            if env.global_done:
                break

            action_dict: dict[str, Any] = {}
            for eid, ent in env.entities.items():
                if not ent.is_alive():
                    continue
                if manual_actions and eid in manual_actions:
                    action_dict[eid] = self._decode_manual_action(ent, manual_actions[eid])
                    session.last_intents[eid] = "MANUAL_OVERRIDE"
                elif ent.team == TeamSide.BLUE and eid in session.last_obs:
                    act = self._infer_action(session, ent, session.last_obs[eid])
                    if act is not None:
                        action_dict[eid] = act

            obs, _, _, _ = env.step(action_dict)
            session.last_obs = obs

            for eid, ent in env.entities.items():
                if ent.is_alive():
                    tr = session.trails.setdefault(eid, [])
                    tr.append([round(float(ent.position[0]), 2), round(float(ent.position[1]), 2)])
                    if len(tr) > 30:
                        tr.pop(0)

            self._record_frame(session)

        # Auto-persist replay once episode finishes
        if env.global_done and session.saved_replay_id is None and self.db is not None:
            try:
                summary = env.get_aar_summary()
                session.saved_replay_id = ReplayRepository(self.db).save_replay(
                    scenario_name=env.scenario_config.name,
                    seed=session.seed,
                    roe_mode=env.roe_mode,
                    winner=summary.get("winner"),
                    total_steps=env.current_step,
                    summary=summary,
                    frames=session.recorded_frames,
                    scenario_id=session.scenario_id,
                )
            except Exception:
                pass

        return self.build_snapshot(session)

    def mutate_entity(self, session_id: str, action: str, entity_spec: dict[str, Any]) -> dict[str, Any]:
        session = self.get_session(session_id)
        env = session.env
        if action == "delete":
            eid = str(entity_spec.get("id", ""))
            if eid in env.entities:
                ent = env.entities.pop(eid)
                env.blue_entities = [e for e in env.blue_entities if e.entity_id != eid]
                env.red_entities = [e for e in env.red_entities if e.entity_id != eid]
                env.sensors.pop(eid, None)
                env.weapons.pop(eid, None)
                session.trails.pop(eid, None)
                del ent
        elif action == "add":
            team = TeamSide.BLUE if str(entity_spec.get("team", "blue")).lower() == "blue" else TeamSide.RED
            dom_s = str(entity_spec.get("domain", "air")).lower()
            variant = str(entity_spec.get("variant", "AC1")).upper()
            x = float(entity_spec.get("x", env.map.size_km * 0.5))
            y = float(entity_spec.get("y", env.map.size_km * 0.5))
            heading_rad = 0.0 if team == TeamSide.BLUE else math.pi
            idx = len(env.entities) + 1
            eid = f"{team.value.lower()}_{dom_s}_{idx}"

            new_ent: SimEntity
            if dom_s == "air":
                new_ent = AirEntity(eid, team, variant, (x, y, 5.0), heading_rad, 450.0, env.rng)
            elif dom_s == "ground":
                z = env.map.elevation_at(x, y)
                new_ent = GroundEntity(eid, team, variant or "SAM", (x, y, z), heading_rad, 20.0, env.rng)
            else:
                new_ent = SeaEntity(
                    eid, team, variant or "FRIGATE", (x, y, 0.0), heading_rad, 22.0, rng=env.rng
                )

            env.entities[eid] = new_ent
            if team == TeamSide.BLUE:
                env.blue_entities.append(new_ent)
            else:
                env.red_entities.append(new_ent)
            env._setup_entity_systems(new_ent)

        return self.build_snapshot(session)

    def update_borders_and_roe(
        self,
        session_id: str,
        border_polygon: list[list[float]] | None = None,
        nfz_polygons: list[list[list[float]]] | None = None,
        roe_mode: str | None = None,
    ) -> dict[str, Any]:
        session = self.get_session(session_id)
        env = session.env
        if border_polygon is not None:
            env.map.set_border_polygon(border_polygon if len(border_polygon) >= 3 else None)
            env.scenario_config.border_polygon = border_polygon if len(border_polygon) >= 3 else None
        if nfz_polygons is not None:
            env.map.set_nfz_polygons(nfz_polygons)
            env.scenario_config.nfz_polygons = nfz_polygons
        if roe_mode in ("peace_patrol", "escalation", "war"):
            env.roe_mode = roe_mode
            env.scenario_config.roe_mode = roe_mode
        return self.build_snapshot(session)

    def build_snapshot(self, session: SimSession) -> dict[str, Any]:
        env = session.env
        entities = [_serialize_entity(env, e, session.last_intents) for e in env.entities.values()]
        return {
            "session_id": session.session_id,
            "scenario_name": env.scenario_config.name,
            "map_size_km": env.map.size_km,
            "terrain": session.terrain,
            "step": env.current_step,
            "episode_horizon": env.scenario_config.episode_horizon,
            "sim_time_s": round(env.sim_time, 2),
            "roe_mode": env.roe_mode,
            "global_done": env.global_done,
            "winner": str(env.last_winner) if env.last_winner else None,
            "nfz_violations": env.nfz_violations,
            "border_polygon": [list(p) for p in env.map.border_polygon] if env.map.border_polygon else None,
            "nfz_polygons": [[list(p) for p in poly] for poly in env.map.nfz_polygons],
            "inference_latency_ms": dict(session.last_latencies_ms),
            "entities": entities,
            "trails": session.trails,
            "saved_replay_id": session.saved_replay_id,
            "aar_summary": env.get_aar_summary() if env.global_done else None,
        }
