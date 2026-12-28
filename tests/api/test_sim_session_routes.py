"""Tests for live simulation session routes, data/catalog routes, ROE, borders, and AAR replays."""

from fastapi.testclient import TestClient

from src.api.model_registry import ModelRegistry
from src.api.server import create_app
from src.core.actions import AirAction
from src.database.db import Database
from src.database.migrations import SchemaManager
from src.database.replay_repo import ReplayRepository
from src.simulator.env import TacticalEnv
from src.simulator.map import Map2D
from src.simulator.scenarios import generate_scenario


def _make_client() -> TestClient:
    db = Database(":memory:")
    SchemaManager(db).apply_migrations()
    reg = ModelRegistry()
    reg.init_random_policies()
    app = create_app(registry=reg, db=db, mount_static=False)
    return TestClient(app)


def test_map_border_polygon_and_nfz() -> None:
    m = Map2D(size_km=50.0, terrain_seed=42)
    m.set_border_polygon([[5, 5], [45, 5], [45, 45], [5, 45]])
    assert m.is_in_bounds((25.0, 25.0, 2.0)) is True
    assert m.is_in_bounds((2.0, 25.0, 2.0)) is False

    m.set_nfz_polygons([[[20, 20], [30, 20], [30, 30], [20, 30]]])
    assert m.is_in_nfz((25.0, 25.0, 2.0)) is True
    assert m.is_in_nfz((10.0, 10.0, 2.0)) is False


def test_peace_patrol_roe_holds_fire_and_aar_summary() -> None:
    sc = generate_scenario(1, seed=7)
    sc.roe_mode = "peace_patrol"
    sc.episode_horizon = 3
    env = TacticalEnv(sc, seed=7)
    env.reset(sc)

    actions = {eid: AirAction(0.0, 4, fire_cannon=1, fire_rocket=1) for eid in env.entities}
    for _ in range(3):
        _, _, _, info = env.step(actions)

    assert info["global_done"] is True
    summary = env.get_aar_summary()
    assert summary["roe_mode"] == "peace_patrol"
    assert summary["shots_fired"]["blue"] == 0
    assert summary["shots_fired"]["red"] == 0
    assert summary["winner"] == "PEACE_COMPLIANT"


def test_replay_repo_roundtrip() -> None:
    db = Database(":memory:")
    SchemaManager(db).apply_migrations()
    repo = ReplayRepository(db)
    rid = repo.save_replay(
        scenario_name="Test_AAR",
        seed=123,
        roe_mode="war",
        winner="BLUE",
        total_steps=10,
        summary={"winner": "BLUE", "blue_alive": 2},
        frames=[{"step": 0, "time_s": 0.0, "entities": []}],
    )
    listed = repo.list_replays()
    assert len(listed) == 1
    assert listed[0]["replay_id"] == rid
    detail = repo.get_replay(rid)
    assert detail is not None
    assert detail["summary"]["winner"] == "BLUE"
    assert len(detail["frames"]) == 1


def test_sim_session_and_data_endpoints() -> None:
    client = _make_client()

    # 1. Agent catalog GET/PUT
    cat = client.get("/agents/catalog")
    assert cat.status_code == 200
    assert len(cat.json()["agents"]) >= 1

    upd = client.put(
        "/agents/catalog/air/AC1",
        json={
            "max_speed": 950.0,
            "min_speed": 100.0,
            "turn_rate_max": 5.5,
            "sensor_range_km": 35.0,
            "weapon_range_km": 3.0,
            "hit_probability": 0.75,
            "ammo_cannon": 220,
            "ammo_rocket": 6,
        },
    )
    assert upd.status_code == 200
    assert upd.json()["agent"]["max_speed"] == 950.0

    # 2. Create live simulation session
    created = client.post("/sim/sessions", json={"level": 5, "roe_mode": "war", "seed": 42})
    assert created.status_code == 200
    sid = created.json()["session_id"]
    state = created.json()["state"]
    assert len(state["entities"]) >= 4
    # Verify full weapon telemetry is present
    assert all("weapons" in e for e in state["entities"])

    # 3. Update borders & ROE
    patched = client.patch(
        f"/sim/sessions/{sid}/borders",
        json={
            "roe_mode": "escalation",
            "border_polygon": [[5, 5], [45, 5], [45, 45], [5, 45]],
            "nfz_polygons": [[[20, 20], [30, 20], [30, 30], [20, 30]]],
        },
    )
    assert patched.status_code == 200
    assert patched.json()["roe_mode"] == "escalation"
    assert len(patched.json()["nfz_polygons"]) == 1

    # 4. Step simulation
    stepped = client.post(f"/sim/sessions/{sid}/step", json={"steps": 2})
    assert stepped.status_code == 200
    assert stepped.json()["step"] == 2

    # 5. Add & delete entity dynamically
    added = client.post(
        f"/sim/sessions/{sid}/entities",
        json={"action": "add", "entity": {"team": "blue", "domain": "ground", "variant": "SAM", "x": 15, "y": 25}},
    )
    assert added.status_code == 200
    assert any(e["domain"] == "ground" for e in added.json()["entities"])

    # 6. Scenario save/list & audits/replays
    sc_res = client.post(
        "/scenarios",
        json={
            "name": "API_Painted_Scenario",
            "level": 5,
            "map_size_km": 50.0,
            "roe_mode": "peace_patrol",
            "border_polygon": [[5, 5], [45, 5], [45, 45], [5, 45]],
            "nfz_polygons": [[[20, 20], [30, 20], [30, 30], [20, 30]]],
        },
    )
    assert sc_res.status_code == 200
    sc_list = client.get("/scenarios?roe_mode=peace_patrol")
    assert sc_list.status_code == 200
    assert any(s["name"] == "API_Painted_Scenario" for s in sc_list.json()["scenarios"])

    assert client.get("/audits/latest").status_code == 200
    assert client.get("/replays").status_code == 200
