"""Verification tests for Phase 5 capabilities: terrain LOS, RCS/ECM, PN missiles,
collective doctrine rewards, permutation-invariant contact attention, and own-ship UDP bridge.
"""

import math
import socket
import numpy as np
import torch

from src.core.collective_rewards import (
    compute_collective_doctrine_reward,
    compute_mutual_support_bonus,
    compute_pincer_bonus,
    compute_sead_coordination_bonus,
)
from src.core.interfaces import TeamSide, WeaponType
from src.integration.ownship_bridge import OwnShipTelemetry, OwnShipUDPBridge
from src.marl.contact_attention import TokenizedContactEncoder, encode_contact_tokens
from src.simulator.entities.air import AirEntity
from src.simulator.entities.ground import GroundEntity
from src.simulator.map import Map2D
from src.simulator.missiles import MissileEntity, compute_rwr_warning
from src.simulator.sensors import Sensor


def test_terrain_los_raycast() -> None:
    m = Map2D(size_km=50.0, terrain_seed=42)
    # Inject a tall ridge across the middle
    m.terrain_grid[45:55, :] = 3.0
    assert m.has_line_of_sight((5.0, 25.0, 0.2), (45.0, 25.0, 0.2)) is False
    assert m.has_line_of_sight((5.0, 25.0, 8.0), (45.0, 25.0, 8.0)) is True


def test_sensor_rcs_ecm_and_los_occlusion() -> None:
    rng = np.random.default_rng(0)
    m = Map2D(size_km=50.0, terrain_seed=1)
    m.terrain_grid[45:55, :] = 3.0

    obs_ent = AirEntity("obs", TeamSide.BLUE, "AC1", (10.0, 25.0, 5.0), 0.0, 400.0, rng)
    tgt_ent = AirEntity("tgt", TeamSide.RED, "AC1", (25.0, 25.0, 5.0), math.pi, 400.0, rng)
    sensor = Sensor("RADAR", max_range_km=40.0, rng=rng)

    pd_clear = sensor.compute_pd(tgt_ent, obs_ent)
    pd_stealth = sensor.compute_pd(tgt_ent, obs_ent, {"target_rcs_m2": 0.05})
    pd_jammed = sensor.compute_pd(tgt_ent, obs_ent, {"jamming_power": 0.6})
    assert pd_clear > pd_stealth
    assert pd_clear > pd_jammed

    # Low-altitude target behind mountain ridge is occluded
    obs_low = AirEntity("obs_l", TeamSide.BLUE, "AC1", (10.0, 25.0, 0.2), 0.0, 400.0, rng)
    tgt_low = AirEntity("tgt_l", TeamSide.RED, "AC1", (40.0, 25.0, 0.2), math.pi, 400.0, rng)
    assert sensor.compute_pd(tgt_low, obs_low, {"map": m}) == 0.0


def test_missile_pn_flyout_and_rwr() -> None:
    rng = np.random.default_rng(42)
    target = AirEntity("red_1", TeamSide.RED, "AC1", (10.0, 10.0, 5.0), math.pi, 100.0, rng)
    missile = MissileEntity(
        missile_id="msl_1",
        shooter_id="blue_1",
        target_id="red_1",
        team=TeamSide.BLUE,
        weapon_type=WeaponType.ROCKET,
        position=np.array([8.0, 10.0, 5.0]),
        heading=0.0,
        speed_kms=1.0,
        kill_radius_km=0.5,
        base_pk=1.0,
    )
    rwr = compute_rwr_warning("red_1", [missile])
    assert rwr["rwr_active"] is True
    assert rwr["threat_count"] == 1.0

    event = None
    for _ in range(30):
        event = missile.step(0.1, target, rng)
        if event is not None:
            break
    assert event is not None
    assert event.hit is True
    assert missile.active is False


def test_collective_doctrine_rewards() -> None:
    rng = np.random.default_rng(0)
    b1 = AirEntity("b1", TeamSide.BLUE, "AC1", (10.0, 20.0, 5.0), 0.0, 400.0, rng)
    b2 = AirEntity("b2", TeamSide.BLUE, "AC1", (20.0, 10.0, 5.0), math.pi / 2, 400.0, rng)
    r_sam = GroundEntity("r_sam", TeamSide.RED, "SAM", (20.0, 20.0, 0.0), 0.0, 0.0, rng)

    assert compute_pincer_bonus(b1, [b1, b2], [r_sam]) > 0.0
    assert compute_sead_coordination_bonus(b1, [r_sam]) > 0.0
    b_near = AirEntity("b3", TeamSide.BLUE, "AC1", (14.0, 20.0, 5.0), 0.0, 400.0, rng)
    assert compute_mutual_support_bonus(b1, [b1, b_near]) > 0.0
    assert compute_collective_doctrine_reward(b1, [b1, b2, r_sam]) > 0.0


def test_tokenized_contact_attention_permutation_invariance() -> None:
    rng = np.random.default_rng(7)
    obs = AirEntity("b1", TeamSide.BLUE, "AC1", (10.0, 10.0, 5.0), 0.0, 400.0, rng)
    c1 = AirEntity("r1", TeamSide.RED, "AC1", (20.0, 12.0, 5.0), math.pi, 450.0, rng)
    c2 = AirEntity("r2", TeamSide.RED, "AC2", (15.0, 25.0, 6.0), 1.0, 380.0, rng)
    c3 = AirEntity("b2", TeamSide.BLUE, "AC1", (12.0, 14.0, 4.5), 0.2, 400.0, rng)

    tokens = encode_contact_tokens(obs, [c1, c2, c3], max_tokens=4, map_size_km=50.0)
    t1 = torch.tensor(tokens, dtype=torch.float32).unsqueeze(0)
    perm = [2, 0, 3, 1]
    t2 = t1[:, perm, :]

    encoder = TokenizedContactEncoder(embed_dim=64, num_heads=4)
    encoder.eval()
    with torch.no_grad():
        out1 = encoder(t1)
        out2 = encoder(t2)

    assert torch.allclose(out1, out2, atol=1e-5)


def test_ownship_udp_bridge_roundtrip() -> None:
    rng = np.random.default_rng(0)
    own = AirEntity("own_ship", TeamSide.BLUE, "AC1", (0.0, 0.0, 1.0), 0.0, 300.0, rng)

    bridge = OwnShipUDPBridge(host="127.0.0.1", port=0)
    bridge.start()
    try:
        assert bridge._sock is not None
        bound_port = bridge._sock.getsockname()[1]

        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        pkt = OwnShipTelemetry("own_ship", x_km=22.5, y_km=33.5, z_km=6.2, heading_deg=90.0, speed_kmh=550.0)
        sender.sendto(pkt.to_json().encode("utf-8"), ("127.0.0.1", bound_port))
        sender.close()

        received = bridge.poll()
        assert received is not None
        bridge.apply_to_entity(own, received)
        assert abs(own.position[0] - 22.5) < 1e-5
        assert abs(own.position[1] - 33.5) < 1e-5
        assert abs(math.degrees(own.heading) - 90.0) < 1e-4
        assert abs(own.speed - 550.0) < 1e-4
    finally:
        bridge.close()
