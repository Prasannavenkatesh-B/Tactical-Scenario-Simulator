"""Unit tests for OwnShipUDPBridge UDP loopback and entity telemetry injection."""

import math
import socket
import time
import numpy as np

from src.core.interfaces import TeamSide
from src.integration.ownship_bridge import OwnShipTelemetry, OwnShipUDPBridge
from src.simulator.entities.air import AirEntity


def test_ownship_udp_loopback_and_apply() -> None:
    bridge = OwnShipUDPBridge(host="127.0.0.1", port=0)
    bridge.start()
    assert bridge._sock is not None
    bound_port = bridge._sock.getsockname()[1]

    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        pkt = OwnShipTelemetry(
            entity_id="blue_air_1",
            x_km=33.5,
            y_km=62.0,
            z_km=9.5,
            heading_deg=120.0,
            speed_kmh=620.0,
            timestamp_s=1.25,
        )
        sender.sendto(pkt.to_json().encode("utf-8"), ("127.0.0.1", bound_port))
        time.sleep(0.05)
        rx = bridge.poll()
        assert rx is not None
        assert rx.entity_id == "blue_air_1"
        assert math.isclose(rx.x_km, 33.5)
        assert math.isclose(rx.y_km, 62.0)

        ent = AirEntity(
            entity_id="blue_air_1",
            team=TeamSide.BLUE,
            aircraft_type="AC1",
            position=np.array([10.0, 10.0, 5.0]),
            heading=0.0,
            speed=400.0,
        )
        OwnShipUDPBridge.apply_to_entity(ent, rx)
        assert np.allclose(ent.position, [33.5, 62.0, 9.5])
        assert math.isclose(math.degrees(ent.heading), 120.0, abs_tol=1e-4)
        assert math.isclose(ent.speed, 620.0)
    finally:
        sender.close()
        bridge.close()
