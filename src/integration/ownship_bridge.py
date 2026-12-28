"""External Own-Ship telemetry bridge (UDP/JSON) for ADE Full Mission Simulator coupling.

Receives live own-ship state packets (position, heading, speed, altitude) from an
external manned/unmanned flight simulator and injects them into TacticalEnv entities.
"""

from dataclasses import dataclass
import json
import math
import socket
import numpy as np

from src.simulator.entities.base import SimEntity


@dataclass
class OwnShipTelemetry:
    """Normalized own-ship state packet received from an external simulator."""

    entity_id: str
    x_km: float
    y_km: float
    z_km: float
    heading_deg: float
    speed_kmh: float
    timestamp_s: float = 0.0

    @classmethod
    def from_json(cls, raw: bytes | str) -> "OwnShipTelemetry":
        data = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
        return cls(
            entity_id=str(data.get("entity_id", "own_ship")),
            x_km=float(data.get("x_km", 0.0)),
            y_km=float(data.get("y_km", 0.0)),
            z_km=float(data.get("z_km", 5.0)),
            heading_deg=float(data.get("heading_deg", 0.0)),
            speed_kmh=float(data.get("speed_kmh", 400.0)),
            timestamp_s=float(data.get("timestamp_s", 0.0)),
        )

    def to_json(self) -> str:
        return json.dumps({
            "entity_id": self.entity_id,
            "x_km": self.x_km,
            "y_km": self.y_km,
            "z_km": self.z_km,
            "heading_deg": self.heading_deg,
            "speed_kmh": self.speed_kmh,
            "timestamp_s": self.timestamp_s,
        })


class OwnShipUDPBridge:
    """Non-blocking UDP receiver/injector mapping external own-ship telemetry to TacticalEnv."""

    def __init__(self, host: str = "127.0.0.1", port: int = 9999) -> None:
        self.host = host
        self.port = port
        self._sock: socket.socket | None = None
        self.last_packet: OwnShipTelemetry | None = None

    def start(self) -> None:
        if self._sock is not None:
            return
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind((self.host, self.port))
        sock.setblocking(False)
        self._sock = sock

    def poll(self) -> OwnShipTelemetry | None:
        """Read latest UDP packet without blocking; returns None if queue is empty."""
        if self._sock is None:
            return None
        latest: OwnShipTelemetry | None = None
        while True:
            try:
                data, _ = self._sock.recvfrom(4096)
                latest = OwnShipTelemetry.from_json(data)
            except BlockingIOError:
                break
            except Exception:
                break
        if latest is not None:
            self.last_packet = latest
        return latest

    @staticmethod
    def apply_to_entity(entity: SimEntity, pkt: OwnShipTelemetry) -> None:
        """Inject external own-ship telemetry directly into a simulator entity."""
        entity.position = np.array([pkt.x_km, pkt.y_km, pkt.z_km], dtype=np.float64)
        entity.heading = math.radians(pkt.heading_deg) % (2.0 * math.pi)
        entity.speed = float(pkt.speed_kmh)

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None
