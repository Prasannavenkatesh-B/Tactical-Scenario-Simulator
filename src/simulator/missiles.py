"""Kinematic missile/SAM flyout entities with Proportional Navigation (PN) guidance.

Enables realistic time-of-flight interception, RWR lock/launch warnings, and
chaff/flare countermeasure break-lock checks instead of instantaneous hit rolls.
"""

from dataclasses import dataclass, field
import math
import numpy as np

from src.core.interfaces import TeamSide, WeaponType
from src.simulator.entities.base import SimEntity


@dataclass
class MissileEvent:
    """Outcome event emitted when an in-flight missile impacts or expires."""

    missile_id: str
    shooter_id: str
    target_id: str
    weapon_type: WeaponType
    hit: bool
    miss_distance_km: float
    spoofed_by_cm: bool = False
    reason: str = "IMPACT"


@dataclass
class MissileEntity:
    """Active in-flight munition guided via Proportional Navigation (PN)."""

    missile_id: str
    shooter_id: str
    target_id: str
    team: TeamSide
    weapon_type: WeaponType
    position: np.ndarray
    heading: float
    speed_kms: float = 0.9  # ~Mach 2.6
    max_turn_rate_rads: float = math.radians(28.0)
    pn_gain: float = 4.0
    max_flight_time_s: float = 25.0
    kill_radius_km: float = 0.25
    base_pk: float = 0.75
    elapsed_s: float = 0.0
    active: bool = True
    _prev_los_rad: float | None = field(default=None, repr=False)

    def step(
        self,
        dt: float,
        target: SimEntity | None,
        rng: np.random.Generator,
        countermeasure_active: bool = False,
    ) -> MissileEvent | None:
        """Advance missile kinematics by dt seconds using PN guidance."""
        if not self.active:
            return None

        self.elapsed_s += dt
        if self.elapsed_s >= self.max_flight_time_s or target is None or not target.is_alive():
            self.active = False
            return MissileEvent(
                missile_id=self.missile_id,
                shooter_id=self.shooter_id,
                target_id=self.target_id,
                weapon_type=self.weapon_type,
                hit=False,
                miss_distance_km=float("inf"),
                reason="EXPIRED",
            )

        # Countermeasure (chaff/flare) break-lock check in terminal phase
        rel = target.position[:2] - self.position[:2]
        dist_km = float(np.linalg.norm(rel))
        if countermeasure_active and dist_km < 3.0 and rng.random() < 0.35:
            self.active = False
            return MissileEvent(
                missile_id=self.missile_id,
                shooter_id=self.shooter_id,
                target_id=self.target_id,
                weapon_type=self.weapon_type,
                hit=False,
                miss_distance_km=dist_km,
                spoofed_by_cm=True,
                reason="COUNTERMEASURE_DECOY",
            )

        # Proportional Navigation guidance law: a_cmd ~ N * LOS_rate
        los_rad = math.atan2(float(rel[1]), float(rel[0]))
        if self._prev_los_rad is not None and dt > 1e-6:
            d_los = (los_rad - self._prev_los_rad + math.pi) % (2.0 * math.pi) - math.pi
            los_rate = d_los / dt
            turn_cmd = self.pn_gain * los_rate
        else:
            heading_err = (los_rad - self.heading + math.pi) % (2.0 * math.pi) - math.pi
            turn_cmd = heading_err / max(dt, 1e-3)
        self._prev_los_rad = los_rad

        turn_cmd = float(np.clip(turn_cmd, -self.max_turn_rate_rads, self.max_turn_rate_rads))
        self.heading = (self.heading + turn_cmd * dt) % (2.0 * math.pi)

        # Advance 2.5D position
        step_dist = self.speed_kms * dt
        self.position = self.position.copy()
        self.position[0] += step_dist * math.cos(self.heading)
        self.position[1] += step_dist * math.sin(self.heading)
        if len(self.position) > 2 and len(target.position) > 2:
            dz = float(target.position[2] - self.position[2])
            max_dz = self.speed_kms * 0.5 * dt
            self.position[2] += float(np.clip(dz, -max_dz, max_dz))

        new_dist = float(np.linalg.norm(target.position[:2] - self.position[:2]))
        if new_dist <= self.kill_radius_km:
            self.active = False
            hit = bool(rng.random() < self.base_pk)
            return MissileEvent(
                missile_id=self.missile_id,
                shooter_id=self.shooter_id,
                target_id=self.target_id,
                weapon_type=self.weapon_type,
                hit=hit,
                miss_distance_km=new_dist if not hit else 0.0,
                reason="IMPACT",
            )
        return None


def compute_rwr_warning(target_id: str, missiles: list[MissileEntity]) -> dict[str, float | bool]:
    """Compute Radar Warning Receiver (RWR) threat alert for an entity."""
    threats = [m for m in missiles if m.active and m.target_id == target_id]
    if not threats:
        return {"rwr_active": False, "threat_count": 0.0, "closest_missile_km": -1.0}
    return {
        "rwr_active": True,
        "threat_count": float(len(threats)),
        "closest_missile_km": round(float(min(m.elapsed_s for m in threats)), 2),
    }
