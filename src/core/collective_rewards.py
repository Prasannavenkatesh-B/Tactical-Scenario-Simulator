"""Collective-doctrine reward shaping for multi-agent coordination (Phase 5).

Rewards emergent joint combat behaviors required to lift doctrinal realism
above 60%: pincer envelopments, mutual wingman support, and SEAD coordination.
"""

import math
import numpy as np

from src.core.interfaces import DomainType, TeamSide
from src.simulator.entities.base import SimEntity


def compute_pincer_bonus(
    entity: SimEntity,
    friendlies: list[SimEntity],
    opponents: list[SimEntity],
    min_angle_deg: float = 75.0,
    max_range_km: float = 18.0,
) -> float:
    """Reward two friendly units flanking a shared opponent from diverging bearings."""
    alive_opps = [o for o in opponents if o.is_alive()]
    alive_friends = [f for f in friendlies if f.is_alive() and f.entity_id != entity.entity_id]
    if not alive_opps or not alive_friends:
        return 0.0

    best_bonus = 0.0
    for opp in alive_opps:
        v1 = entity.position[:2] - opp.position[:2]
        d1 = float(np.linalg.norm(v1))
        if d1 > max_range_km or d1 < 1e-3:
            continue
        ang1 = math.atan2(float(v1[1]), float(v1[0]))
        for friend in alive_friends:
            v2 = friend.position[:2] - opp.position[:2]
            d2 = float(np.linalg.norm(v2))
            if d2 > max_range_km or d2 < 1e-3:
                continue
            ang2 = math.atan2(float(v2[1]), float(v2[0]))
            sep_deg = abs(math.degrees((ang1 - ang2 + math.pi) % (2.0 * math.pi) - math.pi))
            if sep_deg >= min_angle_deg:
                best_bonus = max(best_bonus, min(0.15, (sep_deg / 180.0) * 0.15))
    return best_bonus


def compute_mutual_support_bonus(
    entity: SimEntity,
    friendlies: list[SimEntity],
    support_radius_km: float = 8.0,
) -> float:
    """Reward maintaining mutually supporting formation spacing (not clustered, not isolated)."""
    alive_friends = [f for f in friendlies if f.is_alive() and f.entity_id != entity.entity_id]
    if not alive_friends:
        return 0.0
    min_dist = min(float(np.linalg.norm(entity.position[:2] - f.position[:2])) for f in alive_friends)
    if 1.5 <= min_dist <= support_radius_km:
        return 0.05
    return 0.0


def compute_sead_coordination_bonus(
    entity: SimEntity,
    opponents: list[SimEntity],
    wez_margin_km: float = 12.0,
) -> float:
    """Reward friendly aircraft pressing hostile Ground SAM air-defense emitters."""
    if entity.domain != DomainType.AIR:
        return 0.0
    hostile_sams = [o for o in opponents if o.is_alive() and o.domain == DomainType.GROUND]
    if not hostile_sams:
        return 0.0
    closest_sam = min(hostile_sams, key=lambda o: float(np.linalg.norm(entity.position[:2] - o.position[:2])))
    dist = float(np.linalg.norm(entity.position[:2] - closest_sam.position[:2]))
    if dist <= wez_margin_km:
        return 0.08 * (1.0 - dist / wez_margin_km)
    return 0.0


def compute_collective_doctrine_reward(
    entity: SimEntity,
    all_entities: list[SimEntity],
) -> float:
    """Combined collective-doctrine shaping bonus for an entity."""
    friendlies = [e for e in all_entities if e.team == entity.team]
    opponents = [e for e in all_entities if e.team != entity.team]
    return (
        compute_pincer_bonus(entity, friendlies, opponents)
        + compute_mutual_support_bonus(entity, friendlies)
        + compute_sead_coordination_bonus(entity, opponents)
    )
