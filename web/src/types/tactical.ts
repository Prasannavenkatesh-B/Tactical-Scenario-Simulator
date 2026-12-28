export type DomainType = 'air' | 'ground' | 'sea';
export type TeamType = 'blue' | 'red';
export type TerrainType = 'archipelago' | 'desert' | 'mountain' | 'ocean';
export type ThemeMode = 'dark' | 'light';
export type RoeMode = 'peace_patrol' | 'escalation' | 'war';
export type PaintTool = 'select' | 'border' | 'nfz' | 'deploy_blue' | 'deploy_red';

export interface WeaponStore {
  type: string;
  label: string;
  ammo: number;
  max_ammo: number;
  range_km: number;
  wez_angle_deg?: number;
  base_pk?: number;
  cooldown_s: number;
  ready: boolean;
}

export interface TacticalUnit {
  id: string;
  team: TeamType;
  domain: DomainType;
  class: string;
  x: number; // km (0 to mapSizeKm)
  y: number; // km (0 to mapSizeKm)
  heading: number; // degrees 0 - 360
  speed: number; // knots or km/h
  alt: number; // km
  health: number;
  maxHealth: number;
  ammo: number;
  missiles: number;
  intent: string;
  trail: { x: number; y: number }[];
  weapons?: WeaponStore[];
  winchester?: boolean;
  inNfz?: boolean;
  sensorRangeKm?: number;
}

export interface Projectile {
  x: number;
  y: number;
  heading: number;
  speed: number;
  damage: number;
  team: TeamType;
  type: 'bullet' | 'missile';
  life: number;
  trail?: { x: number; y: number }[];
  sourceId: string;
}

export interface Explosion {
  x: number;
  y: number;
  radius: number;
  maxRadius: number;
  color: string;
  life: number;
}

export interface DamageText {
  x: number;
  y: number;
  text: string;
  color: string;
  life: number;
}

export interface FleetConfig {
  blue: { ac1: number; ac2: number; tank: number; ship: number };
  red: { ac1: number; ac2: number; tank: number; ship: number };
}

export interface TacticalOverlays {
  radar: boolean;
  wez: boolean;
  trails: boolean;
  grid: boolean;
  terrain: boolean;
}

export interface AARSummary {
  scenario_name: string;
  roe_mode: RoeMode | string;
  step: number;
  sim_time_s: number;
  winner: string | null;
  blue_alive: number;
  blue_total: number;
  blue_casualties: number;
  red_alive: number;
  red_total: number;
  red_casualties: number;
  shots_fired: { blue: number; red: number };
  shots_hit: { blue: number; red: number };
  hit_rate_pct: { blue: number; red: number };
  nfz_violations: number;
  recent_events: Array<{
    step: number;
    time_s: number;
    shooter: string;
    target: string;
    weapon: string;
    hit: boolean;
    destroyed: boolean;
  }>;
}

export interface SimEntityPayload {
  id: string;
  team: TeamType;
  domain: DomainType;
  variant: string;
  status: string;
  alive: boolean;
  x: number;
  y: number;
  z: number;
  heading_deg: number;
  speed: number;
  health: number;
  max_health: number;
  sensor_range_km: number;
  doctrine_intent: string;
  winchester: boolean;
  in_nfz: boolean;
  weapons: WeaponStore[];
}

export interface SimStateSnapshot {
  session_id: string;
  scenario_name: string;
  map_size_km: number;
  terrain: string;
  step: number;
  episode_horizon: number;
  sim_time_s: number;
  roe_mode: RoeMode;
  global_done: boolean;
  winner: string | null;
  nfz_violations: number;
  border_polygon: [number, number][] | null;
  nfz_polygons: [number, number][][];
  inference_latency_ms: Record<string, number>;
  entities: SimEntityPayload[];
  trails: Record<string, [number, number][]>;
  saved_replay_id: number | null;
  aar_summary: AARSummary | null;
}

export interface AgentParamRecord {
  param_id?: number;
  domain: string;
  variant: string;
  max_speed: number;
  min_speed: number;
  turn_rate_max: number;
  sensor_range_km: number;
  weapon_range_km: number;
  hit_probability: number;
  ammo_cannon: number;
  ammo_rocket: number;
}

export interface ReplaySummaryRecord {
  replay_id: number;
  scenario_name: string;
  seed: number;
  roe_mode: string;
  winner: string | null;
  total_steps: number;
  summary: AARSummary;
  created_at: string;
}
