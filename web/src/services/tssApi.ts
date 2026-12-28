import type {
  AARSummary,
  AgentParamRecord,
  FleetConfig,
  ReplaySummaryRecord,
  RoeMode,
  SimStateSnapshot,
  TerrainType,
} from '../types/tactical';

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? '';

async function jsonOrThrow<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const text = await res.text().catch(() => '');
    throw new Error(`HTTP ${res.status}: ${text || res.statusText}`);
  }
  return res.json() as Promise<T>;
}

export interface HealthResponse {
  status: string;
  loaded_policies: string[];
  version: string;
}

export interface CreateSessionRequest {
  level?: number;
  scenario_id?: number;
  seed?: number;
  roe_mode?: RoeMode;
  terrain?: TerrainType;
  border_polygon?: [number, number][] | null;
  nfz_polygons?: [number, number][][];
  fleet_config?: FleetConfig;
}

export interface BorderRoeUpdateRequest {
  border_polygon?: [number, number][] | null;
  nfz_polygons?: [number, number][][];
  roe_mode?: RoeMode;
}

// 1. Health & Policies
export const fetchHealth = (): Promise<HealthResponse> =>
  fetch(`${API_BASE}/health`).then(res => jsonOrThrow<HealthResponse>(res));

export const fetchPolicies = (): Promise<{ policies: Array<{ name: string; param_count: number; loaded: boolean }> }> =>
  fetch(`${API_BASE}/policies`).then(res => jsonOrThrow(res));

// 2. Live Simulation Sessions
export const createSimSession = (
  payload: CreateSessionRequest
): Promise<{ session_id: string; state: SimStateSnapshot }> =>
  fetch(`${API_BASE}/sim/sessions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  }).then(res => jsonOrThrow(res));

export const stepSimSession = (
  sessionId: string,
  steps = 1,
  manualActions?: Record<string, Record<string, unknown>>
): Promise<SimStateSnapshot> =>
  fetch(`${API_BASE}/sim/sessions/${sessionId}/step`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ steps, manual_actions: manualActions }),
  }).then(res => jsonOrThrow<SimStateSnapshot>(res));

export const mutateSessionEntity = (
  sessionId: string,
  action: 'add' | 'delete',
  entity: Record<string, unknown>
): Promise<SimStateSnapshot> =>
  fetch(`${API_BASE}/sim/sessions/${sessionId}/entities`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action, entity }),
  }).then(res => jsonOrThrow<SimStateSnapshot>(res));

export const updateSessionBordersAndRoe = (
  sessionId: string,
  payload: BorderRoeUpdateRequest
): Promise<SimStateSnapshot> =>
  fetch(`${API_BASE}/sim/sessions/${sessionId}/borders`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  }).then(res => jsonOrThrow<SimStateSnapshot>(res));

// 3. Scenarios, Agent Catalog, Metrics, Audits & Replays
export const fetchScenarios = (): Promise<{ scenarios: Array<Record<string, unknown>> }> =>
  fetch(`${API_BASE}/scenarios`).then(res => jsonOrThrow(res));

export const saveScenario = (payload: {
  name: string;
  level: number;
  map_size_km: number;
  roe_mode: RoeMode;
  border_polygon: [number, number][] | null;
  nfz_polygons: [number, number][][];
  blue_entities: Array<Record<string, unknown>>;
  red_entities: Array<Record<string, unknown>>;
}): Promise<{ scenario: Record<string, unknown> }> =>
  fetch(`${API_BASE}/scenarios`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  }).then(res => jsonOrThrow(res));

export const fetchAgentCatalog = (): Promise<{ agents: AgentParamRecord[] }> =>
  fetch(`${API_BASE}/agents/catalog`).then(res => jsonOrThrow(res));

export const updateAgentCatalog = (
  domain: string,
  variant: string,
  payload: Omit<AgentParamRecord, 'param_id' | 'domain' | 'variant'>
): Promise<{ agent: AgentParamRecord }> =>
  fetch(`${API_BASE}/agents/catalog/${encodeURIComponent(domain)}/${encodeURIComponent(variant)}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  }).then(res => jsonOrThrow(res));

export const fetchTrainingMetrics = (): Promise<{ metrics: Array<Record<string, unknown>> }> =>
  fetch(`${API_BASE}/metrics/training`).then(res => jsonOrThrow(res));

export const fetchLatestAudits = (): Promise<{
  non_determinism: Record<string, unknown> | null;
  realism: Record<string, unknown> | null;
  realism_stage_b: Record<string, unknown> | null;
}> => fetch(`${API_BASE}/audits/latest`).then(res => jsonOrThrow(res));

export const fetchReplays = (): Promise<{ replays: ReplaySummaryRecord[] }> =>
  fetch(`${API_BASE}/replays`).then(res => jsonOrThrow(res));

export const fetchReplayDetail = (
  replayId: number
): Promise<{ replay: { replay_id: number; summary: AARSummary; frames: Array<Record<string, unknown>> } }> =>
  fetch(`${API_BASE}/replays/${replayId}`).then(res => jsonOrThrow(res));

// 4. WebSocket Real-Time Simulation Stream
export function connectSimWebSocket(
  sessionId: string,
  onSnapshot: (snap: SimStateSnapshot) => void,
  onStatus: (status: 'connected' | 'offline') => void
): WebSocket {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const host = API_BASE
    ? API_BASE.replace(/^http/, 'ws')
    : `${proto}//${window.location.host}`;
  const ws = new WebSocket(`${host}/ws/sim/${sessionId}`);

  ws.onopen = () => onStatus('connected');
  ws.onmessage = ev => {
    try {
      const data = JSON.parse(ev.data) as SimStateSnapshot;
      onSnapshot(data);
    } catch {
      // ignore malformed frame
    }
  };
  ws.onclose = () => onStatus('offline');
  ws.onerror = () => onStatus('offline');
  return ws;
}
