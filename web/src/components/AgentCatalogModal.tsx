import React, { useEffect, useState } from 'react';
import { Database, Save, X } from 'lucide-react';
import { fetchAgentCatalog, updateAgentCatalog } from '../services/tssApi';
import type { AgentParamRecord, ThemeMode } from '../types/tactical';

interface AgentCatalogModalProps {
  isOpen: boolean;
  theme: ThemeMode;
  onClose: () => void;
  onSaved: (msg: string) => void;
}

export const AgentCatalogModal: React.FC<AgentCatalogModalProps> = ({
  isOpen,
  theme,
  onClose,
  onSaved,
}) => {
  const [agents, setAgents] = useState<AgentParamRecord[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!isOpen) return;
    setLoading(true);
    setError(null);
    fetchAgentCatalog()
      .then(res => setAgents(res.agents))
      .catch(() => setError('Backend offline — start FastAPI via serve_web.py to edit SQLite agent_params.'))
      .finally(() => setLoading(false));
  }, [isOpen]);

  if (!isOpen) return null;

  const isLight = theme === 'light';

  const handleChange = (idx: number, field: keyof AgentParamRecord, val: string) => {
    setAgents(prev =>
      prev.map((a, i) => (i === idx ? { ...a, [field]: Number(val) || 0 } : a))
    );
  };

  const handleSave = async (agent: AgentParamRecord) => {
    try {
      await updateAgentCatalog(agent.domain, agent.variant, {
        max_speed: agent.max_speed,
        min_speed: agent.min_speed,
        turn_rate_max: agent.turn_rate_max,
        sensor_range_km: agent.sensor_range_km,
        weapon_range_km: agent.weapon_range_km,
        hit_probability: agent.hit_probability,
        ammo_cannon: agent.ammo_cannon,
        ammo_rocket: agent.ammo_rocket,
      });
      onSaved(`Saved ${agent.domain.toUpperCase()} / ${agent.variant} to SQLite`);
    } catch (e) {
      setError(String(e));
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm p-4">
      <div
        className={`w-full max-w-4xl rounded-2xl border shadow-2xl overflow-hidden ${
          isLight ? 'bg-white border-slate-300 text-slate-800' : 'bg-slate-900 border-slate-700 text-slate-100'
        }`}
      >
        <div className="px-5 py-3.5 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
          <div className="flex items-center space-x-2">
            <Database className="w-4 h-4 text-sky-500" />
            <h2 className="text-sm font-black uppercase tracking-wider">
              SQLite Agent Attributes Catalog (agent_params)
            </h2>
          </div>
          <button onClick={onClose} className="p-1 rounded hover:bg-slate-200 dark:hover:bg-slate-800">
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 max-h-[70vh] overflow-y-auto space-y-3">
          {loading && <div className="text-xs text-slate-400">Loading catalog from SQLite...</div>}
          {error && <div className="text-xs text-amber-500 bg-amber-500/10 border border-amber-500/30 rounded-lg p-2.5">{error}</div>}

          {agents.length > 0 && (
            <div className="overflow-x-auto">
              <table className="w-full text-[11px] font-mono">
                <thead>
                  <tr className="text-left text-slate-400 border-b border-slate-200 dark:border-slate-800">
                    <th className="py-2 pr-2">Domain / Variant</th>
                    <th className="py-2 px-1">Max Spd</th>
                    <th className="py-2 px-1">Turn °/s</th>
                    <th className="py-2 px-1">Sensor km</th>
                    <th className="py-2 px-1">WEZ km</th>
                    <th className="py-2 px-1">Pk</th>
                    <th className="py-2 px-1">Pri Ammo</th>
                    <th className="py-2 px-1">Sec/SAM</th>
                    <th className="py-2 pl-2">Save</th>
                  </tr>
                </thead>
                <tbody>
                  {agents.map((a, idx) => (
                    <tr key={`${a.domain}-${a.variant}`} className="border-b border-slate-100 dark:border-slate-800/60">
                      <td className="py-2 pr-2 font-bold text-sky-500">{a.domain.toUpperCase()} / {a.variant}</td>
                      {(['max_speed', 'turn_rate_max', 'sensor_range_km', 'weapon_range_km', 'hit_probability', 'ammo_cannon', 'ammo_rocket'] as const).map(field => (
                        <td key={field} className="py-1.5 px-1">
                          <input
                            type="number"
                            step={field === 'hit_probability' ? '0.05' : '1'}
                            value={a[field]}
                            onChange={e => handleChange(idx, field, e.target.value)}
                            className={`w-16 px-1.5 py-1 rounded border text-[11px] ${
                              isLight ? 'bg-slate-50 border-slate-300' : 'bg-slate-950 border-slate-700'
                            }`}
                          />
                        </td>
                      ))}
                      <td className="py-1.5 pl-2">
                        <button
                          onClick={() => handleSave(a)}
                          className="px-2 py-1 rounded bg-emerald-600 hover:bg-emerald-500 text-white font-bold flex items-center gap-1"
                        >
                          <Save className="w-3 h-3" /> Save
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
