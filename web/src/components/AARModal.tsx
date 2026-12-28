import React from 'react';
import { Award, ShieldAlert, RotateCcw, X, Target, Activity, Clock } from 'lucide-react';
import type { AARSummary, ThemeMode } from '../types/tactical';

interface AARModalProps {
  isOpen: boolean;
  summary: AARSummary | null;
  theme: ThemeMode;
  onReplay: () => void;
  onClose: () => void;
  onOpenAnalytics: () => void;
}

export const AARModal: React.FC<AARModalProps> = ({
  isOpen,
  summary,
  theme,
  onReplay,
  onClose,
  onOpenAnalytics,
}) => {
  if (!isOpen || !summary) return null;

  const isLight = theme === 'light';
  const winner = (summary.winner || 'DRAW').toUpperCase();
  const isBlueWin = winner === 'BLUE' || winner === 'PEACE_COMPLIANT';
  const isRedWin = winner === 'RED';

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm p-4">
      <div
        className={`w-full max-w-xl rounded-2xl border shadow-2xl overflow-hidden ${
          isLight ? 'bg-white border-slate-300 text-slate-800' : 'bg-slate-900 border-slate-700 text-slate-100'
        }`}
      >
        {/* Header Banner */}
        <div
          className={`px-5 py-4 flex items-center justify-between ${
            isBlueWin
              ? 'bg-gradient-to-r from-sky-700 to-emerald-700 text-white'
              : isRedWin
                ? 'bg-gradient-to-r from-rose-700 to-orange-700 text-white'
                : 'bg-gradient-to-r from-amber-600 to-slate-700 text-white'
          }`}
        >
          <div className="flex items-center space-x-3">
            {isBlueWin ? <Award className="w-7 h-7" /> : <ShieldAlert className="w-7 h-7" />}
            <div>
              <div className="text-[10px] font-mono uppercase tracking-widest opacity-90">
                After-Action Review (AAR) — Mission Complete
              </div>
              <h2 className="text-lg font-black tracking-wide">
                {winner === 'BLUE'
                  ? 'BLUE FORCE VICTORY'
                  : winner === 'RED'
                    ? 'RED FORCE VICTORY'
                    : winner === 'PEACE_COMPLIANT'
                      ? 'PEACE PATROL COMPLIANT'
                      : 'MISSION TIMEOUT (DRAW)'}
              </h2>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 rounded-lg bg-black/20 hover:bg-black/40 transition"
            title="Close Debrief"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Scorecard Body */}
        <div className="p-5 space-y-4">
          <div className="grid grid-cols-3 gap-3 text-center">
            <div className={`p-3 rounded-xl border ${isLight ? 'bg-slate-50 border-slate-200' : 'bg-slate-950 border-slate-800'}`}>
              <div className="text-[10px] font-bold text-slate-400 uppercase flex items-center justify-center gap-1">
                <Clock className="w-3 h-3" /> Duration
              </div>
              <div className="text-lg font-black font-mono mt-0.5">{summary.sim_time_s.toFixed(1)}s</div>
              <div className="text-[10px] text-slate-400 font-mono">Step {summary.step}</div>
            </div>

            <div className={`p-3 rounded-xl border ${isLight ? 'bg-sky-50 border-sky-200' : 'bg-sky-950/30 border-sky-800/50'}`}>
              <div className="text-[10px] font-bold text-sky-500 uppercase">Blue Survivors</div>
              <div className="text-lg font-black font-mono text-sky-500 mt-0.5">
                {summary.blue_alive} / {summary.blue_total}
              </div>
              <div className="text-[10px] text-slate-400">
                Hit Rate: {summary.hit_rate_pct.blue}% ({summary.shots_hit.blue}/{summary.shots_fired.blue})
              </div>
            </div>

            <div className={`p-3 rounded-xl border ${isLight ? 'bg-rose-50 border-rose-200' : 'bg-rose-950/30 border-rose-800/50'}`}>
              <div className="text-[10px] font-bold text-rose-500 uppercase">Red Survivors</div>
              <div className="text-lg font-black font-mono text-rose-500 mt-0.5">
                {summary.red_alive} / {summary.red_total}
              </div>
              <div className="text-[10px] text-slate-400">
                Hit Rate: {summary.hit_rate_pct.red}% ({summary.shots_hit.red}/{summary.shots_fired.red})
              </div>
            </div>
          </div>

          <div className={`flex items-center justify-between text-xs font-mono px-3 py-2 rounded-lg border ${
            isLight ? 'bg-slate-50 border-slate-200' : 'bg-slate-950 border-slate-800'
          }`}>
            <span>ROE Mode: <b className="uppercase text-amber-500">{summary.roe_mode}</b></span>
            <span>NFZ Violations: <b className={summary.nfz_violations > 0 ? 'text-rose-500' : 'text-emerald-500'}>{summary.nfz_violations}</b></span>
          </div>

          {/* Engagement Log */}
          <div>
            <div className="text-[11px] font-black uppercase tracking-wider text-slate-400 mb-1.5 flex items-center gap-1.5">
              <Target className="w-3.5 h-3.5 text-amber-500" /> Key Engagement Events
            </div>
            <div className={`max-h-36 overflow-y-auto rounded-xl border p-2.5 space-y-1 text-[11px] font-mono ${
              isLight ? 'bg-slate-50 border-slate-200' : 'bg-slate-950 border-slate-800'
            }`}>
              {summary.recent_events && summary.recent_events.length > 0 ? (
                summary.recent_events.slice().reverse().map((ev, i) => (
                  <div key={i} className="flex justify-between items-center">
                    <span className="text-slate-400">T+{ev.time_s.toFixed(1)}s</span>
                    <span className="truncate mx-2">
                      <b>{ev.shooter}</b> → {ev.target} ({ev.weapon})
                    </span>
                    <span className={`font-bold ${ev.destroyed ? 'text-rose-500' : ev.hit ? 'text-amber-500' : 'text-slate-500'}`}>
                      {ev.destroyed ? 'KILL' : ev.hit ? 'HIT' : 'MISS'}
                    </span>
                  </div>
                ))
              ) : (
                <div className="text-center text-slate-500 py-3">
                  No weapon engagements recorded during this mission.
                </div>
              )}
            </div>
          </div>

          {/* Actions */}
          <div className="flex items-center justify-end gap-2 pt-2">
            <button
              onClick={onOpenAnalytics}
              className={`px-3.5 py-2 rounded-lg text-xs font-bold border flex items-center gap-1.5 transition ${
                isLight ? 'bg-slate-100 hover:bg-slate-200 border-slate-300' : 'bg-slate-800 hover:bg-slate-700 border-slate-700'
              }`}
            >
              <Activity className="w-3.5 h-3.5 text-emerald-500" />
              <span>View Analytics</span>
            </button>
            <button
              onClick={onReplay}
              className="px-4 py-2 rounded-lg text-xs font-black bg-sky-600 hover:bg-sky-500 text-white flex items-center gap-1.5 transition shadow"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>Run Again</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
