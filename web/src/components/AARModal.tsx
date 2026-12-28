import React, { useEffect, useState } from 'react';
import { Award, ShieldAlert, RotateCcw, X, Target, Activity, Clock, Play, Pause, Film } from 'lucide-react';
import { fetchReplayDetail, fetchReplays } from '../services/tssApi';
import type { AARSummary, ReplaySummaryRecord, ThemeMode } from '../types/tactical';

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
  const [replays, setReplays] = useState<ReplaySummaryRecord[]>([]);
  const [selectedReplayId, setSelectedReplayId] = useState<number | null>(null);
  const [frames, setFrames] = useState<Array<Record<string, unknown>>>([]);
  const [frameIdx, setFrameIdx] = useState(0);
  const [isScrubPlaying, setIsScrubPlaying] = useState(false);
  const [loadingReplay, setLoadingReplay] = useState(false);

  // Load available replays when modal opens
  useEffect(() => {
    if (!isOpen) {
      setIsScrubPlaying(false);
      return;
    }
    fetchReplays()
      .then((res) => {
        setReplays(res.replays || []);
        if (res.replays && res.replays.length > 0) {
          setSelectedReplayId(res.replays[0].replay_id);
        }
      })
      .catch(() => setReplays([]));
  }, [isOpen]);

  // Fetch replay frames when a replay is selected
  useEffect(() => {
    if (!isOpen || selectedReplayId == null) return;
    setLoadingReplay(true);
    setIsScrubPlaying(false);
    fetchReplayDetail(selectedReplayId)
      .then((res) => {
        const loaded = res.replay?.frames || [];
        setFrames(loaded);
        setFrameIdx(0);
      })
      .catch(() => setFrames([]))
      .finally(() => setLoadingReplay(false));
  }, [isOpen, selectedReplayId]);

  // Auto-advance scrubber when playing
  useEffect(() => {
    if (!isScrubPlaying || frames.length <= 1) return;
    const id = window.setInterval(() => {
      setFrameIdx((prev) => {
        if (prev + 1 >= frames.length) {
          setIsScrubPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, 120);
    return () => window.clearInterval(id);
  }, [isScrubPlaying, frames.length]);

  if (!isOpen || !summary) return null;

  const currentFrame = frames[frameIdx] as {
    step?: number;
    sim_time_s?: number;
    entities?: Array<{ team?: string; health?: number; id?: string }>;
  } | undefined;
  const frameEntities = currentFrame?.entities || [];
  const fBlueAlive = frameEntities.filter((e) => e.team === 'blue' && (e.health ?? 0) > 0).length;
  const fRedAlive = frameEntities.filter((e) => e.team === 'red' && (e.health ?? 0) > 0).length;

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

          {/* Interactive Replay Scrubber */}
          {(replays.length > 0 || loadingReplay) && (
            <div className={`rounded-xl border p-3 space-y-2 ${
              isLight ? 'bg-slate-50 border-slate-200' : 'bg-slate-950 border-slate-800'
            }`}>
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-black uppercase tracking-wider text-sky-500 flex items-center gap-1.5">
                  <Film className="w-3.5 h-3.5" /> Mission Replay Scrubber
                </span>
                {replays.length > 0 && (
                  <select
                    value={selectedReplayId ?? ''}
                    onChange={(e) => setSelectedReplayId(Number(e.target.value))}
                    className={`text-[10px] font-mono px-2 py-1 rounded border outline-none ${
                      isLight ? 'bg-white border-slate-300 text-slate-700' : 'bg-slate-900 border-slate-700 text-slate-200'
                    }`}
                  >
                    {replays.map((r) => (
                      <option key={r.replay_id} value={r.replay_id}>
                        #{r.replay_id} • {r.winner || 'DRAW'} • {r.total_steps} steps ({r.roe_mode})
                      </option>
                    ))}
                  </select>
                )}
              </div>

              {loadingReplay ? (
                <div className="text-[11px] font-mono text-slate-400 text-center py-2">
                  Loading compressed replay frames...
                </div>
              ) : frames.length > 0 ? (
                <>
                  <div className="flex items-center gap-2">
                    <button
                      onClick={() => {
                        if (frameIdx >= frames.length - 1) setFrameIdx(0);
                        setIsScrubPlaying((p) => !p);
                      }}
                      className="p-1.5 rounded-lg bg-sky-600 hover:bg-sky-500 text-white transition shrink-0"
                      title={isScrubPlaying ? 'Pause Replay' : 'Play Replay'}
                    >
                      {isScrubPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                    </button>
                    <input
                      type="range"
                      min={0}
                      max={Math.max(0, frames.length - 1)}
                      value={frameIdx}
                      onChange={(e) => {
                        setIsScrubPlaying(false);
                        setFrameIdx(Number(e.target.value));
                      }}
                      className="flex-1 accent-sky-500 cursor-pointer"
                    />
                    <span className="text-[10px] font-mono text-slate-400 shrink-0 min-w-[68px] text-right">
                      {frameIdx + 1} / {frames.length}
                    </span>
                  </div>
                  <div className="flex items-center justify-between text-[10px] font-mono text-slate-500 dark:text-slate-400">
                    <span>
                      T+{(currentFrame?.sim_time_s ?? 0).toFixed(1)}s (Step {currentFrame?.step ?? frameIdx})
                    </span>
                    <span>
                      Blue: <b className="text-sky-500">{fBlueAlive}</b> | Red: <b className="text-rose-500">{fRedAlive}</b>
                    </span>
                  </div>
                </>
              ) : (
                <div className="text-[11px] font-mono text-slate-400 text-center py-1">
                  No frame snapshots stored for this replay.
                </div>
              )}
            </div>
          )}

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
