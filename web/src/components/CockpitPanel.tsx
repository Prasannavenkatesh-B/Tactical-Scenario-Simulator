import React from 'react';
import {
  Plane, Shield, Ship, Crosshair, Rocket, ArrowUp, ArrowDown,
  ArrowLeft, ArrowRight, Bot, User, Skull
} from 'lucide-react';
import type { TacticalUnit, ThemeMode } from '../types/tactical';

interface CockpitPanelProps {
  unit: TacticalUnit | undefined;
  manualOverride: boolean;
  onToggleManual: () => void;
  onFireWeapon: (category: 'primary' | 'secondary') => void;
  onSteer: (action: 'fwd' | 'back' | 'left' | 'right') => void;
  theme: ThemeMode;
  embedded?: boolean;
}

export const CockpitPanel: React.FC<CockpitPanelProps> = ({
  unit,
  manualOverride,
  onToggleManual,
  onFireWeapon,
  onSteer,
  theme,
  embedded = false,
}) => {
  const isLight = theme === 'light';
  const cardBg = isLight ? 'bg-white border-slate-200' : 'bg-slate-950 border-slate-800';
  const isDestroyed = !unit || unit.health <= 0;
  const isRed = unit?.team === 'red';

  // Derive weapon labels & ammo from backend stores when available so Cockpit matches Telemetry
  const primaryStore = unit?.weapons?.[0];
  const secondaryStore = unit?.weapons?.[1];

  const primaryLabel = primaryStore
    ? `FIRE ${primaryStore.label.toUpperCase()} [SPACE]`
    : unit?.domain === 'ground'
      ? 'FIRE AKASH SAM [SPACE]'
      : unit?.domain === 'sea'
        ? 'FIRE BRAHMOS SSM [SPACE]'
        : 'FIRE 30MM CANNON [SPACE]';

  const secondaryLabel = secondaryStore
    ? `LAUNCH ${secondaryStore.label.toUpperCase()} [F]`
    : unit?.domain === 'ground'
      ? 'FIRE AD AUTOCANNON [F]'
      : unit?.domain === 'sea'
        ? 'FIRE NAVAL DECK GUN [F]'
        : 'LAUNCH ASTRA BVR [F]';

  const primaryAmmo = primaryStore ? primaryStore.ammo : (unit?.ammo ?? 0);
  const secondaryAmmo = secondaryStore ? secondaryStore.ammo : (unit?.missiles ?? 0);

  const dpadBtnCls = isLight
    ? 'bg-slate-100 hover:bg-slate-200 active:bg-amber-500 text-slate-700 hover:text-slate-950 border-slate-300 disabled:opacity-40 disabled:cursor-not-allowed'
    : 'bg-slate-800 hover:bg-slate-700 active:bg-amber-600 text-slate-200 hover:text-white border-slate-700 disabled:opacity-40 disabled:cursor-not-allowed';

  const getDomainIcon = () => {
    if (!unit) return <Crosshair className="w-4 h-4 text-amber-500" />;
    switch (unit.domain) {
      case 'air': return <Plane className="w-4 h-4 text-sky-500" />;
      case 'ground': return <Shield className="w-4 h-4 text-emerald-500" />;
      case 'sea': return <Ship className="w-4 h-4 text-cyan-500" />;
    }
  };

  const getDomainStationName = () => {
    if (!unit) return 'UNIT CONTROL';
    switch (unit.domain) {
      case 'air': return 'FIGHTER COCKPIT';
      case 'ground': return 'AIR DEFENSE DECK';
      case 'sea': return 'WARSHIP HELM & CIC';
    }
  };

  return (
    <div className={embedded ? 'p-3 relative' : `border-2 border-amber-500/70 rounded-xl p-3.5 relative shadow-lg ${cardBg}`}>
      {/* Station Title & Manual Toggle */}
      <div className="flex items-center justify-between mb-3">
        <div className="flex items-center space-x-2">
          {getDomainIcon()}
          <h3 className="text-[11px] font-black text-amber-600 dark:text-amber-400 uppercase tracking-wider">
            {getDomainStationName()}
          </h3>
        </div>
        <button
          onClick={onToggleManual}
          disabled={isDestroyed}
          className={`px-2 py-0.5 rounded text-[10px] font-black transition flex items-center space-x-1 disabled:opacity-40 disabled:cursor-not-allowed ${
            manualOverride
              ? 'bg-amber-500 text-slate-950'
              : (isLight ? 'bg-slate-200 text-slate-700 hover:bg-slate-300' : 'bg-slate-800 text-slate-300 hover:bg-slate-700')
          }`}
          title="Press [M] to toggle manual flight override"
        >
          {manualOverride ? <User className="w-3 h-3" /> : <Bot className="w-3 h-3" />}
          <span>{manualOverride ? 'MANUAL [M]' : 'AUTO (AI)'}</span>
        </button>
      </div>

      {/* Status notice for destroyed or Red unit */}
      {isDestroyed && (
        <div className="mb-3 px-2.5 py-1.5 rounded-lg bg-rose-500/15 border border-rose-500/40 text-rose-600 dark:text-rose-400 text-[10px] font-bold flex items-center justify-center gap-1.5">
          <Skull className="w-3.5 h-3.5" />
          <span>UNIT DESTROYED — SELECT AN ALIVE UNIT</span>
        </div>
      )}
      {!isDestroyed && isRed && (
        <div className="mb-2.5 px-2 py-1 rounded-lg bg-sky-500/10 border border-sky-500/30 text-sky-600 dark:text-sky-400 text-[10px] font-semibold text-center">
          Inspecting Red Force (click a Blue unit to pilot)
        </div>
      )}

      {/* Manual Steer & Throttle D-PAD Controls */}
      <div className="grid grid-cols-3 gap-1.5 max-w-[180px] mx-auto mb-3">
        <div />
        <button
          disabled={isDestroyed}
          onClick={() => onSteer('fwd')}
          className={`p-2 rounded-lg text-xs font-bold transition flex items-center justify-center border ${dpadBtnCls}`}
          title="Forward / Speed Up [W]"
        >
          <ArrowUp className="w-4 h-4" />
        </button>
        <div />

        <button
          disabled={isDestroyed}
          onClick={() => onSteer('left')}
          className={`p-2 rounded-lg text-xs font-bold transition flex items-center justify-center border ${dpadBtnCls}`}
          title="Steer Left [A]"
        >
          <ArrowLeft className="w-4 h-4" />
        </button>
        <button
          disabled={isDestroyed}
          onClick={() => onSteer('back')}
          className={`p-2 rounded-lg text-xs font-bold transition flex items-center justify-center border ${dpadBtnCls}`}
          title="Slow Down / Reverse [S]"
        >
          <ArrowDown className="w-4 h-4" />
        </button>
        <button
          disabled={isDestroyed}
          onClick={() => onSteer('right')}
          className={`p-2 rounded-lg text-xs font-bold transition flex items-center justify-center border ${dpadBtnCls}`}
          title="Steer Right [D]"
        >
          <ArrowRight className="w-4 h-4" />
        </button>
      </div>

      {/* Weapons Fire Action Buttons */}
      <div className="space-y-2">
        <button
          disabled={isDestroyed || primaryAmmo <= 0}
          onClick={() => onFireWeapon('primary')}
          className="w-full bg-gradient-to-r from-amber-500 to-orange-500 hover:from-amber-400 hover:to-orange-400 active:scale-[0.98] disabled:opacity-45 disabled:cursor-not-allowed disabled:grayscale text-slate-950 font-black text-[11px] py-2.5 px-2 rounded-lg shadow-sm transition flex items-center justify-between"
        >
          <span className="flex items-center space-x-1.5 truncate">
            <Crosshair className="w-3.5 h-3.5 shrink-0" />
            <span className="truncate">{primaryLabel}</span>
          </span>
          <span className="ml-2 px-1.5 py-0.5 rounded bg-black/15 font-mono text-[10px] shrink-0">
            {primaryAmmo > 0 ? primaryAmmo : 'EMPTY'}
          </span>
        </button>

        <button
          disabled={isDestroyed || secondaryAmmo <= 0}
          onClick={() => onFireWeapon('secondary')}
          className="w-full bg-gradient-to-r from-rose-600 to-red-600 hover:from-rose-500 hover:to-red-500 active:scale-[0.98] disabled:opacity-45 disabled:cursor-not-allowed disabled:grayscale text-white font-black text-[11px] py-2.5 px-2 rounded-lg shadow-sm transition flex items-center justify-between"
        >
          <span className="flex items-center space-x-1.5 truncate">
            <Rocket className="w-3.5 h-3.5 shrink-0" />
            <span className="truncate">{secondaryLabel}</span>
          </span>
          <span className="ml-2 px-1.5 py-0.5 rounded bg-black/25 font-mono text-[10px] shrink-0">
            {secondaryAmmo > 0 ? secondaryAmmo : 'EMPTY'}
          </span>
        </button>
      </div>
    </div>
  );
};
