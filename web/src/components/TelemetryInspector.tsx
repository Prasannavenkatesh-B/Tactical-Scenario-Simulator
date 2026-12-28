import React from 'react';
import { Shield, Compass, Navigation, Crosshair, AlertTriangle } from 'lucide-react';
import type { TacticalUnit, ThemeMode, WeaponStore } from '../types/tactical';

interface TelemetryInspectorProps {
  unit: TacticalUnit | undefined;
  theme: ThemeMode;
  embedded?: boolean;
}

function getFallbackWeapons(unit: TacticalUnit): WeaponStore[] {
  if (unit.domain === 'air') {
    return [
      {
        type: 'CANNON',
        label: '30mm Cannon',
        ammo: unit.ammo,
        max_ammo: 250,
        range_km: 3.5,
        cooldown_s: 0,
        ready: unit.ammo > 0,
      },
      {
        type: 'ROCKET',
        label: 'Astra BVR / Missile',
        ammo: unit.missiles,
        max_ammo: 4,
        range_km: 12,
        cooldown_s: 0,
        ready: unit.missiles > 0,
      },
    ];
  }
  if (unit.domain === 'ground') {
    return [
      {
        type: 'SAM',
        label: 'Akash SAM',
        ammo: unit.missiles,
        max_ammo: 8,
        range_km: 8.0,
        cooldown_s: 0,
        ready: unit.missiles > 0,
      },
      {
        type: 'CANNON',
        label: 'AD Autocannon',
        ammo: unit.ammo,
        max_ammo: 100,
        range_km: 2.5,
        cooldown_s: 0,
        ready: unit.ammo > 0,
      },
    ];
  }
  return [
    {
      type: 'MISSILE',
      label: 'BrahMos SSM',
      ammo: unit.missiles,
      max_ammo: 16,
      range_km: 15.0,
      cooldown_s: 0,
      ready: unit.missiles > 0,
    },
    {
      type: 'CANNON',
      label: 'Naval Deck Gun',
      ammo: unit.ammo,
      max_ammo: 150,
      range_km: 5.0,
      cooldown_s: 0,
      ready: unit.ammo > 0,
    },
  ];
}

export const TelemetryInspector: React.FC<TelemetryInspectorProps> = ({ unit, theme, embedded = false }) => {
  const isLight = theme === 'light';
  const cardBg = isLight ? 'bg-white border-slate-200 shadow-sm' : 'bg-slate-950 border-slate-800';
  const textMuted = isLight ? 'text-slate-500' : 'text-slate-400';

  if (!unit) {
    return (
      <div className={`border rounded-xl p-3 text-xs ${cardBg}`}>
        <span className={textMuted}>No unit selected</span>
      </div>
    );
  }

  const healthPct = Math.round((unit.health / (unit.maxHealth || 100)) * 100);
  const isDestroyed = unit.health <= 0;
  const weapons = unit.weapons && unit.weapons.length > 0 ? unit.weapons : getFallbackWeapons(unit);
  const isWinchester = unit.winchester ?? weapons.every(w => w.ammo <= 0);

  return (
    <div className={embedded ? 'p-3 space-y-2.5' : `border rounded-xl p-3.5 space-y-3 ${cardBg}`}>
      <div className="flex items-center justify-between border-b pb-2 border-slate-200 dark:border-slate-800">
        <div className="flex items-center space-x-1.5">
          <Navigation className="w-3.5 h-3.5 text-sky-500" />
          <h3 className="text-xs font-black uppercase tracking-wider text-sky-600 dark:text-sky-400">
            {unit.id}
          </h3>
        </div>
        <div className="flex items-center gap-1.5">
          {isDestroyed && (
            <span className="text-[10px] px-1.5 py-0.5 rounded font-black tracking-wider bg-rose-500 text-white">
              KIA
            </span>
          )}
          <span className={`text-[10px] px-2 py-0.5 rounded font-black tracking-wider ${
            unit.team === 'blue'
              ? 'bg-sky-500/20 text-sky-700 dark:text-sky-300'
              : 'bg-rose-500/20 text-rose-700 dark:text-rose-300'
          }`}>
            {unit.team.toUpperCase()} FORCE
          </span>
        </div>
      </div>

      <div className={`text-xs font-mono space-y-1.5 ${isLight ? 'text-slate-700' : 'text-slate-300'}`}>
        <div className="flex justify-between items-center">
          <span className={textMuted}>Callsign:</span>
          <b className="font-bold text-sky-600 dark:text-sky-400">{unit.id}</b>
        </div>
        <div className="flex justify-between items-center">
          <span className={textMuted}>Platform:</span>
          <span className="font-bold">{unit.class}</span>
        </div>
        <div className="flex justify-between items-center">
          <span className={textMuted}>Position:</span>
          <span>X: {unit.x.toFixed(1)} km | Y: {unit.y.toFixed(1)} km</span>
        </div>
        <div className="flex justify-between items-center">
          <span className={textMuted}>Velocity / Alt:</span>
          <span>{Math.round(unit.speed)} kts | Alt: {unit.alt.toFixed(1)} km</span>
        </div>
        <div className="flex justify-between items-center">
          <span className={textMuted}>Bearing:</span>
          <div className="flex items-center space-x-1">
            <Compass className="w-3 h-3 text-amber-500" />
            <span>{Math.round(unit.heading)}°</span>
          </div>
        </div>

        {/* Structural Integrity Bar */}
        <div className="pt-2 border-t border-slate-200 dark:border-slate-800">
          <div className="flex justify-between text-[11px] mb-1">
            <span className="flex items-center space-x-1">
              <Shield className="w-3 h-3 text-emerald-500" />
              <span>Structural Integrity:</span>
            </span>
            <b className={healthPct > 50 ? 'text-emerald-500' : (healthPct > 20 ? 'text-amber-500' : 'text-rose-500')}>
              {healthPct}%
            </b>
          </div>
          <div className="w-full bg-slate-200 dark:bg-slate-800 rounded-full h-2 overflow-hidden">
            <div
              className={`h-full transition-all duration-300 ${
                healthPct > 50 ? 'bg-emerald-500' : (healthPct > 20 ? 'bg-amber-500' : 'bg-rose-500')
              }`}
              style={{ width: `${Math.max(0, healthPct)}%` }}
            />
          </div>
        </div>

        {/* Multi-Domain Armament Stores */}
        <div className="pt-2 border-t border-slate-200 dark:border-slate-800 space-y-2">
          <div className="flex items-center justify-between text-[10px] font-bold uppercase tracking-wider">
            <span className="flex items-center gap-1 text-amber-500">
              <Crosshair className="w-3 h-3" /> Armament Stores
            </span>
            {isWinchester && (
              <span className="px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-500 flex items-center gap-0.5">
                <AlertTriangle className="w-2.5 h-2.5" /> WINCHESTER
              </span>
            )}
          </div>
          {weapons.map(w => {
            const pct = w.max_ammo > 0 ? Math.min(100, Math.round((w.ammo / w.max_ammo) * 100)) : 0;
            return (
              <div key={w.type} className="space-y-0.5">
                <div className="flex justify-between text-[11px]">
                  <span className="font-bold truncate">{w.label}</span>
                  <span>
                    <b className={w.ammo > 0 ? (w.ready ? 'text-emerald-500' : 'text-amber-500') : 'text-rose-500'}>
                      {w.ammo}
                    </b>
                    <span className={textMuted}>/{w.max_ammo}</span>
                    {w.range_km > 0 && <span className={`ml-1.5 text-[10px] ${textMuted}`}>({w.range_km}km)</span>}
                  </span>
                </div>
                <div className="w-full bg-slate-200 dark:bg-slate-800 rounded-full h-1.5 overflow-hidden">
                  <div
                    className={`h-full transition-all ${
                      w.ammo <= 0 ? 'bg-rose-500' : w.ready ? 'bg-emerald-500' : 'bg-amber-500'
                    }`}
                    style={{ width: `${pct}%` }}
                  />
                </div>
                {w.cooldown_s > 0 && (
                  <div className="text-[9px] text-amber-500 text-right">RELOADING {w.cooldown_s.toFixed(1)}s</div>
                )}
              </div>
            );
          })}
        </div>

        {/* AI Doctrine / Intent */}
        <div className="pt-1.5 flex items-center justify-between text-[10px] border-t border-slate-200 dark:border-slate-800">
          <span className={textMuted}>Doctrinal Mode:</span>
          <span className="px-1.5 py-0.5 rounded bg-sky-500/10 text-sky-500 font-bold">
            {unit.intent}
          </span>
        </div>
        {unit.inNfz && (
          <div className="px-2 py-1 rounded bg-rose-500/20 text-rose-500 text-[10px] font-bold text-center">
            ⚠ INSIDE NO-FLY ZONE
          </div>
        )}
      </div>
    </div>
  );
};
