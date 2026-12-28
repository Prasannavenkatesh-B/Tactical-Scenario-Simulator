import React, { useRef, useEffect, useState } from 'react';
import { MousePointer2, Square, ShieldAlert, PlusCircle, Trash2 } from 'lucide-react';
import type {
  TacticalUnit, Projectile, Explosion, DamageText,
  TerrainType, ThemeMode, TacticalOverlays, PaintTool, RoeMode
} from '../types/tactical';

interface RadarCanvasProps {
  entitiesRef: React.MutableRefObject<TacticalUnit[]>;
  projectilesRef: React.MutableRefObject<Projectile[]>;
  explosionsRef: React.MutableRefObject<Explosion[]>;
  damageTextsRef: React.MutableRefObject<DamageText[]>;
  selectedUnitId: string;
  onSelectUnit: (id: string) => void;
  mapTerrain: TerrainType;
  theme: ThemeMode;
  toggles: TacticalOverlays;
  blueAlive: number;
  blueTotal: number;
  redAlive: number;
  redTotal: number;
  mapSizeKm?: number;
  roeMode?: RoeMode;
  isPlaying?: boolean;
  paintTool?: PaintTool;
  onChangePaintTool?: (tool: PaintTool) => void;
  borderPolygon?: [number, number][] | null;
  nfzPolygons?: [number, number][][];
  onDrawBorder?: (poly: [number, number][]) => void;
  onAddNfz?: (poly: [number, number][]) => void;
  onClearZones?: () => void;
  onDeployUnit?: (team: 'blue' | 'red', xKm: number, yKm: number) => void;
}

export const RadarCanvas: React.FC<RadarCanvasProps> = ({
  entitiesRef,
  projectilesRef,
  explosionsRef,
  damageTextsRef,
  selectedUnitId,
  onSelectUnit,
  mapTerrain,
  theme,
  toggles,
  blueAlive,
  blueTotal,
  redAlive,
  redTotal,
  mapSizeKm = 100.0,
  roeMode = 'war',
  isPlaying = true,
  paintTool = 'select',
  onChangePaintTool,
  borderPolygon = null,
  nfzPolygons = [],
  onDrawBorder,
  onAddNfz,
  onClearZones,
  onDeployUnit,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const dragStartRef = useRef<{ xKm: number; yKm: number } | null>(null);
  const dragCurrRef = useRef<{ xKm: number; yKm: number } | null>(null);
  const [, setTick] = useState(0);
  const MAP_KM = mapSizeKm;
  const isLight = theme === 'light';

  useEffect(() => {
    let animationFrameId: number;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let sweepAngle = 0;

    const render = () => {
      if (!canvas.parentElement) return;
      const pWidth = canvas.parentElement.clientWidth;
      const pHeight = canvas.parentElement.clientHeight;
      if (canvas.width !== pWidth || canvas.height !== pHeight) {
        canvas.width = pWidth;
        canvas.height = pHeight;
      }
      const width = canvas.width;
      const height = canvas.height;

      const kmToCanvas = (xKm: number, yKm: number) => ({
        x: (xKm / MAP_KM) * width,
        y: (yKm / MAP_KM) * height,
      });

      // 1. CLEAR & BACKGROUND FILL
      if (isLight) {
        if (mapTerrain === 'desert') ctx.fillStyle = '#f8f1e5';
        else if (mapTerrain === 'archipelago') ctx.fillStyle = '#e0f2fe';
        else if (mapTerrain === 'mountain') ctx.fillStyle = '#f1f5f9';
        else ctx.fillStyle = '#e0f2fe';
      } else {
        if (mapTerrain === 'desert') ctx.fillStyle = '#1c130b';
        else if (mapTerrain === 'archipelago') ctx.fillStyle = '#03142e';
        else if (mapTerrain === 'mountain') ctx.fillStyle = '#0a101d';
        else ctx.fillStyle = '#020d24';
      }
      ctx.fillRect(0, 0, width, height);

      // 2. TOPOGRAPHIC TERRAIN
      if (toggles.terrain) {
        if (mapTerrain === 'archipelago') {
          // Island Landmasses
          const islands = [
            { x: 30, y: 35, rx: 14, ry: 9 },
            { x: 70, y: 25, rx: 12, ry: 8 },
            { x: 45, y: 70, rx: 16, ry: 10 },
            { x: 80, y: 75, rx: 10, ry: 7 },
          ];
          islands.forEach(isl => {
            const pt = kmToCanvas(isl.x, isl.y);
            const rxPix = (isl.rx / MAP_KM) * width;
            const ryPix = (isl.ry / MAP_KM) * height;
            ctx.beginPath();
            ctx.ellipse(pt.x, pt.y, rxPix, ryPix, 0.2, 0, Math.PI * 2);
            ctx.fillStyle = isLight ? '#bbf7d0' : '#064e3b';
            ctx.fill();
            ctx.strokeStyle = isLight ? '#86efac' : '#047857';
            ctx.lineWidth = 1.5;
            ctx.stroke();
          });
        } else if (mapTerrain === 'desert') {
          // Dunes and Mesas
          const dunes = [
            { x: 25, y: 20, r: 15 },
            { x: 75, y: 40, r: 20 },
            { x: 35, y: 80, r: 18 },
          ];
          dunes.forEach(d => {
            const pt = kmToCanvas(d.x, d.y);
            const rPix = (d.r / MAP_KM) * width;
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, rPix, 0, Math.PI * 2);
            ctx.fillStyle = isLight ? '#fed7aa' : '#451a03';
            ctx.fill();
          });
        } else if (mapTerrain === 'mountain') {
          // Ridge Contour Lines
          ctx.strokeStyle = isLight ? '#cbd5e1' : '#334155';
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(0, height * 0.4);
          ctx.bezierCurveTo(width * 0.3, height * 0.2, width * 0.7, height * 0.6, width, height * 0.3);
          ctx.stroke();
          ctx.beginPath();
          ctx.moveTo(0, height * 0.7);
          ctx.bezierCurveTo(width * 0.4, height * 0.5, width * 0.6, height * 0.9, width, height * 0.65);
          ctx.stroke();
        }
      }

      // 3. MGRS 10 KM TACTICAL GRID
      if (toggles.grid) {
        ctx.strokeStyle = isLight ? 'rgba(100, 116, 139, 0.15)' : 'rgba(56, 189, 248, 0.08)';
        ctx.lineWidth = 1;
        for (let km = 10; km < MAP_KM; km += 10) {
          const pt = kmToCanvas(km, km);
          ctx.beginPath();
          ctx.moveTo(pt.x, 0);
          ctx.lineTo(pt.x, height);
          ctx.stroke();
          ctx.beginPath();
          ctx.moveTo(0, pt.y);
          ctx.lineTo(width, pt.y);
          ctx.stroke();
        }
      }

      // 4. RADAR ROTATING SWEEP BEAM
      sweepAngle = (sweepAngle + 0.015) % (Math.PI * 2);
      const cx = width / 2;
      const cy = height / 2;
      const maxR = Math.hypot(width, height) / 2;
      const grad = ctx.createRadialGradient(cx, cy, 10, cx, cy, maxR);
      grad.addColorStop(0, isLight ? 'rgba(14, 165, 233, 0.08)' : 'rgba(14, 165, 233, 0.12)');
      grad.addColorStop(1, 'transparent');
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.arc(cx, cy, maxR, sweepAngle, sweepAngle + 0.35);
      ctx.closePath();
      ctx.fill();

      // 5. UNITS
      entitiesRef.current.forEach(u => {
        if (u.health <= 0) return;
        const cPt = kmToCanvas(u.x, u.y);
        const isSelected = (u.id === selectedUnitId);

        // Trajectory Trails
        if (toggles.trails && u.trail.length > 1) {
          ctx.strokeStyle = u.team === 'blue'
            ? (isLight ? 'rgba(2, 132, 199, 0.4)' : 'rgba(56, 189, 248, 0.4)')
            : (isLight ? 'rgba(225, 29, 72, 0.4)' : 'rgba(244, 63, 94, 0.4)');
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          u.trail.forEach((p, idx) => {
            const trPt = kmToCanvas(p.x, p.y);
            if (idx === 0) ctx.moveTo(trPt.x, trPt.y);
            else ctx.lineTo(trPt.x, trPt.y);
          });
          ctx.stroke();
        }

        // Radar Sensor Cones
        if (toggles.radar) {
          const rRangePix = ((u.domain === 'air' ? 45 : (u.domain === 'sea' ? 40 : 35)) / MAP_KM) * width;
          const rad = (u.heading * Math.PI) / 180;
          const spread = (60 * Math.PI) / 180;
          ctx.fillStyle = u.team === 'blue'
            ? (isSelected ? 'rgba(56, 189, 248, 0.15)' : 'rgba(56, 189, 248, 0.05)')
            : 'rgba(244, 63, 94, 0.04)';
          ctx.beginPath();
          ctx.moveTo(cPt.x, cPt.y);
          ctx.arc(cPt.x, cPt.y, rRangePix, rad - Math.PI / 2 - spread / 2, rad - Math.PI / 2 + spread / 2);
          ctx.closePath();
          ctx.fill();
        }

        // Weapon Engagement Zones (WEZ)
        if (toggles.wez && isSelected) {
          const wRangePix = ((u.domain === 'air' ? 28 : (u.domain === 'sea' ? 35 : 22)) / MAP_KM) * width;
          ctx.strokeStyle = u.team === 'blue' ? 'rgba(56, 189, 248, 0.5)' : 'rgba(244, 63, 94, 0.5)';
          ctx.lineWidth = 1;
          ctx.setLineDash([4, 4]);
          ctx.beginPath();
          ctx.arc(cPt.x, cPt.y, wRangePix, 0, Math.PI * 2);
          ctx.stroke();
          ctx.setLineDash([]);
        }

        // Selection Reticle
        if (isSelected) {
          ctx.strokeStyle = '#f59e0b';
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(cPt.x, cPt.y, 16, 0, Math.PI * 2);
          ctx.stroke();
        }

        // Unit Symbology
        ctx.save();
        ctx.translate(cPt.x, cPt.y);
        ctx.rotate((u.heading * Math.PI) / 180);

        const primaryColor = u.team === 'blue' ? '#0284c7' : '#e11d48';
        ctx.fillStyle = primaryColor;
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.5;

        if (u.domain === 'air') {
          // Fighter Jet Chevron
          ctx.beginPath();
          ctx.moveTo(0, -11);
          ctx.lineTo(8, 9);
          ctx.lineTo(0, 5);
          ctx.lineTo(-8, 9);
          ctx.closePath();
          ctx.fill();
          ctx.stroke();
        } else if (u.domain === 'ground') {
          // Armored Tank Shield
          ctx.beginPath();
          ctx.rect(-8, -8, 16, 16);
          ctx.fill();
          ctx.stroke();
          // Cannon barrel
          ctx.beginPath();
          ctx.moveTo(0, -8);
          ctx.lineTo(0, -14);
          ctx.stroke();
        } else {
          // Naval Frigate Wedge
          ctx.beginPath();
          ctx.moveTo(0, -14);
          ctx.lineTo(7, 4);
          ctx.lineTo(6, 12);
          ctx.lineTo(-6, 12);
          ctx.lineTo(-7, 4);
          ctx.closePath();
          ctx.fill();
          ctx.stroke();
        }
        ctx.restore();

        // Label & Health Bar
        ctx.font = '10px ui-monospace, monospace';
        ctx.fillStyle = isLight ? '#0f172a' : '#f8fafc';
        ctx.fillText(u.id, cPt.x + 12, cPt.y - 4);

        // Health Bar
        const barW = 24;
        const barH = 3;
        const hpPct = u.health / (u.maxHealth || 100);
        ctx.fillStyle = 'rgba(0, 0, 0, 0.4)';
        ctx.fillRect(cPt.x - barW / 2, cPt.y + 12, barW, barH);
        ctx.fillStyle = hpPct > 0.5 ? '#10b981' : (hpPct > 0.2 ? '#f59e0b' : '#ef4444');
        ctx.fillRect(cPt.x - barW / 2, cPt.y + 12, barW * hpPct, barH);
      });

      // 6. PROJECTILES
      projectilesRef.current.forEach(p => {
        const cPt = kmToCanvas(p.x, p.y);
        if (p.type === 'missile') {
          ctx.fillStyle = '#f97316';
          ctx.beginPath();
          ctx.arc(cPt.x, cPt.y, 3, 0, Math.PI * 2);
          ctx.fill();
        } else {
          ctx.fillStyle = '#eab308';
          ctx.beginPath();
          ctx.arc(cPt.x, cPt.y, 2, 0, Math.PI * 2);
          ctx.fill();
        }
      });

      // 7. EXPLOSIONS
      explosionsRef.current.forEach(exp => {
        const cPt = kmToCanvas(exp.x, exp.y);
        ctx.strokeStyle = exp.color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(cPt.x, cPt.y, exp.radius, 0, Math.PI * 2);
        ctx.stroke();
      });

      // 8. DAMAGE FLOATING TEXTS
      ctx.font = 'bold 11px ui-monospace, monospace';
      damageTextsRef.current.forEach(dt => {
        const cPt = kmToCanvas(dt.x, dt.y);
        ctx.fillStyle = dt.color;
        ctx.fillText(dt.text, cPt.x - 12, cPt.y);
      });

      // Custom Painted Gaming Area Border Polygon
      if (borderPolygon && borderPolygon.length >= 3) {
        ctx.save();
        ctx.beginPath();
        borderPolygon.forEach(([px, py], i) => {
          const pt = kmToCanvas(px, py);
          if (i === 0) ctx.moveTo(pt.x, pt.y);
          else ctx.lineTo(pt.x, pt.y);
        });
        ctx.closePath();
        ctx.strokeStyle = '#06b6d4';
        ctx.lineWidth = 2.5;
        ctx.setLineDash([8, 6]);
        ctx.stroke();
        ctx.restore();
      }

      // Painted No-Fly Zone (NFZ) Exclusion Polygons
      nfzPolygons.forEach(poly => {
        if (poly.length < 3) return;
        ctx.save();
        ctx.beginPath();
        poly.forEach(([px, py], i) => {
          const pt = kmToCanvas(px, py);
          if (i === 0) ctx.moveTo(pt.x, pt.y);
          else ctx.lineTo(pt.x, pt.y);
        });
        ctx.closePath();
        ctx.fillStyle = 'rgba(244, 63, 94, 0.16)';
        ctx.fill();
        ctx.strokeStyle = '#f43f5e';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([5, 4]);
        ctx.stroke();
        const pt0 = kmToCanvas(poly[0][0], poly[0][1]);
        ctx.fillStyle = '#fb7185';
        ctx.font = 'bold 10px monospace';
        ctx.fillText('NFZ', pt0.x + 6, pt0.y + 12);
        ctx.restore();
      });

      // Active Drag Rectangle Preview for Border / NFZ marking
      if (dragStartRef.current && dragCurrRef.current && (paintTool === 'border' || paintTool === 'nfz')) {
        const p1 = kmToCanvas(dragStartRef.current.xKm, dragStartRef.current.yKm);
        const p2 = kmToCanvas(dragCurrRef.current.xKm, dragCurrRef.current.yKm);
        ctx.save();
        ctx.strokeStyle = paintTool === 'border' ? '#06b6d4' : '#f43f5e';
        ctx.fillStyle = paintTool === 'border' ? 'rgba(6, 182, 212, 0.10)' : 'rgba(244, 63, 94, 0.18)';
        ctx.lineWidth = 2;
        ctx.setLineDash([6, 4]);
        const rx = Math.min(p1.x, p2.x);
        const ry = Math.min(p1.y, p2.y);
        const rw = Math.abs(p2.x - p1.x);
        const rh = Math.abs(p2.y - p1.y);
        ctx.fillRect(rx, ry, rw, rh);
        ctx.strokeRect(rx, ry, rw, rh);
        ctx.restore();
      }

      // Ordnance Pips & WINCHESTER markers under alive units
      entitiesRef.current.forEach(u => {
        if (u.health <= 0) return;
        const cPt = kmToCanvas(u.x, u.y);
        if (u.winchester || (u.ammo <= 0 && u.missiles <= 0)) {
          ctx.fillStyle = '#f59e0b';
          ctx.font = 'bold 9px monospace';
          ctx.fillText('EMPTY', cPt.x - 14, cPt.y + 24);
        }
      });

      animationFrameId = requestAnimationFrame(render);
    };

    animationFrameId = requestAnimationFrame(render);
    return () => cancelAnimationFrame(animationFrameId);
  }, [mapTerrain, theme, toggles, selectedUnitId, MAP_KM, borderPolygon, nfzPolygons, paintTool]);

  const toWorldKm = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return { xKm: 0, yKm: 0 };
    const rect = canvas.getBoundingClientRect();
    const cx = e.clientX - rect.left;
    const cy = e.clientY - rect.top;
    return {
      xKm: Math.max(0, Math.min(MAP_KM, (cx / rect.width) * MAP_KM)),
      yKm: Math.max(0, Math.min(MAP_KM, (cy / rect.height) * MAP_KM)),
    };
  };

  return (
    <div className="flex-1 relative flex items-center justify-center overflow-hidden">
      <canvas
        ref={canvasRef}
        onMouseDown={(e) => {
          const { xKm, yKm } = toWorldKm(e);
          if (paintTool === 'border' || paintTool === 'nfz') {
            dragStartRef.current = { xKm, yKm };
            dragCurrRef.current = { xKm, yKm };
            setTick(t => t + 1);
            return;
          }
          if (paintTool === 'deploy_blue' && onDeployUnit) {
            onDeployUnit('blue', xKm, yKm);
            return;
          }
          if (paintTool === 'deploy_red' && onDeployUnit) {
            onDeployUnit('red', xKm, yKm);
            return;
          }
          let nearest: TacticalUnit | null = null;
          let minD = 999;
          entitiesRef.current.forEach(u => {
            const d = Math.hypot(u.x - xKm, u.y - yKm);
            if (d < minD && d < MAP_KM * 0.08) {
              minD = d;
              nearest = u;
            }
          });
          if (nearest) onSelectUnit((nearest as TacticalUnit).id);
        }}
        onMouseMove={(e) => {
          if (dragStartRef.current && (paintTool === 'border' || paintTool === 'nfz')) {
            dragCurrRef.current = toWorldKm(e);
          }
        }}
        onMouseUp={() => {
          if (dragStartRef.current && dragCurrRef.current) {
            const x1 = Math.min(dragStartRef.current.xKm, dragCurrRef.current.xKm);
            const x2 = Math.max(dragStartRef.current.xKm, dragCurrRef.current.xKm);
            const y1 = Math.min(dragStartRef.current.yKm, dragCurrRef.current.yKm);
            const y2 = Math.max(dragStartRef.current.yKm, dragCurrRef.current.yKm);
            if (x2 - x1 > 2 && y2 - y1 > 2) {
              const poly: [number, number][] = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]];
              if (paintTool === 'border' && onDrawBorder) onDrawBorder(poly);
              if (paintTool === 'nfz' && onAddNfz) onAddNfz(poly);
            }
          }
          dragStartRef.current = null;
          dragCurrRef.current = null;
        }}
        className={`w-full h-full ${
          paintTool === 'select' ? 'cursor-pointer' : paintTool === 'border' || paintTool === 'nfz' ? 'cursor-crosshair' : 'cursor-cell'
        }`}
      />

      {/* Active Paint Tool Hint Pill */}
      {paintTool !== 'select' && (
        <div className="absolute top-16 right-4 z-10 px-2.5 py-1 rounded-lg bg-sky-600/90 text-white text-[10px] font-bold shadow-lg pointer-events-none">
          {paintTool === 'border' && 'Drag rectangle to set Border polygon'}
          {paintTool === 'nfz' && 'Drag rectangle to add No-Fly Zone'}
          {paintTool === 'deploy_blue' && 'Click map to deploy Blue Air AC1'}
          {paintTool === 'deploy_red' && 'Click map to deploy Red Air AC1'}
        </div>
      )}

      {/* TSS Mission Painting Toolbar (Top Right of Canvas) */}
      {onChangePaintTool && (
        <div className={`absolute top-4 right-4 z-10 flex items-center space-x-1 p-1.5 rounded-xl border shadow-xl ${
          isLight ? 'bg-white/95 border-slate-200' : 'bg-slate-900/95 border-slate-800'
        }`}>
          {([
            { id: 'select', label: 'Select', icon: <MousePointer2 className="w-3.5 h-3.5" /> },
            { id: 'border', label: 'Border', icon: <Square className="w-3.5 h-3.5" /> },
            { id: 'nfz', label: 'NFZ', icon: <ShieldAlert className="w-3.5 h-3.5" /> },
            { id: 'deploy_blue', label: '+Blue', icon: <PlusCircle className="w-3.5 h-3.5 text-sky-500" /> },
            { id: 'deploy_red', label: '+Red', icon: <PlusCircle className="w-3.5 h-3.5 text-rose-500" /> },
          ] as Array<{ id: PaintTool; label: string; icon: React.ReactNode }>).map(tool => (
            <button
              key={tool.id}
              onClick={() => onChangePaintTool(tool.id)}
              className={`flex items-center space-x-1 px-2 py-1 rounded-lg text-[10px] font-bold transition ${
                paintTool === tool.id
                  ? 'bg-sky-600 text-white'
                  : (isLight ? 'text-slate-600 hover:bg-slate-200' : 'text-slate-300 hover:bg-slate-800')
              }`}
            >
              {tool.icon}
              <span>{tool.label}</span>
            </button>
          ))}
          {onClearZones && (borderPolygon || nfzPolygons.length > 0) && (
            <button
              onClick={onClearZones}
              className="p-1.5 rounded-lg text-rose-500 hover:bg-rose-500/10"
              title="Clear Borders & NFZs"
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      )}

      {/* Mini In-Canvas Status HUD */}
      <div className={`absolute top-4 left-4 rounded-xl p-3 text-xs font-mono space-y-1.5 pointer-events-none z-10 shadow-xl border ${
        isLight ? 'bg-white/90 backdrop-blur border-slate-200 text-slate-800' : 'bg-slate-900/90 backdrop-blur border-slate-800 text-slate-300'
      }`}>
        <div className="flex items-center justify-between font-bold border-b pb-1 border-slate-200 dark:border-slate-800">
          <span className="text-amber-600 dark:text-amber-400 font-black tracking-wide">
            MAP: {mapTerrain.toUpperCase()} ({MAP_KM}km)
          </span>
          <span className={`text-[10px] ml-3 font-black ${isPlaying ? 'text-emerald-500' : 'text-amber-500'}`}>
            {isPlaying ? '● LIVE' : '⏸ PAUSED'}
          </span>
        </div>
        <div className="flex space-x-4 pt-0.5">
          <div>Blue: <b className="text-sky-600 dark:text-sky-400 text-sm">{blueAlive}</b>/{blueTotal}</div>
          <div>Red: <b className="text-rose-600 dark:text-rose-400 text-sm">{redAlive}</b>/{redTotal}</div>
        </div>
        <div className="text-[11px] text-slate-500 dark:text-slate-400 pt-0.5">
          ROE: <b className={roeMode === 'war' ? 'text-rose-500' : roeMode === 'escalation' ? 'text-amber-500' : 'text-emerald-500'}>
            {roeMode.toUpperCase()}
          </b>
        </div>
      </div>
    </div>
  );
};
