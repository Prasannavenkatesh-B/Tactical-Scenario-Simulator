import ms from 'milsymbol';
import type { TacticalUnit, ThemeMode } from '../types/tactical';

/**
 * Maps TSS unit (team, domain, class/variant) to a standard
 * MIL-STD-2525C / NATO APP-6C 15-character SIDC.
 */
export function getUnitSidc(unit: Pick<TacticalUnit, 'team' | 'domain' | 'class'>): string {
  const aff = unit.team === 'blue' ? 'F' : unit.team === 'red' ? 'H' : 'N';
  const cls = (unit.class || '').toUpperCase();

  if (unit.domain === 'air') {
    // Fixed Wing Interceptor for AC2, otherwise Fighter
    if (cls.includes('AC2') || cls.includes('INTERCEPT')) return `S${aff}APMFI--------`;
    return `S${aff}APMF---------`;
  }
  if (unit.domain === 'ground') {
    // Armored Tank vs Air Defense (SAM)
    if (cls.includes('TANK') && !cls.includes('SAM')) return `S${aff}GPUCA--------`;
    return `S${aff}GPUCD--------`;
  }
  // Sea surface combatant (Frigate / Destroyer)
  return `S${aff}SPCLFF-------`;
}

interface CachedSymbol {
  canvas: HTMLCanvasElement;
  anchorX: number;
  anchorY: number;
}

const symbolCache = new Map<string, CachedSymbol>();

/**
 * Returns a cached offscreen HTMLCanvasElement rendered by `milsymbol`
 * so 60 FPS canvas rendering never re-parses SVG paths each frame.
 */
export function getMilSymbolCanvas(
  unit: Pick<TacticalUnit, 'team' | 'domain' | 'class'>,
  theme: ThemeMode,
  size = 26
): CachedSymbol {
  const sidc = getUnitSidc(unit);
  const key = `${sidc}_${theme}_${size}`;
  const cached = symbolCache.get(key);
  if (cached) return cached;

  const isLight = theme === 'light';
  const sym = new ms.Symbol(sidc, {
    size,
    frame: true,
    fill: true,
    outlineWidth: isLight ? 2 : 1.5,
    outlineColor: isLight ? 'rgba(255,255,255,0.85)' : 'rgba(2,6,23,0.9)',
  });

  const anchor = sym.getAnchor();
  const entry: CachedSymbol = {
    canvas: sym.asCanvas(),
    anchorX: anchor.x,
    anchorY: anchor.y,
  };
  symbolCache.set(key, entry);
  return entry;
}
