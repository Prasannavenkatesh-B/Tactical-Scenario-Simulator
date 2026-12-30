import type { TerrainType } from '../types/tactical';

export type BasemapMode = 'dark' | 'satellite' | 'topo' | 'vector3d' | 'osm';

export interface TheaterPreset {
  label: string;
  center: [number, number]; // [lng, lat]
  zoom: number;
  coordsText: string;
  defaultPitch: number;
  defaultBearing: number;
}

export const THEATER_PRESETS: Record<TerrainType, TheaterPreset> = {
  mountain: {
    label: 'LADAKH / LAC',
    center: [77.8, 34.2],
    zoom: 9.4,
    coordsText: '34.2°N, 77.8°E',
    defaultPitch: 56,
    defaultBearing: -18,
  },
  desert: {
    label: 'THAR DESERT',
    center: [70.9, 26.9],
    zoom: 9.2,
    coordsText: '26.9°N, 70.9°E',
    defaultPitch: 45,
    defaultBearing: -10,
  },
  archipelago: {
    label: 'ANDAMAN & NICOBAR',
    center: [92.75, 11.7],
    zoom: 9.1,
    coordsText: '11.7°N, 92.8°E',
    defaultPitch: 48,
    defaultBearing: 12,
  },
  ocean: {
    label: 'ARABIAN SEA',
    center: [71.8, 18.9],
    zoom: 8.6,
    coordsText: '18.9°N, 71.8°E',
    defaultPitch: 42,
    defaultBearing: 0,
  },
};

const KM_PER_DEG_LAT = 111.32;

/**
 * Convert TSS local battlespace coordinates (0..mapSizeKm, Y-down screen-style)
 * into georeferenced [lng, lat] centered on the selected theater preset.
 */
export function kmToLngLat(
  xKm: number,
  yKm: number,
  mapSizeKm: number,
  preset: TheaterPreset
): [number, number] {
  const [cLng, cLat] = preset.center;
  const kmPerDegLng = KM_PER_DEG_LAT * Math.cos((cLat * Math.PI) / 180);
  const dxKm = xKm - mapSizeKm / 2;
  const dyKm = mapSizeKm / 2 - yKm; // north is +lat, TSS y=0 is top
  return [cLng + dxKm / kmPerDegLng, cLat + dyKm / KM_PER_DEG_LAT];
}

/**
 * Inverse projection: real [lng, lat] back into TSS local (xKm, yKm),
 * clamped cleanly to [0, mapSizeKm].
 */
export function lngLatToKm(
  lng: number,
  lat: number,
  mapSizeKm: number,
  preset: TheaterPreset
): { xKm: number; yKm: number } {
  const [cLng, cLat] = preset.center;
  const kmPerDegLng = KM_PER_DEG_LAT * Math.cos((cLat * Math.PI) / 180);
  const dxKm = (lng - cLng) * kmPerDegLng;
  const dyKm = (lat - cLat) * KM_PER_DEG_LAT;
  const xKm = Math.max(0, Math.min(mapSizeKm, mapSizeKm / 2 + dxKm));
  const yKm = Math.max(0, Math.min(mapSizeKm, mapSizeKm / 2 - dyKm));
  return { xKm, yKm };
}

/** Build a closed GeoJSON circle polygon ring (in [lng, lat]) of radiusKm. */
export function buildCircleRing(
  xKm: number,
  yKm: number,
  radiusKm: number,
  mapSizeKm: number,
  preset: TheaterPreset,
  segments = 48
): [number, number][] {
  const ring: [number, number][] = [];
  for (let i = 0; i <= segments; i++) {
    const a = (i / segments) * Math.PI * 2;
    ring.push(kmToLngLat(xKm + Math.cos(a) * radiusKm, yKm + Math.sin(a) * radiusKm, mapSizeKm, preset));
  }
  return ring;
}

/** Build a closed GeoJSON radar cone sector polygon ring (in [lng, lat]). */
export function buildSectorRing(
  xKm: number,
  yKm: number,
  headingDeg: number,
  rangeKm: number,
  spreadDeg: number,
  mapSizeKm: number,
  preset: TheaterPreset,
  segments = 16
): [number, number][] {
  const ring: [number, number][] = [kmToLngLat(xKm, yKm, mapSizeKm, preset)];
  const startDeg = headingDeg - spreadDeg / 2;
  for (let i = 0; i <= segments; i++) {
    const deg = startDeg + (i / segments) * spreadDeg;
    // Heading 0 = North (y decreasing), 90 = East (x increasing)
    const rad = (deg * Math.PI) / 180;
    const px = xKm + Math.sin(rad) * rangeKm;
    const py = yKm - Math.cos(rad) * rangeKm;
    ring.push(kmToLngLat(px, py, mapSizeKm, preset));
  }
  ring.push(kmToLngLat(xKm, yKm, mapSizeKm, preset));
  return ring;
}

/** Build 10 km MGRS tactical grid lines covering [0..mapSizeKm]. */
export function buildMgrsGridGeoJson(
  mapSizeKm: number,
  preset: TheaterPreset,
  stepKm = 10
) {
  const features: Array<{
    type: 'Feature';
    properties: { kind: string };
    geometry: { type: 'LineString'; coordinates: [number, number][] };
  }> = [];
  for (let km = 0; km <= mapSizeKm; km += stepKm) {
    // Vertical meridian
    features.push({
      type: 'Feature',
      properties: { kind: km === 0 || km === mapSizeKm ? 'edge' : 'grid' },
      geometry: {
        type: 'LineString',
        coordinates: [
          kmToLngLat(km, 0, mapSizeKm, preset),
          kmToLngLat(km, mapSizeKm, mapSizeKm, preset),
        ],
      },
    });
    // Horizontal parallel
    features.push({
      type: 'Feature',
      properties: { kind: km === 0 || km === mapSizeKm ? 'edge' : 'grid' },
      geometry: {
        type: 'LineString',
        coordinates: [
          kmToLngLat(0, km, mapSizeKm, preset),
          kmToLngLat(mapSizeKm, km, mapSizeKm, preset),
        ],
      },
    });
  }
  return { type: 'FeatureCollection', features };
}

/** Convert a local-km polygon into a closed GeoJSON ring. */
export function polyKmToRing(
  poly: [number, number][],
  mapSizeKm: number,
  preset: TheaterPreset
): [number, number][] {
  const ring = poly.map(([x, y]) => kmToLngLat(x, y, mapSizeKm, preset));
  if (ring.length > 0) {
    const [fx, fy] = ring[0];
    const [lx, ly] = ring[ring.length - 1];
    if (fx !== lx || fy !== ly) ring.push([fx, fy]);
  }
  return ring;
}
