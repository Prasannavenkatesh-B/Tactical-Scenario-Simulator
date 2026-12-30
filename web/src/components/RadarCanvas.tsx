import React, { useEffect, useRef, useState, useCallback } from 'react';
import * as maplibregl from 'maplibre-gl';
import workerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?url';
import 'maplibre-gl/dist/maplibre-gl.css';
import {
  MousePointer2, Square, ShieldAlert, PlusCircle, Trash2,
  Mountain, Layers, LocateFixed, Compass
} from 'lucide-react';
import { getMilSymbolCanvas, getUnitSidc } from '../utils/milSymbols';
import {
  THEATER_PRESETS,
  buildCircleRing,
  buildMgrsGridGeoJson,
  buildSectorRing,
  kmToLngLat,
  lngLatToKm,
  polyKmToRing,
  type BasemapMode,
} from '../utils/geoTransform';
import type {
  TacticalUnit, Projectile, Explosion, DamageText,
  TerrainType, ThemeMode, TacticalOverlays, PaintTool, RoeMode
} from '../types/tactical';

// Bundle MapLibre web worker via Vite so 3D terrain DEM & vector tiles always load offline
maplibregl.setWorkerUrl(workerUrl);

const AWS_TERRARIUM_TILES = [
  'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png',
];

function buildMapStyle(mode: BasemapMode, theme: ThemeMode): string | maplibregl.StyleSpecification {
  if (mode === 'vector3d') {
    // Free zero-API-key OpenFreeMap vector tiles with 3D extruded buildings
    return theme === 'light'
      ? 'https://tiles.openfreemap.org/styles/liberty'
      : 'https://tiles.openfreemap.org/styles/dark';
  }

  let tileUrl = 'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}';
  let attribution = 'Tiles © Esri — Esri, DeLorme, NAVTEQ';
  if (mode === 'satellite') {
    tileUrl = 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}';
    attribution = 'Tiles © Esri — Source: Esri, Maxar, Earthstar Geographics';
  } else if (mode === 'topo') {
    tileUrl = 'https://tile.opentopomap.org/{z}/{x}/{y}.png';
    attribution = '© OpenTopoMap (CC-BY-SA) © OpenStreetMap contributors';
  } else if (mode === 'osm') {
    tileUrl = 'https://tile.openstreetmap.org/{z}/{x}/{y}.png';
    attribution = '© OpenStreetMap contributors';
  }

  const bgColor = theme === 'light' ? '#e2e8f0' : '#020d24';
  return {
    version: 8,
    sources: {
      'basemap-raster': {
        type: 'raster',
        tiles: [tileUrl],
        tileSize: 256,
        maxzoom: mode === 'topo' ? 17 : 19,
        attribution,
      },
    },
    layers: [
      { id: 'tactical-bg-fallback', type: 'background', paint: { 'background-color': bgColor } },
      {
        id: 'basemap-raster-layer',
        type: 'raster',
        source: 'basemap-raster',
        paint: {
          'raster-opacity': 0.96,
          'raster-contrast': mode === 'dark' ? 0.16 : 0.06,
        },
      },
    ],
  };
}

const EMPTY_FC = { type: 'FeatureCollection' as const, features: [] };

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
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const registeredIconsRef = useRef<Set<string>>(new Set());

  // Keep latest props accessible inside MapLibre event listeners without recreating map
  const propsRef = useRef({
    selectedUnitId,
    onSelectUnit,
    mapTerrain,
    theme,
    toggles,
    mapSizeKm,
    paintTool,
    borderPolygon,
    nfzPolygons,
    onDrawBorder,
    onAddNfz,
    onDeployUnit,
  });
  propsRef.current = {
    selectedUnitId,
    onSelectUnit,
    mapTerrain,
    theme,
    toggles,
    mapSizeKm,
    paintTool,
    borderPolygon,
    nfzPolygons,
    onDrawBorder,
    onAddNfz,
    onDeployUnit,
  };

  const dragStartRef = useRef<{ xKm: number; yKm: number } | null>(null);
  const dragCurrRef = useRef<{ xKm: number; yKm: number } | null>(null);

  const [basemapMode, setBasemapMode] = useState<BasemapMode>(() =>
    theme === 'light' ? 'topo' : 'dark'
  );
  const [is3D, setIs3D] = useState<boolean>(true);
  const isLight = theme === 'light';
  const theater = THEATER_PRESETS[mapTerrain];

  // Auto-align basemap when user flips Dark/Light theme if on default dark/osm/topo
  useEffect(() => {
    setBasemapMode((prev) => {
      if (prev === 'satellite' || prev === 'vector3d') return prev;
      return theme === 'light' ? 'osm' : 'dark';
    });
  }, [theme]);

  /** Register all tactical GeoJSON sources, 3D terrain DEM, hillshade & layers on style load. */
  const setupTacticalLayers = useCallback((map: maplibregl.Map) => {
    registeredIconsRef.current.clear();

    // 1. Free AWS Terrarium 3D DEM Terrain + Hillshade
    if (!map.getSource('aws-dem')) {
      map.addSource('aws-dem', {
        type: 'raster-dem',
        tiles: AWS_TERRARIUM_TILES,
        tileSize: 256,
        encoding: 'terrarium',
        maxzoom: 15,
      });
    }
    if (is3D && propsRef.current.toggles.terrain) {
      try {
        map.setTerrain({ source: 'aws-dem', exaggeration: 1.55 });
      } catch {
        // Ignore if terrain unsupported in current software GL context
      }
      if (!map.getLayer('tss-hillshade')) {
        const beforeId = map.getLayer('basemap-raster-layer') ? undefined : undefined;
        map.addLayer(
          {
            id: 'tss-hillshade',
            type: 'hillshade',
            source: 'aws-dem',
            paint: {
              'hillshade-exaggeration': 0.45,
              'hillshade-shadow-color': '#0f172a',
              'hillshade-highlight-color': '#cbd5e1',
            },
          },
          beforeId
        );
      }
    }

    // 2. Empty Tactical GeoJSON Sources
    const sources = [
      'tss-grid',
      'tss-border',
      'tss-nfz',
      'tss-drag-preview',
      'tss-radar-cones',
      'tss-wez',
      'tss-trails',
      'tss-headings',
      'tss-projectiles',
      'tss-explosions',
      'tss-units',
    ];
    for (const id of sources) {
      if (!map.getSource(id)) {
        map.addSource(id, { type: 'geojson', data: EMPTY_FC });
      }
    }

    // 3. MGRS 10 km Grid
    if (!map.getLayer('tss-grid-line')) {
      map.addLayer({
        id: 'tss-grid-line',
        type: 'line',
        source: 'tss-grid',
        paint: {
          'line-color': [
            'case',
            ['==', ['get', 'kind'], 'edge'],
            'rgba(56, 189, 248, 0.55)',
            'rgba(56, 189, 248, 0.18)',
          ],
          'line-width': ['case', ['==', ['get', 'kind'], 'edge'], 1.8, 0.9],
        },
      });
    }

    // 4. Custom Gaming Area Border
    if (!map.getLayer('tss-border-line')) {
      map.addLayer({
        id: 'tss-border-line',
        type: 'line',
        source: 'tss-border',
        paint: { 'line-color': '#06b6d4', 'line-width': 2.5, 'line-dasharray': [4, 3] },
      });
    }

    // 5. No-Fly Zones (NFZ)
    if (!map.getLayer('tss-nfz-fill')) {
      map.addLayer({
        id: 'tss-nfz-fill',
        type: 'fill',
        source: 'tss-nfz',
        paint: { 'fill-color': '#f43f5e', 'fill-opacity': 0.22 },
      });
      map.addLayer({
        id: 'tss-nfz-line',
        type: 'line',
        source: 'tss-nfz',
        paint: { 'line-color': '#f43f5e', 'line-width': 2, 'line-dasharray': [3, 2] },
      });
    }

    // 6. Active Drag Preview Rectangle
    if (!map.getLayer('tss-drag-fill')) {
      map.addLayer({
        id: 'tss-drag-fill',
        type: 'fill',
        source: 'tss-drag-preview',
        paint: { 'fill-color': ['get', 'color'], 'fill-opacity': 0.18 },
      });
      map.addLayer({
        id: 'tss-drag-line',
        type: 'line',
        source: 'tss-drag-preview',
        paint: { 'line-color': ['get', 'color'], 'line-width': 2.2, 'line-dasharray': [3, 2] },
      });
    }

    // 7. Radar Detection Cones
    if (!map.getLayer('tss-radar-fill')) {
      map.addLayer({
        id: 'tss-radar-fill',
        type: 'fill',
        source: 'tss-radar-cones',
        paint: {
          'fill-color': ['get', 'color'],
          'fill-opacity': ['get', 'opacity'],
        },
      });
    }

    // 8. Weapon Engagement Zones (WEZ)
    if (!map.getLayer('tss-wez-line')) {
      map.addLayer({
        id: 'tss-wez-line',
        type: 'line',
        source: 'tss-wez',
        paint: {
          'line-color': ['get', 'color'],
          'line-width': 1.8,
          'line-dasharray': [4, 3],
        },
      });
    }

    // 9. Flight Trajectory Trails & Heading Vectors
    if (!map.getLayer('tss-trails-line')) {
      map.addLayer({
        id: 'tss-trails-line',
        type: 'line',
        source: 'tss-trails',
        paint: { 'line-color': ['get', 'color'], 'line-width': 2, 'line-opacity': 0.72 },
      });
    }
    if (!map.getLayer('tss-headings-line')) {
      map.addLayer({
        id: 'tss-headings-line',
        type: 'line',
        source: 'tss-headings',
        paint: { 'line-color': ['get', 'color'], 'line-width': 2.2 },
      });
    }

    // 10. Projectiles & Explosions
    if (!map.getLayer('tss-explosions-circle')) {
      map.addLayer({
        id: 'tss-explosions-circle',
        type: 'circle',
        source: 'tss-explosions',
        paint: {
          'circle-radius': ['get', 'radius'],
          'circle-color': ['get', 'color'],
          'circle-opacity': 0.35,
          'circle-stroke-width': 2,
          'circle-stroke-color': ['get', 'color'],
        },
      });
    }
    if (!map.getLayer('tss-projectiles-circle')) {
      map.addLayer({
        id: 'tss-projectiles-circle',
        type: 'circle',
        source: 'tss-projectiles',
        paint: {
          'circle-radius': ['get', 'radius'],
          'circle-color': ['get', 'color'],
          'circle-stroke-width': 1,
          'circle-stroke-color': '#ffffff',
        },
      });
    }

    // 11. Selected Unit Halo Ring
    if (!map.getLayer('tss-units-halo')) {
      map.addLayer({
        id: 'tss-units-halo',
        type: 'circle',
        source: 'tss-units',
        filter: ['==', ['get', 'selected'], true],
        paint: {
          'circle-radius': 24,
          'circle-color': 'rgba(245, 158, 11, 0.14)',
          'circle-stroke-width': 2.5,
          'circle-stroke-color': '#f59e0b',
        },
      });
    }

    // 12. NATO APP-6 Unit Icons (milsymbol sprites) + Callsign Labels
    if (!map.getLayer('tss-units-symbol')) {
      map.addLayer({
        id: 'tss-units-symbol',
        type: 'symbol',
        source: 'tss-units',
        layout: {
          'icon-image': ['get', 'iconKey'],
          'icon-size': 1.0,
          'icon-allow-overlap': true,
          'icon-ignore-placement': true,
          'text-field': ['get', 'label'],
          'text-font': ['Open Sans Bold', 'Arial Unicode MS Bold'],
          'text-size': 11,
          'text-offset': [0, 1.9],
          'text-anchor': 'top',
          'text-allow-overlap': true,
          'text-optional': true,
        },
        paint: {
          'text-color': propsRef.current.theme === 'light' ? '#0f172a' : '#f8fafc',
          'text-halo-color': propsRef.current.theme === 'light' ? '#ffffff' : '#020617',
          'text-halo-width': 1.5,
        },
      });
    }
  }, [is3D]);

  /** Ensure a milsymbol icon is registered in MapLibre's sprite atlas once. */
  const ensureMilIcon = useCallback((map: maplibregl.Map, unit: TacticalUnit, currentTheme: ThemeMode): string => {
    const sidc = getUnitSidc(unit);
    const key = `mil_${sidc}_${currentTheme}`;
    if (registeredIconsRef.current.has(key) && map.hasImage(key)) return key;

    const cached = getMilSymbolCanvas(unit, currentTheme, unit.domain === 'air' ? 28 : 30);
    const ctx = cached.canvas.getContext('2d');
    if (ctx) {
      const imgData = ctx.getImageData(0, 0, cached.canvas.width, cached.canvas.height);
      if (!map.hasImage(key)) {
        map.addImage(key, {
          width: cached.canvas.width,
          height: cached.canvas.height,
          data: new Uint8Array(imgData.data.buffer),
        });
      }
      registeredIconsRef.current.add(key);
    }
    return key;
  }, []);

  /** Mount MapLibre GL instance once and wire interactive mouse/click/drag handlers. */
  useEffect(() => {
    if (!containerRef.current) return;
    const initPreset = THEATER_PRESETS[propsRef.current.mapTerrain];

    const map = new maplibregl.Map({
      container: containerRef.current,
      style: buildMapStyle(basemapMode, propsRef.current.theme),
      center: initPreset.center,
      zoom: initPreset.zoom,
      pitch: is3D ? initPreset.defaultPitch : 0,
      bearing: is3D ? initPreset.defaultBearing : 0,
      maxPitch: 75,
      canvasContextAttributes: { antialias: true },
      attributionControl: false,
    });

    map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), 'bottom-right');
    map.addControl(new maplibregl.ScaleControl({ maxWidth: 110, unit: 'metric' }), 'bottom-left');
    map.addControl(new maplibregl.AttributionControl({ compact: true }), 'bottom-right');

    map.on('style.load', () => {
      setupTacticalLayers(map);
    });

    // Click to select unit or deploy new unit
    map.on('click', (e) => {
      const p = propsRef.current;
      const preset = THEATER_PRESETS[p.mapTerrain];
      const { xKm, yKm } = lngLatToKm(e.lngLat.lng, e.lngLat.lat, p.mapSizeKm, preset);

      if (p.paintTool === 'deploy_blue' && p.onDeployUnit) {
        p.onDeployUnit('blue', xKm, yKm);
        return;
      }
      if (p.paintTool === 'deploy_red' && p.onDeployUnit) {
        p.onDeployUnit('red', xKm, yKm);
        return;
      }
      if (p.paintTool === 'select') {
        // Check rendered unit symbols first
        const hits = map.getLayer('tss-units-symbol')
          ? map.queryRenderedFeatures(e.point, { layers: ['tss-units-symbol'] })
          : [];
        if (hits.length > 0 && hits[0].properties?.id) {
          p.onSelectUnit(String(hits[0].properties.id));
          return;
        }
        // Fallback nearest unit within 6% of map size
        let nearest: TacticalUnit | null = null;
        let minD = 999;
        entitiesRef.current.forEach((u) => {
          if (u.health <= 0) return;
          const d = Math.hypot(u.x - xKm, u.y - yKm);
          if (d < minD && d < p.mapSizeKm * 0.08) {
            minD = d;
            nearest = u;
          }
        });
        if (nearest) p.onSelectUnit((nearest as TacticalUnit).id);
      }
    });

    // Drag-to-paint Border / NFZ directly on the 3D map
    map.on('mousedown', (e) => {
      const p = propsRef.current;
      if (p.paintTool !== 'border' && p.paintTool !== 'nfz') return;
      map.dragPan.disable();
      const preset = THEATER_PRESETS[p.mapTerrain];
      const pt = lngLatToKm(e.lngLat.lng, e.lngLat.lat, p.mapSizeKm, preset);
      dragStartRef.current = pt;
      dragCurrRef.current = pt;
    });

    map.on('mousemove', (e) => {
      const p = propsRef.current;
      if (!dragStartRef.current || (p.paintTool !== 'border' && p.paintTool !== 'nfz')) return;
      const preset = THEATER_PRESETS[p.mapTerrain];
      dragCurrRef.current = lngLatToKm(e.lngLat.lng, e.lngLat.lat, p.mapSizeKm, preset);
    });

    map.on('mouseup', () => {
      const p = propsRef.current;
      if (dragStartRef.current && dragCurrRef.current) {
        const x1 = Math.min(dragStartRef.current.xKm, dragCurrRef.current.xKm);
        const x2 = Math.max(dragStartRef.current.xKm, dragCurrRef.current.xKm);
        const y1 = Math.min(dragStartRef.current.yKm, dragCurrRef.current.yKm);
        const y2 = Math.max(dragStartRef.current.yKm, dragCurrRef.current.yKm);
        if (x2 - x1 > 1.5 && y2 - y1 > 1.5) {
          const poly: [number, number][] = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]];
          if (p.paintTool === 'border' && p.onDrawBorder) p.onDrawBorder(poly);
          if (p.paintTool === 'nfz' && p.onAddNfz) p.onAddNfz(poly);
        }
      }
      dragStartRef.current = null;
      dragCurrRef.current = null;
      map.dragPan.enable();
    });

    // Silently tolerate offline tile errors in air-gapped labs
    map.on('error', () => { /* keep tactical fallback visible */ });

    const ro = new ResizeObserver(() => map.resize());
    ro.observe(containerRef.current);

    mapRef.current = map;
    return () => {
      ro.disconnect();
      map.remove();
      mapRef.current = null;
    };
    // Recreate only on basemap style change (smooth camera fly handles terrain/pitch!)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [basemapMode]);

  // Smoothly fly camera when theater changes
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    const preset = THEATER_PRESETS[mapTerrain];
    map.flyTo({
      center: preset.center,
      zoom: preset.zoom,
      pitch: is3D ? preset.defaultPitch : 0,
      bearing: is3D ? preset.defaultBearing : 0,
      duration: 900,
    });
  }, [mapTerrain, is3D]);

  // Toggle 3D terrain extrusion cleanly
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !map.isStyleLoaded()) return;
    try {
      if (is3D && toggles.terrain && map.getSource('aws-dem')) {
        map.setTerrain({ source: 'aws-dem', exaggeration: 1.55 });
      } else {
        map.setTerrain(null);
      }
    } catch {
      // Ignore if unsupported
    }
  }, [is3D, toggles.terrain]);

  // 15–20 Hz GeoJSON Data Sync Loop (smooth, zero React re-renders!)
  useEffect(() => {
    const interval = window.setInterval(() => {
      const map = mapRef.current;
      if (!map || !map.isStyleLoaded() || !map.getSource('tss-units')) return;

      const p = propsRef.current;
      const preset = THEATER_PRESETS[p.mapTerrain];

      // Grid
      (map.getSource('tss-grid') as maplibregl.GeoJSONSource).setData(
        p.toggles.grid ? buildMgrsGridGeoJson(p.mapSizeKm, preset, 10) : EMPTY_FC
      );

      // Border
      (map.getSource('tss-border') as maplibregl.GeoJSONSource).setData(
        p.borderPolygon && p.borderPolygon.length >= 3
          ? {
              type: 'FeatureCollection',
              features: [{
                type: 'Feature',
                properties: {},
                geometry: { type: 'LineString', coordinates: polyKmToRing(p.borderPolygon, p.mapSizeKm, preset) },
              }],
            }
          : EMPTY_FC
      );

      // NFZ
      (map.getSource('tss-nfz') as maplibregl.GeoJSONSource).setData(
        p.nfzPolygons && p.nfzPolygons.length > 0
          ? {
              type: 'FeatureCollection',
              features: p.nfzPolygons
                .filter((poly) => poly.length >= 3)
                .map((poly) => ({
                  type: 'Feature',
                  properties: {},
                  geometry: { type: 'Polygon', coordinates: [polyKmToRing(poly, p.mapSizeKm, preset)] },
                })),
            }
          : EMPTY_FC
      );

      // Active drag preview
      if (dragStartRef.current && dragCurrRef.current && (p.paintTool === 'border' || p.paintTool === 'nfz')) {
        const x1 = Math.min(dragStartRef.current.xKm, dragCurrRef.current.xKm);
        const x2 = Math.max(dragStartRef.current.xKm, dragCurrRef.current.xKm);
        const y1 = Math.min(dragStartRef.current.yKm, dragCurrRef.current.yKm);
        const y2 = Math.max(dragStartRef.current.yKm, dragCurrRef.current.yKm);
        const poly: [number, number][] = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]];
        (map.getSource('tss-drag-preview') as maplibregl.GeoJSONSource).setData({
          type: 'FeatureCollection',
          features: [{
            type: 'Feature',
            properties: { color: p.paintTool === 'border' ? '#06b6d4' : '#f43f5e' },
            geometry: { type: 'Polygon', coordinates: [polyKmToRing(poly, p.mapSizeKm, preset)] },
          }],
        });
      } else {
        (map.getSource('tss-drag-preview') as maplibregl.GeoJSONSource).setData(EMPTY_FC);
      }

      // Units, Trails, Radar Cones, WEZ, Heading Vectors
      const unitFeatures: Array<Record<string, unknown>> = [];
      const trailFeatures: Array<Record<string, unknown>> = [];
      const headingFeatures: Array<Record<string, unknown>> = [];
      const coneFeatures: Array<Record<string, unknown>> = [];
      const wezFeatures: Array<Record<string, unknown>> = [];

      entitiesRef.current.forEach((u) => {
        if (u.health <= 0) return;
        const lngLat = kmToLngLat(u.x, u.y, p.mapSizeKm, preset);
        const isSel = u.id === p.selectedUnitId;
        const iconKey = ensureMilIcon(map, u, p.theme);
        const hpPct = Math.round((u.health / (u.maxHealth || 100)) * 100);
        const empty = u.winchester || (u.ammo <= 0 && u.missiles <= 0);

        unitFeatures.push({
          type: 'Feature',
          properties: {
            id: u.id,
            iconKey,
            selected: isSel,
            label: `${u.id}${empty ? ' [EMPTY]' : hpPct < 100 ? ` (${hpPct}%)` : ''}`,
          },
          geometry: { type: 'Point', coordinates: lngLat },
        });

        // Heading vector (~4.5 km forward)
        const hRad = (u.heading * Math.PI) / 180;
        const vKm = u.domain === 'air' ? 5.5 : 3.8;
        const tip = kmToLngLat(
          u.x + Math.sin(hRad) * vKm,
          u.y - Math.cos(hRad) * vKm,
          p.mapSizeKm,
          preset
        );
        headingFeatures.push({
          type: 'Feature',
          properties: { color: u.team === 'blue' ? '#38bdf8' : '#fb7185' },
          geometry: { type: 'LineString', coordinates: [lngLat, tip] },
        });

        // Trails
        if (p.toggles.trails && u.trail.length > 1) {
          trailFeatures.push({
            type: 'Feature',
            properties: { color: u.team === 'blue' ? '#38bdf8' : '#f43f5e' },
            geometry: {
              type: 'LineString',
              coordinates: u.trail.map((pt) => kmToLngLat(pt.x, pt.y, p.mapSizeKm, preset)),
            },
          });
        }

        // Radar detection cones
        if (p.toggles.radar) {
          const rKm = u.domain === 'air' ? 22 : u.domain === 'sea' ? 19 : 16;
          coneFeatures.push({
            type: 'Feature',
            properties: {
              color: u.team === 'blue' ? '#38bdf8' : '#f43f5e',
              opacity: isSel ? 0.22 : 0.08,
            },
            geometry: {
              type: 'Polygon',
              coordinates: [buildSectorRing(u.x, u.y, u.heading, rKm, 60, p.mapSizeKm, preset)],
            },
          });
        }

        // WEZ ring on selected unit
        if (p.toggles.wez && isSel) {
          const wKm = u.domain === 'air' ? 14 : u.domain === 'sea' ? 18 : 11;
          wezFeatures.push({
            type: 'Feature',
            properties: { color: u.team === 'blue' ? '#38bdf8' : '#f43f5e' },
            geometry: {
              type: 'LineString',
              coordinates: buildCircleRing(u.x, u.y, wKm, p.mapSizeKm, preset),
            },
          });
        }
      });

      (map.getSource('tss-units') as maplibregl.GeoJSONSource).setData({ type: 'FeatureCollection', features: unitFeatures } as never);
      (map.getSource('tss-headings') as maplibregl.GeoJSONSource).setData({ type: 'FeatureCollection', features: headingFeatures } as never);
      (map.getSource('tss-trails') as maplibregl.GeoJSONSource).setData({ type: 'FeatureCollection', features: trailFeatures } as never);
      (map.getSource('tss-radar-cones') as maplibregl.GeoJSONSource).setData({ type: 'FeatureCollection', features: coneFeatures } as never);
      (map.getSource('tss-wez') as maplibregl.GeoJSONSource).setData({ type: 'FeatureCollection', features: wezFeatures } as never);

      // Projectiles
      (map.getSource('tss-projectiles') as maplibregl.GeoJSONSource).setData({
        type: 'FeatureCollection',
        features: projectilesRef.current.map((pr) => ({
          type: 'Feature',
          properties: {
            radius: pr.type === 'missile' ? 4.5 : 2.8,
            color: pr.type === 'missile' ? '#f97316' : '#eab308',
          },
          geometry: { type: 'Point', coordinates: kmToLngLat(pr.x, pr.y, p.mapSizeKm, preset) },
        })),
      });

      // Explosions
      (map.getSource('tss-explosions') as maplibregl.GeoJSONSource).setData({
        type: 'FeatureCollection',
        features: explosionsRef.current.map((ex) => ({
          type: 'Feature',
          properties: { radius: Math.max(6, ex.radius), color: ex.color },
          geometry: { type: 'Point', coordinates: kmToLngLat(ex.x, ex.y, p.mapSizeKm, preset) },
        })),
      });
    }, 66);

    return () => window.clearInterval(interval);
  }, [entitiesRef, projectilesRef, explosionsRef, ensureMilIcon]);

  const handleRecenter = () => {
    const map = mapRef.current;
    if (!map) return;
    map.flyTo({
      center: theater.center,
      zoom: theater.zoom,
      pitch: is3D ? theater.defaultPitch : 0,
      bearing: is3D ? theater.defaultBearing : 0,
      duration: 700,
    });
  };

  return (
    <div className="flex-1 relative overflow-hidden">
      {/* Interactive 3D MapLibre GL Tactical Battlespace */}
      <div ref={containerRef} className="w-full h-full" />

      {/* Top-Right Paint Toolbar + Basemap & 2D/3D Controls */}
      <div className="absolute top-3 right-3 z-10 flex flex-col items-end gap-1.5">
        {onChangePaintTool && (
          <div className={`flex items-center space-x-0.5 p-1 rounded-xl border shadow-xl backdrop-blur ${
            isLight ? 'bg-white/95 border-slate-200' : 'bg-slate-900/95 border-slate-800'
          }`}>
            {([
              { id: 'select', label: 'Select', icon: <MousePointer2 className="w-3 h-3" /> },
              { id: 'border', label: 'Border', icon: <Square className="w-3 h-3" /> },
              { id: 'nfz', label: 'NFZ', icon: <ShieldAlert className="w-3 h-3" /> },
              { id: 'deploy_blue', label: '+Blue', icon: <PlusCircle className="w-3 h-3 text-sky-500" /> },
              { id: 'deploy_red', label: '+Red', icon: <PlusCircle className="w-3 h-3 text-rose-500" /> },
            ] as Array<{ id: PaintTool; label: string; icon: React.ReactNode }>).map((tool) => (
              <button
                key={tool.id}
                onClick={() => onChangePaintTool(tool.id)}
                className={`flex items-center space-x-1 px-1.5 py-1 rounded-lg text-[10px] font-bold transition ${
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
                className="p-1 rounded-lg text-rose-500 hover:bg-rose-500/10"
                title="Clear Borders & NFZs"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        )}

        {/* Map Style Switcher + 2D/3D Pitch Toggle + Recenter */}
        <div className={`flex items-center space-x-1 p-1 rounded-xl border shadow-lg backdrop-blur ${
          isLight ? 'bg-white/95 border-slate-200' : 'bg-slate-900/95 border-slate-800'
        }`}>
          <Layers className="w-3.5 h-3.5 mx-1 text-slate-400" />
          {([
            { id: 'dark', label: 'Dark' },
            { id: 'satellite', label: 'Sat' },
            { id: 'topo', label: 'Topo' },
            { id: 'vector3d', label: 'Vector' },
            { id: 'osm', label: 'OSM' },
          ] as Array<{ id: BasemapMode; label: string }>).map((m) => (
            <button
              key={m.id}
              onClick={() => setBasemapMode(m.id)}
              className={`px-2 py-0.5 rounded-lg text-[10px] font-bold transition ${
                basemapMode === m.id
                  ? 'bg-amber-500 text-slate-950'
                  : (isLight ? 'text-slate-600 hover:bg-slate-200' : 'text-slate-300 hover:bg-slate-800')
              }`}
              title={`Switch to ${m.label} basemap`}
            >
              {m.label}
            </button>
          ))}
          <span className="w-px h-4 bg-slate-300 dark:bg-slate-700 mx-0.5" />
          <button
            onClick={() => setIs3D((v) => !v)}
            className={`px-2 py-0.5 rounded-lg text-[10px] font-black flex items-center gap-1 transition ${
              is3D
                ? 'bg-emerald-600 text-white'
                : (isLight ? 'bg-slate-100 text-slate-700 hover:bg-slate-200' : 'bg-slate-800 text-slate-300 hover:bg-slate-700')
            }`}
            title="Toggle 3D Terrain Tilt (AWS Terrarium DEM)"
          >
            <Mountain className="w-3 h-3" />
            <span>{is3D ? '3D' : '2D'}</span>
          </button>
          <button
            onClick={handleRecenter}
            className={`p-1 rounded-lg transition ${
              isLight ? 'text-slate-600 hover:bg-slate-200' : 'text-slate-300 hover:bg-slate-800'
            }`}
            title="Recenter Theater Camera"
          >
            <LocateFixed className="w-3.5 h-3.5" />
          </button>
        </div>

        {/* Active Paint Tool Hint Pill */}
        {paintTool !== 'select' && (
          <div className="px-2.5 py-1 rounded-lg bg-sky-600/95 text-white text-[10px] font-bold shadow-lg pointer-events-none">
            {paintTool === 'border' && 'Drag rectangle on map to set Border'}
            {paintTool === 'nfz' && 'Drag rectangle on map to add No-Fly Zone'}
            {paintTool === 'deploy_blue' && 'Click map to deploy Blue Air AC1'}
            {paintTool === 'deploy_red' && 'Click map to deploy Red Air AC1'}
          </div>
        )}
      </div>

      {/* Mini In-Canvas Status HUD (Top Left) */}
      <div className={`absolute top-3 left-3 rounded-xl px-2.5 py-2 text-[11px] font-mono space-y-0.5 pointer-events-none z-10 shadow-xl border backdrop-blur ${
        isLight ? 'bg-white/90 border-slate-200 text-slate-800' : 'bg-slate-900/90 border-slate-800 text-slate-300'
      }`}>
        <div className="flex items-center justify-between font-bold border-b pb-1 border-slate-200 dark:border-slate-800">
          <span className="text-amber-600 dark:text-amber-400 font-black tracking-wide">
            {theater.label} ({mapSizeKm}km)
          </span>
          <span className={`text-[10px] ml-3 font-black ${isPlaying ? 'text-emerald-500' : 'text-amber-500'}`}>
            {isPlaying ? '● LIVE' : '⏸ PAUSED'}
          </span>
        </div>
        <div className="text-[10px] text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
          <Compass className="w-3 h-3 text-sky-500" />
          <span>{theater.coordsText} • {is3D ? '3D DEM' : '2D'} • {basemapMode.toUpperCase()}</span>
        </div>
        <div className="flex space-x-4 pt-0.5">
          <div>Blue: <b className="text-sky-600 dark:text-sky-400 text-sm">{blueAlive}</b>/{blueTotal}</div>
          <div>Red: <b className="text-rose-600 dark:text-rose-400 text-sm">{redAlive}</b>/{redTotal}</div>
        </div>
        <div className="text-[11px] text-slate-500 dark:text-slate-400">
          ROE: <b className={roeMode === 'war' ? 'text-rose-500' : roeMode === 'escalation' ? 'text-amber-500' : 'text-emerald-500'}>
            {roeMode.toUpperCase()}
          </b>
        </div>
      </div>
    </div>
  );
};
