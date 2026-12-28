import React, { useEffect, useRef } from 'react';
import * as maplibregl from 'maplibre-gl';
import workerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?url';
import 'maplibre-gl/dist/maplibre-gl.css';
import type { TerrainType, ThemeMode } from '../types/tactical';

// Bundle the MapLibre web worker via Vite so raster/vector tiles render properly
maplibregl.setWorkerUrl(workerUrl);

export interface TheaterPreset {
  label: string;
  center: [number, number]; // [lng, lat]
  zoom: number;
  coordsText: string;
}

export const THEATER_PRESETS: Record<TerrainType, TheaterPreset> = {
  mountain: {
    label: 'LADAKH / LAC',
    center: [77.8, 34.2],
    zoom: 8.6,
    coordsText: '34.2°N, 77.8°E',
  },
  desert: {
    label: 'THAR DESERT',
    center: [70.9, 26.9],
    zoom: 8.6,
    coordsText: '26.9°N, 70.9°E',
  },
  archipelago: {
    label: 'ANDAMAN & NICOBAR',
    center: [92.75, 11.7],
    zoom: 8.5,
    coordsText: '11.7°N, 92.8°E',
  },
  ocean: {
    label: 'ARABIAN SEA',
    center: [71.8, 18.9],
    zoom: 8.0,
    coordsText: '18.9°N, 71.8°E',
  },
};

function buildRasterStyle(theme: ThemeMode): maplibregl.StyleSpecification {
  const isLight = theme === 'light';
  const tileUrl = isLight
    ? 'https://tile.openstreetmap.org/{z}/{x}/{y}.png'
    : 'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}';
  const bgColor = isLight ? '#e2e8f0' : '#020d24';

  return {
    version: 8,
    sources: {
      'tactical-basemap': {
        type: 'raster',
        tiles: [tileUrl],
        tileSize: 256,
        attribution: isLight
          ? '© OpenStreetMap contributors'
          : 'Tiles © Esri — Esri, DeLorme, NAVTEQ',
      },
    },
    layers: [
      {
        id: 'tactical-bg-fallback',
        type: 'background',
        paint: { 'background-color': bgColor },
      },
      {
        id: 'tactical-raster-layer',
        type: 'raster',
        source: 'tactical-basemap',
        minzoom: 0,
        maxzoom: 19,
        paint: {
          'raster-opacity': isLight ? 0.90 : 0.92,
          'raster-contrast': isLight ? 0.08 : 0.18,
          'raster-saturation': isLight ? -0.15 : -0.1,
        },
      },
    ],
  };
}

interface MapLibreBasemapProps {
  terrain: TerrainType;
  theme: ThemeMode;
}

/**
 * Georeferenced non-interactive MapLibre GL tactical basemap rendered beneath
 * the transparent 100 km × 100 km RadarCanvas overlay. Uses free CARTO raster
 * tiles (no API key) with an automatic solid tactical background when offline.
 */
export const MapLibreBasemap: React.FC<MapLibreBasemapProps> = ({ terrain, theme }) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const preset = THEATER_PRESETS[terrain];

  useEffect(() => {
    if (!containerRef.current) return;
    const map = new maplibregl.Map({
      container: containerRef.current,
      style: buildRasterStyle(theme),
      center: preset.center,
      zoom: preset.zoom,
      interactive: false,
      attributionControl: false,
    });
    map.addControl(new maplibregl.AttributionControl({ compact: true }), 'bottom-right');
    // Quietly ignore tile errors in offline / air-gapped environments
    map.on('error', () => {
      // Fallback background color remains visible
    });
    mapRef.current = map;

    const ro = new ResizeObserver(() => map.resize());
    ro.observe(containerRef.current);

    return () => {
      ro.disconnect();
      map.remove();
      mapRef.current = null;
    };
    // Recreate cleanly when theme changes so style swaps without flicker
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [theme]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    map.jumpTo({ center: preset.center, zoom: preset.zoom });
  }, [preset.center, preset.zoom]);

  return (
    <div className="absolute inset-0 w-full h-full pointer-events-none z-0" aria-hidden="true">
      <div ref={containerRef} className="w-full h-full" />
    </div>
  );
};
