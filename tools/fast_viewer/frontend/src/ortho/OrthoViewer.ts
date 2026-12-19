import maplibregl, { Map as MLMap } from 'maplibre-gl';
import { Protocol } from 'pmtiles';
import distance from '@turf/distance';
import area from '@turf/area';
import { point, polygon } from '@turf/helpers';
import type { OrthoAsset, SiteEntry, UnitSystem, VariantEntry } from '../types';

let protocolRegistered = false;
function ensurePmtilesProtocol() {
  if (protocolRegistered) return;
  const protocol = new Protocol();
  maplibregl.addProtocol('pmtiles', protocol.tile);
  protocolRegistered = true;
}

function wgs84ToUtm36N(lon: number, lat: number): [number, number] {
  const a = 6378137.0;
  const f = 1 / 298.257223563;
  const k0 = 0.9996;
  const e2 = 2 * f - f * f;
  const ep2 = e2 / (1 - e2);
  const lon0 = 33.0 * (Math.PI / 180); // Zone 36N central meridian
  const phi = (lat * Math.PI) / 180;
  const lam = (lon * Math.PI) / 180;
  const N = a / Math.sqrt(1 - e2 * Math.sin(phi) ** 2);
  const T = Math.tan(phi) ** 2;
  const C = ep2 * Math.cos(phi) ** 2;
  const A = Math.cos(phi) * (lam - lon0);
  const M =
    a *
    ((1 - e2 / 4 - (3 * e2 ** 2) / 64 - (5 * e2 ** 3) / 256) * phi -
      ((3 * e2) / 8 + (3 * e2 ** 2) / 32 + (45 * e2 ** 3) / 1024) * Math.sin(2 * phi) +
      ((15 * e2 ** 2) / 256 + (45 * e2 ** 3) / 1024) * Math.sin(4 * phi) -
      ((35 * e2 ** 3) / 3072) * Math.sin(6 * phi));
  const easting =
    k0 * N * (A + ((1 - T + C) * A ** 3) / 6 + ((5 - 18 * T + T * T + 72 * C - 58 * ep2) * A ** 5) / 120) + 500000;
  const northing =
    k0 *
    (M +
      N *
        Math.tan(phi) *
        (A * A / 2 +
          ((5 - T + 9 * C + 4 * C * C) * A ** 4) / 24 +
          ((61 - 58 * T + T * T + 600 * C - 330 * ep2) * A ** 6) / 720));
  return [easting, northing];
}

function makeRasterSource(asset: OrthoAsset): maplibregl.RasterSourceSpecification {
  const origin = window.location.origin;
  if (asset.mode === 'pmtiles' && asset.pmtiles_url) {
    return {
      type: 'raster',
      url: `pmtiles://${origin}${asset.pmtiles_url}`,
      tileSize: 256,
      bounds: asset.bounds,
      minzoom: asset.minzoom ?? 10,
      maxzoom: asset.maxzoom ?? 21,
    };
  }
  return {
    type: 'raster',
    tiles: [`${origin}${asset.tile_url}`],
    tileSize: 256,
    bounds: asset.bounds,
    minzoom: asset.minzoom ?? 10,
    maxzoom: asset.maxzoom ?? 22,
  };
}

export class OrthoViewer {
  private baseMap: MLMap | null = null;
  private swipeMap: MLMap | null = null;
  private currentSite: SiteEntry | null = null;
  private currentVariant: VariantEntry | null = null;
  private lastFittedSite = '';
  private showReference = true;
  private showRecon = true;
  private opacity = 100;
  private swipeActive = false;
  private swipeRatio = 0.5;
  private unitSystem: UnitSystem = 'metric';
  private measureMode: 'none' | 'dist' | 'area' = 'none';
  private measurePoints: [number, number][] = [];
  private syncing = false;
  private onRefChanged?: (checked: boolean) => void;

  constructor(opts: { onRefChanged?: (checked: boolean) => void } = {}) {
    this.onRefChanged = opts.onRefChanged;
    ensurePmtilesProtocol();
    this.bindUi();
  }

  private bindUi() {
    const $ = (id: string) => document.getElementById(id)!;

    $('ortho-zoom-recon').addEventListener('click', () => this.fitToRecon());
    $('layer-zoom-recon').addEventListener('click', () => this.fitToRecon());
    $('layer-zoom-ref').addEventListener('click', () => this.fitToRef());

    $('ortho-layers-btn').addEventListener('click', () => {
      const panel = $('ortho-layers-panel');
      const open = panel.hidden;
      panel.hidden = !open;
      $('ortho-layers-btn').setAttribute('aria-pressed', String(open));
    });
    $('ortho-layers-close').addEventListener('click', () => {
      $('ortho-layers-panel').hidden = true;
      $('ortho-layers-btn').setAttribute('aria-pressed', 'false');
    });

    ($('layer-toggle-recon') as HTMLInputElement).addEventListener('change', (e) => {
      this.showRecon = (e.target as HTMLInputElement).checked;
      this.applyLayerState();
    });
    ($('layer-toggle-ref') as HTMLInputElement).addEventListener('change', (e) => {
      this.showReference = (e.target as HTMLInputElement).checked;
      this.applyLayerState();
      this.onRefChanged?.(this.showReference);
    });

    $('ortho-measure-dist').addEventListener('click', () =>
      this.setMeasureMode(this.measureMode === 'dist' ? 'none' : 'dist'),
    );
    $('ortho-measure-area').addEventListener('click', () =>
      this.setMeasureMode(this.measureMode === 'area' ? 'none' : 'area'),
    );
    $('ortho-measure-clear').addEventListener('click', () => this.clearMeasurement());

    ($('unit-select-2d') as HTMLSelectElement).addEventListener('change', (e) => {
      this.unitSystem = (e.target as HTMLSelectElement).value as UnitSystem;
      this.updateMeasureOverlay();
    });

    // Swipe divider drag
    const divider = $('swipe-divider');
    let dragging = false;
    divider.addEventListener('pointerdown', (e) => {
      dragging = true;
      divider.setPointerCapture(e.pointerId);
    });
    divider.addEventListener('pointermove', (e) => {
      if (!dragging) return;
      const host = $('ortho-view').getBoundingClientRect();
      this.swipeRatio = Math.max(0.03, Math.min(0.97, (e.clientX - host.left) / host.width));
      this.applySwipeClip();
    });
    divider.addEventListener('pointerup', () => {
      dragging = false;
    });
  }

  private ensureBaseMap(): Promise<MLMap> {
    if (this.baseMap) return Promise.resolve(this.baseMap);
    return new Promise((resolve) => {
      const map = new maplibregl.Map({
        container: 'ortho-map-base',
        style: {
          version: 8,
          sources: {},
          layers: [{ id: 'bg', type: 'background', paint: { 'background-color': '#111821' } }],
        },
        center: [34.85, 31.65],
        zoom: 15,
        maxZoom: 23,
        attributionControl: false,
      });
      map.addControl(new maplibregl.NavigationControl({ showCompass: true }), 'bottom-left');
      map.addControl(new maplibregl.ScaleControl({ maxWidth: 160, unit: 'metric' }), 'bottom-left');

      map.on('mousemove', (e) => {
        const { lng, lat } = e.lngLat;
        const [E, N] = wgs84ToUtm36N(lng, lat);
        document.getElementById('ortho-coords')!.textContent =
          `${lat.toFixed(6)}, ${lng.toFixed(6)} · UTM36N ${E.toFixed(1)}E ${N.toFixed(1)}N · z${map.getZoom().toFixed(1)}`;
      });

      map.on('click', (e) => {
        if (this.measureMode === 'none') return;
        this.measurePoints.push([e.lngLat.lng, e.lngLat.lat]);
        this.updateMeasureOverlay();
      });

      map.on('move', () => {
        if (!this.swipeMap || this.syncing) return;
        this.syncing = true;
        this.swipeMap.jumpTo({
          center: map.getCenter(),
          zoom: map.getZoom(),
          bearing: map.getBearing(),
          pitch: map.getPitch(),
        });
        this.syncing = false;
      });

      map.on('load', () => {
        this.baseMap = map;
        resolve(map);
      });
    });
  }

  private ensureSwipeMap(): Promise<MLMap> {
    if (this.swipeMap) return Promise.resolve(this.swipeMap);
    return new Promise((resolve) => {
      const center = this.baseMap?.getCenter() ?? { lng: 34.85, lat: 31.65 };
      const zoom = this.baseMap?.getZoom() ?? 16;
      const map = new maplibregl.Map({
        container: 'ortho-map-swipe',
        style: {
          version: 8,
          sources: {},
          layers: [{ id: 'bg', type: 'background', paint: { 'background-color': '#111821' } }],
        },
        center,
        zoom,
        maxZoom: 23,
        interactive: false,
        attributionControl: false,
      });
      map.on('load', () => {
        this.swipeMap = map;
        resolve(map);
      });
    });
  }

  private rebuildLayers(map: MLMap, includeRef: boolean, includeRecon: boolean) {
    for (const lid of ['measure-fill', 'measure-line', 'measure-pts', 'recon-layer', 'ref-layer']) {
      if (map.getLayer(lid)) map.removeLayer(lid);
    }
    for (const sid of ['measure-src', 'recon-src', 'ref-src']) {
      if (map.getSource(sid)) map.removeSource(sid);
    }

    const ref = this.currentSite?.reference;
    const ortho = this.currentVariant?.ortho;

    if (includeRef && ref) {
      map.addSource('ref-src', makeRasterSource(ref));
      map.addLayer({
        id: 'ref-layer',
        type: 'raster',
        source: 'ref-src',
        layout: { visibility: this.showReference ? 'visible' : 'none' },
        paint: { 'raster-opacity': 1, 'raster-fade-duration': 0 },
      });
    }

    if (includeRecon && ortho) {
      map.addSource('recon-src', makeRasterSource(ortho));
      map.addLayer({
        id: 'recon-layer',
        type: 'raster',
        source: 'recon-src',
        layout: { visibility: this.showRecon ? 'visible' : 'none' },
        paint: {
          'raster-opacity': this.swipeActive ? 1 : this.opacity / 100,
          'raster-fade-duration': 0,
        },
      });
    }

    if (map === this.baseMap) {
      map.addSource('measure-src', {
        type: 'geojson',
        data: { type: 'FeatureCollection', features: [] },
      });
      map.addLayer({
        id: 'measure-fill',
        type: 'fill',
        source: 'measure-src',
        filter: ['==', '$type', 'Polygon'],
        paint: { 'fill-color': '#7cc5ff', 'fill-opacity': 0.22 },
      });
      map.addLayer({
        id: 'measure-line',
        type: 'line',
        source: 'measure-src',
        filter: ['in', '$type', 'LineString', 'Polygon'],
        paint: { 'line-color': '#8bd0ff', 'line-width': 2.5 },
      });
      map.addLayer({
        id: 'measure-pts',
        type: 'circle',
        source: 'measure-src',
        filter: ['==', '$type', 'Point'],
        paint: { 'circle-radius': 4.5, 'circle-color': '#ffffff', 'circle-stroke-color': '#18598a', 'circle-stroke-width': 2 },
      });
    }
  }

  public async show(site: SiteEntry, variant: VariantEntry, opts: { reference: boolean; opacity: number }) {
    this.currentSite = site;
    this.currentVariant = variant;
    this.showReference = opts.reference;
    this.opacity = opts.opacity;

    (document.getElementById('layer-toggle-ref') as HTMLInputElement).checked = this.showReference;
    (document.getElementById('layer-toggle-recon') as HTMLInputElement).checked = this.showRecon;

    const ortho = variant.ortho;
    const ref = site.reference;
    const metaEl = document.getElementById('ortho-layer-meta')!;
    const modeTag = ortho?.mode === 'pmtiles' ? 'PMTiles WebP (0% server CPU)' : 'Dynamic COG (cached)';
    const refTag = ref?.mode === 'pmtiles' ? 'PMTiles WebP' : ref ? 'Dynamic COG' : 'None';
    metaEl.textContent = `Recon: ${modeTag} · Ref: ${refTag}`;

    const map = await this.ensureBaseMap();
    map.resize();
    this.rebuildLayers(map, true, !this.swipeActive);
    if (this.swipeActive) {
      const smap = await this.ensureSwipeMap();
      smap.resize();
      this.rebuildLayers(smap, false, true);
      smap.jumpTo({ center: map.getCenter(), zoom: map.getZoom(), bearing: map.getBearing(), pitch: map.getPitch() });
      this.applySwipeClip();
    }

    if (this.lastFittedSite !== site.site) {
      this.lastFittedSite = site.site;
      this.fitToRecon();
    }
    this.updateMeasureOverlay();
  }

  public fitToRecon() {
    const b = this.currentVariant?.ortho?.bounds || this.currentSite?.reference?.bounds;
    if (!b || !this.baseMap) return;
    this.baseMap.fitBounds([[b[0], b[1]], [b[2], b[3]]], { padding: 36, duration: 0, maxZoom: 20 });
  }

  public fitToRef() {
    const b = this.currentSite?.reference?.bounds || this.currentVariant?.ortho?.bounds;
    if (!b || !this.baseMap) return;
    this.baseMap.fitBounds([[b[0], b[1]], [b[2], b[3]]], { padding: 36, duration: 0, maxZoom: 18 });
  }

  public setReference(enabled: boolean) {
    this.showReference = enabled;
    (document.getElementById('layer-toggle-ref') as HTMLInputElement).checked = enabled;
    this.applyLayerState();
  }

  public setOpacity(val: number) {
    this.opacity = val;
    this.applyLayerState();
  }

  private applyLayerState() {
    if (!this.baseMap) return;
    if (this.baseMap.getLayer('ref-layer')) {
      this.baseMap.setLayoutProperty('ref-layer', 'visibility', this.showReference ? 'visible' : 'none');
    }
    if (this.baseMap.getLayer('recon-layer')) {
      this.baseMap.setLayoutProperty('recon-layer', 'visibility', this.showRecon ? 'visible' : 'none');
      this.baseMap.setPaintProperty('recon-layer', 'raster-opacity', this.opacity / 100);
    }
    if (this.swipeMap?.getLayer('recon-layer')) {
      this.swipeMap.setLayoutProperty('recon-layer', 'visibility', this.showRecon ? 'visible' : 'none');
    }
  }

  public async setSwipe(enabled: boolean) {
    this.swipeActive = enabled;
    const swipeEl = document.getElementById('ortho-map-swipe')!;
    const divider = document.getElementById('swipe-divider')!;
    swipeEl.hidden = !enabled;
    divider.hidden = !enabled;
    if (!this.baseMap) return;

    if (enabled) {
      // Base map shows Reference only; Swipe map shows Reconstruction clipped on the right
      this.rebuildLayers(this.baseMap, true, false);
      const smap = await this.ensureSwipeMap();
      smap.resize();
      this.rebuildLayers(smap, false, true);
      smap.jumpTo({
        center: this.baseMap.getCenter(),
        zoom: this.baseMap.getZoom(),
        bearing: this.baseMap.getBearing(),
        pitch: this.baseMap.getPitch(),
      });
      this.applySwipeClip();
    } else {
      this.rebuildLayers(this.baseMap, true, true);
    }
    this.updateMeasureOverlay();
  }

  private applySwipeClip() {
    const pct = (this.swipeRatio * 100).toFixed(2);
    document.getElementById('ortho-map-swipe')!.style.clipPath = `inset(0 0 0 ${pct}%)`;
    document.getElementById('swipe-divider')!.style.left = `${pct}%`;
  }

  private setMeasureMode(mode: 'none' | 'dist' | 'area') {
    this.measureMode = mode;
    this.measurePoints = [];
    document.getElementById('ortho-measure-dist')!.setAttribute('aria-pressed', String(mode === 'dist'));
    document.getElementById('ortho-measure-area')!.setAttribute('aria-pressed', String(mode === 'area'));
    if (this.baseMap) {
      this.baseMap.getCanvas().style.cursor = mode === 'none' ? '' : 'crosshair';
    }
    this.updateMeasureOverlay();
  }

  private clearMeasurement() {
    this.measurePoints = [];
    this.updateMeasureOverlay();
  }

  private updateMeasureOverlay() {
    const readout = document.getElementById('ortho-measure-readout')!;
    const clearBtn = document.getElementById('ortho-measure-clear')!;
    clearBtn.hidden = this.measurePoints.length === 0;

    const features: GeoJSON.Feature[] = this.measurePoints.map((pt) => point(pt));
    if (this.measureMode === 'dist' && this.measurePoints.length >= 2) {
      features.push({
        type: 'Feature',
        properties: {},
        geometry: { type: 'LineString', coordinates: this.measurePoints },
      });
      let totalM = 0;
      for (let i = 1; i < this.measurePoints.length; i++) {
        totalM += distance(point(this.measurePoints[i - 1]), point(this.measurePoints[i]), { units: 'meters' });
      }
      readout.hidden = false;
      readout.textContent =
        this.unitSystem === 'metric'
          ? `Distance: ${totalM >= 1000 ? `${(totalM / 1000).toFixed(3)} km` : `${totalM.toFixed(2)} m`} (${this.measurePoints.length} pts)`
          : `Distance: ${(totalM * 3.28084).toFixed(1)} ft (${this.measurePoints.length} pts)`;
    } else if (this.measureMode === 'area' && this.measurePoints.length >= 3) {
      const ring = [...this.measurePoints, this.measurePoints[0]];
      const poly = polygon([ring]);
      features.push(poly);
      const sqM = area(poly);
      readout.hidden = false;
      readout.textContent =
        this.unitSystem === 'metric'
          ? `Area: ${sqM >= 10000 ? `${(sqM / 10000).toFixed(3)} ha` : `${sqM.toFixed(1)} m²`}`
          : `Area: ${(sqM * 0.000247105).toFixed(3)} ac (${(sqM * 10.7639).toFixed(0)} ft²)`;
    } else if (this.measureMode !== 'none') {
      readout.hidden = false;
      readout.textContent = this.measureMode === 'dist' ? 'Click 2+ points to measure distance' : 'Click 3+ points to measure area';
    } else {
      readout.hidden = true;
    }

    const src = this.baseMap?.getSource('measure-src') as maplibregl.GeoJSONSource | undefined;
    src?.setData({ type: 'FeatureCollection', features });
  }

  public resize() {
    this.baseMap?.resize();
    this.swipeMap?.resize();
  }
}
