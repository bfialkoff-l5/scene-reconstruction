import './styles.css';
import { OrthoViewer } from './ortho/OrthoViewer';
import { Scene3DViewer } from './scene3d/Scene3DViewer';
import { FlightsViewer } from './flights/FlightsViewer';
import type { CatalogResponse, SiteEntry, VariantEntry, ViewMode } from './types';

const VIEWS: ViewMode[] = ['ortho', 'pointcloud', 'mesh', 'flights'];

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

let sites: SiteEntry[] = [];
let loadVersion = 0;
let preloadTimer: number | undefined;

let saved: Record<string, any> = {};
try {
  saved = JSON.parse(localStorage.getItem('recon-review-v2') || localStorage.getItem('recon-review') || '{}');
} catch {
  saved = {};
}

const hashParams = new URLSearchParams(location.hash.slice(1));
const state: {
  site: string;
  variant: string;
  preferredVariant: string;
  view: ViewMode;
  clip: string;
  reference: boolean;
  opacity: number;
  swipe: boolean;
} = {
  site: hashParams.get('site') || saved.site || 'psagot',
  variant: hashParams.get('variant') || saved.variant || '',
  preferredVariant: hashParams.get('variant') || saved.preferredVariant || '',
  view: (VIEWS.includes(hashParams.get('view') as ViewMode) ? hashParams.get('view') : saved.view || 'ortho') as ViewMode,
  clip: hashParams.get('clip') || saved.clip || '',
  reference: saved.reference !== false,
  opacity: Number.isFinite(saved.opacity) ? Math.max(0, Math.min(100, saved.opacity)) : 100,
  swipe: false,
};
if (!VIEWS.includes(state.view)) state.view = 'ortho';

const orthoViewer = new OrthoViewer({
  onRefChanged: (checked) => {
    state.reference = checked;
    $<HTMLInputElement>('reference').checked = checked;
    persist();
  },
});
const scene3D = new Scene3DViewer();
const flightsViewer = new FlightsViewer();

function currentSite(): SiteEntry | undefined {
  return sites.find((s) => s.site === state.site);
}

function currentVariant(): VariantEntry | undefined {
  const s = currentSite();
  if (!s) return undefined;
  return s.variants[state.variant] || s.variants[s.default_variant] || Object.values(s.variants)[0];
}

function availableViews(): ViewMode[] {
  return VIEWS.filter((v) => v !== 'flights' || !$('flights-tab').hidden);
}

function busy(msg: string) {
  $('loading').hidden = false;
  $('loading').classList.remove('error');
  $('message').textContent = msg;
  $('retry').hidden = true;
}

function fail(err: unknown) {
  $('loading').hidden = false;
  $('loading').classList.add('error');
  $('message').textContent = err instanceof Error ? err.message : String(err);
  $('retry').hidden = false;
  $('status').textContent = 'Unable to open view';
}

function persist() {
  try {
    localStorage.setItem('recon-review-v2', JSON.stringify(state));
  } catch {
    // Ignore quota errors
  }
  const hash: Record<string, string> = { site: state.site, variant: state.variant, view: state.view };
  if (state.view === 'flights' && state.clip) hash.clip = state.clip;
  history.replaceState(null, '', '#' + new URLSearchParams(hash));
}

function resolveVariantForSite(s: SiteEntry): string {
  // 1. If user explicitly chose a variant (via dropdown or URL hash) and this site has it,
  //    ONLY keep it if it's packed OR the user explicitly picked a non-default historical variant
  //    (so visiting Eitan's packed `odm_v2_tier2` never drags other sites onto unpacked Legacy OBJ!).
  if (state.preferredVariant && s.variants[state.preferredVariant]) {
    return state.preferredVariant;
  }
  return s.default_variant || Object.keys(s.variants)[0] || '';
}

function paintChrome() {
  const s = currentSite();
  if (!s) return;
  const vEntries = Object.entries(s.variants);
  state.variant = resolveVariantForSite(s);
  const v = currentVariant();

  const varSel = $<HTMLSelectElement>('variant');
  varSel.replaceChildren(
    ...vEntries.map(([key, val]) => {
      const opt = document.createElement('option');
      opt.value = key;
      opt.textContent = `${val.packed ? '⚡ ' : ''}${val.label || key}`;
      return opt;
    }),
  );

  $<HTMLSelectElement>('site').value = state.site;
  varSel.value = state.variant;
  varSel.hidden = state.view === 'flights';

  $('reference-option').hidden = state.view !== 'ortho';
  $<HTMLInputElement>('reference').checked = state.reference;
  $('swipe-toggle').hidden = state.view !== 'ortho' || !s.reference;
  $('swipe-toggle').setAttribute('aria-pressed', String(state.swipe));
  $('ortho-opacity-control').hidden = state.view !== 'ortho' || state.swipe;
  $<HTMLInputElement>('ortho-opacity').value = String(state.opacity);
  $('ortho-opacity-value').textContent = `${state.opacity}%`;

  document.querySelectorAll<HTMLElement>('[data-view]').forEach((b) => {
    b.setAttribute('aria-pressed', String(b.dataset.view === state.view));
  });

  const idx = sites.findIndex((x) => x.site === state.site);
  $('position').textContent = `${idx + 1} / ${sites.length} sites`;
  $<HTMLButtonElement>('previous-site').disabled = $<HTMLButtonElement>('next-site').disabled = sites.length < 2;

  const nativeLink = $<HTMLAnchorElement>('native');
  const nativeHref = state.view === 'ortho' ? s.webodm_map_url : v?.webodm_model_url;
  if (nativeHref) {
    nativeLink.href = nativeHref;
    nativeLink.hidden = false;
  } else {
    nativeLink.hidden = true;
  }

  const viewTitle =
    state.view === 'pointcloud' ? 'Point cloud' : state.view === 'mesh' ? 'Mesh' : state.view === 'flights' ? 'Flights' : 'Ortho';
  document.title =
    state.view === 'flights'
      ? `${s.label} · Synthetic Flights`
      : `${s.label} · ${v?.label || state.variant} · ${viewTitle}`;

  persist();
}

async function show() {
  clearTimeout(preloadTimer);
  const token = ++loadVersion;
  const s = currentSite();
  if (!s) return;

  const hasFlights = s.has_flights || (await flightsViewer.hasSiteFlights(s.site));
  if (token !== loadVersion) return;
  $('flights-tab').hidden = !hasFlights;
  if (state.view === 'flights' && !hasFlights) state.view = 'ortho';

  paintChrome();
  const v = currentVariant();
  if (!v) return;

  // Hide inactive views cleanly
  $('ortho-view').hidden = state.view !== 'ortho';
  $('scene3d-view').hidden = state.view !== 'mesh' && state.view !== 'pointcloud';
  $('flights-view').hidden = state.view !== 'flights';

  if (state.view !== 'mesh' && state.view !== 'pointcloud') {
    scene3D.pause();
  }
  if (state.view !== 'flights') {
    flightsViewer.deactivate();
  }

  try {
    if (state.view === 'flights') {
      busy(`Opening ${s.label} synthetic flights…`);
      const chosen = await flightsViewer.activate(s.site, state.clip, (clipId) => {
        state.clip = clipId;
        persist();
      });
      if (token !== loadVersion) return;
      state.clip = chosen || '';
      persist();
      $('loading').hidden = true;
      $('status').textContent = `${s.label} · Synthetic flights · Direct HTTP Range`;
      return;
    }

    if (state.view === 'ortho') {
      busy(`Opening ${s.label} ortho…`);
      await orthoViewer.show(s, v, { reference: state.reference, opacity: state.opacity });
      if (token !== loadVersion) return;
      $('loading').hidden = true;
      const modeTag = v.ortho?.mode === 'pmtiles' ? 'PMTiles' : 'Cached COG';
      $('status').textContent = state.reference ? `${v.label} over reference · ${modeTag}` : `${s.label} · ${v.label} · ${modeTag}`;

      // Lightly warm 3D Tiles root L0 JSON/GLB in HTTP cache after 500 ms (zero WebGL overhead)
      if (!(navigator as any).connection?.saveData) {
        preloadTimer = window.setTimeout(() => {
          scene3D.preloadMesh(s, v).then(() => {
            if (token === loadVersion && v.mesh?.mode === '3dtiles') {
              const idx = sites.findIndex((x) => x.site === state.site);
              $('position').textContent = `${idx + 1} / ${sites.length} sites · 3D ready`;
            }
          });
        }, 500);
      }
      return;
    }

    // 3D Mesh or Point Cloud (shared WebGL canvas — 0 ms toggle!)
    busy(`Opening ${s.label} ${state.view === 'pointcloud' ? 'point cloud' : '3D mesh'}…`);
    await scene3D.show(s, v, state.view);
    if (token !== loadVersion) return;
    $('loading').hidden = true;
    const tag =
      state.view === 'mesh'
        ? v.mesh?.mode === '3dtiles'
          ? '3D Tiles + KTX2'
          : 'Legacy OBJ'
        : v.pointcloud?.mode === 'copc'
          ? 'COPC'
          : 'Native EPT';
    $('status').textContent = `${s.label} · ${v.label} · ${tag}`;
  } catch (err) {
    if (token === loadVersion) fail(err);
  }
}

function changeSite(delta: number) {
  if (!sites.length) return;
  scene3D.saveCurrentPose();
  const idx = sites.findIndex((s) => s.site === state.site);
  state.site = sites[(idx + delta + sites.length) % sites.length].site;
  show();
}

function changeView(next: ViewMode) {
  if (next === state.view) return;
  state.view = next;
  show();
}

// Global keyboard shortcuts (capture phase — works even when focus is inside MapLibre or WebGL canvas!)
document.addEventListener(
  'keydown',
  (ev: KeyboardEvent) => {
    if (ev.altKey || ev.ctrlKey || ev.metaKey || ev.shiftKey || ev.repeat) return;
    if ((ev.target as HTMLElement)?.closest?.('input,textarea,select,[contenteditable]:not([contenteditable="false"])')) return;
    if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(ev.key) || !sites.length) return;
    ev.preventDefault();
    ev.stopImmediatePropagation();
    if (ev.key === 'ArrowLeft') changeSite(-1);
    else if (ev.key === 'ArrowRight') changeSite(1);
    else {
      const active = availableViews();
      const step = ev.key === 'ArrowDown' ? 1 : -1;
      changeView(active[(active.indexOf(state.view) + active.length + step) % active.length]);
    }
  },
  true,
);

$('previous-site').onclick = () => changeSite(-1);
$('next-site').onclick = () => changeSite(1);
$<HTMLSelectElement>('site').onchange = () => {
  scene3D.saveCurrentPose();
  state.site = $<HTMLSelectElement>('site').value;
  show();
};
$<HTMLSelectElement>('variant').onchange = () => {
  scene3D.saveCurrentPose();
  const s = currentSite();
  const chosen = $<HTMLSelectElement>('variant').value;
  state.variant = chosen;
  // Selecting a site's default packed variant resets preferredVariant to '' (follow each site's best packed variant);
  // selecting a specific historical variant preserves that preference across sites.
  state.preferredVariant = s && chosen === s.default_variant ? '' : chosen;
  show();
};
$<HTMLInputElement>('reference').onchange = () => {
  state.reference = $<HTMLInputElement>('reference').checked;
  orthoViewer.setReference(state.reference);
  persist();
};
$('swipe-toggle').onclick = () => {
  state.swipe = !state.swipe;
  $('swipe-toggle').setAttribute('aria-pressed', String(state.swipe));
  $('ortho-opacity-control').hidden = state.swipe;
  orthoViewer.setSwipe(state.swipe);
};
$<HTMLInputElement>('ortho-opacity').oninput = () => {
  state.opacity = Number($<HTMLInputElement>('ortho-opacity').value);
  $('ortho-opacity-value').textContent = `${state.opacity}%`;
  orthoViewer.setOpacity(state.opacity);
  persist();
};
$('retry').onclick = () => show();
document.querySelectorAll<HTMLElement>('[data-view]').forEach((b) => {
  b.onclick = () => changeView(b.dataset.view as ViewMode);
});

async function refreshCatalog(initial = false) {
  const resp = await fetch(`/api/catalog?t=${Date.now()}`, { cache: 'no-store' });
  if (!resp.ok) throw new Error(`Catalog unavailable (HTTP ${resp.status})`);
  const data: CatalogResponse = await resp.json();
  const next = (data.sites || []).filter((s) => Object.keys(s.variants || {}).length > 0);
  if (!next.length) throw new Error('No reconstruction sites found.');
  if (JSON.stringify(next) === JSON.stringify(sites)) return;
  sites = next;
  const siteSel = $<HTMLSelectElement>('site');
  siteSel.replaceChildren(
    ...sites.map((s) => {
      const opt = document.createElement('option');
      opt.value = s.site;
      opt.textContent = s.label;
      return opt;
    }),
  );
  if (!currentSite()) state.site = sites[0].site;
  if (initial) {
    const cs = currentSite();
    if (cs && state.preferredVariant === cs.default_variant) {
      state.preferredVariant = '';
    }
  }
  paintChrome();
  if (initial) await show();
}

window.addEventListener('hashchange', () => {
  const h = new URLSearchParams(location.hash.replace(/^#/, ''));
  const ns = h.get('site') || state.site;
  const nv = h.get('variant') || '';
  const nm = (h.get('view') as ViewMode) || state.view;
  const nc = h.get('clip') || '';
  if (ns === state.site && (nv || state.variant) === state.variant && nm === state.view && nc === state.clip) return;
  if (ns !== state.site || (nv && nv !== state.variant)) scene3D.saveCurrentPose();
  state.site = ns;
  const nextSiteObj = sites.find((x) => x.site === ns);
  if (nv) {
    state.variant = nv;
    state.preferredVariant = nextSiteObj && nv === nextSiteObj.default_variant ? '' : nv;
  }
  if (VIEWS.includes(nm)) state.view = nm;
  state.clip = nc;
  show();
});

refreshCatalog(true)
  .then(() => {
    window.setInterval(() => refreshCatalog().catch(() => {}), 15000);
  })
  .catch(fail);
