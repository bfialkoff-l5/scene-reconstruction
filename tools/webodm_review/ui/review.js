'use strict';
(() => {
  const $ = id => document.getElementById(id);
  let frame = null, cachedSite = '', preloadTimer;
  const records = new Map();
  const views = ['ortho', 'pointcloud', 'mesh', 'flights'];
  let sites = [], loadVersion = 0;
  const poses = new Map();
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem('recon-review') || '{}'); } catch (_) {}
  const params = new URLSearchParams(location.hash.slice(1));
  const state = {
    site: params.get('site') || saved.site || 'eitan',
    variant: params.get('variant') || saved.variant || 'scan',
    view: params.get('view') || saved.view || 'ortho',
    clip: params.get('clip') || saved.clip || '',
    reference: saved.reference !== false,
    opacity: Number.isFinite(saved.opacity) ? Math.max(0, Math.min(100, saved.opacity)) : 100,
  };
  if (!views.includes(state.view)) state.view = 'ortho';
  function availableViews() { return views.filter(v => v !== 'flights' || !$('flights-tab').hidden); }

  const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
  function site() { return sites.find(s => s.site === state.site); }
  function task() { return site()?.tasks[state.variant]; }
  function busy(message) {
    $('loading').hidden = false; $('loading').classList.remove('error');
    $('message').textContent = message; $('retry').hidden = true; $('status').textContent = '';
  }
  function fail(error) {
    $('loading').hidden = false; $('loading').classList.add('error');
    $('message').textContent = error.message || String(error); $('retry').hidden = false;
    $('status').textContent = 'Unable to open view';
  }
  async function until(check, token, timeout = 60000, entry = null) {
    const start = Date.now();
    while (Date.now() - start < timeout) {
      if ((token !== null && token !== loadVersion) || entry?.disposed) throw new Error('superseded');
      const result = check();
      if (result) return result;
      await pause(100);
    }
    throw new Error('The viewer is taking longer than expected. Try again, or open it in WebODM.');
  }
  function persist() {
    try { localStorage.setItem('recon-review', JSON.stringify(state)); } catch (_) {}
    const hash = {site: state.site, variant: state.variant, view: state.view};
    if (state.view === 'flights' && state.clip) hash.clip = state.clip;
    history.replaceState(null, '', '#' + new URLSearchParams(hash));
  }
  function variantLabel() { return task()?.label || (state.variant === 'scan' ? 'SCAN' : state.variant === 'baseline' ? 'Baseline' : state.variant); }
  function paint() {
    const available = Object.entries(site().tasks).filter(([key]) => key !== 'reference');
    if (!task()) state.variant = site().tasks.scan ? 'scan' : available[0][0];
    $('variant').replaceChildren(...available.map(([key, value]) => Object.assign(document.createElement('option'), {value:key, textContent:value.label || (key==='scan'?'SCAN':key==='baseline'?'Baseline':key)})));
    $('site').value = state.site; $('variant').value = state.variant;
    $('variant').hidden = state.view === 'flights';
    $('reference-option').hidden = state.view !== 'ortho'; $('reference').checked = state.reference;
    $('ortho-opacity-control').hidden = state.view !== 'ortho';
    $('ortho-opacity').value = state.opacity; $('ortho-opacity-value').textContent = `${state.opacity}%`;
    document.querySelectorAll('[data-view]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.view === state.view)));
    $('position').textContent = `${sites.findIndex(s => s.site === state.site) + 1} / ${sites.length} sites`;
    $('previous-site').disabled = $('next-site').disabled = sites.length < 2;
    $('native').href = state.view === 'ortho' ? `/map/project/${site().project}/` : task().model;
    const viewTitle = state.view === 'pointcloud' ? 'Point cloud' : state.view === 'mesh' ? 'Mesh' : state.view === 'flights' ? 'Flights' : 'Ortho';
    document.title = state.view === 'flights' ? `${site().label} · Synthetic Flights` : `${site().label} · ${variantLabel()} · ${viewTitle}`;
    persist();
  }
  function savePose() {
    try {
      const v = frame?.contentWindow.viewer?.scene.view;
      if (v && v.position.lengthSq() > 1) poses.set(state.site, {position: v.position.toArray(), yaw: v.yaw, pitch: v.pitch, radius: v.radius});
    } catch (_) {}
  }
  function embedChrome(doc) {
    if (doc.getElementById('review-embed-style')) return;
    const style = doc.createElement('style'); style.id = 'review-embed-style';
    style.textContent = `
      html,body,#wrapper,#page-wrapper,section.main,.content,[data-mapview],[data-modelview]{height:100%!important;min-height:0!important;margin:0!important;padding:0!important;}
      html,body{overflow:hidden!important}#navbar-top,.sidebar,.map-view-header,.model-view-header{display:none!important}
      #page-wrapper{border:0!important}.map-view,.model-view{height:100%!important}
      .map-container{height:100%!important}.switchModeButton{display:none!important}
      .opacity-slider,.popup-opacity-slider,.leaflet-sbs-divider,.leaflet-sbs-range,
      .layer-action:has([title="Side By Side"]){display:none!important}
    `;
    doc.head.append(style);
    doc.addEventListener('keydown', keydown, true);
    doc.defaultView.dispatchEvent(new Event('resize'));
  }
  async function configureMap(token, zoom, entry) {
    const doc = entry.el.contentDocument;
    // Use WebODM's native empty basemap. Reference and reconstruction stay intact.
    const none = await until(() => [...doc.querySelectorAll('.leaflet-control-layers-base label')]
      .find(label => label.textContent.trim() === 'None')?.querySelector('input'), token);
    if (!none.checked) none.click();
    const button = await until(() => doc.querySelector('[title="Layers"]'), token);
    if (!doc.querySelector('.leaflet-control-layers-control.open')) button.click();
    // WebODM mounts task groups progressively. Waiting for any two groups can
    // race an older selected task or the reference after new imports arrive.
    await until(() => (entry.mapTasks || Object.values(site().tasks)).every(t => {
      const heading = [...doc.querySelectorAll('.layer-group-title')]
        .find(h => h.textContent.trim() === t.name);
      return heading && [...heading.parentElement.querySelectorAll('.layer-control-title')]
        .some(row => row.querySelector('a[title="Orthophoto"]'));
    }), token);
    let active;
    for (const heading of doc.querySelectorAll('.layer-group-title')) {
      const row = [...heading.parentElement.querySelectorAll('.layer-control-title')]
        .find(r => r.querySelector('a[title="Orthophoto"]'));
      if (!row) continue;
      const selected = heading.textContent.trim() === task().name;
      const reference = heading.textContent.trim() === site().tasks.reference?.name;
      const desired = selected || (reference && state.reference);
      const toggle = row.querySelector('a.toggle:not(.expand-layer)');
      if (!!toggle.querySelector('.fa-check-square') !== desired) { toggle.click(); await pause(30); }
      const swipe = row.querySelector('[title="Side By Side"]');
      const shouldSwipe = false;
      if (swipe && swipe.classList.contains('fa-chevron-right') !== shouldSwipe) { swipe.click(); await pause(30); }
      if (selected) active = row;
    }
    if (!active) throw new Error('The selected reconstruction layer is unavailable.');
    if (zoom) {
      active.querySelector('[title="Zoom To"]').click();
      await pause(80);
      doc.querySelector('.leaflet-popup-close-button')?.click();
    }
    doc.querySelector('.layers-control-panel .close-button')?.click();
    await until(() => doc.querySelector('img.leaflet-tile-loaded[src*="tasks"]'), token);
    if (!entry.opacityObserver) {
      entry.opacityObserver = new MutationObserver(() => applyOrthoOpacity(entry));
      entry.opacityObserver.observe(doc.querySelector('.leaflet-tile-pane'), {childList:true, subtree:true});
    }
    applyOrthoOpacity(entry);
  }
  function applyOrthoOpacity(entry = records.get('ortho')) {
    if (!entry?.loaded || entry.disposed || entry.site !== state.site) return;
    const id = task().id;
    for (const layer of entry.el.contentDocument.querySelectorAll('.leaflet-tile-pane > .leaflet-layer')) {
      const reconstructed = !!layer.querySelector(`img[src*="/tasks/${id}/orthophoto/tiles/"]`);
      layer.style.opacity = reconstructed ? String(state.opacity / 100) : '1';
      layer.style.clip = '';
    }
  }
  async function configureModel(token, restorePose, entry, view = state.view, siteId = state.site) {
    const w = entry.el.contentWindow, doc = entry.el.contentDocument;
    await until(() => w.viewer?.scene.pointclouds.length > 0, token, 60000, entry);
    // Native scene restoration can finish after the cloud has been attached.
    await until(() => w.viewer.scene.view.position.lengthSq() > 1, token, 60000, entry);
    const text = view === 'mesh' ? 'Textured Model' : 'Point Cloud';
    const button = await until(() => [...doc.querySelectorAll('.model-type-selector button')].find(b => b.textContent.trim() === text), token, 60000, entry);
    if (!button.classList.contains('btn-primary')) button.click();
    if (restorePose && poses.has(siteId)) {
      const p = poses.get(siteId), v = w.viewer.scene.view;
      v.position.fromArray(p.position); v.yaw = p.yaw; v.pitch = p.pitch; v.radius = p.radius;
    }
    if (view === 'mesh') {
      await until(() => {
        let textured = false, complete = true;
        w.viewer.scene.scene.traverse(o => {
          if (o.isMesh && o.visible) {
            const materials = Array.isArray(o.material) ? o.material : [o.material];
            for (const m of materials) {
              if (m.map) { textured = true; if (!m.map.image?.complete) complete = false; }
            }
          }
        });
        return textured && complete;
      }, token, 120000, entry);
      entry.meshReady = true;
    }
  }
  function rendering(entry, enabled) {
    const v = entry?.el.contentWindow?.viewer;
    if (v?.renderer && entry.paused === enabled) {
      v.renderer.setAnimationLoop(enabled ? v.loop.bind(v) : null);
      entry.paused = !enabled;
      entry.el.dataset.rendering = enabled ? 'active' : 'paused';
      if (enabled) v.clock.getDelta();
    }
  }
  function dispose(entry) {
    entry.disposed = true; entry.opacityObserver?.disconnect(); clearInterval(entry.pulse); rendering(entry, false); entry.el.remove();
  }
  function record(role, url, force = false) {
    if (cachedSite !== state.site) {
      records.forEach(dispose); records.clear(); cachedSite = state.site;
    }
    let entry = records.get(role);
    if (entry && (entry.url !== url || force)) { dispose(entry); records.delete(role); entry = null; }
    if (!entry) {
      const el = document.createElement('iframe');
      el.title = role === 'ortho' ? 'Orthophoto viewer' : '3D reconstruction viewer';
      el.allow = 'fullscreen'; el.allowFullscreen = true; el.className = 'viewer-inactive';
      el.id = `viewer-${role}`; el.setAttribute('aria-hidden', 'true'); el.tabIndex = -1;
      entry = {el, url, role, site: state.site, paused: false, loaded: false, disposed: false};
      entry.promise = new Promise(resolve => { el.onload = () => {
        // Ignore the iframe's initial about:blank load.
        if (el.contentWindow.location.pathname !== new URL(url, location.href).pathname) return;
        entry.loaded = true; resolve();
      }; });
      records.set(role, entry);
      el.src = url; document.querySelector('main').insertBefore(el, $('loading'));
    }
    return entry;
  }
  function activate(entry) {
    records.forEach(other => {
      const active = other === entry;
      other.el.classList.toggle('viewer-inactive', !active);
      other.el.id = active ? 'viewer' : `viewer-${other.role}`;
      other.el.tabIndex = active ? 0 : -1;
      other.el.setAttribute('aria-hidden', String(!active));
      if (other.role === 'model' && !other.warming) rendering(other, active);
    });
    frame = entry?.el || null;
  }
  function positionLabel() {
    const model = records.get('model');
    const suffix = model?.warming ? ' · Preparing 3D…' : model?.meshReady ? ' · 3D ready' : '';
    $('position').textContent = `${sites.findIndex(s => s.site === state.site) + 1} / ${sites.length} sites${suffix}`;
  }
  function warm3D() {
    if (state.view !== 'ortho' || navigator.connection?.saveData || (navigator.deviceMemory && navigator.deviceMemory < 4)) return;
    const entry = record('model', task().model);
    if (entry.warmPromise || entry.meshReady) return;
    entry.warming = true; entry.el.dataset.preload = 'loading'; positionLabel();
    // Hidden iframes may throttle animation. A bounded 4 Hz pulse lets native
    // scene setup finish, then rendering stops completely until the view opens.
    entry.pulse = setInterval(() => {
      if (entry.el !== frame && !entry.disposed) {
        const v = entry.el.contentWindow.viewer;
        if (v?.renderer) v.loop(entry.el.contentWindow.performance.now());
      }
    }, 250);
    entry.warmPromise = (async () => {
      await entry.promise;
      if (entry.disposed) return;
      embedChrome(entry.el.contentDocument);
      await configureModel(null, true, entry, 'mesh', entry.site);
      entry.el.dataset.preload = 'ready';
    })().catch(() => { entry.el.dataset.preload = 'unavailable'; }).finally(() => {
      entry.warming = false; clearInterval(entry.pulse);
      if (!entry.disposed) rendering(entry, entry.el === frame);
      if (entry.site === state.site) positionLabel();
    });
  }
  async function show(forceReload = false) {
    clearTimeout(preloadTimer);
    window.nativeMaterialReview.reset();
    const token = ++loadVersion;
    const hasFlights = window.flightsReview ? await window.flightsReview.hasSiteFlights(state.site) : false;
    if (token !== loadVersion) return;
    $('flights-tab').hidden = !hasFlights;
    if (state.view === 'flights' && !hasFlights) state.view = 'ortho';
    paint();
    if (state.view === 'flights') {
      activate(null);
      const chosen = await window.flightsReview.activate(state.site, state.clip, clipId => {
        state.clip = clipId;
        persist();
      });
      if (token !== loadVersion) return;
      state.clip = chosen || '';
      persist();
      $('loading').hidden = true;
      $('status').textContent = `${site().label} · Synthetic flights · Repaired ODM v2 mesh`;
      positionLabel();
      return;
    }
    window.flightsReview?.deactivate();
    const taskSet = Object.values(site().tasks).map(t => t.id).sort().join(',');
    const url = state.view === 'ortho'
      ? `/map/project/${site().project}/?review_tasks=${encodeURIComponent(taskSet)}` : task().model;
    const role = state.view === 'ortho' ? 'ortho' : 'model';
    const previous = records.get(role);
    const reload = forceReload || cachedSite !== state.site || previous?.url !== url;
    const entry = record(role, url, forceReload);
    if (role === 'ortho') entry.mapTasks = Object.values(site().tasks);
    activate(entry);
    busy(`Opening ${site().label} ${state.view === 'pointcloud' ? 'point cloud' : state.view}…`);
    try {
      await entry.promise;
      if (entry.warmPromise) await entry.warmPromise;
      if (token !== loadVersion) return;
      embedChrome(entry.el.contentDocument);
      rendering(entry, true);
      if (state.view === 'ortho') await configureMap(token, reload, entry);
      else await configureModel(token, reload, entry);
      if (token !== loadVersion) return;
      // These Dvira meshes retain the original 85-degree material and UV assignments.
      if (state.view === 'mesh' && state.site === 'dvira' &&
          ['textureangle85', 'componentreview85', 'texturefillconfirmed'].includes(state.variant)) {
        window.nativeMaterialReview.attach(entry.el.contentWindow.viewer);
      }
      $('loading').hidden = true;
      const label = variantLabel();
      $('status').textContent = state.view === 'ortho' && state.reference
        ? `${label} over reference` : `${site().label} · ${label}${state.view === 'pointcloud' && task().cloud_role ? ' · Reused input cloud' : ''}`;
      positionLabel();
      if (state.view === 'ortho') preloadTimer = setTimeout(warm3D, 750);
    } catch (error) { if (token === loadVersion) fail(error); }
  }
  function changeSite(delta) {
    if (!sites.length) return;
    savePose();
    const index = sites.findIndex(s => s.site === state.site);
    state.site = sites[(index + delta + sites.length) % sites.length].site;
    show();
  }
  function changeView(view) {
    if (view === state.view) return;
    savePose(); state.view = view; show();
  }
  function keydown(event) {
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey || event.repeat) return;
    if (event.target.closest?.('input,textarea,select,[contenteditable]:not([contenteditable="false"])')) return;
    if (!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(event.key) || !sites.length) return;
    event.preventDefault(); event.stopImmediatePropagation();
    if (event.key === 'ArrowLeft') changeSite(-1);
    else if (event.key === 'ArrowRight') changeSite(1);
    else {
      const active = availableViews();
      changeView(active[(active.indexOf(state.view) + active.length + (event.key === 'ArrowDown' ? 1 : -1)) % active.length]);
    }
  }
  document.addEventListener('keydown', keydown, true);
  $('previous-site').onclick = () => changeSite(-1); $('next-site').onclick = () => changeSite(1);
  $('site').onchange = () => { savePose(); state.site = $('site').value; show(); };
  $('variant').onchange = () => { savePose(); state.variant = $('variant').value; show(); };
  $('reference').onchange = () => { state.reference = $('reference').checked; show(); };
  $('ortho-opacity').oninput = () => {
    state.opacity = Number($('ortho-opacity').value);
    $('ortho-opacity-value').textContent = `${state.opacity}%`;
    applyOrthoOpacity(); persist();
  };
  $('retry').onclick = () => show(true);
  document.querySelectorAll('[data-view]').forEach(b => b.onclick = () => changeView(b.dataset.view));
  async function refreshCatalog(initial = false) {
    const response = await fetch(`catalog/sites.json?t=${Date.now()}`, {cache:'no-store'});
    if (!response.ok) throw new Error('The review catalog is unavailable.');
    const data = await response.json();
    const next = data.sites.filter(s => Object.keys(s.tasks || {}).some(k => k !== 'reference'));
    if (!next.length) throw new Error('No reconstruction sites are ready yet.');
    if (JSON.stringify(next) === JSON.stringify(sites)) return;
    sites = next;
    $('site').replaceChildren(...sites.map(s => Object.assign(document.createElement('option'), {value:s.site, textContent:s.label})));
    if (!site()) state.site = sites[0].site;
    paint();
    if (initial) await show();
  }
  async function start() {
    // Establish WebODM's normal private single-user session before loading frames.
    await fetch('/', {credentials:'same-origin'});
    await refreshCatalog(true);
    setInterval(() => refreshCatalog().catch(() => {}), 15000);
  }
  start().catch(fail);
})();
