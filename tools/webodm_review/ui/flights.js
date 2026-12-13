'use strict';
window.flightsReview = (() => {
  const catalogCache = new Map();
  let container, video, clipList, speedGroup, minimap, ctx;
  let metaTitle, metaSub, metaStats, mapTimeEl, mapAglEl;
  let currentSite = '', currentCatalog = null, activeClip = null;
  let active = false, rafId = 0, onClipChange = null;
  let playbackRate = 1;
  let mapTransform = null;

  const GROUP_ORDER = ['gt_original', 'gt_lower_1', 'gt_lower_2', 'novel'];
  const GROUP_COLORS = {
    gt_original: '#69c2ff',
    gt_lower_1: '#5be0b3',
    gt_lower_2: '#ffbe55',
    novel: '#f47cc4',
  };

  function el(tag, props = {}, ...children) {
    const node = Object.assign(document.createElement(tag), props);
    for (const c of children) if (c != null) node.append(c);
    return node;
  }

  function formatTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) sec = 0;
    const m = Math.floor(sec / 60);
    const s = sec - m * 60;
    return `${String(m).padStart(2, '0')}:${s < 10 ? '0' : ''}${s.toFixed(1)}`;
  }

  function formatMB(bytes) {
    if (!Number.isFinite(bytes)) return '';
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function ensureDom() {
    if (container) return;
    container = document.getElementById('flights-view');
    video = document.getElementById('flights-video');
    clipList = document.getElementById('flights-clips');
    speedGroup = document.getElementById('flights-speeds');
    minimap = document.getElementById('flights-minimap');
    ctx = minimap.getContext('2d');
    metaTitle = document.getElementById('flights-meta-title');
    metaSub = document.getElementById('flights-meta-sub');
    metaStats = document.getElementById('flights-meta-stats');
    mapTimeEl = document.getElementById('flights-map-time');
    mapAglEl = document.getElementById('flights-map-agl');

    speedGroup.querySelectorAll('button[data-rate]').forEach(btn => {
      btn.addEventListener('click', () => setRate(Number(btn.dataset.rate)));
    });

    video.addEventListener('play', startLoop);
    video.addEventListener('pause', () => { stopLoop(); drawMinimap(); });
    video.addEventListener('ended', () => { stopLoop(); drawMinimap(); });
    video.addEventListener('timeupdate', () => { if (video.paused) drawMinimap(); });
    video.addEventListener('seeked', drawMinimap);
    video.addEventListener('loadedmetadata', () => {
      video.playbackRate = playbackRate;
      drawMinimap();
    });

    minimap.addEventListener('click', handleMinimapClick);
    window.addEventListener('resize', () => { if (active) resizeMinimap(); });
  }

  function setRate(rate) {
    playbackRate = rate;
    if (video) video.playbackRate = rate;
    speedGroup?.querySelectorAll('button[data-rate]').forEach(btn => {
      btn.setAttribute('aria-pressed', String(Number(btn.dataset.rate) === rate));
    });
  }

  async function fetchCatalog(siteId) {
    if (catalogCache.has(siteId)) return catalogCache.get(siteId);
    try {
      const resp = await fetch(`catalog/${encodeURIComponent(siteId)}-videos.json?t=${Date.now()}`, {cache: 'no-store'});
      if (!resp.ok) { catalogCache.set(siteId, null); return null; }
      const data = await resp.json();
      if (!data?.clips?.length) { catalogCache.set(siteId, null); return null; }
      catalogCache.set(siteId, data);
      return data;
    } catch (_) {
      return null;
    }
  }

  function interpolateTrack(track, t) {
    if (!track?.length) return null;
    if (t <= track[0][0]) return {t: track[0][0], x: track[0][1], y: track[0][2], yaw: track[0][3], agl: track[0][4]};
    const last = track[track.length - 1];
    if (t >= last[0]) return {t: last[0], x: last[1], y: last[2], yaw: last[3], agl: last[4]};
    let lo = 0, hi = track.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (track[mid][0] <= t) lo = mid; else hi = mid;
    }
    const a = track[lo], b = track[hi];
    const span = Math.max(1e-6, b[0] - a[0]);
    const f = Math.max(0, Math.min(1, (t - a[0]) / span));
    // Shortest-arc yaw interpolation.
    let dyaw = ((b[3] - a[3] + Math.PI) % (2 * Math.PI)) - Math.PI;
    if (dyaw < -Math.PI) dyaw += 2 * Math.PI;
    return {
      t,
      x: a[1] + (b[1] - a[1]) * f,
      y: a[2] + (b[2] - a[2]) * f,
      yaw: a[3] + dyaw * f,
      agl: a[4] + (b[4] - a[4]) * f,
    };
  }

  function computeTransform(w, h) {
    if (!currentCatalog) return null;
    const pts = [];
    const fp = currentCatalog.footprint;
    if (fp?.mesh_outline?.length) pts.push(...fp.mesh_outline);
    if (fp?.core_outline?.length) pts.push(...fp.core_outline);
    for (const c of currentCatalog.clips) {
      for (const p of (c.track || [])) pts.push([p[1], p[2]]);
    }
    if (!pts.length) return null;
    let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
    for (const [x, y] of pts) {
      if (x < xmin) xmin = x;
      if (x > xmax) xmax = x;
      if (y < ymin) ymin = y;
      if (y > ymax) ymax = y;
    }
    const pad = 24;
    const spanX = Math.max(20, xmax - xmin);
    const spanY = Math.max(20, ymax - ymin);
    const scale = Math.min((w - 2 * pad) / spanX, (h - 2 * pad) / spanY);
    const ox = (w - spanX * scale) / 2 - xmin * scale;
    const oy = (h + spanY * scale) / 2 + ymin * scale;
    return {
      scale,
      toCanvas: (x, y) => [ox + x * scale, oy - y * scale],
      toWorld: (cx, cy) => [(cx - ox) / scale, (oy - cy) / scale],
    };
  }

  function resizeMinimap() {
    if (!minimap) return;
    const rect = minimap.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = Math.round(rect.width * dpr);
    const ch = Math.round(rect.height * dpr);
    if (minimap.width !== cw || minimap.height !== ch) {
      minimap.width = cw;
      minimap.height = ch;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    mapTransform = computeTransform(rect.width, rect.height);
    drawMinimap();
  }

  function drawPoly(points, fill, stroke, lineWidth = 1) {
    if (!points?.length || !mapTransform) return;
    ctx.beginPath();
    points.forEach((p, idx) => {
      const [cx, cy] = mapTransform.toCanvas(p[0], p[1]);
      if (idx === 0) ctx.moveTo(cx, cy); else ctx.lineTo(cx, cy);
    });
    ctx.closePath();
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lineWidth; ctx.stroke(); }
  }

  function drawMinimap() {
    if (!ctx || !minimap || !currentCatalog) return;
    const rect = minimap.getBoundingClientRect();
    const w = rect.width, h = rect.height;
    if (!w || !h) return;
    if (!mapTransform) mapTransform = computeTransform(w, h);
    if (!mapTransform) return;

    ctx.clearRect(0, 0, w, h);
    // Subtle dark map background.
    ctx.fillStyle = '#0f1720';
    ctx.fillRect(0, 0, w, h);

    // Subtle grid lines.
    ctx.strokeStyle = 'rgba(130,165,200,0.07)';
    ctx.lineWidth = 1;
    for (let x = 32; x < w; x += 32) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
    for (let y = 32; y < h; y += 32) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }

    // Mesh footprint and dense core polygons.
    const fp = currentCatalog.footprint;
    if (fp?.mesh_outline?.length) drawPoly(fp.mesh_outline, 'rgba(92,130,168,0.16)', 'rgba(130,170,210,0.38)', 1.2);
    if (fp?.core_outline?.length) drawPoly(fp.core_outline, 'rgba(110,168,220,0.12)', 'rgba(145,198,245,0.42)', 1);

    // Inactive clip paths.
    for (const clip of currentCatalog.clips) {
      if (clip === activeClip || !clip.track?.length) continue;
      ctx.beginPath();
      clip.track.forEach((pt, idx) => {
        const [cx, cy] = mapTransform.toCanvas(pt[1], pt[2]);
        if (idx === 0) ctx.moveTo(cx, cy); else ctx.lineTo(cx, cy);
      });
      ctx.strokeStyle = 'rgba(165,186,208,0.30)';
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }

    // Active clip path + progress + animated heading chevron.
    if (activeClip?.track?.length) {
      const color = GROUP_COLORS[activeClip.group] || '#7cc5ff';
      const curT = video?.currentTime || 0;

      // Full active track.
      ctx.beginPath();
      activeClip.track.forEach((pt, idx) => {
        const [cx, cy] = mapTransform.toCanvas(pt[1], pt[2]);
        if (idx === 0) ctx.moveTo(cx, cy); else ctx.lineTo(cx, cy);
      });
      ctx.strokeStyle = 'rgba(255,255,255,0.22)';
      ctx.lineWidth = 4;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.stroke();

      ctx.strokeStyle = color;
      ctx.lineWidth = 2.4;
      ctx.stroke();

      // Start marker.
      const [sx, sy] = mapTransform.toCanvas(activeClip.track[0][1], activeClip.track[0][2]);
      ctx.beginPath();
      ctx.arc(sx, sy, 3.5, 0, Math.PI * 2);
      ctx.fillStyle = '#e5edf5';
      ctx.fill();

      // Animated drone heading chevron at currentTime.
      const pose = interpolateTrack(activeClip.track, curT);
      if (pose) {
        const [px, py] = mapTransform.toCanvas(pose.x, pose.y);
        // Subtle FOV cone ahead of aircraft.
        const coneLen = 22;
        const halfFov = 0.42;
        ctx.save();
        ctx.translate(px, py);
        // Compass yaw: 0 = North (-Y on canvas), +pi/2 = East (+X on canvas) -> canvas angle = yaw - pi/2.
        ctx.rotate(pose.yaw);
        ctx.beginPath();
        ctx.moveTo(0, 0);
        ctx.lineTo(-Math.sin(halfFov) * coneLen, -Math.cos(halfFov) * coneLen);
        ctx.lineTo(Math.sin(halfFov) * coneLen, -Math.cos(halfFov) * coneLen);
        ctx.closePath();
        ctx.fillStyle = 'rgba(124,197,255,0.24)';
        ctx.fill();

        // Crisp chevron pointing forward (-Y in rotated frame).
        ctx.beginPath();
        ctx.moveTo(0, -9);
        ctx.lineTo(6.5, 6);
        ctx.lineTo(0, 2.5);
        ctx.lineTo(-6.5, 6);
        ctx.closePath();
        ctx.fillStyle = '#ffffff';
        ctx.fill();
        ctx.strokeStyle = '#0e1720';
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.restore();

        if (mapTimeEl) mapTimeEl.textContent = `${formatTime(curT)} / ${formatTime(activeClip.duration_s)}`;
        if (mapAglEl) mapAglEl.textContent = `AGL ${pose.agl.toFixed(1)} m`;
      }
    }

    // North indicator (top-right).
    ctx.save();
    ctx.fillStyle = 'rgba(210,226,242,0.8)';
    ctx.font = '600 11px system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('N', w - 16, 18);
    ctx.beginPath();
    ctx.moveTo(w - 16, 22);
    ctx.lineTo(w - 19, 30);
    ctx.lineTo(w - 16, 28);
    ctx.lineTo(w - 13, 30);
    ctx.closePath();
    ctx.fill();

    // Scale bar (bottom-left).
    const barMeters = mapTransform.scale * 100 <= w * 0.35 ? 100 : 50;
    const barPx = barMeters * mapTransform.scale;
    ctx.strokeStyle = 'rgba(210,226,242,0.75)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(12, h - 12);
    ctx.lineTo(12 + barPx, h - 12);
    ctx.stroke();
    ctx.textAlign = 'left';
    ctx.font = '11px system-ui, sans-serif';
    ctx.fillText(`${barMeters} m`, 12, h - 17);
    ctx.restore();
  }

  function handleMinimapClick(ev) {
    if (!activeClip?.track?.length || !mapTransform || !video) return;
    const rect = minimap.getBoundingClientRect();
    const clickX = ev.clientX - rect.left;
    const clickY = ev.clientY - rect.top;
    // Find nearest point along piecewise-linear segments of active track in canvas pixels.
    let bestDistSq = Infinity;
    let bestT = 0;
    const tr = activeClip.track;
    for (let i = 0; i < tr.length - 1; i++) {
      const [ax, ay] = mapTransform.toCanvas(tr[i][1], tr[i][2]);
      const [bx, by] = mapTransform.toCanvas(tr[i + 1][1], tr[i + 1][2]);
      const dx = bx - ax, dy = by - ay;
      const lenSq = dx * dx + dy * dy;
      const u = lenSq > 1e-6 ? Math.max(0, Math.min(1, ((clickX - ax) * dx + (clickY - ay) * dy) / lenSq)) : 0;
      const px = ax + u * dx, py = ay + u * dy;
      const dSq = (clickX - px) ** 2 + (clickY - py) ** 2;
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        bestT = tr[i][0] + u * (tr[i + 1][0] - tr[i][0]);
      }
    }
    if (bestDistSq <= 42 * 42) {
      video.currentTime = Math.max(0, Math.min(video.duration || activeClip.duration_s, bestT));
      drawMinimap();
    }
  }

  function startLoop() {
    if (rafId) return;
    const tick = () => {
      if (!active || !video || video.paused || video.ended) { rafId = 0; return; }
      drawMinimap();
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
  }

  function stopLoop() {
    if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
  }

  function renderClipCards() {
    if (!clipList || !currentCatalog) return;
    const grouped = new Map();
    for (const clip of currentCatalog.clips) {
      const g = clip.group || 'other';
      if (!grouped.has(g)) grouped.set(g, {label: clip.group_label || g, clips: []});
      grouped.get(g).clips.push(clip);
    }
    const keys = [...grouped.keys()].sort((a, b) => {
      const ia = GROUP_ORDER.indexOf(a), ib = GROUP_ORDER.indexOf(b);
      return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
    });

    clipList.replaceChildren();
    for (const gKey of keys) {
      const group = grouped.get(gKey);
      const section = el('div', {className: 'flight-group'});
      section.append(el('div', {className: 'flight-group-label', textContent: group.label}));
      for (const clip of group.clips) {
        const dot = el('span', {className: 'flight-dot'});
        dot.style.background = GROUP_COLORS[clip.group] || '#7cc5ff';
        const btn = el('button', {
          type: 'button',
          className: 'flight-card',
          ariaPressed: String(clip === activeClip),
        });
        btn.dataset.clipId = clip.id;
        btn.setAttribute('aria-pressed', String(clip === activeClip));
        const head = el('div', {className: 'flight-card-head'}, dot, el('span', {className: 'flight-card-title', textContent: clip.title}));
        const badges = el('div', {className: 'flight-badges'},
          clip.side_by_side ? el('span', {className: 'flight-badge', textContent: 'Real | Synthetic'}) : null,
          el('span', {className: 'flight-badge', textContent: `${clip.agl_min_m.toFixed(0)}–${clip.agl_max_m.toFixed(0)}m AGL`}),
          el('span', {className: 'flight-badge', textContent: `${clip.duration_s.toFixed(0)}s`}),
          el('span', {className: 'flight-badge', textContent: `${clip.mesh_coverage_pct.toFixed(0)}% mesh`}),
        );
        btn.append(head, badges);
        btn.addEventListener('click', () => selectClip(clip.id, true));
        section.append(btn);
      }
      clipList.append(section);
    }
  }

  function selectClip(clipId, notify = true) {
    if (!currentCatalog) return;
    const next = currentCatalog.clips.find(c => c.id === clipId) || currentCatalog.clips[0];
    if (!next) return;
    const srcSuffix = next.bytes ? `?v=${next.bytes}` : '';
    const videoUrl = `${next.video}${srcSuffix}`;
    const posterUrl = next.poster ? `${next.poster}${srcSuffix}` : '';
    const changed = activeClip?.id !== next.id || video.getAttribute('src') !== videoUrl;
    activeClip = next;

    clipList.querySelectorAll('.flight-card').forEach(btn => {
      btn.setAttribute('aria-pressed', String(btn.dataset.clipId === next.id));
    });

    metaTitle.textContent = `${currentCatalog.site_label} · ${next.title}`;
    metaSub.textContent = next.subtitle || '';
    const winTag = next.source_window?.gt_video
      ? ` · Source ${next.source_window.gt_video} (${formatTime(next.source_window.start_s)}–${formatTime(next.source_window.end_s)})`
      : '';
    metaStats.textContent = `${next.width}×${next.height} @ ${next.fps} fps · ${next.duration_s.toFixed(0)}s · Mean AGL ${next.agl_mean_m.toFixed(1)}m · ${next.speed_mean_mps.toFixed(1)} m/s · Pitch ${next.pitch_mean_deg.toFixed(1)}° · Mesh ${next.mesh_coverage_pct.toFixed(1)}% · ${formatMB(next.bytes)}${winTag}`;

    if (changed) {
      stopLoop();
      video.pause();
      video.poster = posterUrl;
      video.src = videoUrl;
      video.load();
      video.playbackRate = playbackRate;
    }
    resizeMinimap();
    if (notify && onClipChange) onClipChange(next.id);
  }

  async function hasSiteFlights(siteId) {
    const cat = await fetchCatalog(siteId);
    return !!(cat && cat.clips && cat.clips.length > 0);
  }

  async function activate(siteId, preferredClipId, clipCallback) {
    ensureDom();
    onClipChange = clipCallback;
    const cat = await fetchCatalog(siteId);
    if (!cat?.clips?.length) return null;
    currentSite = siteId;
    currentCatalog = cat;
    active = true;
    container.hidden = false;
    setRate(playbackRate);
    renderClipCards();
    const chosen = cat.clips.find(c => c.id === preferredClipId)?.id || cat.clips[0].id;
    selectClip(chosen, false);
    requestAnimationFrame(resizeMinimap);
    return chosen;
  }

  function deactivate() {
    active = false;
    stopLoop();
    if (video && !video.paused) video.pause();
    if (container) container.hidden = true;
  }

  function activeClipId() { return activeClip?.id || ''; }

  return {hasSiteFlights, activate, deactivate, activeClipId};
})();
