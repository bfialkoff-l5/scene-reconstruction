import type { FlightCatalog, FlightClip } from '../types';

const GROUP_ORDER = ['gt_original', 'gt_lower_1', 'gt_lower_2', 'novel'];
const GROUP_COLORS: Record<string, string> = {
  gt_original: '#69c2ff',
  gt_lower_1: '#5be0b3',
  gt_lower_2: '#ffbe55',
  novel: '#f47cc4',
};

function formatTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) sec = 0;
  const m = Math.floor(sec / 60);
  const s = sec - m * 60;
  return `${String(m).padStart(2, '0')}:${s < 10 ? '0' : ''}${s.toFixed(1)}`;
}

function formatMB(bytes?: number): string {
  if (!bytes || !Number.isFinite(bytes)) return '';
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export class FlightsViewer {
  private catalogCache = new Map<string, FlightCatalog | null>();
  private currentCatalog: FlightCatalog | null = null;
  private activeClip: FlightClip | null = null;
  private compareMode = false;
  private active = false;
  private rafId = 0;
  private playbackRate = 1;
  private onClipChange?: (clipId: string) => void;
  private mapTransform: {
    scale: number;
    toCanvas: (x: number, y: number) => [number, number];
  } | null = null;

  private container!: HTMLElement;
  private video!: HTMLVideoElement;
  private videoB!: HTMLVideoElement;
  private clipList!: HTMLElement;
  private speedGroup!: HTMLElement;
  private compareBtn!: HTMLButtonElement;
  private minimap!: HTMLCanvasElement;
  private ctx!: CanvasRenderingContext2D;
  private metaTitle!: HTMLElement;
  private metaSub!: HTMLElement;
  private metaStats!: HTMLElement;
  private mapTimeEl!: HTMLElement;
  private mapAglEl!: HTMLElement;
  private initialized = false;

  private ensureDom() {
    if (this.initialized) return;
    this.initialized = true;
    this.container = document.getElementById('flights-view')!;
    this.video = document.getElementById('flights-video') as HTMLVideoElement;
    this.videoB = document.getElementById('flights-video-b') as HTMLVideoElement;
    this.clipList = document.getElementById('flights-clips')!;
    this.speedGroup = document.getElementById('flights-speeds')!;
    this.compareBtn = document.getElementById('flights-compare-toggle') as HTMLButtonElement;
    this.minimap = document.getElementById('flights-minimap') as HTMLCanvasElement;
    this.ctx = this.minimap.getContext('2d')!;
    this.metaTitle = document.getElementById('flights-meta-title')!;
    this.metaSub = document.getElementById('flights-meta-sub')!;
    this.metaStats = document.getElementById('flights-meta-stats')!;
    this.mapTimeEl = document.getElementById('flights-map-time')!;
    this.mapAglEl = document.getElementById('flights-map-agl')!;

    this.speedGroup.querySelectorAll('button[data-rate]').forEach((btn) => {
      btn.addEventListener('click', () => this.setRate(Number((btn as HTMLElement).dataset.rate)));
    });

    this.compareBtn.addEventListener('click', () => {
      this.compareMode = !this.compareMode;
      this.compareBtn.setAttribute('aria-pressed', String(this.compareMode));
      this.syncComparePlayer();
    });

    this.video.addEventListener('play', () => {
      this.startLoop();
      if (this.compareMode && this.videoB.paused && this.videoB.src) {
        this.videoB.play().catch(() => {});
      }
    });
    this.video.addEventListener('pause', () => {
      this.stopLoop();
      this.drawMinimap();
      if (this.compareMode && !this.videoB.paused) this.videoB.pause();
    });
    this.video.addEventListener('ended', () => {
      this.stopLoop();
      this.drawMinimap();
    });
    this.video.addEventListener('timeupdate', () => {
      if (this.video.paused) this.drawMinimap();
    });
    this.video.addEventListener('seeked', () => {
      this.drawMinimap();
      if (this.compareMode && this.videoB.readyState >= 1) {
        this.videoB.currentTime = Math.min(this.videoB.duration || 0, this.video.currentTime);
      }
    });
    this.video.addEventListener('loadedmetadata', () => {
      this.video.playbackRate = this.playbackRate;
      this.drawMinimap();
    });

    this.minimap.addEventListener('click', (ev) => this.handleMinimapClick(ev));
    window.addEventListener('resize', () => {
      if (this.active) this.resizeMinimap();
    });
  }

  private setRate(rate: number) {
    this.playbackRate = rate;
    if (this.video) this.video.playbackRate = rate;
    if (this.videoB) this.videoB.playbackRate = rate;
    this.speedGroup?.querySelectorAll('button[data-rate]').forEach((btn) => {
      btn.setAttribute('aria-pressed', String(Number((btn as HTMLElement).dataset.rate) === rate));
    });
  }

  private syncComparePlayer() {
    if (!this.currentCatalog || this.currentCatalog.clips.length < 2) {
      this.videoB.hidden = true;
      this.videoB.pause();
      return;
    }
    this.videoB.hidden = !this.compareMode;
    if (this.compareMode) {
      const other = this.currentCatalog.clips.find((c) => c.id !== this.activeClip?.id) || this.currentCatalog.clips[0];
      const suffix = other.bytes ? `?v=${other.bytes}` : '';
      const url = `${other.video}${suffix}`;
      if (this.videoB.getAttribute('src') !== url) {
        this.videoB.poster = other.poster ? `${other.poster}${suffix}` : '';
        this.videoB.src = url;
        this.videoB.load();
      }
      this.videoB.playbackRate = this.playbackRate;
      if (!this.video.paused) this.videoB.play().catch(() => {});
    } else {
      this.videoB.pause();
    }
  }

  public async fetchCatalog(siteId: string): Promise<FlightCatalog | null> {
    if (this.catalogCache.has(siteId)) return this.catalogCache.get(siteId) ?? null;
    try {
      const resp = await fetch(`/api/flights/${encodeURIComponent(siteId)}`);
      if (!resp.ok) {
        this.catalogCache.set(siteId, null);
        return null;
      }
      const data: FlightCatalog = await resp.json();
      if (!data?.clips?.length) {
        this.catalogCache.set(siteId, null);
        return null;
      }
      this.catalogCache.set(siteId, data);
      return data;
    } catch {
      return null;
    }
  }

  public async hasSiteFlights(siteId: string): Promise<boolean> {
    const cat = await this.fetchCatalog(siteId);
    return !!(cat && cat.clips && cat.clips.length > 0);
  }

  private interpolateTrack(track: [number, number, number, number, number][], t: number) {
    if (!track.length) return null;
    if (t <= track[0][0]) return { t: track[0][0], x: track[0][1], y: track[0][2], yaw: track[0][3], agl: track[0][4] };
    const last = track[track.length - 1];
    if (t >= last[0]) return { t: last[0], x: last[1], y: last[2], yaw: last[3], agl: last[4] };
    let lo = 0;
    let hi = track.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (track[mid][0] <= t) lo = mid;
      else hi = mid;
    }
    const a = track[lo];
    const b = track[hi];
    const f = Math.max(0, Math.min(1, (t - a[0]) / Math.max(1e-6, b[0] - a[0])));
    let dyaw = ((b[3] - a[3] + Math.PI) % (2 * Math.PI)) - Math.PI;
    if (dyaw < -Math.PI) dyaw += 2 * Math.PI;
    return { t, x: a[1] + (b[1] - a[1]) * f, y: a[2] + (b[2] - a[2]) * f, yaw: a[3] + dyaw * f, agl: a[4] + (b[4] - a[4]) * f };
  }

  private computeTransform(w: number, h: number) {
    if (!this.currentCatalog) return null;
    const pts: [number, number][] = [];
    const fp = this.currentCatalog.footprint;
    if (fp?.mesh_outline?.length) pts.push(...fp.mesh_outline);
    if (fp?.core_outline?.length) pts.push(...fp.core_outline);
    for (const c of this.currentCatalog.clips) {
      for (const p of c.track || []) pts.push([p[1], p[2]]);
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
      toCanvas: (x: number, y: number): [number, number] => [ox + x * scale, oy - y * scale],
    };
  }

  private resizeMinimap() {
    if (!this.minimap) return;
    const rect = this.minimap.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = Math.round(rect.width * dpr);
    const ch = Math.round(rect.height * dpr);
    if (this.minimap.width !== cw || this.minimap.height !== ch) {
      this.minimap.width = cw;
      this.minimap.height = ch;
    }
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.mapTransform = this.computeTransform(rect.width, rect.height);
    this.drawMinimap();
  }

  private drawPoly(points: [number, number][], fill: string, stroke: string, lineWidth = 1) {
    if (!points?.length || !this.mapTransform) return;
    this.ctx.beginPath();
    points.forEach((p, idx) => {
      const [cx, cy] = this.mapTransform!.toCanvas(p[0], p[1]);
      if (idx === 0) this.ctx.moveTo(cx, cy);
      else this.ctx.lineTo(cx, cy);
    });
    this.ctx.closePath();
    if (fill) { this.ctx.fillStyle = fill; this.ctx.fill(); }
    if (stroke) { this.ctx.strokeStyle = stroke; this.ctx.lineWidth = lineWidth; this.ctx.stroke(); }
  }

  private drawMinimap() {
    if (!this.ctx || !this.minimap || !this.currentCatalog) return;
    const rect = this.minimap.getBoundingClientRect();
    const w = rect.width, h = rect.height;
    if (!w || !h) return;
    if (!this.mapTransform) this.mapTransform = this.computeTransform(w, h);
    if (!this.mapTransform) return;

    const ctx = this.ctx;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#0f1720';
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = 'rgba(130,165,200,0.07)';
    ctx.lineWidth = 1;
    for (let x = 32; x < w; x += 32) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
    for (let y = 32; y < h; y += 32) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }

    const fp = this.currentCatalog.footprint;
    if (fp?.mesh_outline?.length) this.drawPoly(fp.mesh_outline, 'rgba(92,130,168,0.16)', 'rgba(130,170,210,0.38)', 1.2);
    if (fp?.core_outline?.length) this.drawPoly(fp.core_outline, 'rgba(110,168,220,0.12)', 'rgba(145,198,245,0.42)', 1);

    for (const clip of this.currentCatalog.clips) {
      if (clip === this.activeClip || !clip.track?.length) continue;
      ctx.beginPath();
      clip.track.forEach((pt, idx) => {
        const [cx, cy] = this.mapTransform!.toCanvas(pt[1], pt[2]);
        if (idx === 0) ctx.moveTo(cx, cy);
        else ctx.lineTo(cx, cy);
      });
      ctx.strokeStyle = 'rgba(165,186,208,0.30)';
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }

    if (this.activeClip?.track?.length) {
      const color = GROUP_COLORS[this.activeClip.group] || '#7cc5ff';
      const curT = this.video?.currentTime || 0;

      ctx.beginPath();
      this.activeClip.track.forEach((pt, idx) => {
        const [cx, cy] = this.mapTransform!.toCanvas(pt[1], pt[2]);
        if (idx === 0) ctx.moveTo(cx, cy);
        else ctx.lineTo(cx, cy);
      });
      ctx.strokeStyle = 'rgba(255,255,255,0.22)';
      ctx.lineWidth = 4;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.stroke();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.4;
      ctx.stroke();

      const [sx, sy] = this.mapTransform.toCanvas(this.activeClip.track[0][1], this.activeClip.track[0][2]);
      ctx.beginPath();
      ctx.arc(sx, sy, 3.5, 0, Math.PI * 2);
      ctx.fillStyle = '#e5edf5';
      ctx.fill();

      const pose = this.interpolateTrack(this.activeClip.track, curT);
      if (pose) {
        const [px, py] = this.mapTransform.toCanvas(pose.x, pose.y);
        const coneLen = 22, halfFov = 0.42;
        ctx.save();
        ctx.translate(px, py);
        ctx.rotate(pose.yaw);
        ctx.beginPath();
        ctx.moveTo(0, 0);
        ctx.lineTo(-Math.sin(halfFov) * coneLen, -Math.cos(halfFov) * coneLen);
        ctx.lineTo(Math.sin(halfFov) * coneLen, -Math.cos(halfFov) * coneLen);
        ctx.closePath();
        ctx.fillStyle = 'rgba(124,197,255,0.24)';
        ctx.fill();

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

        this.mapTimeEl.textContent = `${formatTime(curT)} / ${formatTime(this.activeClip.duration_s)}`;
        this.mapAglEl.textContent = `AGL ${pose.agl.toFixed(1)} m`;
      }
    }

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

    const barMeters = this.mapTransform.scale * 100 <= w * 0.35 ? 100 : 50;
    const barPx = barMeters * this.mapTransform.scale;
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

  private handleMinimapClick(ev: MouseEvent) {
    if (!this.activeClip?.track?.length || !this.mapTransform || !this.video) return;
    const rect = this.minimap.getBoundingClientRect();
    const clickX = ev.clientX - rect.left;
    const clickY = ev.clientY - rect.top;
    let bestDistSq = Infinity, bestT = 0;
    const tr = this.activeClip.track;
    for (let i = 0; i < tr.length - 1; i++) {
      const [ax, ay] = this.mapTransform.toCanvas(tr[i][1], tr[i][2]);
      const [bx, by] = this.mapTransform.toCanvas(tr[i + 1][1], tr[i + 1][2]);
      const dx = bx - ax, dy = by - ay, lenSq = dx * dx + dy * dy;
      const u = lenSq > 1e-6 ? Math.max(0, Math.min(1, ((clickX - ax) * dx + (clickY - ay) * dy) / lenSq)) : 0;
      const px = ax + u * dx, py = ay + u * dy;
      const dSq = (clickX - px) ** 2 + (clickY - py) ** 2;
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        bestT = tr[i][0] + u * (tr[i + 1][0] - tr[i][0]);
      }
    }
    if (bestDistSq <= 42 * 42) {
      this.video.currentTime = Math.max(0, Math.min(this.video.duration || this.activeClip.duration_s, bestT));
      this.drawMinimap();
    }
  }

  private startLoop() {
    if (this.rafId) return;
    const tick = () => {
      if (!this.active || !this.video || this.video.paused || this.video.ended) {
        this.rafId = 0;
        return;
      }
      this.drawMinimap();
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  private stopLoop() {
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = 0;
    }
  }

  private renderClipCards() {
    if (!this.clipList || !this.currentCatalog) return;
    const grouped = new Map<string, { label: string; clips: FlightClip[] }>();
    for (const clip of this.currentCatalog.clips) {
      const g = clip.group || 'other';
      if (!grouped.has(g)) grouped.set(g, { label: clip.group_label || g, clips: [] });
      grouped.get(g)!.clips.push(clip);
    }
    const keys = [...grouped.keys()].sort((a, b) => {
      const ia = GROUP_ORDER.indexOf(a), ib = GROUP_ORDER.indexOf(b);
      return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
    });

    this.clipList.replaceChildren();
    for (const gKey of keys) {
      const group = grouped.get(gKey)!;
      const section = document.createElement('div');
      section.className = 'flight-group';
      const lbl = document.createElement('div');
      lbl.className = 'flight-group-label';
      lbl.textContent = group.label;
      section.append(lbl);

      for (const clip of group.clips) {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'flight-card';
        btn.dataset.clipId = clip.id;
        btn.setAttribute('aria-pressed', String(clip === this.activeClip));

        const head = document.createElement('div');
        head.className = 'flight-card-head';
        const dot = document.createElement('span');
        dot.className = 'flight-dot';
        dot.style.background = GROUP_COLORS[clip.group] || '#7cc5ff';
        const title = document.createElement('span');
        title.textContent = clip.title;
        head.append(dot, title);

        const badges = document.createElement('div');
        badges.className = 'flight-badges';
        const addBadge = (t: string) => {
          const sp = document.createElement('span');
          sp.className = 'flight-badge';
          sp.textContent = t;
          badges.append(sp);
        };
        if (clip.side_by_side) addBadge('Real | Synthetic');
        addBadge(`${clip.agl_min_m.toFixed(0)}–${clip.agl_max_m.toFixed(0)}m AGL`);
        addBadge(`${clip.duration_s.toFixed(0)}s`);
        addBadge(`${clip.mesh_coverage_pct.toFixed(0)}% mesh`);

        btn.append(head, badges);
        btn.addEventListener('click', () => this.selectClip(clip.id, true));
        section.append(btn);
      }
      this.clipList.append(section);
    }
  }

  private selectClip(clipId: string, notify = true) {
    if (!this.currentCatalog) return;
    const next = this.currentCatalog.clips.find((c) => c.id === clipId) || this.currentCatalog.clips[0];
    if (!next) return;
    const srcSuffix = next.bytes ? `?v=${next.bytes}` : '';
    const videoUrl = `${next.video}${srcSuffix}`;
    const posterUrl = next.poster ? `${next.poster}${srcSuffix}` : '';
    const changed = this.activeClip?.id !== next.id || this.video.getAttribute('src') !== videoUrl;
    this.activeClip = next;

    this.clipList.querySelectorAll('.flight-card').forEach((btn) => {
      btn.setAttribute('aria-pressed', String((btn as HTMLElement).dataset.clipId === next.id));
    });

    this.metaTitle.textContent = `${this.currentCatalog.site_label} · ${next.title}`;
    this.metaSub.textContent = next.subtitle || '';
    const winTag = next.source_window?.gt_video
      ? ` · Source ${next.source_window.gt_video} (${formatTime(next.source_window.start_s)}–${formatTime(next.source_window.end_s)})`
      : '';
    this.metaStats.textContent =
      `${next.width}×${next.height} @ ${next.fps} fps · ${next.duration_s.toFixed(0)}s · Mean AGL ${next.agl_mean_m.toFixed(1)}m · ${next.speed_mean_mps.toFixed(1)} m/s · Pitch ${next.pitch_mean_deg.toFixed(1)}° · Mesh ${next.mesh_coverage_pct.toFixed(1)}% · ${formatMB(next.bytes)}${winTag}`;

    if (changed) {
      this.stopLoop();
      this.video.pause();
      this.video.poster = posterUrl;
      this.video.src = videoUrl;
      this.video.load();
      this.video.playbackRate = this.playbackRate;
    }
    this.syncComparePlayer();
    this.resizeMinimap();
    if (notify && this.onClipChange) this.onClipChange(next.id);
  }

  public async activate(siteId: string, preferredClipId: string, onClipChange: (id: string) => void): Promise<string | null> {
    this.ensureDom();
    this.onClipChange = onClipChange;
    const cat = await this.fetchCatalog(siteId);
    if (!cat?.clips?.length) return null;
    this.currentCatalog = cat;
    this.active = true;
    this.container.hidden = false;
    this.compareBtn.hidden = cat.clips.length < 2;
    this.setRate(this.playbackRate);
    this.renderClipCards();
    const chosen = cat.clips.find((c) => c.id === preferredClipId)?.id || cat.clips[0].id;
    this.selectClip(chosen, false);
    requestAnimationFrame(() => this.resizeMinimap());
    return chosen;
  }

  public deactivate() {
    this.active = false;
    this.stopLoop();
    if (this.video && !this.video.paused) this.video.pause();
    if (this.videoB && !this.videoB.paused) this.videoB.pause();
    if (this.container) this.container.hidden = true;
  }
}
