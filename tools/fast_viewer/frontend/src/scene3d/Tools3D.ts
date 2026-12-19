import * as THREE from 'three';
import type { UnitSystem } from '../types';

export type MeasureTool3D = 'none' | 'dist' | 'height' | 'area' | 'profile';

export class Tools3D {
  public readonly group = new THREE.Group();
  public tool: MeasureTool3D = 'none';
  public unitSystem: UnitSystem = 'metric';
  private points: THREE.Vector3[] = [];
  private originUtm: [number, number] = [0, 0];
  private markerGeom = new THREE.SphereGeometry(0.6, 12, 12);
  private markerMat = new THREE.MeshBasicMaterial({ color: 0xffd166 });
  private lineMat = new THREE.LineBasicMaterial({ color: 0x7cc5ff, linewidth: 2 });

  public setOrigin(origin?: [number, number] | null) {
    this.originUtm = origin ?? [0, 0];
  }

  public setTool(next: MeasureTool3D) {
    this.tool = next;
    this.clear();
    for (const [id, m] of [
      ['btn-3d-dist', 'dist'],
      ['btn-3d-height', 'height'],
      ['btn-3d-area', 'area'],
      ['btn-3d-profile', 'profile'],
    ] as const) {
      document.getElementById(id)!.setAttribute('aria-pressed', String(next === m));
    }
    const readout = document.getElementById('scene3d-measure-readout')!;
    if (next === 'none') {
      readout.hidden = true;
      document.getElementById('profile-panel')!.hidden = true;
    } else {
      readout.hidden = false;
      const hints: Record<MeasureTool3D, string> = {
        none: '',
        dist: 'Click 2+ points on mesh/cloud to measure 3D distance',
        height: 'Click 1 point for Z/UTM elevation, or 2 points for ΔZ height',
        area: 'Click 3+ points to measure polygon area',
        profile: 'Click 2 points to sample an elevation profile cross-section',
      };
      readout.textContent = hints[next];
    }
  }

  public clear() {
    while (this.group.children.length > 0) {
      const ch = this.group.children[0];
      this.group.remove(ch);
      if ((ch as THREE.Line).geometry && (ch as THREE.Line).geometry !== this.markerGeom) {
        (ch as THREE.Line).geometry.dispose();
      }
    }
    this.points = [];
    document.getElementById('btn-3d-clear')!.hidden = true;
    if (this.tool === 'none') {
      document.getElementById('scene3d-measure-readout')!.hidden = true;
    }
    document.getElementById('profile-panel')!.hidden = true;
  }

  private fmtLen(m: number): string {
    return this.unitSystem === 'metric' ? `${m.toFixed(2)} m` : `${(m * 3.28084).toFixed(2)} ft`;
  }

  private fmtArea(m2: number): string {
    if (this.unitSystem === 'metric') {
      return m2 >= 10000 ? `${(m2 / 10000).toFixed(3)} ha (${m2.toFixed(0)} m²)` : `${m2.toFixed(1)} m²`;
    }
    return `${(m2 * 0.000247105).toFixed(3)} ac (${(m2 * 10.7639).toFixed(0)} ft²)`;
  }

  public addPoint(pt: THREE.Vector3, sampleZ?: (x: number, y: number) => number | null) {
    if (this.tool === 'profile' && this.points.length >= 2) this.clear();
    if (this.tool === 'height' && this.points.length >= 2) this.clear();

    this.points.push(pt.clone());
    const sphere = new THREE.Mesh(this.markerGeom, this.markerMat);
    sphere.position.copy(pt);
    this.group.add(sphere);

    document.getElementById('btn-3d-clear')!.hidden = false;
    this.rebuildVisualsAndReadout(sampleZ);
  }

  public rebuildVisualsAndReadout(sampleZ?: (x: number, y: number) => number | null) {
    // Remove old lines
    for (let i = this.group.children.length - 1; i >= 0; i--) {
      const ch = this.group.children[i];
      if (ch instanceof THREE.Line) {
        this.group.remove(ch);
        ch.geometry.dispose();
      }
    }

    const readout = document.getElementById('scene3d-measure-readout')!;
    if (!this.points.length) return;
    readout.hidden = false;

    if (this.points.length >= 2) {
      const linePts = this.tool === 'area' && this.points.length >= 3
        ? [...this.points, this.points[0]]
        : this.points;
      const g = new THREE.BufferGeometry().setFromPoints(linePts);
      this.group.add(new THREE.Line(g, this.lineMat));
    }

    if (this.tool === 'height') {
      const p0 = this.points[0];
      if (this.points.length === 1) {
        readout.textContent = `Z = ${this.fmtLen(p0.z)} MSL · UTM (${(p0.x + this.originUtm[0]).toFixed(1)}, ${(p0.y + this.originUtm[1]).toFixed(1)})`;
      } else {
        const p1 = this.points[1];
        const dz = p1.z - p0.z;
        const dh = Math.hypot(p1.x - p0.x, p1.y - p0.y);
        readout.textContent = `ΔZ = ${dz >= 0 ? '+' : ''}${this.fmtLen(dz)} · Horiz ${this.fmtLen(dh)} · Z₁=${this.fmtLen(p0.z)}, Z₂=${this.fmtLen(p1.z)}`;
      }
    } else if (this.tool === 'dist') {
      let total3D = 0, total2D = 0;
      for (let i = 1; i < this.points.length; i++) {
        total3D += this.points[i - 1].distanceTo(this.points[i]);
        total2D += Math.hypot(this.points[i].x - this.points[i - 1].x, this.points[i].y - this.points[i - 1].y);
      }
      const dz = this.points[this.points.length - 1].z - this.points[0].z;
      readout.textContent = `3D Dist: ${this.fmtLen(total3D)} · Horiz: ${this.fmtLen(total2D)} · ΔZ: ${this.fmtLen(dz)}`;
    } else if (this.tool === 'area' && this.points.length >= 3) {
      // Shoelace horizontal area + 3D fan area
      let area2D = 0;
      for (let i = 0; i < this.points.length; i++) {
        const a = this.points[i];
        const b = this.points[(i + 1) % this.points.length];
        area2D += a.x * b.y - b.x * a.y;
      }
      area2D = Math.abs(area2D) * 0.5;
      readout.textContent = `Area: ${this.fmtArea(area2D)} (${this.points.length} vertices)`;
    } else if (this.tool === 'profile' && this.points.length === 2) {
      const a = this.points[0], b = this.points[1];
      const dist = Math.hypot(b.x - a.x, b.y - a.y);
      const samples: { d: number; z: number }[] = [];
      const N = 64;
      for (let i = 0; i <= N; i++) {
        const t = i / N;
        const x = a.x + (b.x - a.x) * t;
        const y = a.y + (b.y - a.y) * t;
        const z = sampleZ?.(x, y) ?? (a.z + (b.z - a.z) * t);
        samples.push({ d: dist * t, z });
      }
      this.drawProfile(samples, dist);
      readout.textContent = `Profile transect: ${this.fmtLen(dist)} · ΔZ = ${this.fmtLen(b.z - a.z)}`;
    }
  }

  private drawProfile(samples: { d: number; z: number }[], totalDist: number) {
    const panel = document.getElementById('profile-panel')!;
    const canvas = document.getElementById('profile-canvas') as HTMLCanvasElement;
    const title = document.getElementById('profile-title')!;
    panel.hidden = false;

    const ctx = canvas.getContext('2d')!;
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#0e161f';
    ctx.fillRect(0, 0, w, h);

    let minZ = Infinity, maxZ = -Infinity;
    for (const s of samples) {
      if (s.z < minZ) minZ = s.z;
      if (s.z > maxZ) maxZ = s.z;
    }
    const zSpan = Math.max(2, maxZ - minZ);
    title.textContent = `Elevation Profile · Length ${this.fmtLen(totalDist)} · Z ${this.fmtLen(minZ)}–${this.fmtLen(maxZ)}`;

    const padL = 48, padR = 14, padT = 14, padB = 24;
    const pw = w - padL - padR, ph = h - padT - padB;

    ctx.strokeStyle = 'rgba(140,175,210,0.18)';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = padT + (ph * i) / 4;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
      const zv = maxZ - (zSpan * i) / 4;
      ctx.fillStyle = '#92adc8';
      ctx.font = '10px system-ui, sans-serif';
      ctx.textAlign = 'right';
      ctx.fillText(`${zv.toFixed(1)}m`, padL - 6, y + 3);
    }

    ctx.beginPath();
    samples.forEach((s, idx) => {
      const x = padL + (s.d / Math.max(1e-3, totalDist)) * pw;
      const y = padT + ((maxZ - s.z) / zSpan) * ph;
      if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = '#7cc5ff';
    ctx.lineWidth = 2.2;
    ctx.stroke();

    ctx.lineTo(padL + pw, padT + ph);
    ctx.lineTo(padL, padT + ph);
    ctx.closePath();
    ctx.fillStyle = 'rgba(124,197,255,0.18)';
    ctx.fill();

    ctx.fillStyle = '#92adc8';
    ctx.textAlign = 'center';
    ctx.fillText('0 m', padL, h - 6);
    ctx.fillText(`${(totalDist * 0.5).toFixed(0)} m`, padL + pw * 0.5, h - 6);
    ctx.fillText(`${totalDist.toFixed(0)} m`, padL + pw, h - 6);
  }

  public dispose() {
    this.clear();
    this.markerGeom.dispose();
    this.markerMat.dispose();
    this.lineMat.dispose();
  }
}
