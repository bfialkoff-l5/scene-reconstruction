import * as THREE from 'three';

export interface CameraShot {
  filename: string;
  focal: number;
  width: number;
  height: number;
  pos: [number, number, number];
  rot: [number, number, number];
}

export class CameraFrustums {
  public readonly group = new THREE.Group();
  private pickables: THREE.Mesh[] = [];
  private baseGeom: THREE.BufferGeometry;
  private defaultMat: THREE.MeshBasicMaterial;
  private hoverMat: THREE.MeshBasicMaterial;
  private hovered: THREE.Mesh | null = null;
  private siteId = '';
  private variantKey = '';
  private scale = 1.0;

  constructor() {
    this.group.visible = false;
    // Simple crisp camera pyramid pointing along +Z (OpenSfM camera frame)
    const w = 1.1, h = 0.65, d = 1.6;
    const verts = new Float32Array([
      0, 0, 0,  -w, -h, d,   w, -h, d,
      0, 0, 0,   w, -h, d,   w,  h, d,
      0, 0, 0,   w,  h, d,  -w,  h, d,
      0, 0, 0,  -w,  h, d,  -w, -h, d,
      -w, -h, d,  w, -h, d,  w,  h, d,
      -w, -h, d,  w,  h, d, -w,  h, d,
    ]);
    this.baseGeom = new THREE.BufferGeometry();
    this.baseGeom.setAttribute('position', new THREE.BufferAttribute(verts, 3));
    this.baseGeom.computeVertexNormals();
    this.defaultMat = new THREE.MeshBasicMaterial({
      color: 0x58b8ff,
      wireframe: true,
      transparent: true,
      opacity: 0.65,
    });
    this.hoverMat = new THREE.MeshBasicMaterial({
      color: 0xffd166,
      wireframe: false,
      transparent: true,
      opacity: 0.85,
      side: THREE.DoubleSide,
    });
  }

  public async load(shotsUrl: string, siteId: string, variantKey: string): Promise<number> {
    this.clear();
    this.siteId = siteId;
    this.variantKey = variantKey;
    const resp = await fetch(shotsUrl);
    if (!resp.ok) return 0;
    const data: { cameras: CameraShot[] } = await resp.json();

    for (const cam of data.cameras) {
      const m = new THREE.Mesh(this.baseGeom, this.defaultMat);
      // Match WebODM ModelView.jsx OpenSfM Rodrigues rotation convention
      const axis = new THREE.Vector3(-cam.rot[0], -cam.rot[1], -cam.rot[2]);
      const angle = axis.length();
      if (angle > 1e-6) {
        axis.divideScalar(angle);
        const q = new THREE.Quaternion().setFromAxisAngle(axis, angle);
        m.quaternion.copy(q);
      }
      m.position.set(cam.pos[0], cam.pos[1], cam.pos[2]);
      m.scale.setScalar(this.scale);
      (m.userData as any).shot = cam;
      this.group.add(m);
      this.pickables.push(m);
    }
    return data.cameras.length;
  }

  public setVisible(v: boolean) {
    this.group.visible = v;
  }

  public setScale(s: number) {
    this.scale = s;
    for (const m of this.pickables) m.scale.setScalar(s);
  }

  public raycastHover(raycaster: THREE.Raycaster): CameraShot | null {
    if (!this.group.visible || !this.pickables.length) return null;
    const hits = raycaster.intersectObjects(this.pickables, false);
    const next = hits.length > 0 ? (hits[0].object as THREE.Mesh) : null;
    if (this.hovered && this.hovered !== next) {
      this.hovered.material = this.defaultMat;
    }
    this.hovered = next;
    if (next) {
      next.material = this.hoverMat;
      return (next.userData as any).shot as CameraShot;
    }
    return null;
  }

  public openPopup(shot: CameraShot) {
    const popup = document.getElementById('camera-popup')!;
    const title = document.getElementById('camera-popup-title')!;
    const img = document.getElementById('camera-popup-img') as HTMLImageElement;
    const meta = document.getElementById('camera-popup-meta')!;

    title.textContent = shot.filename;
    img.src = `/api/camera-image/${encodeURIComponent(this.siteId)}/${encodeURIComponent(this.variantKey)}/${encodeURIComponent(shot.filename)}`;
    meta.textContent = `${shot.width}×${shot.height} · focal=${shot.focal.toFixed(4)} · Local (${shot.pos[0].toFixed(1)}, ${shot.pos[1].toFixed(1)}, Z=${shot.pos[2].toFixed(1)} m)`;
    popup.hidden = false;
  }

  public clear() {
    for (const m of this.pickables) this.group.remove(m);
    this.pickables = [];
    this.hovered = null;
  }

  public dispose() {
    this.clear();
    this.baseGeom.dispose();
    this.defaultMat.dispose();
    this.hoverMat.dispose();
  }
}
