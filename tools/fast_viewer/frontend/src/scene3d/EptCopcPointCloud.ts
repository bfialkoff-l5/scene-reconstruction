import * as THREE from 'three';

interface EptNode {
  key: string;
  d: number;
  x: number;
  y: number;
  z: number;
  pointCount: number; // -1 means sub-hierarchy JSON/page needs loading
  box: THREE.Box3;
  center: THREE.Vector3;
  radius: number;
  loaded: boolean;
  loading: boolean;
  pointsObj?: THREE.Points;
  children?: EptNode[];
  hierarchyLoaded?: boolean;
  copcOffset?: number;
  copcSize?: number;
}

export type PointColorMode = 'rgb' | 'elevation' | 'classification';
export type PointShape = 'circle' | 'square';

const VERT_SHADER = /* glsl */ `
  attribute vec3 color;
  attribute float aClass;
  uniform float uSize;
  uniform float uColorMode;
  uniform float uMinZ;
  uniform float uMaxZ;
  uniform float uClipEnabled;
  uniform vec3 uClipMin;
  uniform vec3 uClipMax;
  varying vec3 vColor;
  varying float vDiscard;

  vec3 turbo(float t) {
    t = clamp(t, 0.0, 1.0);
    const vec4 r4 = vec4(0.1357, 4.6153, -42.6603, 132.1310);
    const vec4 g4 = vec4(0.0914, 2.1941, 4.8429, -14.1850);
    const vec4 b4 = vec4(0.1066, 12.6419, -60.5820, 110.3627);
    const vec2 r2 = vec2(-152.9423, 59.2863);
    const vec2 g2 = vec2(4.2772, 2.8295);
    const vec2 b2 = vec2(-89.9031, 27.3482);
    vec4 v4 = vec4(1.0, t, t*t, t*t*t);
    vec2 v2 = v4.zw * v4.z;
    return clamp(vec3(dot(v4, r4) + dot(v2, r2), dot(v4, g4) + dot(v2, g2), dot(v4, b4) + dot(v2, b2)), 0.0, 1.0);
  }

  vec3 classColor(float c) {
    int ci = int(c + 0.5);
    if (ci == 2) return vec3(0.68, 0.52, 0.34); // ground
    if (ci == 3 || ci == 4 || ci == 5) return vec3(0.24, 0.72, 0.34); // vegetation
    if (ci == 6) return vec3(0.88, 0.32, 0.25); // building
    if (ci == 9) return vec3(0.20, 0.55, 0.92); // water
    return vec3(0.75, 0.80, 0.86);
  }

  void main() {
    vDiscard = 0.0;
    if (uClipEnabled > 0.5) {
      if (position.x < uClipMin.x || position.x > uClipMax.x ||
          position.y < uClipMin.y || position.y > uClipMax.y ||
          position.z < uClipMin.z || position.z > uClipMax.z) {
        vDiscard = 1.0;
      }
    }
    if (uColorMode < 0.5) {
      vColor = color;
    } else if (uColorMode < 1.5) {
      float t = (position.z - uMinZ) / max(1.0, uMaxZ - uMinZ);
      vColor = turbo(t);
    } else {
      vColor = classColor(aClass);
    }
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    gl_PointSize = uSize;
    gl_Position = projectionMatrix * mvPos;
  }
`;

const FRAG_SHADER = /* glsl */ `
  uniform float uCircle;
  varying vec3 vColor;
  varying float vDiscard;
  void main() {
    if (vDiscard > 0.5) discard;
    if (uCircle > 0.5) {
      vec2 d = gl_PointCoord - vec2(0.5);
      if (dot(d, d) > 0.25) discard;
    }
    gl_FragColor = vec4(vColor, 1.0);
  }
`;

export class EptCopcPointCloud {
  public readonly group = new THREE.Group();
  public boundsLocal = new THREE.Box3();
  public totalDatasetPoints = 0;
  public visiblePoints = 0;
  public loadedNodesCount = 0;

  private eptBaseUrl = '';
  private copcUrl = '';
  private copcMeta: {
    pdrf: number;
    recordLen: number;
    scale: [number, number, number];
    offset: [number, number, number];
  } | null = null;
  private origin: [number, number] = [0, 0];
  private rootBounds: number[] = [0, 0, 0, 1, 1, 1];
  private nodes = new Map<string, EptNode>();
  private rootNode: EptNode | null = null;
  private material: THREE.ShaderMaterial;
  private workers: Worker[] = [];
  private workerCursor = 0;
  private nextReqId = 1;
  private pending = new Map<number, { resolve: (v: any) => void; reject: (e: any) => void }>();
  private inFlight = 0;
  private maxInFlight = 6;
  private disposed = false;
  private pointBudget = 3_000_000;
  private frustum = new THREE.Frustum();
  private projScreenMat = new THREE.Matrix4();

  constructor() {
    this.material = new THREE.ShaderMaterial({
      vertexShader: VERT_SHADER,
      fragmentShader: FRAG_SHADER,
      uniforms: {
        uSize: { value: 2.0 },
        uColorMode: { value: 0.0 },
        uMinZ: { value: 0.0 },
        uMaxZ: { value: 200.0 },
        uCircle: { value: 1.0 },
        uClipEnabled: { value: 0.0 },
        uClipMin: { value: new THREE.Vector3(-1e9, -1e9, -1e9) },
        uClipMax: { value: new THREE.Vector3(1e9, 1e9, 1e9) },
      },
    });
    this.initWorkers();
  }

  private initWorkers() {
    for (let i = 0; i < 2; i++) {
      const w = new Worker(new URL('./lazWorker.ts', import.meta.url), { type: 'module' });
      w.onmessage = (ev) => {
        const { id, error } = ev.data;
        const cb = this.pending.get(id);
        if (!cb) return;
        this.pending.delete(id);
        if (error) cb.reject(new Error(error));
        else cb.resolve(ev.data);
      };
      this.workers.push(w);
    }
  }

  private decodeLaz(url: string, stride = 1, copc?: any): Promise<any> {
    return new Promise((resolve, reject) => {
      const id = this.nextReqId++;
      this.pending.set(id, { resolve, reject });
      const w = this.workers[this.workerCursor++ % this.workers.length];
      w.postMessage({ id, url, origin: this.origin, stride, copc });
    });
  }

  public async loadCopc(copcUrl: string, originUtm?: [number, number] | null): Promise<void> {
    this.clear();
    this.copcUrl = copcUrl;
    const hdrResp = await fetch(copcUrl, { headers: { Range: 'bytes=0-1023' } });
    if (!hdrResp.ok) throw new Error(`Failed to fetch COPC header: HTTP ${hdrResp.status}`);
    const hdrBuf = await hdrResp.arrayBuffer();
    const dv = new DataView(hdrBuf);
    const headerSize = dv.getUint16(94, true);
    const pdrf = dv.getUint8(104) & 0x3f;
    const recordLen = dv.getUint16(105, true);
    const scale: [number, number, number] = [
      dv.getFloat64(131, true),
      dv.getFloat64(139, true),
      dv.getFloat64(147, true),
    ];
    const offset: [number, number, number] = [
      dv.getFloat64(155, true),
      dv.getFloat64(163, true),
      dv.getFloat64(171, true),
    ];
    const maxX = dv.getFloat64(179, true);
    const minX = dv.getFloat64(187, true);
    const maxY = dv.getFloat64(195, true);
    const minY = dv.getFloat64(203, true);
    const maxZ = dv.getFloat64(211, true);
    const minZ = dv.getFloat64(219, true);
    this.totalDatasetPoints = Number(dv.getBigUint64(247, true));
    this.copcMeta = { pdrf, recordLen, scale, offset };

    // First VLR immediately follows LAS 1.4 header (375 bytes) and is the 160-byte COPC info VLR
    const vlrDataOff = headerSize + 54;
    const cx = dv.getFloat64(vlrDataOff + 0, true);
    const cy = dv.getFloat64(vlrDataOff + 8, true);
    const cz = dv.getFloat64(vlrDataOff + 16, true);
    const half = dv.getFloat64(vlrDataOff + 24, true);
    const rootHierOff = Number(dv.getBigUint64(vlrDataOff + 40, true));
    const rootHierSize = Number(dv.getBigUint64(vlrDataOff + 48, true));

    this.rootBounds = [cx - half, cy - half, cz - half, cx + half, cy + half, cz + half];
    this.origin = originUtm ?? [(minX + maxX) * 0.5, (minY + maxY) * 0.5];
    this.boundsLocal.set(
      new THREE.Vector3(minX - this.origin[0], minY - this.origin[1], minZ),
      new THREE.Vector3(maxX - this.origin[0], maxY - this.origin[1], maxZ),
    );
    this.material.uniforms.uMinZ.value = minZ;
    this.material.uniforms.uMaxZ.value = maxZ;

    await this.loadCopcHierarchyPage(rootHierOff, rootHierSize);
    this.rootNode = this.nodes.get('0-0-0-0') || null;
  }

  private async loadCopcHierarchyPage(byteOffset: number, byteSize: number): Promise<void> {
    if (!this.copcUrl || byteSize <= 0) return;
    const resp = await fetch(this.copcUrl, {
      headers: { Range: `bytes=${byteOffset}-${byteOffset + byteSize - 1}` },
    });
    if (!resp.ok) return;
    const buf = await resp.arrayBuffer();
    const dv = new DataView(buf);
    for (let off = 0; off + 32 <= buf.byteLength; off += 32) {
      const d = dv.getInt32(off + 0, true);
      const x = dv.getInt32(off + 4, true);
      const y = dv.getInt32(off + 8, true);
      const z = dv.getInt32(off + 12, true);
      const chunkOff = Number(dv.getBigUint64(off + 16, true));
      const chunkSize = dv.getInt32(off + 24, true);
      const count = dv.getInt32(off + 28, true);
      const key = `${d}-${x}-${y}-${z}`;
      let node = this.nodes.get(key);
      if (!node) {
        const box = this.nodeBoundsLocal(d, x, y, z);
        const sphere = new THREE.Sphere();
        box.getBoundingSphere(sphere);
        node = {
          key, d, x, y, z,
          pointCount: count,
          box,
          center: sphere.center,
          radius: sphere.radius,
          loaded: false,
          loading: false,
          copcOffset: chunkOff,
          copcSize: chunkSize,
        };
        this.nodes.set(key, node);
      } else {
        node.pointCount = count;
        node.copcOffset = chunkOff;
        node.copcSize = chunkSize;
        if (count >= 0) node.hierarchyLoaded = true;
      }
    }
    for (const node of this.nodes.values()) {
      if (node.d === 0) continue;
      const pKey = `${node.d - 1}-${node.x >> 1}-${node.y >> 1}-${node.z >> 1}`;
      const parent = this.nodes.get(pKey);
      if (parent) {
        if (!parent.children) parent.children = [];
        if (!parent.children.includes(node)) parent.children.push(node);
      }
    }
  }

  public async loadEpt(eptUrl: string, originUtm?: [number, number] | null): Promise<void> {
    this.clear();
    const resp = await fetch(eptUrl);
    if (!resp.ok) throw new Error(`Failed to fetch EPT metadata: HTTP ${resp.status}`);
    const ept = await resp.json();
    this.eptBaseUrl = eptUrl.slice(0, eptUrl.lastIndexOf('/') + 1);
    this.totalDatasetPoints = Number(ept.points || 0);
    this.rootBounds = ept.bounds;
    const bc: number[] = ept.boundsConforming || ept.bounds;

    this.origin = originUtm ?? [(bc[0] + bc[3]) * 0.5, (bc[1] + bc[4]) * 0.5];
    this.boundsLocal.set(
      new THREE.Vector3(bc[0] - this.origin[0], bc[1] - this.origin[1], bc[2]),
      new THREE.Vector3(bc[3] - this.origin[0], bc[4] - this.origin[1], bc[5]),
    );
    this.material.uniforms.uMinZ.value = bc[2];
    this.material.uniforms.uMaxZ.value = bc[5];

    await this.loadHierarchy('0-0-0-0');
    this.rootNode = this.nodes.get('0-0-0-0') || null;
  }

  private nodeBoundsLocal(d: number, x: number, y: number, z: number): THREE.Box3 {
    const rb = this.rootBounds;
    const step = (rb[3] - rb[0]) / Math.pow(2, d);
    const minX = rb[0] + x * step - this.origin[0];
    const minY = rb[1] + y * step - this.origin[1];
    const minZ = rb[2] + z * step;
    return new THREE.Box3(
      new THREE.Vector3(minX, minY, minZ),
      new THREE.Vector3(minX + step, minY + step, minZ + step),
    );
  }

  private async loadHierarchy(rootKey: string): Promise<void> {
    const resp = await fetch(`${this.eptBaseUrl}ept-hierarchy/${rootKey}.json`);
    if (!resp.ok) return;
    const hier: Record<string, number> = await resp.json();
    for (const [key, count] of Object.entries(hier)) {
      const [d, x, y, z] = key.split('-').map(Number);
      let node = this.nodes.get(key);
      if (!node) {
        const box = this.nodeBoundsLocal(d, x, y, z);
        const sphere = new THREE.Sphere();
        box.getBoundingSphere(sphere);
        node = {
          key, d, x, y, z,
          pointCount: count,
          box,
          center: sphere.center,
          radius: sphere.radius,
          loaded: false,
          loading: false,
        };
        this.nodes.set(key, node);
      } else if (count >= 0) {
        node.pointCount = count;
        node.hierarchyLoaded = true;
      }
    }
    // Link parent -> children
    for (const node of this.nodes.values()) {
      if (node.d === 0) continue;
      const pKey = `${node.d - 1}-${node.x >> 1}-${node.y >> 1}-${node.z >> 1}`;
      const parent = this.nodes.get(pKey);
      if (parent) {
        if (!parent.children) parent.children = [];
        if (!parent.children.includes(node)) parent.children.push(node);
      }
    }
  }

  public setPointBudget(budget: number) { this.pointBudget = budget; }
  public setPointSize(sz: number) { this.material.uniforms.uSize.value = sz; }
  public setColorMode(mode: PointColorMode) {
    this.material.uniforms.uColorMode.value = mode === 'rgb' ? 0 : mode === 'elevation' ? 1 : 2;
  }
  public setPointShape(shape: PointShape) {
    this.material.uniforms.uCircle.value = shape === 'circle' ? 1.0 : 0.0;
  }
  public setClipBox(enabled: boolean, min: THREE.Vector3, max: THREE.Vector3) {
    this.material.uniforms.uClipEnabled.value = enabled ? 1.0 : 0.0;
    this.material.uniforms.uClipMin.value.copy(min);
    this.material.uniforms.uClipMax.value.copy(max);
  }

  public update(camera: THREE.PerspectiveCamera, viewportHeight: number) {
    if (!this.rootNode || !this.group.visible || this.disposed) return;

    this.projScreenMat.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    this.frustum.setFromProjectionMatrix(this.projScreenMat);

    // Hide all loaded nodes first, then selectively reveal highest-priority nodes within pointBudget
    for (const n of this.nodes.values()) {
      if (n.pointsObj) n.pointsObj.visible = false;
    }

    const fovFactor = viewportHeight / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5)));
    const queue: { node: EptNode; weight: number }[] = [{ node: this.rootNode, weight: 1e9 }];
    const toLoad: EptNode[] = [];
    let budgetUsed = 0;

    while (queue.length > 0) {
      // Pop highest weight
      let bestIdx = 0;
      for (let i = 1; i < queue.length; i++) {
        if (queue[i].weight > queue[bestIdx].weight) bestIdx = i;
      }
      const { node } = queue.splice(bestIdx, 1)[0];

      if (!this.frustum.intersectsBox(node.box)) continue;

      if (node.pointCount === -1 && !node.hierarchyLoaded && !node.loading) {
        node.loading = true;
        const p = this.copcUrl && node.copcOffset && node.copcSize
          ? this.loadCopcHierarchyPage(node.copcOffset, node.copcSize)
          : this.loadHierarchy(node.key);
        p.finally(() => {
          node.loading = false;
          node.hierarchyLoaded = true;
        });
        continue;
      }

      const pts = Math.max(0, node.pointCount);
      if (budgetUsed + pts > this.pointBudget && node.d > 0) continue;

      if (node.loaded && node.pointsObj) {
        node.pointsObj.visible = true;
        budgetUsed += node.pointsObj.geometry.attributes.position.count;
      } else if (!node.loading && pts > 0) {
        toLoad.push(node);
        budgetUsed += pts;
      }

      if (node.children) {
        for (const ch of node.children) {
          const dist = Math.max(1.0, camera.position.distanceTo(ch.center) - ch.radius);
          const screenRadius = (ch.radius / dist) * fovFactor;
          if (screenRadius > 28) {
            queue.push({ node: ch, weight: screenRadius });
          }
        }
      }
    }

    this.visiblePoints = budgetUsed;

    for (const node of toLoad) {
      if (this.inFlight >= this.maxInFlight) break;
      this.fetchNode(node);
    }
  }

  private fetchNode(node: EptNode) {
    node.loading = true;
    this.inFlight++;
    const isCopc = Boolean(this.copcUrl && this.copcMeta && node.copcOffset && node.copcSize);
    const url = isCopc ? this.copcUrl : `${this.eptBaseUrl}ept-data/${node.key}.laz`;
    const copcArg = isCopc
      ? {
          byteOffset: node.copcOffset!,
          byteSize: node.copcSize!,
          pointCount: node.pointCount,
          ...this.copcMeta!,
        }
      : undefined;
    this.decodeLaz(url, 1, copcArg)
      .then((res) => {
        if (this.disposed) return;
        const geom = new THREE.BufferGeometry();
        geom.setAttribute('position', new THREE.BufferAttribute(res.positions, 3));
        geom.setAttribute('color', new THREE.BufferAttribute(res.colors, 3, true));
        geom.setAttribute('aClass', new THREE.BufferAttribute(new Float32Array(res.classes), 1));
        geom.boundingBox = node.box.clone();
        geom.boundingSphere = new THREE.Sphere(node.center.clone(), node.radius);
        const pts = new THREE.Points(geom, this.material);
        pts.frustumCulled = false;
        node.pointsObj = pts;
        node.loaded = true;
        this.loadedNodesCount++;
        this.group.add(pts);
      })
      .catch(() => {
        // Ignore transient aborted or missing nodes
      })
      .finally(() => {
        node.loading = false;
        this.inFlight--;
      });
  }

  public clear() {
    for (const n of this.nodes.values()) {
      if (n.pointsObj) {
        this.group.remove(n.pointsObj);
        n.pointsObj.geometry.dispose();
      }
    }
    this.nodes.clear();
    this.rootNode = null;
    this.copcUrl = '';
    this.copcMeta = null;
    this.visiblePoints = 0;
    this.loadedNodesCount = 0;
  }

  public dispose() {
    this.disposed = true;
    this.clear();
    this.material.dispose();
    for (const w of this.workers) w.terminate();
    this.workers = [];
  }
}
