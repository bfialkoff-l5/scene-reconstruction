import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { KTX2Loader } from 'three/examples/jsm/loaders/KTX2Loader.js';
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader.js';
import { MTLLoader } from 'three/examples/jsm/loaders/MTLLoader.js';
import { TilesRenderer } from '3d-tiles-renderer';
import { EptCopcPointCloud, PointColorMode, PointShape } from './EptCopcPointCloud';
import { CameraFrustums } from './CameraFrustums';
import { Tools3D } from './Tools3D';
import type { SiteEntry, UnitSystem, VariantEntry } from '../types';

const EDL_VERT = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

const EDL_FRAG = /* glsl */ `
  uniform sampler2D tColor;
  uniform sampler2D tDepth;
  uniform vec2 uResolution;
  uniform float uNear;
  uniform float uFar;
  uniform float uEdlStrength;
  varying vec2 vUv;

  float linearDepth(float z) {
    float z_n = 2.0 * z - 1.0;
    return 2.0 * uNear * uFar / (uFar + uNear - z_n * (uFar - uNear));
  }

  void main() {
    vec4 col = texture2D(tColor, vUv);
    float d0 = texture2D(tDepth, vUv).r;
    if (d0 >= 0.99999 || uEdlStrength <= 0.0) {
      gl_FragColor = col;
      return;
    }
    float ld0 = log2(max(0.001, linearDepth(d0)));
    vec2 px = vec2(1.5) / uResolution;
    float resp = 0.0;
    vec2 offs[4];
    offs[0] = vec2(px.x, 0.0);
    offs[1] = vec2(-px.x, 0.0);
    offs[2] = vec2(0.0, px.y);
    offs[3] = vec2(0.0, -px.y);
    for (int i = 0; i < 4; i++) {
      float di = texture2D(tDepth, vUv + offs[i]).r;
      if (di < 0.99999) {
        float ldi = log2(max(0.001, linearDepth(di)));
        resp += max(0.0, ld0 - ldi);
      }
    }
    float shade = exp(-resp * 60.0 * uEdlStrength);
    gl_FragColor = vec4(col.rgb * shade, col.a);
  }
`;

export class Scene3DViewer {
  private host!: HTMLElement;
  private renderer!: THREE.WebGLRenderer;
  private scene!: THREE.Scene;
  private camera!: THREE.PerspectiveCamera;
  private controls!: OrbitControls;

  private ktx2Loader!: KTX2Loader;
  private dracoLoader!: DRACOLoader;
  private gltfLoader!: GLTFLoader;

  private meshGroup = new THREE.Group();
  private tilesRenderer: TilesRenderer | null = null;
  private legacyObjRoot: THREE.Object3D | null = null;
  private pointCloud = new EptCopcPointCloud();
  private cameras = new CameraFrustums();
  private tools = new Tools3D();

  // EDL render target + fullscreen quad
  private edlTarget: THREE.WebGLRenderTarget | null = null;
  private edlScene = new THREE.Scene();
  private edlCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  private edlMat: THREE.ShaderMaterial;
  private edlEnabled = true;

  // Clipping planes for 3D mesh (6 planes synced with point cloud clip box)
  private clipPlanes: THREE.Plane[] = [
    new THREE.Plane(new THREE.Vector3(1, 0, 0), 1e9),
    new THREE.Plane(new THREE.Vector3(-1, 0, 0), 1e9),
    new THREE.Plane(new THREE.Vector3(0, 1, 0), 1e9),
    new THREE.Plane(new THREE.Vector3(0, -1, 0), 1e9),
    new THREE.Plane(new THREE.Vector3(0, 0, 1), 1e9),
    new THREE.Plane(new THREE.Vector3(0, 0, -1), 1e9),
  ];
  private clipEnabled = false;

  private mode: 'mesh' | 'pointcloud' = 'mesh';
  private navMode: 'orbit' | 'flight' = 'orbit';
  private keysDown = new Set<string>();
  private sceneBounds = new THREE.Box3(new THREE.Vector3(-300, -300, 0), new THREE.Vector3(300, 300, 150));
  private activeKey = '';
  private activeSiteId = '';
  private activeVariant: VariantEntry | null = null;
  private savedPoses = new Map<string, { pos: THREE.Vector3; target: THREE.Vector3 }>();
  private active = false;
  private rafId = 0;
  private lastTime = 0;
  private fpsFrames = 0;
  private fpsAccum = 0;
  private fps = 0;
  private wireframe = false;
  private raycaster = new THREE.Raycaster();
  private pointerDownPos = { x: 0, y: 0 };
  private nativeTexOverride: { tex: THREE.Texture; materials: Map<THREE.Material, THREE.Texture | null> } | null = null;
  private ktxCache = new Map<string, Promise<THREE.CompressedTexture>>();
  private ktxTextures: THREE.CompressedTexture[] = [];
  private ktxEpoch = 0;
  private showToken = 0;
  private initialized = false;

  constructor() {
    this.edlMat = new THREE.ShaderMaterial({
      vertexShader: EDL_VERT,
      fragmentShader: EDL_FRAG,
      uniforms: {
        tColor: { value: null },
        tDepth: { value: null },
        uResolution: { value: new THREE.Vector2(1280, 720) },
        uNear: { value: 0.5 },
        uFar: { value: 15000 },
        uEdlStrength: { value: 0.85 },
      },
      depthTest: false,
      depthWrite: false,
    });
    const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.edlMat);
    this.edlScene.add(quad);
  }

  private ensureInit() {
    if (this.initialized) return;
    this.initialized = true;
    this.host = document.getElementById('scene3d-canvas-host')!;

    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setClearColor(0x111821, 1);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.localClippingEnabled = false;
    this.host.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.add(new THREE.AmbientLight(0xffffff, 1.0));
    this.scene.add(this.meshGroup);
    this.scene.add(this.pointCloud.group);
    this.scene.add(this.cameras.group);
    this.scene.add(this.tools.group);

    // Photogrammetry Z-up camera convention (exact match to local UTM E, N, Z_msl)
    this.camera = new THREE.PerspectiveCamera(50, 16 / 9, 0.5, 15000);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(0, -450, 350);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.screenSpacePanning = false;
    this.controls.maxPolarAngle = Math.PI * 0.96;

    // Shared decoders (100% local, zero CDN requests) + deduplicated KTX2 GPU texture cache.
    // Keep THREE.Cache disabled: KTX2Loader transfers FileLoader ArrayBuffers to its BasisU
    // worker via postMessage(..., [buffer]), which detaches cached ArrayBuffers and breaks any
    // revisit to a site. Browser HTTP Cache-Control (immutable) handles disk/memory caching safely.
    THREE.Cache.enabled = false;
    this.dracoLoader = new DRACOLoader();
    this.dracoLoader.setDecoderPath('/decoders/draco/');
    this.createGltfLoaders();

    this.bindUi();
    this.resize();
    window.addEventListener('resize', () => this.resize());
  }

  private createGltfLoaders() {
    this.ktx2Loader = new KTX2Loader();
    this.ktx2Loader.setTranscoderPath('/decoders/basis/');
    this.ktx2Loader.setWorkerLimit(Math.min(4, navigator.hardwareConcurrency || 4));
    this.ktx2Loader.detectSupport(this.renderer);
    const rawKtxLoad = this.ktx2Loader.load.bind(this.ktx2Loader);
    (this.ktx2Loader as any).load = (
      url: string,
      onLoad?: (tex: THREE.CompressedTexture) => void,
      onProgress?: (ev: ProgressEvent) => void,
      onError?: (err: unknown) => void,
    ) => {
      const epoch = this.ktxEpoch;
      let prom = this.ktxCache.get(url);
      if (!prom) {
        prom = new Promise<THREE.CompressedTexture>((res, rej) => {
          rawKtxLoad(
            url,
            (tex) => {
              if (epoch !== this.ktxEpoch) {
                tex.dispose();
                return;
              }
              tex.colorSpace = THREE.SRGBColorSpace;
              const origDispose = tex.dispose.bind(tex);
              (tex as any).__realDispose = origDispose;
              tex.dispose = () => {};
              this.ktxTextures.push(tex);
              res(tex);
            },
            onProgress,
            (err) => {
              if (epoch !== this.ktxEpoch) return;
              this.ktxCache.delete(url);
              rej(err);
            },
          );
        });
        this.ktxCache.set(url, prom);
      }
      prom
        .then((tex) => {
          if (epoch === this.ktxEpoch) onLoad?.(tex);
        })
        .catch((err) => {
          if (epoch === this.ktxEpoch) onError?.(err);
        });
      return new THREE.CompressedTexture([], 0, 0);
    };

    this.gltfLoader = new GLTFLoader();
    this.gltfLoader.setKTX2Loader(this.ktx2Loader);
    this.gltfLoader.setDRACOLoader(this.dracoLoader);
    this.gltfLoader.setMeshoptDecoder(MeshoptDecoder);
  }

  private bindUi() {
    const $ = (id: string) => document.getElementById(id)!;

    $('btn-3d-reset').addEventListener('click', () => this.resetCamera());
    $('btn-3d-nav').addEventListener('click', () => {
      this.navMode = this.navMode === 'orbit' ? 'flight' : 'orbit';
      $('btn-3d-nav').textContent = this.navMode === 'orbit' ? 'Orbit' : 'Flight (WASD)';
      $('btn-3d-nav').setAttribute('aria-pressed', String(this.navMode === 'flight'));
    });

    $('btn-3d-panel').addEventListener('click', () => {
      const p = $('scene3d-panel');
      const open = p.hidden;
      p.hidden = !open;
      $('btn-3d-panel').setAttribute('aria-pressed', String(open));
    });
    $('scene3d-panel-close').addEventListener('click', () => {
      $('scene3d-panel').hidden = true;
      $('btn-3d-panel').setAttribute('aria-pressed', 'false');
    });

    $('btn-3d-cameras').addEventListener('click', () => {
      const cb = $('cam-visible') as HTMLInputElement;
      cb.checked = !cb.checked;
      this.cameras.setVisible(cb.checked);
      $('btn-3d-cameras').setAttribute('aria-pressed', String(cb.checked));
    });
    ($('cam-visible') as HTMLInputElement).addEventListener('change', (e) => {
      const v = (e.target as HTMLInputElement).checked;
      this.cameras.setVisible(v);
      $('btn-3d-cameras').setAttribute('aria-pressed', String(v));
    });
    ($('cam-scale') as HTMLInputElement).addEventListener('input', (e) => {
      const v = Number((e.target as HTMLInputElement).value);
      $('cam-scale-val').textContent = `${v.toFixed(1)}×`;
      this.cameras.setScale(v);
    });

    $('camera-popup-close').addEventListener('click', () => { $('camera-popup').hidden = true; });
    $('profile-close').addEventListener('click', () => { $('profile-panel').hidden = true; });

    // Point cloud controls
    ($('pc-budget') as HTMLInputElement).addEventListener('input', (e) => {
      const v = Number((e.target as HTMLInputElement).value);
      $('pc-budget-val').textContent = `${(v / 1e6).toFixed(2)}M`;
      this.pointCloud.setPointBudget(v);
    });
    ($('pc-size') as HTMLInputElement).addEventListener('input', (e) => {
      const v = Number((e.target as HTMLInputElement).value);
      $('pc-size-val').textContent = `${v.toFixed(1)} px`;
      this.pointCloud.setPointSize(v);
    });
    ($('pc-color-mode') as HTMLSelectElement).addEventListener('change', (e) => {
      this.pointCloud.setColorMode((e.target as HTMLSelectElement).value as PointColorMode);
    });
    ($('pc-shape') as HTMLSelectElement).addEventListener('change', (e) => {
      this.pointCloud.setPointShape((e.target as HTMLSelectElement).value as PointShape);
    });
    ($('pc-edl') as HTMLInputElement).addEventListener('change', (e) => {
      this.edlEnabled = (e.target as HTMLInputElement).checked;
    });

    // Mesh controls
    ($('mesh-sse') as HTMLInputElement).addEventListener('input', (e) => {
      const v = Number((e.target as HTMLInputElement).value);
      $('mesh-sse-val').textContent = `${v} px`;
      if (this.tilesRenderer) this.tilesRenderer.errorTarget = v;
    });
    ($('mesh-wireframe') as HTMLInputElement).addEventListener('change', (e) => {
      this.wireframe = (e.target as HTMLInputElement).checked;
      this.applyWireframe(this.meshGroup);
    });

    // 3D Measurement tools
    $('btn-3d-dist').addEventListener('click', () => this.tools.setTool(this.tools.tool === 'dist' ? 'none' : 'dist'));
    $('btn-3d-height').addEventListener('click', () => this.tools.setTool(this.tools.tool === 'height' ? 'none' : 'height'));
    $('btn-3d-area').addEventListener('click', () => this.tools.setTool(this.tools.tool === 'area' ? 'none' : 'area'));
    $('btn-3d-profile').addEventListener('click', () => this.tools.setTool(this.tools.tool === 'profile' ? 'none' : 'profile'));
    $('btn-3d-clear').addEventListener('click', () => this.tools.clear());

    // Clipping box
    $('btn-3d-clip').addEventListener('click', () => {
      const sec = $('clip-controls-section');
      const open = sec.hidden;
      sec.hidden = !open;
      $('scene3d-panel').hidden = false;
      $('btn-3d-panel').setAttribute('aria-pressed', 'true');
      $('btn-3d-clip').setAttribute('aria-pressed', String(open));
      if (open) {
        ($('clip-enabled') as HTMLInputElement).checked = true;
        this.clipEnabled = true;
        this.updateClipBox();
      }
    });
    ($('clip-enabled') as HTMLInputElement).addEventListener('change', (e) => {
      this.clipEnabled = (e.target as HTMLInputElement).checked;
      this.updateClipBox();
    });
    for (const id of ['clip-xmin', 'clip-xmax', 'clip-ymin', 'clip-ymax', 'clip-zmin', 'clip-zmax']) {
      $(id).addEventListener('input', () => this.updateClipBox());
    }

    ($('unit-select-3d') as HTMLSelectElement).addEventListener('change', (e) => {
      this.tools.unitSystem = (e.target as HTMLSelectElement).value as UnitSystem;
      this.tools.rebuildVisualsAndReadout();
    });

    // Dvira native 4K material hot-swap parity
    ($('material-picker') as HTMLSelectElement).addEventListener('change', (e) => {
      const url = (e.target as HTMLSelectElement).value;
      this.applyNative4kMaterial(url);
    });

    // Pointer picking (measurements + camera popups)
    const dom = this.renderer.domElement;
    dom.addEventListener('pointerdown', (e) => {
      this.pointerDownPos = { x: e.clientX, y: e.clientY };
    });
    dom.addEventListener('pointermove', (e) => {
      if (!this.cameras.group.visible) return;
      const rect = dom.getBoundingClientRect();
      const ndc = new THREE.Vector2(
        ((e.clientX - rect.left) / rect.width) * 2 - 1,
        -((e.clientY - rect.top) / rect.height) * 2 + 1,
      );
      this.raycaster.setFromCamera(ndc, this.camera);
      const hit = this.cameras.raycastHover(this.raycaster);
      dom.style.cursor = hit ? 'pointer' : this.tools.tool !== 'none' ? 'crosshair' : '';
    });
    dom.addEventListener('pointerup', (e) => {
      if (Math.hypot(e.clientX - this.pointerDownPos.x, e.clientY - this.pointerDownPos.y) > 5) return;
      const rect = dom.getBoundingClientRect();
      const ndc = new THREE.Vector2(
        ((e.clientX - rect.left) / rect.width) * 2 - 1,
        -((e.clientY - rect.top) / rect.height) * 2 + 1,
      );
      this.raycaster.setFromCamera(ndc, this.camera);

      // Check camera frustum click first
      if (this.cameras.group.visible) {
        const shot = this.cameras.raycastHover(this.raycaster);
        if (shot) {
          this.cameras.openPopup(shot);
          return;
        }
      }

      if (this.tools.tool !== 'none') {
        const pt = this.pickSurfacePoint(ndc);
        if (pt) {
          this.tools.addPoint(pt, (x, y) => this.sampleSurfaceZ(x, y));
        }
      }
    });

    // Flight keyboard controls (WASD + Q/E)
    window.addEventListener('keydown', (e) => {
      if (!this.active || this.navMode !== 'flight') return;
      if ((e.target as HTMLElement)?.closest?.('input,textarea,select')) return;
      this.keysDown.add(e.code);
    });
    window.addEventListener('keyup', (e) => this.keysDown.delete(e.code));
  }

  private pickSurfacePoint(ndc: THREE.Vector2): THREE.Vector3 | null {
    this.raycaster.setFromCamera(ndc, this.camera);
    if (this.mode === 'mesh') {
      const hits = this.raycaster.intersectObjects(this.meshGroup.children, true);
      if (hits.length > 0) return hits[0].point.clone();
    } else {
      this.raycaster.params.Points.threshold = 2.0;
      const hits = this.raycaster.intersectObjects(this.pointCloud.group.children, true);
      if (hits.length > 0) return hits[0].point.clone();
    }
    return null;
  }

  private sampleSurfaceZ(x: number, y: number): number | null {
    const down = new THREE.Raycaster(
      new THREE.Vector3(x, y, this.sceneBounds.max.z + 500),
      new THREE.Vector3(0, 0, -1),
    );
    if (this.mode === 'mesh') {
      const hits = down.intersectObjects(this.meshGroup.children, true);
      if (hits.length > 0) return hits[0].point.z;
    } else {
      down.params.Points.threshold = 3.0;
      const hits = down.intersectObjects(this.pointCloud.group.children, true);
      if (hits.length > 0) return hits[0].point.z;
    }
    return null;
  }

  private meshMaterials(o: THREE.Mesh): THREE.Material[] {
    return Array.isArray(o.material) ? o.material : [o.material];
  }

  private applyWireframe(root: THREE.Object3D) {
    root.traverse((o) => {
      if ((o as THREE.Mesh).isMesh) {
        for (const m of this.meshMaterials(o as THREE.Mesh)) {
          if ('wireframe' in m) (m as THREE.MeshStandardMaterial).wireframe = this.wireframe;
        }
      }
    });
  }

  private applyClipPlanesToObject(root: THREE.Object3D) {
    root.traverse((o) => {
      if ((o as THREE.Mesh).isMesh) {
        for (const m of this.meshMaterials(o as THREE.Mesh)) {
          m.clippingPlanes = this.clipEnabled ? this.clipPlanes : [];
          m.needsUpdate = true;
        }
      }
    });
  }

  private updateClipBox() {
    const val = (id: string) => Number((document.getElementById(id) as HTMLInputElement).value) / 100;
    const x0 = val('clip-xmin'), x1 = Math.max(x0 + 0.01, val('clip-xmax'));
    const y0 = val('clip-ymin'), y1 = Math.max(y0 + 0.01, val('clip-ymax'));
    const z0 = val('clip-zmin'), z1 = Math.max(z0 + 0.01, val('clip-zmax'));

    document.getElementById('clip-x-val')!.textContent = `${Math.round(x0 * 100)}–${Math.round(x1 * 100)}%`;
    document.getElementById('clip-y-val')!.textContent = `${Math.round(y0 * 100)}–${Math.round(y1 * 100)}%`;
    document.getElementById('clip-z-val')!.textContent = `${Math.round(z0 * 100)}–${Math.round(z1 * 100)}%`;

    const mn = this.sceneBounds.min, mx = this.sceneBounds.max;
    const cMin = new THREE.Vector3(
      THREE.MathUtils.lerp(mn.x, mx.x, x0),
      THREE.MathUtils.lerp(mn.y, mx.y, y0),
      THREE.MathUtils.lerp(mn.z, mx.z, z0),
    );
    const cMax = new THREE.Vector3(
      THREE.MathUtils.lerp(mn.x, mx.x, x1),
      THREE.MathUtils.lerp(mn.y, mx.y, y1),
      THREE.MathUtils.lerp(mn.z, mx.z, z1),
    );

    this.clipPlanes[0].constant = -cMin.x;
    this.clipPlanes[1].constant = cMax.x;
    this.clipPlanes[2].constant = -cMin.y;
    this.clipPlanes[3].constant = cMax.y;
    this.clipPlanes[4].constant = -cMin.z;
    this.clipPlanes[5].constant = cMax.z;

    this.renderer.localClippingEnabled = this.clipEnabled;
    this.applyClipPlanesToObject(this.meshGroup);
    this.pointCloud.setClipBox(this.clipEnabled, cMin, cMax);
  }

  private releaseNative4k() {
    if (!this.nativeTexOverride) return;
    for (const [mat, orig] of this.nativeTexOverride.materials) {
      (mat as THREE.MeshBasicMaterial).map = orig;
      mat.needsUpdate = true;
    }
    this.nativeTexOverride.tex.dispose();
    this.nativeTexOverride = null;
  }

  private async applyNative4kMaterial(url: string) {
    this.releaseNative4k();
    if (!url) return;
    const fname = url.split('/').pop() || '';
    const tex = await new THREE.TextureLoader().loadAsync(url);
    tex.colorSpace = THREE.SRGBColorSpace;
    const matched = new Map<THREE.Material, THREE.Texture | null>();
    this.meshGroup.traverse((o) => {
      if (!(o as THREE.Mesh).isMesh) return;
      for (const m of this.meshMaterials(o as THREE.Mesh)) {
        const bm = m as THREE.MeshBasicMaterial;
        const src = (bm.map?.image as HTMLImageElement | undefined)?.src || '';
        if (src.endsWith(fname)) {
          matched.set(m, bm.map);
          bm.map = tex;
          bm.needsUpdate = true;
        }
      }
    });
    this.nativeTexOverride = { tex, materials: matched };
  }

  public saveCurrentPose() {
    if (!this.initialized || !this.activeSiteId) return;
    this.savedPoses.set(this.activeSiteId, {
      pos: this.camera.position.clone(),
      target: this.controls.target.clone(),
    });
  }

  public resetCamera() {
    const center = new THREE.Vector3();
    const size = new THREE.Vector3();
    this.sceneBounds.getCenter(center);
    this.sceneBounds.getSize(size);
    const radius = Math.max(40, size.length() * 0.5);
    this.controls.target.copy(center);
    this.camera.position.set(center.x, center.y - radius * 1.15, center.z + radius * 0.85);
    this.camera.near = Math.max(0.2, radius * 0.001);
    this.camera.far = Math.max(15000, radius * 30);
    this.camera.updateProjectionMatrix();
    this.controls.update();
  }

  private clearMesh() {
    this.ktxEpoch++;
    this.releaseNative4k();
    if (this.tilesRenderer) {
      this.meshGroup.remove(this.tilesRenderer.group);
      this.tilesRenderer.dispose();
      this.tilesRenderer = null;
    }
    // Terminate any queued BasisU transcode workers from the previous site immediately so the
    // newly selected site's L0/L1 tiles do not stall behind stale 4K texture transcodes.
    if (this.ktx2Loader) {
      this.ktx2Loader.dispose();
      this.createGltfLoaders();
    }
    for (const tex of this.ktxTextures) {
      try {
        ((tex as any).__realDispose || tex.dispose).call(tex);
      } catch {
        // ignore
      }
    }
    this.ktxTextures = [];
    this.ktxCache.clear();
    const hud = document.getElementById('scene3d-hud');
    if (hud && this.mode === 'mesh') hud.textContent = 'Loading mesh…';
    if (this.legacyObjRoot) {
      this.meshGroup.remove(this.legacyObjRoot);
      this.legacyObjRoot.traverse((o) => {
        if ((o as THREE.Mesh).isMesh) {
          (o as THREE.Mesh).geometry?.dispose();
          for (const m of this.meshMaterials(o as THREE.Mesh)) {
            (m as THREE.MeshBasicMaterial).map?.dispose();
            m.dispose();
          }
        }
      });
      this.legacyObjRoot = null;
    }
  }

  private mount3DTiles(tilesetUrl: string, token: number): Promise<void> {
    return new Promise((resolve, reject) => {
      const tiles = new TilesRenderer(tilesetUrl);
      tiles.errorTarget = Number((document.getElementById('mesh-sse') as HTMLInputElement)?.value || 10);
      tiles.maxDepth = 10;
      tiles.lruCache.minSize = 60;
      tiles.lruCache.maxSize = 180;
      // Shared KTX2 GPU textures are deduplicated in this.ktxCache (16-35 textures total);
      // 3d-tiles-renderer's default 400 MB byte estimator double-counts shared textures per tile
      // and trips lruCache.isFull() after the first L2 tile, stalling all remaining tiles.
      tiles.lruCache.minBytesSize = 0;
      tiles.lruCache.maxBytesSize = Infinity;
      tiles.downloadQueue.maxJobs = 12;
      // Parse shallowest tile (L0 -> L1 -> L2) sequentially so L0's tiny 512px textures
      // always render first instead of competing with L2's 4K BasisU transcodes.
      tiles.parseQueue.maxJobs = 1;
      tiles.manager.addHandler(/\.gltf$|\.glb$/i, this.gltfLoader);
      tiles.setCamera(this.camera);
      tiles.setResolutionFromRenderer(this.camera, this.renderer);

      let firstTileResolved = false;
      const done = () => {
        if (!firstTileResolved) {
          firstTileResolved = true;
          resolve();
        }
      };

      tiles.addEventListener('load-model', (e: any) => {
        if (token !== this.showToken) return;
        const sceneObj = e.scene as THREE.Object3D;
        if (this.wireframe) this.applyWireframe(sceneObj);
        if (this.clipEnabled) this.applyClipPlanesToObject(sceneObj);
        done();
      });
      tiles.addEventListener('load-tileset', () => {
        if (token !== this.showToken) return;
        const box = new THREE.Box3();
        if (tiles.getBoundingBox(box)) {
          this.sceneBounds.copy(box);
          if (!this.savedPoses.has(this.activeSiteId)) {
            this.resetCamera();
          }
        }
      });
      tiles.addEventListener('load-error', (e: any) => {
        if (token !== this.showToken) return;
        console.warn('[3DTiles] load-error:', e?.url || '', e?.error || e);
        if (!firstTileResolved) reject(new Error(e?.error?.message || 'Failed to load 3D Tiles'));
      });

      this.tilesRenderer = tiles;
      this.meshGroup.add(tiles.group);

      // Drive initial tile fetch immediately even if waiting for first model
      tiles.update();
      setTimeout(done, 4500);
    });
  }

  private async mountLegacyObj(objUrl: string, token: number, mtlUrl?: string | null, texBase?: string): Promise<void> {
    const objLoader = new OBJLoader();
    if (mtlUrl) {
      const mtlLoader = new MTLLoader();
      if (texBase) mtlLoader.setResourcePath(texBase);
      const mats = await mtlLoader.loadAsync(mtlUrl);
      if (token !== this.showToken) return;
      mats.preload();
      objLoader.setMaterials(mats);
    }
    const obj = await objLoader.loadAsync(objUrl);
    if (token !== this.showToken) {
      obj.traverse((o) => {
        if ((o as THREE.Mesh).isMesh) {
          (o as THREE.Mesh).geometry?.dispose();
          for (const m of this.meshMaterials(o as THREE.Mesh)) {
            (m as THREE.MeshBasicMaterial).map?.dispose();
            m.dispose();
          }
        }
      });
      return;
    }
    this.legacyObjRoot = obj;
    this.meshGroup.add(obj);
    const box = new THREE.Box3().setFromObject(obj);
    if (!box.isEmpty()) {
      this.sceneBounds.copy(box);
      if (!this.savedPoses.has(this.activeSiteId)) this.resetCamera();
    }
  }

  public async show(site: SiteEntry, variant: VariantEntry, viewMode: 'mesh' | 'pointcloud'): Promise<void> {
    this.ensureInit();
    const token = ++this.showToken;
    this.mode = viewMode;
    this.active = true;
    this.resize();
    this.startLoop();

    const key = `${site.site}::${variant.key}`;
    const sameVariant = key === this.activeKey;

    if (!sameVariant) {
      this.saveCurrentPose();
      const siteChanged = this.activeSiteId !== site.site;
      this.activeSiteId = site.site;
      this.activeKey = key;
      this.activeVariant = variant;

      this.clearMesh();
      this.pointCloud.clear();
      this.cameras.clear();
      this.tools.clear();
      this.tools.setOrigin(variant.origin_utm);

      // Configure native 4K material picker for Dvira legacy variants
      const matWrap = document.getElementById('native-material')!;
      const matPicker = document.getElementById('material-picker') as HTMLSelectElement;
      matPicker.replaceChildren(new Option('Standard', ''));
      for (const m of variant.native_4k_materials || []) {
        matPicker.add(new Option(m.label, m.url));
      }
      matWrap.hidden = !(viewMode === 'mesh' && (variant.native_4k_materials?.length ?? 0) > 0);

      // Setup bounds early if available from packed metadata
      if (variant.mesh?.bounds_local) {
        const b = variant.mesh.bounds_local;
        this.sceneBounds.set(new THREE.Vector3(b[0], b[1], b[2]), new THREE.Vector3(b[3], b[4], b[5]));
      }

      if (siteChanged || !this.savedPoses.has(site.site)) {
        this.resetCamera();
      } else {
        const saved = this.savedPoses.get(site.site)!;
        this.camera.position.copy(saved.pos);
        this.controls.target.copy(saved.target);
        this.controls.update();
      }

      // Load camera frustums lazily in background if available
      const camBtn = document.getElementById('btn-3d-cameras')!;
      const camSec = document.getElementById('cam-controls-section')!;
      if (variant.has_shots && variant.shots_url) {
        camBtn.hidden = false;
        camSec.hidden = false;
        this.cameras.load(variant.shots_url, site.site, variant.key).catch(() => {});
      } else {
        camBtn.hidden = true;
        camSec.hidden = true;
      }

      // Load EPT or COPC point cloud metadata (fast JSON/Range header, ~5ms)
      if (variant.pointcloud?.mode === 'ept' && variant.pointcloud.ept_url) {
        await this.pointCloud.loadEpt(variant.pointcloud.ept_url, variant.origin_utm);
        if (token !== this.showToken) return;
        if (!variant.mesh?.bounds_local && !this.pointCloud.boundsLocal.isEmpty()) {
          this.sceneBounds.copy(this.pointCloud.boundsLocal);
          if (!this.savedPoses.has(site.site)) this.resetCamera();
        }
      } else if ((variant.pointcloud as any)?.mode === 'copc' && (variant.pointcloud as any)?.copc_url) {
        await this.pointCloud.loadCopc((variant.pointcloud as any).copc_url, variant.origin_utm);
        if (token !== this.showToken) return;
        if (!variant.mesh?.bounds_local && !this.pointCloud.boundsLocal.isEmpty()) {
          this.sceneBounds.copy(this.pointCloud.boundsLocal);
          if (!this.savedPoses.has(site.site)) this.resetCamera();
        }
      }
    }

    if (token !== this.showToken) return;

    // Toggle visibility instantaneously (0 ms switch between Mesh & Point Cloud!)
    this.meshGroup.visible = viewMode === 'mesh';
    this.pointCloud.group.visible = viewMode === 'pointcloud';
    document.getElementById('pc-controls-section')!.hidden = viewMode !== 'pointcloud';
    document.getElementById('mesh-controls-section')!.hidden = viewMode !== 'mesh';
    document.getElementById('native-material')!.hidden = !(
      viewMode === 'mesh' && (variant.native_4k_materials?.length ?? 0) > 0
    );

    // Mount mesh lazily when entering Mesh view (or preloading)
    if (viewMode === 'mesh' && !this.tilesRenderer && !this.legacyObjRoot && variant.mesh) {
      if (variant.mesh.mode === '3dtiles' && variant.mesh.tileset_url) {
        await this.mount3DTiles(variant.mesh.tileset_url, token);
      } else if (variant.mesh.mode === 'obj_fallback' && variant.mesh.obj_url) {
        await this.mountLegacyObj(variant.mesh.obj_url, token, variant.mesh.mtl_url, variant.mesh.tex_base_url);
      }
    }
    if (token !== this.showToken) return;
    this.resize();
  }

  public async preloadMesh(site: SiteEntry, variant: VariantEntry): Promise<void> {
    if (variant.mesh?.mode !== '3dtiles' || !variant.mesh.tileset_url) return;
    // Warm HTTP cache for tileset.json + l0.glb in background without spawning a hidden WebGL loop
    try {
      const ts = await fetch(variant.mesh.tileset_url).then((r) => r.json());
      const base = variant.mesh.tileset_url.slice(0, variant.mesh.tileset_url.lastIndexOf('/') + 1);
      if (ts?.root?.content?.uri) {
        await fetch(base + ts.root.content.uri);
      }
    } catch {
      // Ignore preload errors
    }
  }

  public pause() {
    this.saveCurrentPose();
    this.active = false;
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = 0;
    }
  }

  public resize() {
    if (!this.initialized || !this.host) return;
    const rect = this.host.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width));
    const h = Math.max(1, Math.floor(rect.height));
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
    if (this.tilesRenderer) {
      this.tilesRenderer.setResolutionFromRenderer(this.camera, this.renderer);
    }
    const dpr = this.renderer.getPixelRatio();
    const tw = Math.max(1, Math.floor(w * dpr));
    const th = Math.max(1, Math.floor(h * dpr));
    if (!this.edlTarget || this.edlTarget.width !== tw || this.edlTarget.height !== th) {
      this.edlTarget?.dispose();
      const depthTex = new THREE.DepthTexture(tw, th);
      depthTex.type = THREE.UnsignedIntType;
      this.edlTarget = new THREE.WebGLRenderTarget(tw, th, {
        minFilter: THREE.NearestFilter,
        magFilter: THREE.NearestFilter,
        depthTexture: depthTex,
      });
      this.edlMat.uniforms.tColor.value = this.edlTarget.texture;
      this.edlMat.uniforms.tDepth.value = depthTex;
      this.edlMat.uniforms.uResolution.value.set(tw, th);
    }
  }

  private startLoop() {
    if (this.rafId) return;
    this.lastTime = performance.now();
    const tick = (now: number) => {
      if (!this.active) {
        this.rafId = 0;
        return;
      }
      this.rafId = requestAnimationFrame(tick);
      const dt = Math.min(0.1, (now - this.lastTime) / 1000);
      this.lastTime = now;

      this.fpsFrames++;
      this.fpsAccum += dt;
      if (this.fpsAccum >= 0.5) {
        this.fps = Math.round(this.fpsFrames / this.fpsAccum);
        this.fpsFrames = 0;
        this.fpsAccum = 0;
        this.updateStatsHud();
      }

      if (this.navMode === 'flight' && this.keysDown.size > 0) {
        const speed = Math.max(20, this.camera.position.distanceTo(this.controls.target) * 0.4) * dt;
        const fwd = new THREE.Vector3();
        this.camera.getWorldDirection(fwd);
        const right = new THREE.Vector3().crossVectors(fwd, this.camera.up).normalize();
        const delta = new THREE.Vector3();
        if (this.keysDown.has('KeyW')) delta.addScaledVector(fwd, speed);
        if (this.keysDown.has('KeyS')) delta.addScaledVector(fwd, -speed);
        if (this.keysDown.has('KeyD')) delta.addScaledVector(right, speed);
        if (this.keysDown.has('KeyA')) delta.addScaledVector(right, -speed);
        if (this.keysDown.has('KeyE')) delta.z += speed;
        if (this.keysDown.has('KeyQ')) delta.z -= speed;
        this.camera.position.add(delta);
        this.controls.target.add(delta);
      }

      this.controls.update();
      this.camera.updateMatrixWorld();

      if (this.mode === 'mesh' && this.tilesRenderer) {
        this.tilesRenderer.update();
        this.renderer.setRenderTarget(null);
        this.renderer.render(this.scene, this.camera);
      } else if (this.mode === 'pointcloud') {
        this.pointCloud.update(this.camera, this.host.clientHeight || 720);
        if (this.edlEnabled && this.edlTarget) {
          this.edlMat.uniforms.uNear.value = this.camera.near;
          this.edlMat.uniforms.uFar.value = this.camera.far;
          this.renderer.setRenderTarget(this.edlTarget);
          this.renderer.render(this.scene, this.camera);
          this.renderer.setRenderTarget(null);
          this.renderer.render(this.edlScene, this.edlCam);
        } else {
          this.renderer.setRenderTarget(null);
          this.renderer.render(this.scene, this.camera);
        }
      } else {
        this.renderer.setRenderTarget(null);
        this.renderer.render(this.scene, this.camera);
      }
    };
    this.rafId = requestAnimationFrame(tick);
  }

  private updateStatsHud() {
    const hud = document.getElementById('scene3d-hud')!;
    const stats = document.getElementById('scene3d-stats')!;
    const info = this.renderer.info;
    if (this.mode === 'mesh') {
      const tris = info.render.triangles;
      const tex = info.memory.textures;
      hud.textContent = `${this.fps} fps · ${(tris / 1000).toFixed(0)}k tris · ${tex} GPU tex · ${info.render.calls} draws`;
      stats.textContent = `FPS: ${this.fps}\nTriangles: ${tris.toLocaleString()}\nGPU textures: ${tex}\nDraw calls: ${info.render.calls}`;
    } else {
      hud.textContent = `${this.fps} fps · ${(this.pointCloud.visiblePoints / 1e6).toFixed(2)}M / ${(this.pointCloud.totalDatasetPoints / 1e6).toFixed(1)}M pts · ${this.pointCloud.loadedNodesCount} EPT nodes`;
      stats.textContent = `FPS: ${this.fps}\nVisible pts: ${this.pointCloud.visiblePoints.toLocaleString()}\nTotal cloud: ${this.pointCloud.totalDatasetPoints.toLocaleString()}\nLoaded EPT nodes: ${this.pointCloud.loadedNodesCount}`;
    }
  }
}
