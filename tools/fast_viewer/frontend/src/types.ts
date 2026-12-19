export type ViewMode = 'ortho' | 'pointcloud' | 'mesh' | 'flights';
export type UnitSystem = 'metric' | 'imperial';

export interface OrthoAsset {
  mode: 'pmtiles' | 'dynamic';
  pmtiles_url?: string;
  tile_url?: string;
  bounds?: [number, number, number, number];
  minzoom: number;
  maxzoom: number;
  bytes?: number;
}

export interface MeshAsset {
  mode: '3dtiles' | 'obj_fallback';
  tileset_url?: string;
  obj_url?: string;
  mtl_url?: string | null;
  tex_base_url?: string;
  bounds_local?: [number, number, number, number, number, number];
  faces?: number;
  n_materials?: number;
  first_frame_bytes?: number;
  total_bytes?: number;
}

export interface PointCloudAsset {
  mode: 'ept' | 'copc';
  ept_url?: string;
  copc_url?: string;
}

export interface NativeMaterialOption {
  name: string;
  label: string;
  url: string;
}

export interface VariantEntry {
  key: string;
  id: string;
  name: string;
  label: string;
  cloud_role?: string | null;
  packed: boolean;
  origin_utm?: [number, number] | null;
  ortho?: OrthoAsset | null;
  mesh?: MeshAsset | null;
  pointcloud?: PointCloudAsset | null;
  has_shots: boolean;
  shots_url?: string | null;
  native_4k_materials: NativeMaterialOption[];
  webodm_map_url?: string | null;
  webodm_model_url?: string | null;
}

export interface SiteEntry {
  site: string;
  label: string;
  project?: number | null;
  webodm_map_url?: string | null;
  has_flights: boolean;
  reference?: (OrthoAsset & { id?: string; name?: string }) | null;
  variants: Record<string, VariantEntry>;
  default_variant: string;
}

export interface CatalogResponse {
  sites: SiteEntry[];
}

export interface FlightClip {
  id: string;
  group: string;
  group_label?: string;
  title: string;
  subtitle?: string;
  video: string;
  poster?: string;
  width: number;
  height: number;
  fps: number;
  duration_s: number;
  bytes?: number;
  side_by_side?: boolean;
  agl_min_m: number;
  agl_max_m: number;
  agl_mean_m: number;
  speed_mean_mps: number;
  pitch_mean_deg: number;
  mesh_coverage_pct: number;
  track?: [number, number, number, number, number][];
  source_window?: { gt_video?: string; start_s: number; end_s: number };
}

export interface FlightCatalog {
  site: string;
  site_label: string;
  footprint?: {
    bounds_local?: number[];
    mesh_outline?: [number, number][];
    core_outline?: [number, number][];
  };
  clips: FlightClip[];
}
