"""Deterministic regional thinning of per-flight proposals, before extraction.

All support and connectivity here are predictions from uncertain telemetry. They
are not visibility, matches, measured depth or evidence of geographic accuracy.
No flight quotas, mutable caches, image reads or reconstruction state are used.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math

import cv2
import numpy as np

from .schema import fingerprint, regional_selection_settings as settings

VERSION = 'regional-consolidation-v1'
MAX_ANGULAR_VIEWS = 4096

def _pair_exists(rays, cosine):
    # Exact predicate, with cheap bounds/early witnesses before block products.
    if len(rays)<2:return False
    rays=rays.astype(np.float64,copy=False)
    span=np.ptp(rays,axis=0)
    if span @ span < 2*(1-cosine)-2e-6:return False
    dots=rays @ rays[0]
    if np.any(dots<=cosine+1e-10):return True
    if np.any(rays @ rays[int(np.argmin(dots))]<=cosine+1e-10):return True
    for start in range(0,len(rays),128):
        if np.any(rays[start:start+128] @ rays.T <= cosine+1e-10):return True
    return False


def _clique(adjacency, count):
    if len(adjacency)<count:return False
    if count<=1:return bool(len(adjacency))
    if count==2:return bool(adjacency.any())
    for i in range(len(adjacency)-count+1):
        neighbors=np.flatnonzero(adjacency[i,i+1:])+i+1
        if len(neighbors)>=count-1 and _clique(adjacency[np.ix_(neighbors,neighbors)],count-1):return True
    return False


def _independent_views(rays, count, cosine):
    if len(rays)>MAX_ANGULAR_VIEWS:
        raise ValueError('Regional cell exceeds 4096-view angular budget; replan proposal spacing or partition the mission')
    if len(rays)<count:return False
    if count<=1:return bool(len(rays))
    if count==2:return _pair_exists(rays,cosine)
    # Ephemeral per-cell graph, never a scene-wide quadratic observation matrix.
    rays=rays.astype(np.float64,copy=False)
    adjacency=rays @ rays.T <= cosine+1e-10
    np.fill_diagonal(adjacency,False)
    return _clique(adjacency,count)


def _witness(adjacency, count):
    if len(adjacency)<count:return None
    if count<=1:return (0,) if len(adjacency) else None
    if count==2:
        if not adjacency.any():return None
        return tuple(map(int,divmod(int(adjacency.argmax()),len(adjacency))))
    for i in range(len(adjacency)-count+1):
        neighbors=np.flatnonzero(adjacency[i,i+1:])+i+1
        if len(neighbors)<count-1:continue
        found=_witness(adjacency[np.ix_(neighbors,neighbors)],count-1)
        if found is not None:return (i,*(int(neighbors[j]) for j in found))
    return None


@dataclass
class Cell:
    views: np.ndarray
    rays: np.ndarray
    groups: np.ndarray
    sampling: np.ndarray
    minimum_views: int
    minimum_groups: int
    best_sampling: int
    independent_count: int
    independent_cosine: float
    pair_cosine: float | None
    independent_witness: tuple = ()
    angle_witness: tuple = ()

    def __post_init__(self):
        # Bins are bounded by the validated >=1-degree setting (each axis <256).
        self.group_codes=(self.groups[:,0].astype(np.int32)*65536+
                          self.groups[:,1].astype(np.int32)*256+self.groups[:,2])
        self.group_counts=Counter(map(int,self.group_codes))
        self.remaining_count=len(self.views)
        self.best_count=int(np.count_nonzero(self.sampling==self.best_sampling))

    def removed(self, removing):
        position=int(np.searchsorted(self.views,removing))
        self.remaining_count-=1
        group=int(self.group_codes[position]);self.group_counts[group]-=1
        if not self.group_counts[group]:del self.group_counts[group]
        if self.sampling[position]==self.best_sampling:self.best_count-=1

    def supported(self, active, removing, keep, count, cosine, cache_name):
        witness=getattr(self,cache_name)
        if witness and removing not in witness and all(active[i] for i in witness):return True
        remaining=self.views[keep]
        rays=self.rays[keep].astype(np.float64,copy=False)
        adjacency=rays @ rays.T <= cosine+1e-10
        np.fill_diagonal(adjacency,False)
        found=_witness(adjacency,count)
        if found is None:return False
        setattr(self,cache_name,tuple(int(remaining[i]) for i in found))
        return True

    def allows(self, active, removing):
        position=int(np.searchsorted(self.views,removing))
        if self.remaining_count-1 < self.minimum_views:
            return 'coverage_count'
        group=int(self.group_codes[position])
        if self.group_counts[group]==1 and len(self.group_counts)-1 < self.minimum_groups:
            return 'view_directions'
        if self.sampling[position]==self.best_sampling and self.best_count==1:
            return 'source_sampling'
        keep = active[self.views] & (self.views != removing)
        if not self.supported(active,removing,keep,self.independent_count,self.independent_cosine,'independent_witness'):
            return 'independent_viewpoints'
        if self.pair_cosine is not None and not self.supported(active,removing,keep,2,self.pair_cosine,'angle_witness'):
            return 'triangulation_angle'
        return None


def _connected_without(i, active_bits, neighbors):
    targets = neighbors[i] & active_bits & ~(1 << i)
    if not targets:
        # Never silently erase a complete disconnected component.
        return False
    if targets.bit_count() == 1:
        return True
    allowed = active_bits & ~(1 << i)
    frontier = targets & -targets
    seen = 0
    while frontier:
        bit = frontier & -frontier
        frontier ^= bit
        node = bit.bit_length()-1
        seen |= bit
        frontier |= neighbors[node] & allowed & ~seen
        if targets & ~seen == 0:
            return True
    return False


def _components(bits, neighbors):
    count = 0
    while bits:
        frontier = bits & -bits
        seen = 0
        while frontier:
            bit = frontier & -frontier
            frontier ^= bit
            seen |= bit
            frontier |= neighbors[bit.bit_length()-1] & bits & ~seen
        bits &= ~seen
        count += 1
    return count


def _observations(rows, aoi, heights, selection, config, progress=None):
    """Project fixed world-grid cells in every declared height scenario.

    Each height scenario has its own constraints. Never let coverage at one
    uncertain height substitute for coverage at another. Jacobian singular
    values describe weakest-axis raw-image sampling on a horizontal tangent.
    """
    edge = float(selection['coverage_grid_m'])
    bounds = np.asarray(aoi['bounds_utm'], dtype=float)
    width, height = np.ceil((bounds[2:]-bounds[:2])/edge).astype(int)
    if width < 1 or height < 1 or width*height > 20_000_000:
        raise ValueError('Invalid consolidation grid extent')
    cells, views, rays, sampling = [], [], [], []
    protected = {}
    total = 0
    margin_fraction = selection.get('direct_view_interior_margin_fraction', .06)
    min_down = math.cos(math.radians(selection.get('direct_view_max_off_vertical_deg', 70.)))
    for i, row in enumerate(rows):
        if progress is not None and i%100==0:progress('projecting', candidates_done=i, observations=total)
        box = np.array(row.get('footprint_bounds_utm', [np.nan]*4), dtype=float)
        if not np.isfinite(box).all():
            protected[i] = 'unqualified_context'; continue
        camera = row['camera']; K = np.asarray(camera['K'], float); D = np.asarray(camera['D'], float)
        C = np.asarray(row.get('retrieval_center_utm', row['center_utm']), float)
        R = cv2.Rodrigues(np.asarray(row['rotation_prior'], float))[0]
        if not np.isfinite(C).all() or not np.isfinite(R).all():
            raise ValueError('Nonfinite camera geometry in consolidation')
        lo = np.maximum(0, np.floor((box[:2]-bounds[:2])/edge).astype(int))
        hi = np.minimum([width-1, height-1], np.floor((box[2:]-bounds[:2])/edge).astype(int))
        count = 0
        # Bound projection buffers independently of footprint extent.
        for y0 in range(int(lo[1]), int(hi[1])+1, 32):
            yy, xx = np.mgrid[y0:min(y0+32,hi[1]+1), lo[0]:hi[0]+1]
            flat = yy.ravel()*width+xx.ravel()
            xy = bounds[:2]+np.c_[xx.ravel()+.5, yy.ravel()+.5]*edge
            for scenario, z in enumerate(heights):
                X = np.c_[xy, np.full(len(xy), z)]
                q = (X-C) @ R.T
                delta = C-X; distance = np.linalg.norm(delta, axis=1)
                valid = (q[:,2]>0) & (delta[:,2]>=min_down*distance)
                if not valid.any():continue
                X = X[valid]; ids = flat[valid]; delta = delta[valid]; distance = distance[valid]
                def project(points):
                    return cv2.projectPoints(points-C, np.asarray(row['rotation_prior'],float), np.zeros(3), K, D)[0][:,0]
                uv = project(X)
                margin = margin_fraction*max(camera['width'],camera['height'])
                valid = (uv[:,0]>=margin)&(uv[:,0]<=camera['width']-1-margin)&(uv[:,1]>=margin)&(uv[:,1]<=camera['height']-1-margin)
                dx=(project(X+[.1,0,0])-uv)/.1; dy=(project(X+[0,.1,0])-uv)/.1
                jac=np.stack([dx,dy],axis=2)
                singular=np.linalg.svd(jac,compute_uv=False)[:,-1]
                valid &= np.isfinite(singular)&(singular>1e-8)
                if not valid.any():continue
                gsd=1/singular[valid]
                total += int(valid.sum()); count += int(valid.sum())
                if total>config['max_cell_observations']:
                    raise ValueError('Regional consolidation observation budget exceeded; explicitly increase budget or grid size')
                cells.append(ids[valid]+scenario*width*height)
                views.append(np.full(valid.sum(),i,np.int32))
                rays.append((delta[valid]/distance[valid,None]).astype(np.float32))
                sampling.append(np.floor(np.log2(gsd)/config['sampling_bin_stops']).astype(np.int32))
        if not count:protected[i]='unqualified_context'
    if not cells:return None, protected
    return (np.concatenate(cells), np.concatenate(views), np.concatenate(rays), np.concatenate(sampling)), protected


def _stream_neighbors(rows, active):
    """Return active (prev_idx, next_idx) along each (flight, stream) ordered by frame."""
    groups: dict[tuple[str, str], list[int]] = {}
    for i, r in enumerate(rows):
        if active[i]:
            groups.setdefault((r["flight"], r["stream"]), []).append(i)
    prev_map: dict[int, int | None] = {}
    next_map: dict[int, int | None] = {}
    for idxs in groups.values():
        idxs.sort(key=lambda idx: int(rows[idx]["frame"]))
        for k, idx in enumerate(idxs):
            prev_map[idx] = idxs[k - 1] if k > 0 else None
            next_map[idx] = idxs[k + 1] if k + 1 < len(idxs) else None
    return prev_map, next_map


def _seq_gap_xy(row_a: dict, row_b: dict) -> float:
    ca = row_a.get("retrieval_center_utm", row_a["center_utm"])
    cb = row_b.get("retrieval_center_utm", row_b["center_utm"])
    return float(math.hypot(float(ca[0]) - float(cb[0]), float(ca[1]) - float(cb[1])))


def enforce_cruise_budget(
    rows: list[dict],
    *,
    max_images: int = 2400,
    verify_pair_fn=None,
) -> tuple[list[dict], dict]:
    """Cruise-only global image budget guard (never drops tracking_bridge or turn_bridge).

    If len(rows) > max_images, iteratively removes cruise frames that open the smallest
    sequential gap (<= d_max_m) and pass visual pair verification (when provided).
    """
    if max_images <= 0 or len(rows) <= max_images:
        return list(rows), {"applied": False, "before": len(rows), "after": len(rows), "removed": 0}

    rows = sorted(rows, key=lambda r: r["name"])
    active = np.ones(len(rows), dtype=bool)
    removed = 0
    verify_cache: dict[tuple[int, int], bool] = {}

    while int(active.sum()) > max_images:
        prev_map, next_map = _stream_neighbors(rows, active)
        best_cand = None
        best_key = None
        for i, r in enumerate(rows):
            if not active[i]:
                continue
            role = r.get("role", "cruise")
            if role in ("tracking_bridge", "turn_bridge"):
                continue
            p = prev_map.get(i)
            n = next_map.get(i)
            if p is None or n is None:
                continue  # Never drop flight endpoints
            gap = _seq_gap_xy(rows[p], rows[n])
            d_max = r.get("d_max_m")
            if d_max is not None and gap > float(d_max):
                continue
            key = (gap, float(r.get("quality", {}).get("score", 0.0)), r["name"])
            if best_key is None or key < best_key:
                if verify_pair_fn is not None:
                    pair_k = (p, n)
                    ok = verify_cache.get(pair_k)
                    if ok is None:
                        ok = bool(verify_pair_fn(rows[p], rows[n]))
                        verify_cache[pair_k] = ok
                    if not ok:
                        continue
                best_key = key
                best_cand = i
        if best_cand is None:
            break
        active[best_cand] = False
        removed += 1

    kept = [r for i, r in enumerate(rows) if active[i]]
    return kept, {
        "applied": True,
        "max_images": int(max_images),
        "before": len(rows),
        "after": len(kept),
        "removed": removed,
    }


def consolidate(rows, aoi, heights, selection, *, progress=None, verify_pair_fn=None):
    """Return canonical rows and an auditable report; never mutate inputs.

    The same removal rules apply to N=1 and N>1. Fixed bins/angle tiers and a
    fixed-point pass make applying consolidation to its survivors idempotent.
    Connectivity is the potential overlap graph, not verified image matches.
    When frames carry adaptive tracking roles (`tracking_bridge`, `turn_bridge`),
    `d_max_m` bounds, or `verify_pair_fn` (`ORB-FMat(prev, next)`), consolidation
    never breaks visual tracking chains or opens sequential gaps > `d_max_m`.
    """
    config=settings(selection)
    rows=sorted(rows,key=lambda r:r['name'])
    if len({r['name'] for r in rows})!=len(rows):raise ValueError('Duplicate regional frame identities')
    if not rows:raise ValueError('No regional candidates')
    heights=np.unique(np.asarray(heights,float))
    if not len(heights) or not np.isfinite(heights).all():raise ValueError('Invalid retrieval height scenarios')
    target=selection.get('target_independent_views',3)
    if type(target) is not int or not 2<=target<=4:raise ValueError('target_independent_views must be an integer in 2..4')
    desired=float(selection.get('desired_convergence_angle_deg',10.))
    minimum=float(selection.get('minimum_triangulation_angle_deg',2.))
    if not 0<minimum<=desired<90:raise ValueError('Invalid consolidation angle targets')
    identity=fingerprint(dict(version=VERSION,rows=rows,aoi=aoi,heights=heights.tolist(),selection=selection))
    report=dict(version=VERSION,inputs_hash=identity,settings=config,candidate_count=len(rows),
                predicted_only=verify_pair_fn is None,geometric_verification_required=True,height_scenarios_m=heights.tolist(),
                counts_by_flight_before=dict(sorted(Counter(r['flight'] for r in rows).items())))
    if not config['enabled']:
        return rows,{**report,'selected_count':len(rows),'removed_count':0,'reason':'disabled','decisions':[]}
    observations,protected=_observations(rows,aoi,heights,selection,config,progress)
    for i, r in enumerate(rows):
        role = r.get('role')
        if role in ('tracking_bridge', 'turn_bridge') and i not in protected:
            protected[i] = f'role:{role}'
    if progress is not None:progress('projections_complete', observations=0 if observations is None else len(observations[0]))
    constraints=[]; memberships=[[] for _ in rows];neighbors=[0]*len(rows)
    if observations is not None:
        ids,view,ray,sample=observations
        order=np.argsort(ids,kind='stable');ids,view,ray,sample=ids[order],view[order],ray[order],sample[order]
        _,starts,counts=np.unique(ids,return_index=True,return_counts=True)
        bin_width=2*math.sin(math.radians(config['direction_bin_deg'])/2)
        for cell_number,(start,count) in enumerate(zip(starts,counts)):
            if progress is not None and cell_number%10000==0:progress('building_constraints', cells_done=cell_number, total_cells=len(starts))
            sl=slice(start,start+count);v=view[sl];r=ray[sl];s=sample[sl]
            groups=np.floor((r+1)/bin_width).astype(np.int16)
            cosine=None
            # Fixed achievable tiers avoid successive reruns eroding geometry.
            tiers=sorted(set([minimum,desired/2,desired]),reverse=True)
            for angle in tiers:
                if angle>=minimum and _pair_exists(r,math.cos(math.radians(angle))):
                    cosine=math.cos(math.radians(angle));break
            independent_cosine=math.cos(math.radians(minimum))
            independent=min(target,len(v))
            while not _independent_views(r,independent,independent_cosine):independent-=1
            cell=Cell(v,r,groups,s,min(target,len(v)),min(target,len(np.unique(groups,axis=0))),
                      int(s.min()),independent,independent_cosine,cosine)
            index=len(constraints);constraints.append(cell)
            bits=sum(1<<int(i) for i in v)
            for i in v:
                i=int(i);memberships[i].append(index);neighbors[i] |= bits & ~(1<<i)
    if progress is not None:progress('constraints_complete', cells=len(constraints))
    active=np.ones(len(rows),bool);bits=(1<<len(rows))-1
    before_components=_components(bits,neighbors)
    # Build ordered stream indices for O(1) active prev/next lookup during sequential-gap & ORB checks
    stream_groups: dict[tuple[str, str], list[int]] = {}
    stream_pos: dict[int, tuple[tuple[str, str], int]] = {}
    for i, r in enumerate(rows):
        key = (r['flight'], r['stream'])
        stream_groups.setdefault(key, []).append(i)
    for key, idxs in stream_groups.items():
        idxs.sort(key=lambda idx: int(rows[idx]['frame']))
        for pos, idx in enumerate(idxs):
            stream_pos[idx] = (key, pos)

    def _active_prev_next(idx: int) -> tuple[int | None, int | None]:
        key, pos = stream_pos[idx]
        idxs = stream_groups[key]
        p = None
        for k in range(pos - 1, -1, -1):
            if active[idxs[k]]:
                p = idxs[k]
                break
        n = None
        for k in range(pos + 1, len(idxs)):
            if active[idxs[k]]:
                n = idxs[k]
                break
        return p, n

    verify_cache: dict[tuple[int, int], bool] = {}
    rank=sorted(range(len(rows)),key=lambda i:(float(rows[i].get('quality',{}).get('score',0)),-len(memberships[i]),rows[i]['name']))
    decisions={};passes=0
    # Connectivity can change a node's articulation status as leaves disappear.
    # Repeat to a fixed point rather than relying on one input-order-dependent pass.
    while True:
        changed=False;passes+=1
        for i in rank:
            if not active[i]:continue
            reason=protected.get(i)
            if reason is None:
                d_max = rows[i].get('d_max_m')
                if d_max is not None or verify_pair_fn is not None:
                    p_idx, n_idx = _active_prev_next(i)
                    if p_idx is not None and n_idx is not None:
                        if d_max is not None and _seq_gap_xy(rows[p_idx], rows[n_idx]) > float(d_max):
                            reason = 'sequential_gap'
                        elif verify_pair_fn is not None:
                            pair_k = (p_idx, n_idx)
                            ok = verify_cache.get(pair_k)
                            if ok is None:
                                ok = bool(verify_pair_fn(rows[p_idx], rows[n_idx]))
                                verify_cache[pair_k] = ok
                            if not ok:
                                reason = 'visual_tracking_bridge'
            if reason is None:
                for c in memberships[i]:
                    reason=constraints[c].allows(active,i)
                    if reason:break
            if reason is None and not _connected_without(i,bits,neighbors):reason='potential_connectivity'
            if reason:
                decisions[i]=dict(name=rows[i]['name'],retained=True,reason=reason)
            else:
                active[i]=False;bits &= ~(1<<i);changed=True
                for c in memberships[i]:constraints[c].removed(i)
                decisions[i]=dict(name=rows[i]['name'],retained=False,reason='regional_redundancy')
        if progress is not None:progress('removal_pass', pass_number=passes, selected=int(active.sum()))
        if not changed:break
    selected=[r for i,r in enumerate(rows) if active[i]]
    report.update(selected_count=len(selected),removed_count=len(rows)-len(selected),passes=passes,
                  predicted_cell_scenarios=len(constraints),
                  predicted_scenarios_with_target_independent_views=sum(c.independent_count==target for c in constraints),potential_components_before=before_components,
                  potential_components_after=_components(bits,neighbors),
                  counts_by_flight_after=dict(sorted(Counter(r['flight'] for r in selected).items())),
                  decisions=[decisions[i] for i in range(len(rows))])
    return selected,report
