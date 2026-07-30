from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class GaugeFixPair:
    origin_shot: str
    scale_shot: str


@dataclass(frozen=True)
class ObservationGraphComponent:
    component_id: str
    shot_ids: tuple[str, ...]
    point_ids: tuple[str, ...]


class _UnionFind:
    def __init__(self, nodes: Iterable[str]) -> None:
        self.parent = {node: node for node in nodes}

    def find(self, node: str) -> str:
        parent = self.parent[node]
        if parent != node:
            self.parent[node] = self.find(parent)
        return self.parent[node]

    def union(self, left: str, right: str) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left != root_right:
            self.parent[root_right] = root_left


def connected_shot_components(
    *,
    shot_ids: Iterable[str],
    observations: Iterable[tuple[str, str]],
) -> tuple[ObservationGraphComponent, ...]:
    """Group shots by shared 3D points in the observation graph."""
    shots = tuple(sorted(set(shot_ids)))
    if not shots:
        return ()
    uf = _UnionFind(shots)
    for shot_id, _point_id in observations:
        uf.find(shot_id)
    point_to_shots: dict[str, set[str]] = {}
    for shot_id, point_id in observations:
        point_to_shots.setdefault(point_id, set()).add(shot_id)
    for members in point_to_shots.values():
        members_list = sorted(members)
        for index in range(1, len(members_list)):
            uf.union(members_list[0], members_list[index])

    grouped: dict[str, dict[str, set[str]]] = {}
    for shot_id, point_id in observations:
        root = uf.find(shot_id)
        bucket = grouped.setdefault(root, {"shots": set(), "points": set()})
        bucket["shots"].add(shot_id)
        bucket["points"].add(point_id)

    for shot_id in shots:
        grouped.setdefault(uf.find(shot_id), {"shots": {shot_id}, "points": set()})

    components: list[ObservationGraphComponent] = []
    for index, (_root, payload) in enumerate(sorted(grouped.items(), key=lambda item: min(item[1]["shots"]))):
        ordered_shots = tuple(sorted(payload["shots"]))
        ordered_points = tuple(sorted(payload["points"]))
        label = ordered_shots[0] if ordered_shots else f"component_{index}"
        components.append(
            ObservationGraphComponent(
                component_id=label,
                shot_ids=ordered_shots,
                point_ids=ordered_points,
            )
        )
    return tuple(components)


def gauge_fix_pairs_for_component(
    component: ObservationGraphComponent,
    *,
    scope_id: str,
    namespaced_shot_id,
) -> tuple[GaugeFixPair, ...]:
    if len(component.shot_ids) >= 2:
        origin = namespaced_shot_id(scope_id, component.shot_ids[0])
        scale = namespaced_shot_id(scope_id, component.shot_ids[1])
        return (GaugeFixPair(origin_shot=origin, scale_shot=scale),)
    return ()


def fixed_shots_for_component(
    component: ObservationGraphComponent,
    *,
    scope_id: str,
    namespaced_shot_id,
) -> frozenset[str]:
    if len(component.shot_ids) == 1:
        return frozenset({namespaced_shot_id(scope_id, component.shot_ids[0])})
    return frozenset()


def discover_joint_gauge_fixes(
    *,
    components: Iterable[tuple[str, Iterable[str], Iterable[tuple[str, str]]]],
    namespaced_shot_id,
) -> tuple[tuple[GaugeFixPair, ...], frozenset[str]]:
    """Discover gauge pairs and fixed single-shot instances for a joint solve."""
    pairs: list[GaugeFixPair] = []
    fixed: set[str] = set()
    for scope_id, shot_ids, observations in components:
        graph_components = connected_shot_components(
            shot_ids=shot_ids,
            observations=observations,
        )
        for graph_component in graph_components:
            pairs.extend(
                gauge_fix_pairs_for_component(
                    graph_component,
                    scope_id=scope_id,
                    namespaced_shot_id=namespaced_shot_id,
                )
            )
            fixed.update(
                fixed_shots_for_component(
                    graph_component,
                    scope_id=scope_id,
                    namespaced_shot_id=namespaced_shot_id,
                )
            )
    return tuple(pairs), frozenset(fixed)
