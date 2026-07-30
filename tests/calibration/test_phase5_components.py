from __future__ import annotations

from scene_recon.calibration.phase5_components import (
    connected_shot_components,
    discover_joint_gauge_fixes,
)


def test_connected_shot_components_split_disconnected_graph() -> None:
    components = connected_shot_components(
        shot_ids=("1", "2", "3", "4"),
        observations=(
            ("1", "p0"),
            ("2", "p0"),
            ("3", "p1"),
            ("4", "p1"),
        ),
    )
    assert len(components) == 2
    assert {tuple(component.shot_ids) for component in components} == {
        ("1", "2"),
        ("3", "4"),
    }


def test_discover_joint_gauge_fixes_handles_multi_bank_multi_component() -> None:
    pairs, fixed = discover_joint_gauge_fixes(
        components=[
            (
                "bank_a::comp_00",
                ["1", "2"],
                [("1", "p0"), ("2", "p0")],
            ),
            (
                "bank_a::comp_01",
                ["3"],
                [("3", "p1")],
            ),
            (
                "bank_b::comp_00",
                ["4", "5"],
                [("4", "p2"), ("5", "p2")],
            ),
        ],
        namespaced_shot_id=lambda scope, shot: f"{scope}::{shot}",
    )
    assert len(pairs) == 2
    assert fixed == frozenset({"bank_a::comp_01::3"})
    assert pairs[0].origin_shot.endswith("::1")
    assert pairs[0].scale_shot.endswith("::2")
