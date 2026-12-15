"""Region ODM v2 (`region-odm-v2`) — stock OpenDroneMap GPU pipeline.

Canonical implementation lives here. ``tools/odm_v2/`` provides thin CLI wrappers
that mount this package into the container as ``/runner``.
"""

STAGES = [
    "prep",
    "sparse",
    "selfcal",
    "gate",
    "geolock",
    "undistort",
    "dense",
    "mesh_ortho",
    "calibrate_outputs",
    "provenance",
    "quality",
    "synthetic_flights",
    "publish_viewer",
]

# Stock image that supersedes the never-published 3.6.0-gpu tag.
DEFAULT_DOCKER_IMAGE = "opendronemap/odm:3.6.1-gpu"
DEFAULT_DOCKER_DIGEST = "sha256:b53124846c00846fb05cc484fb61a314e55b19ae498e596446f4b82e02abb6d1"
DEFAULT_DOCKER_IMAGE_PIN = f"{DEFAULT_DOCKER_IMAGE}@{DEFAULT_DOCKER_DIGEST}"

__all__ = [
    "STAGES",
    "DEFAULT_DOCKER_IMAGE",
    "DEFAULT_DOCKER_DIGEST",
    "DEFAULT_DOCKER_IMAGE_PIN",
]
