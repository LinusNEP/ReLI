"""Visuo-lingual perception and object grounding."""

from __future__ import annotations

import logging
from collections.abc import Callable

from ..camera import Camera
from ..config import ReLIConfig
from ..types import Pose2D
from .base import Detector, GroundedObject, Grounder, Observation, Proposal
from .tracking import SceneMemory

__all__ = [
    "Detector",
    "GroundedObject",
    "Grounder",
    "Observation",
    "Proposal",
    "SceneMemory",
    "build_grounder",
]

log = logging.getLogger(__name__)


def build_grounder(
    cfg: ReLIConfig, pose: Callable[[], Pose2D], camera: Camera | None
) -> Grounder | None:
    """Create the grounder for this configuration (None when there is no perception)."""
    p = cfg.perception
    if not p.enabled:
        return None
    if p.detector == "sim":
        from .grounder import SimGrounder

        return SimGrounder(cfg, pose)
    if camera is None:
        log.warning(
            "perception.detector is '%s' but no camera is configured; object actions are disabled.",
            p.detector,
        )
        return None

    from .depth import MonocularDepth
    from .detectors import build_detector, resolve_device
    from .grounder import VisionGrounder
    from .verifier import DualEncoderVerifier

    device = resolve_device(p.device)
    verifier = DualEncoderVerifier(p.verifier, device) if p.verifier.model else None
    mono = None
    if p.depth.monocular_model and not camera.has_depth:
        mono = MonocularDepth(p.depth.monocular_model, device)
    return VisionGrounder(cfg, camera, pose, build_detector(p), verifier, mono)
