"""Visuo-lingual grounding pipeline.

camera frame ──► open-vocabulary proposals (SAM 3 / Grounding DINO / OWLv2 / YOLO-World)
             ──► mask-quality filter Q(M_i) >= tau_q
             ──► degradation weight Theta_i (low light, blur, truncation)
             ──► optional dual-encoder verification p(d_j | M_i), energy
             ──► target selection o*
             ──► depth (sensor, or monocular metric depth)
             ──► back-projection, camera -> base -> map, Kalman scene memory
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable

import numpy as np

from ..camera import Camera, CameraFrame
from ..config import ReLIConfig
from ..types import Pose2D, wrap_angle
from .base import Detector, GroundedObject, Grounder, Observation, Proposal, label_match
from .depth import MonocularDepth
from .geometry import (
    backproject,
    base_from_optical,
    base_to_map,
    degradation_vector,
    degradation_weight,
    mask_quality,
    region_centroid,
    region_depth,
    transform,
)
from .tracking import SceneMemory, Track
from .verifier import DualEncoderVerifier, masked_crop, select_scores

log = logging.getLogger(__name__)


def _unique(items: list[str]) -> list[str]:
    seen: dict[str, None] = {}
    for s in items:
        s = s.strip()
        if s and s.casefold() not in {k.casefold() for k in seen}:
            seen[s] = None
    return list(seen)


def track_to_object(t: Track, pose: Pose2D, now: float) -> GroundedObject:
    dx, dy = t.mean[0] - pose.x, t.mean[1] - pose.y
    return GroundedObject(
        label=t.label,
        score=t.score,
        position=t.mean.copy(),
        radius_m=t.radius_m,
        range_m=math.hypot(dx, dy),
        bearing_rad=wrap_angle(math.atan2(dy, dx) - pose.yaw),
        source="memory",
        age_s=now - t.last_seen,
    )


class VisionGrounder(Grounder):
    def __init__(
        self,
        cfg: ReLIConfig,
        camera: Camera,
        pose: Callable[[], Pose2D],
        detector: Detector,
        verifier: DualEncoderVerifier | None = None,
        monocular: MonocularDepth | None = None,
        memory: SceneMemory | None = None,
    ):
        self.cfg = cfg
        self.p = cfg.perception
        self.camera = camera
        self.pose = pose
        self.detector = detector
        self.verifier = verifier
        self.monocular = monocular
        self.memory = memory or SceneMemory(cfg.perception.tracking)
        self.T_base_opt = base_from_optical(cfg.camera.extrinsics)
        self._lock = threading.Lock()

    # ----------------------------------------------------------- interface
    def frame(self) -> np.ndarray | None:
        f = self.camera.read()
        return None if f is None else f.image

    def observe(self, queries: list[str] | None = None) -> Observation:
        frame = self.camera.read()
        if frame is None:
            return Observation(None, [])
        prompts = _unique(list(queries) if queries else list(self.p.vocabulary))
        pose = self.pose()
        with self._lock:
            proposals = self.detector.detect(frame.image, prompts)
            objects = self._ground(
                frame,
                proposals,
                prompts,
                pose,
                query=prompts[0] if queries and len(prompts) == 1 else None,
            )
        for o in objects:
            if o.position is not None and o.range_m is not None:
                self.memory.update(o.label, o.position, o.range_m, o.score, o.radius_m)
        return Observation(frame.image, objects)

    def locate(self, query: str) -> GroundedObject | None:
        obs = self.observe([query])
        if obs.objects:
            return obs.objects[0]  # already sorted by the Eq. 9 score
        remembered = self.remembered(query)
        return remembered[0] if remembered else None

    def remembered(self, query: str | None = None) -> list[GroundedObject]:
        pose, now = self.pose(), self.memory.clock()
        return [track_to_object(t, pose, now) for t in self.memory.query(query)]

    # ------------------------------------------------------------ pipeline
    def _ground(
        self,
        frame: CameraFrame,
        proposals: list[Proposal],
        prompts: list[str],
        pose: Pose2D,
        query: str | None,
    ) -> list[GroundedObject]:
        image = frame.image
        kept = []
        for prop in proposals:
            q = mask_quality(prop.mask) if prop.mask is not None else 1.0
            if q >= self.p.mask_quality_threshold:
                kept.append((prop, q))
        if not kept:
            return []

        theta = np.array(
            [
                degradation_weight(
                    degradation_vector(image, prop.box, prop.mask, self.p.degradation),
                    self.p.degradation.beta,
                )
                for prop, _ in kept
            ]
        )
        det = np.array([prop.score for prop, _ in kept])
        evidence: list[dict] = [
            {"detector": float(prop.score), "mask_quality": q, "theta": float(t)}
            for (prop, q), t in zip(kept, theta, strict=True)
        ]
        scores = theta * det
        keep = np.ones(len(kept), dtype=bool)

        if self.verifier is not None:
            labels = _unique([*prompts, *self.p.vocabulary])
            crops = [
                masked_crop(image, prop.box, prop.mask, self.verifier.cfg.crop_margin)
                for prop, _ in kept
            ]
            if query is not None:
                v = self.verifier.score(crops, labels, query)
                scores = select_scores(v["probs"], v["label_sim"], theta, det)
            else:
                # Scene scan: each region is scored against the prompt that produced it.
                v = self.verifier.score(crops, labels, labels[0])
                idx = [
                    max(
                        range(len(labels)),
                        key=lambda j, lbl=prop.label: label_match(lbl, labels[j]),
                    )
                    for prop, _ in kept
                ]
                p_own = v["probs"][np.arange(len(kept)), idx]
                scores = theta * det * p_own
            thr = self.verifier.cfg.energy_threshold
            if thr is not None:
                keep &= v["energy"] <= thr
            for i, ev in enumerate(evidence):
                ev["energy"] = float(v["energy"][i])
                ev["p_max"] = float(v["probs"][i].max())

        depth = frame.depth
        if depth is None and self.monocular is not None:
            try:
                depth = self.monocular.estimate(image)
            except Exception:  # objects stay usable without range
                log.exception("Monocular depth failed")

        objects = []
        for i, (prop, _) in enumerate(kept):
            if not keep[i]:
                continue
            obj = GroundedObject(
                prop.label, float(scores[i]), prop.box, prop.mask, evidence=evidence[i]
            )
            if depth is not None:
                self._localise(obj, depth, frame, pose)
            objects.append(obj)
        objects.sort(key=lambda o: o.score, reverse=True)
        return objects

    def _localise(
        self, obj: GroundedObject, depth: np.ndarray, frame: CameraFrame, pose: Pose2D
    ) -> None:
        assert obj.box is not None
        z = region_depth(depth, obj.box, obj.mask, self.p.depth)
        if z is None:
            return
        u, v = region_centroid(obj.box, obj.mask)
        K = frame.intrinsics
        p_base = transform(self.T_base_opt, backproject(u, v, z, K))
        obj.position = base_to_map(p_base, pose)
        obj.range_m = float(math.hypot(p_base[0], p_base[1]))
        obj.bearing_rad = float(math.atan2(p_base[1], p_base[0]))
        obj.radius_m = 0.5 * (obj.box[2] - obj.box[0]) * z / K.fx


class SimGrounder(Grounder):
    """Ground-truth perception for the simulator: objects from ``robot.sim.objects``
    are visible inside the configured field of view and range."""

    def __init__(
        self, cfg: ReLIConfig, pose: Callable[[], Pose2D], memory: SceneMemory | None = None
    ):
        self.cfg = cfg
        self.sim = cfg.robot.sim
        self.pose = pose
        self.memory = memory or SceneMemory(cfg.perception.tracking)

    def observe(self, queries: list[str] | None = None) -> Observation:
        pose = self.pose()
        found = []
        for o in self.sim.objects:
            dx, dy = o.x - pose.x, o.y - pose.y
            rng, bearing = math.hypot(dx, dy), wrap_angle(math.atan2(dy, dx) - pose.yaw)
            if rng > self.sim.max_range_m or abs(bearing) > math.radians(self.sim.fov_deg) / 2:
                continue
            score = max((label_match(q, o.label) for q in queries), default=0.0) if queries else 1.0
            if score <= 0:
                continue
            position = np.array([o.x, o.y, o.z])
            found.append(
                GroundedObject(
                    o.label,
                    score,
                    position=position,
                    radius_m=o.radius,
                    range_m=rng,
                    bearing_rad=bearing,
                    source="sim",
                )
            )
            self.memory.update(o.label, position, rng, score, o.radius)
        found.sort(key=lambda g: (g.score, -(g.range_m or 0.0)), reverse=True)
        return Observation(None, found)

    def locate(self, query: str) -> GroundedObject | None:
        obs = self.observe([query])
        if obs.objects:
            return obs.objects[0]
        remembered = self.remembered(query)
        return remembered[0] if remembered else None

    def remembered(self, query: str | None = None) -> list[GroundedObject]:
        pose, now = self.pose(), self.memory.clock()
        return [track_to_object(t, pose, now) for t in self.memory.query(query)]
