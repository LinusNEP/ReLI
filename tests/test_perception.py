import math

import numpy as np
import pytest

from reli.config import DegradationConfig, DepthConfig, Extrinsics, Intrinsics, TrackingConfig
from reli.perception.base import label_match
from reli.perception.geometry import (
    backproject,
    base_from_optical,
    base_to_map,
    degradation_vector,
    degradation_weight,
    intrinsics_from_fov,
    mask_quality,
    region_depth,
    transform,
)
from reli.perception.tracking import SceneMemory
from reli.perception.verifier import energy, masked_crop, select_scores, softmax
from reli.types import Pose2D

K = Intrinsics(fx=500, fy=500, cx=320, cy=240)


def test_optical_to_base_axes():
    T = base_from_optical(Extrinsics(x=0.1, z=0.5))
    # A point 2 m in front of the camera, 0.5 m to the right in the image (+x optical).
    p = transform(T, np.array([0.5, 0.0, 2.0]))
    assert p == pytest.approx([2.1, -0.5, 0.5])  # forward, right is -y in REP 103, up


def test_pitched_camera():
    T = base_from_optical(Extrinsics(pitch_deg=30))  # tilted down
    p = transform(T, np.array([0.0, 0.0, 1.0]))  # along the optical axis
    assert p[0] == pytest.approx(math.cos(math.radians(30)))
    assert p[2] == pytest.approx(-math.sin(math.radians(30)))


def test_backproject_and_map():
    p = backproject(320 + 50, 240, 2.0, K)
    assert p == pytest.approx([0.2, 0.0, 2.0])
    m = base_to_map(np.array([1.0, 0.0, 0.0]), Pose2D(1.0, 1.0, math.pi / 2))
    assert m == pytest.approx([1.0, 2.0, 0.0])


def test_intrinsics_from_fov():
    k = intrinsics_from_fov(640, 480, 90.0)
    assert k.fx == pytest.approx(320.0) and k.cx == 320 and k.cy == 240


def test_mask_quality_solid_vs_ragged():
    solid = np.zeros((50, 50), bool)
    solid[10:40, 5:45] = True
    assert mask_quality(solid) == pytest.approx(1.0)
    ring = np.zeros((50, 50), bool)
    ring[10:40, 10:40] = True
    ring[13:37, 13:37] = False
    assert mask_quality(ring) < 0.5
    assert mask_quality(np.zeros((5, 5), bool)) == 0.0


def test_degradation_dark_and_blurred_regions_are_down_weighted():
    rng = np.random.default_rng(0)
    sharp = rng.integers(0, 255, (100, 100, 3), dtype=np.uint8)
    flat_dark = np.full((100, 100, 3), 10, np.uint8)
    cfg = DegradationConfig()
    box = (20, 20, 80, 80)
    w_sharp = degradation_weight(degradation_vector(sharp, box, None, cfg), 1.0)
    w_dark = degradation_weight(degradation_vector(flat_dark, box, None, cfg), 1.0)
    assert w_sharp > 0.9 and w_dark < 0.3
    omega = degradation_vector(sharp, (0, 20, 50, 80), None, cfg)
    assert omega[2] > 0  # touches the image border -> truncated


def test_region_depth_median_near_centroid():
    depth = np.full((100, 100), 3.0, np.float32)
    depth[45:55, 45:55] = np.nan  # holes at the centre
    depth[40:60, 40:60][np.isfinite(depth[40:60, 40:60])] = 2.0
    z = region_depth(depth, (30, 30, 70, 70), None, DepthConfig(window_px=10))
    assert z == pytest.approx(2.0)
    mask = np.zeros((100, 100), bool)
    mask[0:10, 0:10] = True
    z = region_depth(depth, (0, 0, 10, 10), mask, DepthConfig())
    assert z == pytest.approx(3.0)
    assert region_depth(np.zeros((10, 10)), (0, 0, 10, 10), None, DepthConfig()) is None


def test_softmax_energy_and_selection():
    logits = np.array([[10.0, 0.0], [0.0, 0.0]])
    p = softmax(logits)
    assert p[0, 0] > 0.99 and p[1] == pytest.approx([0.5, 0.5])
    e = energy(logits)
    assert e[0] < e[1]  # confident region has lower energy
    assert e[1] == pytest.approx(-math.log(2.0))
    scores = select_scores(
        p, np.array([1.0, 0.2]), theta=np.array([0.5, 1.0]), det_scores=np.array([0.9, 0.9])
    )
    assert scores[0] == pytest.approx(0.5 * 0.9 * p[0, 0])
    assert scores[1] == pytest.approx(0.9 * 0.5)


def test_masked_crop_fills_background():
    img = np.zeros((20, 20, 3), np.uint8)
    img[5:10, 5:10] = 200
    mask = np.zeros((20, 20), bool)
    mask[5:10, 5:10] = True
    crop = masked_crop(img, (5, 5, 10, 10), mask, margin=0.2)
    assert crop.min() == 200


def test_label_match():
    assert label_match("chairs", "the chair") == 1.0
    assert label_match("red chair", "chair") == 0.5
    assert label_match("cup", "table") == 0.0


def test_scene_memory_kalman_fusion():
    t = [0.0]
    mem = SceneMemory(TrackingConfig(ttl_s=10), clock=lambda: t[0])
    mem.update("chair", np.array([2.0, 0.0, 0.0]), range_m=2.0, score=0.8)
    t[0] = 1.0
    track = mem.update("chair", np.array([2.2, 0.0, 0.0]), range_m=2.0, score=0.9)
    assert 2.0 < track.mean[0] < 2.2 and track.hits == 2
    mem.update("chair", np.array([5.0, 0.0, 0.0]), range_m=5.0, score=0.9)  # outside gate
    assert len(mem.query("chair")) == 2
    assert mem.query("table") == []
    t[0] = 20.0
    assert mem.query() == []  # expired
