import base64
import math

import numpy as np
import pytest

from reli.robot.rosbridge import decode_image, quaternion_from_yaw, yaw_from_quaternion


def test_quaternion_roundtrip():
    for yaw in (-3.0, -1.0, 0.0, 0.5, 3.1):
        assert yaw_from_quaternion(quaternion_from_yaw(yaw)) == pytest.approx(yaw)
    assert yaw_from_quaternion(
        {"x": 0, "y": 0, "z": math.sin(math.pi / 4), "w": math.cos(math.pi / 4)}
    ) == pytest.approx(math.pi / 2)


def _msg(arr: np.ndarray, encoding: str, pad: int = 0) -> dict:
    h, w = arr.shape[:2]
    rows = arr.reshape(h, -1).view(np.uint8)
    step = rows.shape[1] + pad
    data = np.zeros((h, step), np.uint8)
    data[:, : rows.shape[1]] = rows
    return {
        "height": h,
        "width": w,
        "encoding": encoding,
        "is_bigendian": 0,
        "step": step,
        "data": base64.b64encode(data.tobytes()).decode(),
    }


def test_decode_depth_and_colour_with_row_padding():
    depth = (np.arange(12, dtype=np.uint16) * 100).reshape(3, 4)
    out = decode_image(_msg(depth, "16UC1", pad=4))
    assert out.dtype == np.uint16 and np.array_equal(out, depth)
    rgb = np.random.default_rng(1).integers(0, 255, (2, 3, 3), dtype=np.uint8)
    assert np.array_equal(decode_image(_msg(rgb, "rgb8", pad=2)), rgb)
    f = np.linspace(0.5, 3.0, 6, dtype=np.float32).reshape(2, 3)
    assert np.allclose(decode_image(_msg(f, "32FC1")), f)
    with pytest.raises(ValueError):
        decode_image({**_msg(depth, "16UC1"), "encoding": "yuv422"})
