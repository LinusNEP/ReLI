"""Camera sources. All of them deliver BGR images and depth in metres (float32)."""

from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from .config import CameraConfig, Intrinsics
from .perception.geometry import intrinsics_from_fov

log = logging.getLogger(__name__)


@dataclass
class CameraFrame:
    image: np.ndarray  # HxWx3 uint8, BGR
    depth: np.ndarray | None  # HxW float32, metres (NaN/0 = invalid)
    intrinsics: Intrinsics
    stamp: float


class Camera(ABC):
    has_depth: bool = False  # True if frames carry metric depth

    def __init__(self, cfg: CameraConfig):
        self.cfg = cfg

    @abstractmethod
    def read(self) -> CameraFrame | None:
        """Latest frame, or None if none is available yet."""

    def intrinsics_for(
        self, width: int, height: int, driver: Intrinsics | None = None
    ) -> Intrinsics:
        """Configured intrinsics win, then the driver's, then an estimate from the FOV."""
        return (
            self.cfg.intrinsics or driver or intrinsics_from_fov(width, height, self.cfg.hfov_deg)
        )

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release the device."""


class WebcamCamera(Camera):
    def __init__(self, cfg: CameraConfig):
        super().__init__(cfg)
        import cv2

        self._cap = cv2.VideoCapture(cfg.webcam_index)
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open webcam {cfg.webcam_index}")
        self._lock = threading.Lock()

    def read(self) -> CameraFrame | None:
        with self._lock:
            ok, frame = self._cap.read()
        if not ok:
            return None
        h, w = frame.shape[:2]
        return CameraFrame(frame, None, self.intrinsics_for(w, h), time.time())

    def close(self) -> None:
        self._cap.release()


class RealSenseCamera(Camera):
    """Intel RealSense over USB, depth aligned to colour (no ROS needed)."""

    has_depth = True

    def __init__(self, cfg: CameraConfig):
        super().__init__(cfg)
        import pyrealsense2 as rs

        rcfg = rs.config()
        s = cfg.realsense
        rcfg.enable_stream(rs.stream.color, s.width, s.height, rs.format.bgr8, s.fps)
        rcfg.enable_stream(rs.stream.depth, s.width, s.height, rs.format.z16, s.fps)
        self._pipe = rs.pipeline()
        profile = self._pipe.start(rcfg)
        self._align = rs.align(rs.stream.color)
        self._scale = float(profile.get_device().first_depth_sensor().get_depth_scale())
        i = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self._K = Intrinsics(fx=i.fx, fy=i.fy, cx=i.ppx, cy=i.ppy)
        self._lock = threading.Lock()

    def read(self) -> CameraFrame | None:
        with self._lock:
            frames = self._align.process(self._pipe.wait_for_frames())
        color, depth = frames.get_color_frame(), frames.get_depth_frame()
        if not color:
            return None
        image = np.asanyarray(color.get_data()).copy()
        depth_m = (
            np.asanyarray(depth.get_data()).astype(np.float32) * self._scale if depth else None
        )
        h, w = image.shape[:2]
        return CameraFrame(image, depth_m, self.intrinsics_for(w, h, self._K), time.time())

    def close(self) -> None:
        self._pipe.stop()


def build_camera(cfg: CameraConfig) -> Camera | None:
    """Local camera from the configuration (``robot`` cameras come from the robot)."""
    if cfg.source == "webcam":
        return WebcamCamera(cfg)
    if cfg.source == "realsense":
        return RealSenseCamera(cfg)
    return None
