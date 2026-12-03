"""Robot back-ends."""

from __future__ import annotations

from dataclasses import dataclass

from ..camera import Camera, build_camera
from ..config import ReLIConfig
from .base import MotionResult, Robot

__all__ = ["MotionResult", "Robot", "RobotBundle", "build_robot"]


@dataclass
class RobotBundle:
    robot: Robot
    camera: Camera | None
    connection: object | None = None  # RosbridgeConnection when using rosbridge


def build_robot(cfg: ReLIConfig) -> RobotBundle:
    """Robot and camera for this configuration."""
    if cfg.robot.backend == "sim":
        from .sim import SimRobot

        if cfg.camera.source == "robot":
            raise ValueError("camera.source 'robot' needs robot.backend 'rosbridge'")
        return RobotBundle(SimRobot(cfg.robot), build_camera(cfg.camera))

    try:
        import roslibpy  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise ImportError("robot.backend 'rosbridge' needs: pip install 'reli-robot[ros]'") from exc
    from .rosbridge import RosbridgeCamera, RosbridgeConnection, RosbridgeRobot

    conn = RosbridgeConnection(cfg.robot.rosbridge)
    camera = (
        RosbridgeCamera(cfg.camera, conn)
        if cfg.camera.source == "robot"
        else build_camera(cfg.camera)
    )
    return RobotBundle(RosbridgeRobot(cfg.robot, conn), camera, conn)
