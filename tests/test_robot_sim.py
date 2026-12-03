import math
import threading

import pytest

from reli.config import ReLIConfig
from reli.robot.sim import SimRobot


@pytest.fixture
def robot():
    cfg = ReLIConfig()
    cfg.robot.sim.realtime_factor = 0
    return SimRobot(cfg.robot)


def test_move_and_turn_closed_loop(robot):
    assert robot.move(2.0, 0.4).success
    assert robot.pose().x == pytest.approx(2.0, abs=0.01)
    assert robot.turn(math.radians(90), math.radians(30)).success
    assert robot.pose().yaw_deg == pytest.approx(90, abs=0.5)
    assert robot.move(-1.0, 0.4).success
    assert robot.pose().y == pytest.approx(-1.0, abs=0.01)


def test_turn_more_than_a_full_circle(robot):
    assert robot.turn(math.radians(-720), math.radians(90)).success
    assert robot.pose().yaw_deg == pytest.approx(0, abs=0.5)


def test_full_circle_arc_returns_to_start(robot):
    assert robot.arc(1.0, 2 * math.pi, 0.3, left=True).success
    p = robot.pose()
    assert math.hypot(p.x, p.y) < 0.02


def test_navigate_to_with_final_heading(robot):
    assert robot.navigate_to(-3.0, 4.0, math.radians(45), 0.5).success
    p = robot.pose()
    assert math.hypot(p.x + 3, p.y - 4) <= robot.control.goal_tolerance_m
    assert p.yaw_deg == pytest.approx(45, abs=1)


def test_cancel_interrupts_motion(robot):
    cancel = threading.Event()
    cancel.set()
    res = robot.move(5.0, 0.5, cancel)
    assert not res.success and res.reason == "cancelled"
    assert robot.pose().x == pytest.approx(0.0)


def test_wait_uses_simulated_time(robot):
    t0 = robot._now()
    assert robot.wait(30.0).success
    assert robot._now() - t0 == pytest.approx(30.0, abs=0.1)
