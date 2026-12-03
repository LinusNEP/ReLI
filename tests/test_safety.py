import math

from reli.config import ReLIConfig
from reli.safety import SafetyGuard
from reli.types import Action, Pose2D


def guard(**safety):
    cfg = ReLIConfig.model_validate(
        {
            "safety": {"workspace": {"x_min": -5, "x_max": 5, "y_min": -5, "y_max": 5}, **safety},
            "destinations": {"lab": {"x": 4, "y": 4}},
        }
    )
    return SafetyGuard(cfg)


def move(d, **kw):
    return Action("MOVE", {"distance": d, "direction": "forward", **kw})


def test_accepts_plan_inside_limits():
    r = guard().review(
        [move(2), Action("TURN", {"angle": 90, "direction": "left"}), move(1)], Pose2D()
    )
    assert r.ok
    assert math.isclose(r.rollout.end.x, 2.0) and math.isclose(r.rollout.end.y, 1.0)
    assert math.isclose(r.rollout.path_length_m, 3.0)


def test_rejects_whole_plan_on_one_violation():
    r = guard().review([move(1), move(1, speed=3.0)], Pose2D())
    assert not r.ok and "speed" in r.violations[0]
    assert len(r.actions) == 1  # the plan is not executed partially


def test_clamp_mode_adjusts():
    r = guard(on_violation="clamp").review([move(20)], Pose2D(-4, 0, 0))
    assert not r.ok  # clamped to 10 m but that still leaves the workspace
    r = guard(on_violation="clamp", max_distance_m=3).review([move(5)], Pose2D())
    assert r.ok and r.actions[0].params["distance"] == 3 and r.adjustments


def test_rollout_catches_combined_excursion():
    # Each step is legal on its own; together they leave the 10 x 10 m workspace.
    r = guard().review([move(4), move(4)], Pose2D())
    assert not r.ok and "workspace" in r.violations[0]


def test_rollout_arc_and_goals():
    g = guard()
    arc = Action("ARC", {"radius": 1.0, "angle": 180.0, "direction": "left"})
    r = g.review([arc], Pose2D())
    assert r.ok
    assert math.isclose(r.rollout.end.x, 0.0, abs_tol=1e-6)
    assert math.isclose(r.rollout.end.y, 2.0, abs_tol=1e-6)
    r = g.review([Action("GO_TO_COORDINATES", {"x": 9, "y": 0})], Pose2D())
    assert not r.ok
    r = g.review([Action("GO_TO_DESTINATION", {"destination": "lab"})], Pose2D())
    assert r.ok and math.isclose(r.rollout.end.x, 4)


def test_object_steps_are_unmodelled_and_goal_check():
    g = guard()
    r = g.review([Action("GO_TO_OBJECT", {"object": "chair"})], Pose2D())
    assert r.ok and r.rollout.unmodelled == ["1:GO_TO_OBJECT"]
    assert g.goal_allowed(1, 1) and not g.goal_allowed(6, 0)


def test_plan_length_and_whitelist():
    assert not guard(max_plan_steps=2).review([move(0.1)] * 3, Pose2D()).ok
    r = guard(allowed_actions=["MOVE"]).review([Action("WAIT", {"duration": 1})], Pose2D())
    assert not r.ok and "not allowed" in r.violations[0]
    assert guard(allowed_actions=["MOVE"]).review([Action("STOP")], Pose2D()).ok
