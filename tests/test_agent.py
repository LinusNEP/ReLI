import json
import math

import pytest

from conftest import FakeProvider, turn, wait_idle
from reli.types import Pose2D

MOVE1 = {"action": "MOVE", "distance": 1, "direction": "forward", "speed": None}
TURN90 = {"action": "TURN", "angle": 90, "direction": "left", "angular_speed": None}


def responses(events):
    return [e.text for e in events if e.kind == "response"]


def test_conversation_turn_replies_in_users_language(make_agent):
    p = FakeProvider({"wer bist du?": turn("de", "converse", "Ich bin ein Roboter.")})
    agent, events = make_agent(p)
    r = agent.handle("wer bist du?")
    assert r.outcome == "replied" and agent.language == "de"
    assert responses(events) == ["Ich bin ein Roboter."]
    assert events[0].language == "de"


def test_single_step_executes_without_consent(make_agent):
    agent, events = make_agent(FakeProvider({"go": turn(actions=[MOVE1])}))
    assert agent.handle("go").outcome == "executing"
    wait_idle(agent)
    assert agent.robot.pose().x == pytest.approx(1.0, abs=0.01)
    assert "I moved forward 1 m." in responses(events)


def test_multi_step_plan_waits_for_consent(make_agent):
    p = FakeProvider(
        {
            "square": turn(
                reply="Square.",
                actions=[
                    {
                        "action": "POLYGON",
                        "sides": 4,
                        "side_length": 1,
                        "direction": "left",
                        "speed": None,
                    },
                    {"action": "REPORT_POSE"},
                ],
            )
        }
    )
    agent, events = make_agent(p)
    r = agent.handle("square")
    assert r.outcome == "awaiting_consent" and agent.awaiting_consent
    assert len(r.primitives) == 9
    assert "Expected end pose: x=0 m, y=0 m" in responses(events)[-1]
    assert agent.robot.pose().x == 0  # nothing moved yet
    r = agent.handle("Ja")  # template match, no model call
    assert r.outcome == "executing"
    wait_idle(agent)
    p0 = agent.robot.pose()
    assert math.hypot(p0.x, p0.y) < 0.05


def test_consent_denied_and_superseded(make_agent):
    p = FakeProvider(
        {
            "two": turn(actions=[MOVE1, TURN90]),
            "instead turn": turn(actions=[TURN90]),
        }
    )
    agent, events = make_agent(p)
    agent.handle("two")
    assert agent.handle("nope").outcome == "cancelled"
    assert responses(events)[-1] == "Okay, I cancelled the plan."
    agent.handle("two")
    # Not a yes/no answer: the classifier says unclear and the text is a new instruction.
    p.default = {"decision": "unclear"}
    r = agent.handle("instead turn")
    assert r.outcome == "executing" and [a.name for a in r.primitives] == ["TURN"]


def test_safety_rejection_is_reported(make_agent):
    p = FakeProvider({"far": turn(actions=[{**MOVE1, "distance": 50}])})
    agent, events = make_agent(p)
    r = agent.handle("far")
    assert r.outcome == "rejected"
    assert responses(events)[-1].startswith("I cannot do that safely")


def test_stop_phrase_bypasses_the_model(make_agent):
    p = FakeProvider()
    agent, events = make_agent(p)
    assert agent.handle("STOP!").outcome == "stopped"
    assert p.calls == []
    assert responses(events) == ["I stopped."]


def test_repair_then_success(make_agent):
    outputs = iter(
        [
            json.dumps(turn(actions=[{"action": "MOVE"}])),  # missing distance
            json.dumps(turn(actions=[MOVE1])),
        ]
    )
    p = FakeProvider(lambda system, messages, schema: next(outputs))
    agent, _ = make_agent(p)
    r = agent.handle("move a bit")
    assert r.plan.repaired and r.plan.usable and r.outcome == "executing"
    assert "missing required 'distance'" in p.calls[1][1][-1].content


def test_unusable_output_asks_to_rephrase(make_agent):
    p = FakeProvider(lambda s, m, schema: "I am not JSON")
    agent, events = make_agent(p)
    assert agent.handle("??").outcome == "error"
    assert "rephrase" in responses(events)[-1]


def test_go_to_object_stops_in_front(make_agent):
    p = FakeProvider(
        {
            "chair": turn(
                actions=[
                    {
                        "action": "GO_TO_OBJECT",
                        "object": "chair",
                        "approach_distance": None,
                        "speed": None,
                    }
                ]
            )
        }
    )
    agent, events = make_agent(p)
    agent.handle("chair")
    wait_idle(agent)
    pose = agent.robot.pose()
    # chair at (3, 0) with radius 0.3; default stand-off 0.6 m from its surface
    assert pose.x == pytest.approx(2.1, abs=0.1) and abs(pose.y) < 0.05
    assert "I am now in front of the chair." in responses(events)


def test_object_search_turns_until_found(make_agent):
    p = FakeProvider({"cup": turn(actions=[{"action": "FACE_OBJECT", "object": "red cup"}])})
    agent, events = make_agent(p)
    agent.handle("cup")  # the cup at (0, 2) is outside the initial 70 deg field of view
    wait_idle(agent)
    assert agent.robot.pose().yaw_deg == pytest.approx(90, abs=1)
    assert "Looking around for the red cup..." in responses(events)


def test_query_actions_and_history(make_agent):
    p = FakeProvider(
        {
            "where": turn(
                actions=[{"action": "REPORT_POSE"}, {"action": "LOCATE_OBJECTS", "object": None}]
            )
        }
    )
    agent, events = make_agent(p)
    agent.handle("where")
    wait_idle(agent)
    out = responses(events)
    assert "I am at x=0 m, y=0 m, heading 0 degrees." in out
    assert any(t.startswith("I can see: chair") for t in out)
    assert len(agent.history) == 2


def test_language_fixed_per_turn(make_agent):
    p = FakeProvider({"hola": turn("en", "converse", "Hola.")})
    agent, _ = make_agent(p)
    agent.handle("hola", language="es")
    assert agent.language == "es"
    assert 'fixed to "es"' in p.calls[0][0]


def test_interaction_log_written(make_agent, cfg):
    agent, _ = make_agent(FakeProvider({"go": turn(actions=[MOVE1])}))
    agent.handle("go")
    wait_idle(agent)
    lines = agent.journal.path.read_text().splitlines()
    records = [json.loads(line) for line in lines]
    turns = [r for r in records if r["type"] == "turn"]
    assert len(turns) == 1 and turns[0]["response_time_s"] is not None
    assert any(r["type"] == "execution" and r["success"] for r in records)


def test_progress_messages_keep_the_language_of_their_plan(make_agent):
    p = FakeProvider(
        {
            "vor": turn("de", reply="Los.", actions=[MOVE1]),
            "位置": turn("zh-Hans", reply="好的。", actions=[{"action": "REPORT_POSE"}]),
        }
    )
    agent, events = make_agent(p)
    agent.handle("vor")
    wait_idle(agent)
    agent.handle("位置")
    wait_idle(agent)
    by_text = {e.text: e.language for e in events if e.kind == "response"}
    assert by_text["I moved forward 1 m."] == "de"
    assert by_text["I am at x=1 m, y=0 m, heading 0 degrees."] == "zh-Hans"


def test_confirmed_plan_is_rechecked_and_pending_plans_expire(make_agent, cfg):
    p = FakeProvider({"two": turn(actions=[{**MOVE1, "distance": 4}, TURN90])})
    agent, events = make_agent(p)
    agent.handle("two")
    agent.robot.set_pose(Pose2D(8.0, 0.0, 0.0))  # the robot moved in the meantime
    r = agent.handle("yes")
    assert r.outcome == "rejected" and "workspace" in responses(events)[-1]

    cfg.consent.timeout_s = 1e-6
    agent.handle("two")
    p.default = turn("en", "converse", "Hello again.")
    r = agent.handle("yes")  # the plan expired, so "yes" is just a new message
    assert r.outcome == "replied" and responses(events)[-1] == "Hello again."
