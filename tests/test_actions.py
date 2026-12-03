import json

import pytest

from reli.actions import Catalog, expand, is_motion
from reli.types import Action


@pytest.fixture
def catalog():
    return Catalog({"camera"}, ["kitchen", "office"])


def test_catalog_respects_capabilities():
    bare = Catalog()
    assert "GO_TO_OBJECT" not in bare and "DESCRIBE_SCENE" not in bare
    assert "GO_TO_DESTINATION" not in bare  # no destinations configured
    assert "MOVE" in bare and "STOP" in bare
    assert "GO_TO_DESTINATION" in Catalog(destinations=["kitchen"])


def test_allowed_actions_always_keeps_stop():
    c = Catalog(allowed=["MOVE"])
    assert set(c.specs) == {"MOVE", "STOP"}


def test_schema_is_strict(catalog):
    schema = catalog.turn_schema()
    json.dumps(schema)
    assert schema["additionalProperties"] is False
    for variant in schema["properties"]["actions"]["items"]["anyOf"]:
        assert variant["additionalProperties"] is False
        assert set(variant["required"]) == set(variant["properties"])
    dest = next(
        v
        for v in schema["properties"]["actions"]["items"]["anyOf"]
        if v["properties"]["action"]["enum"] == ["GO_TO_DESTINATION"]
    )
    assert dest["properties"]["destination"]["enum"] == ["kitchen", "office"]


def test_validate_coerces_and_defaults(catalog):
    actions, errors = catalog.validate(
        [
            {"action": "move", "distance": "1,5", "direction": "Forward", "speed": None},
            {"action": "TURN", "angle": 90},
            {"action": "GO_TO_DESTINATION", "destination": "Kitchen"},
        ]
    )
    assert errors == []
    assert actions[0] == Action("MOVE", {"distance": 1.5, "direction": "forward"})
    assert actions[1].params["direction"] == "left"
    assert actions[2].params["destination"] == "kitchen"


@pytest.mark.parametrize(
    "item, fragment",
    [
        ({"action": "FLY"}, "unknown action"),
        ({"action": "MOVE"}, "missing required 'distance'"),
        ({"action": "MOVE", "distance": -1}, "must be >= 0.0"),
        ({"action": "MOVE", "distance": True}, "boolean"),
        ({"action": "MOVE", "distance": "far"}, "must be a number"),
        ({"action": "MOVE", "distance": 1, "colour": "red"}, "unknown parameter"),
        ({"action": "POLYGON", "sides": 2.5, "side_length": 1}, "integer"),
        ({"action": "GO_TO_DESTINATION", "destination": "moon"}, "must be one of"),
        ({"action": "ARC", "radius": 0}, "must be > 0.0"),
    ],
)
def test_validate_reports_errors(catalog, item, fragment):
    actions, errors = catalog.validate([item])
    assert actions == []
    assert fragment in errors[0]


def test_validate_rejects_non_list(catalog):
    assert catalog.validate({"action": "STOP"}) == ([], ["'actions' must be an array"])


def test_expand_polygon_and_rectangle(catalog):
    actions, _ = catalog.validate(
        [
            {"action": "POLYGON", "sides": 3, "side_length": 2, "direction": "right"},
            {"action": "RECTANGLE", "length": 2, "width": 1},
            {"action": "REPORT_POSE"},
        ]
    )
    prims = expand(actions)
    assert len(prims) == 6 + 8 + 1
    assert prims[1] == Action("TURN", {"angle": 120.0, "direction": "right", "angular_speed": None})
    assert [p.params.get("distance") for p in prims[6:14:2]] == [2.0, 1.0, 2.0, 1.0]
    assert prims[-1].name == "REPORT_POSE"


def test_is_motion():
    assert is_motion([Action("REPORT_POSE"), Action("MOVE", {"distance": 1})])
    assert not is_motion([Action("REPORT_POSE"), Action("STOP")])


def test_describe_lists_every_action(catalog):
    text = catalog.describe()
    for name in catalog.specs:
        assert f"- {name}:" in text
