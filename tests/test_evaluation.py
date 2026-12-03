import json
import math

from conftest import FakeProvider, turn
from reli.evaluation import Tolerance, evaluate, plans_match, summarise
from reli.types import Action


def move(d, **kw):
    return Action("MOVE", {"distance": d, "direction": "forward", **kw})


def test_plans_match_tolerant_vs_strict():
    tol = Tolerance()
    gold = [move(2.0)]
    assert plans_match([move(2.03, speed=0.3)], gold, tol, strict=False)
    assert not plans_match([move(2.03)], gold, tol, strict=True)
    assert not plans_match([move(2.5)], gold, tol, strict=False)
    square = [Action("POLYGON", {"sides": 4, "side_length": 1.0, "direction": "left"})]
    explicit = [
        a
        for _ in range(4)
        for a in (
            move(1.0),
            Action("TURN", {"angle": 90.0, "direction": "left", "angular_speed": None}),
        )
    ]
    assert plans_match(explicit, square, tol, strict=False)  # compared after expansion P


def test_evaluate_ipa_tsr_art(cfg):
    items = [
        {
            "id": "a",
            "language": "de",
            "tier": "HRL",
            "text": "zwei meter",
            "gold": [{"action": "MOVE", "distance": 2}],
        },
        {
            "id": "b",
            "language": "sw",
            "tier": "LRL",
            "text": "jikoni",
            "gold": [{"action": "GO_TO_DESTINATION", "destination": "kitchen"}],
        },
        {"id": "c", "language": "en", "tier": "HRL", "text": "hi", "intent": "converse"},
        {
            "id": "d",
            "language": "en",
            "tier": "HRL",
            "text": "wrong",
            "gold": [{"action": "MOVE", "distance": 1}],
        },
    ]
    p = FakeProvider(
        {
            "zwei meter": turn(
                "de",
                actions=[{"action": "MOVE", "distance": 2.0, "direction": "forward", "speed": 0.5}],
            ),
            # same destination by coordinates: different plan, same outcome (IPA no, TSR yes)
            "jikoni": turn(
                "sw",
                actions=[
                    {"action": "GO_TO_COORDINATES", "x": 2.0, "y": -1.0, "yaw": None, "speed": None}
                ],
            ),
            "hi": turn("en", "converse", "Hello!"),
            "wrong": turn(
                actions=[{"action": "MOVE", "distance": 1, "direction": "backward", "speed": None}]
            ),
        }
    )
    results = {r.id: r for r in evaluate(cfg, p, items)}
    assert results["a"].ipa and not results["a"].ipa_strict and results["a"].tsr
    assert not results["b"].ipa and results["b"].tsr
    assert results["c"].ipa and results["c"].tsr
    assert not results["d"].ipa and not results["d"].tsr
    table = summarise(list(results.values()))
    assert table["ALL"]["n"] == 4 and table["ALL"]["TSR"] == 75.0
    assert table["LRL"]["IPA"] == 0.0 and not math.isnan(table["HRL"]["ART_s"])
    json.dumps(table)


def test_sample_benchmark_is_valid(cfg):
    """Every reference plan in the shipped benchmark validates against the sim config."""
    from reli.actions import Catalog
    from reli.config import ReLIConfig
    from reli.evaluation import load_benchmark

    sim = ReLIConfig.load("sim")
    catalog = Catalog({"camera"}, list(sim.destinations))
    items = load_benchmark("sample")
    assert len(items) >= 20
    for item in items:
        _, errors = catalog.validate(item.get("gold", []))
        assert not errors, (item["id"], errors)


def test_alternatives_intents_and_stop_normalisation(cfg):
    items = [
        {
            "id": "arc",
            "language": "en",
            "tier": "HRL",
            "category": "W_c",
            "text": "arc",
            "gold": [
                {"action": "ARC", "radius": 1, "angle": 180, "direction": "left"},
                {"action": "STOP"},
            ],
            "alternatives": [[{"action": "ARC", "radius": 1, "angle": 180, "direction": "right"}]],
        },
        {
            "id": "back",
            "language": "en",
            "tier": "HRL",
            "category": "W_c,G_n",
            "text": "back",
            "intent": ["execute", "clarify"],
            "gold": [{"action": "MOVE", "distance": 1, "direction": "backward"}],
        },
        {
            "id": "obj",
            "language": "en",
            "tier": "LRL",
            "category": "O_n",
            "text": "obj",
            "gold": [{"action": "GO_TO_OBJECT", "object": "chair"}],
        },
    ]
    p = FakeProvider(
        {
            "arc": turn(
                actions=[
                    {
                        "action": "ARC",
                        "radius": 1,
                        "angle": 180,
                        "direction": "right",
                        "speed": None,
                    }
                ]
            ),
            "back": turn(intent="clarify", reply="How far?"),
            "obj": turn(
                actions=[
                    {
                        "action": "GO_TO_OBJECT",
                        "object": "the chair near you",
                        "approach_distance": None,
                        "speed": None,
                    }
                ]
            ),
        }
    )
    results = {r.id: r for r in evaluate(cfg, p, items)}
    assert results["arc"].ipa and results["arc"].tsr  # alternative direction, STOP ignored
    assert results["back"].ipa and results["back"].tsr  # asking is an accepted intent
    assert results["obj"].ipa and results["obj"].tsr  # noun phrase contains the reference
    table = summarise(list(results.values()), by="category")
    assert table["W_c"]["n"] == 2 and table["G_n"]["n"] == 1 and table["ALL"]["n"] == 3


def test_unstated_defaults_are_not_compared():
    from reli.actions import Catalog

    catalog = Catalog()
    stated, _ = catalog.validate([{"action": "TURN", "angle": 180}], fill_defaults=False)
    assert "direction" not in stated[0].params
    right, _ = catalog.validate([{"action": "TURN", "angle": 180, "direction": "right"}])
    assert plans_match(right, stated, Tolerance(), strict=False)
    full, _ = catalog.validate([{"action": "TURN", "angle": 180}])
    assert not plans_match(right, full, Tolerance(), strict=True)


def test_select_filters_and_samples():
    from reli.evaluation import select

    items = [
        {"language": lang, "tier": tier} for lang, tier in [("de", "HRL")] * 5 + [("sw", "LRL")] * 5
    ]
    assert len(select(items, languages=["DE"])) == 5
    assert len(select(items, tiers=["lrl"])) == 5
    sample = select(items, per_language=2, seed=1)
    assert len(sample) == 4 and sample == select(items, per_language=2, seed=1)


def test_bundled_paper_benchmark_is_consistent():
    """Every reference plan of the paper benchmark validates and succeeds against itself
    in the simulator (so TSR is well defined for all of them)."""
    import math

    from reli.actions import Catalog
    from reli.config import ReLIConfig
    from reli.evaluation import load_benchmark, task_success
    from reli.types import Pose2D

    sim = ReLIConfig.load("sim")
    sim.robot.sim.realtime_factor = 0
    catalog = Catalog({"camera"}, list(sim.destinations))
    items = load_benchmark("paper")
    assert len(items) > 5000 and {i["tier"] for i in items} >= {"HRL", "LRL"}
    english = [i for i in items if i["language"] == "en"]
    assert len(english) == 125
    for item in english:
        for plan in ([item["gold"]] if item.get("gold") else []) + item.get("alternatives", []):
            actions, errors = catalog.validate(plan)
            assert not errors, (item["id"], errors)
            assert task_success(sim, actions, actions, Pose2D(0, 0, 0), Tolerance()), item["id"]
        assert math.isfinite(len(item["text"]))
