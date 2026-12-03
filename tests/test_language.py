import json

import pytest

from conftest import FakeProvider
from reli.config import ConsentConfig, ReLIConfig
from reli.consent import ConsentClassifier, normalise
from reli.localization import Localizer
from reli.prompts import Prompts, placeholders, render


@pytest.fixture
def prompts():
    return Prompts.load()


def test_render_leaves_unknown_braces():
    assert render('{"a": {x}} {y}', x=1) == '{"a": 1} {y}'
    assert placeholders("Go to {destination} at {speed}") == {"destination", "speed"}


def test_every_message_renders(prompts):
    for key, template in prompts.messages.items():
        out = render(template, **{p: "1" for p in placeholders(template)})
        assert "{" not in out, key


def test_localizer_caches_and_validates(prompts, tmp_path):
    answers = iter(["Ich bin bei {destination} angekommen.", "kaputt ohne Platzhalter"])
    p = FakeProvider(lambda s, m, schema: next(answers))
    cache = tmp_path / "t.json"
    loc = Localizer(p, prompts, cache)
    assert (
        loc.message("arrived_destination", "de", destination="Küche")
        == "Ich bin bei Küche angekommen."
    )
    assert (
        loc.message("arrived_destination", "de", destination="Labor")
        == "Ich bin bei Labor angekommen."
    )
    assert len(p.calls) == 1  # cached after the first translation
    assert json.loads(cache.read_text())["de"]
    # A translation that loses a placeholder falls back to English and is not cached.
    assert loc.message("moved_forward", "de", distance="2") == "I moved forward 2 m."
    assert loc.message("moved_forward", "en", distance="2") == "I moved forward 2 m."
    # The disk cache is reused by a new instance without a model call.
    loc2 = Localizer(FakeProvider(), prompts, cache)
    assert loc2.message("arrived_destination", "de", destination="X") == "Ich bin bei X angekommen."


def test_consent_templates_and_llm(prompts):
    p = FakeProvider(default={"decision": "yes"})
    c = ConsentClassifier(ConsentConfig(), p, prompts)
    assert c.classify("Ja!") == "yes" and c.classify(" NEIN. ") == "no"
    assert c.classify("是") == "yes"
    assert p.calls == []
    assert c.classify("na klar, mach das") == "yes"
    assert len(p.calls) == 1 and p.calls[0][2]["properties"]["decision"]["enum"]
    p.default = "garbage"
    assert c.classify("hmm") == "unclear"


def test_normalise():
    assert normalise("  Go   ahead!! ") == "go ahead"
    assert normalise("ＯＫ") == "ok"


def test_prompt_override_merges(tmp_path):
    f = tmp_path / "p.yaml"
    f.write_text("messages:\n  stopped: 'Halted.'\n", encoding="utf-8")
    p = Prompts.load(f)
    assert p.messages["stopped"] == "Halted."
    assert "moved_forward" in p.messages and "system" in p._data


def test_system_prompt_contains_context(make_agent):
    from reli.planner import PlanningContext
    from reli.types import Pose2D

    agent, _ = make_agent(FakeProvider())
    text = agent.planner.system_prompt(
        PlanningContext(Pose2D(1, 2, 0), "en", scene=["- chair at (3.00, 0.00)"])
    )
    assert "x=1.00 m, y=2.00 m" in text and "- kitchen: Kitchen [canteen]" in text
    assert "- chair at (3.00, 0.00)" in text and "GO_TO_OBJECT" in text
    assert "{" in text  # JSON examples survive rendering


def test_config_rejects_unknown_keys(tmp_path):
    bad = tmp_path / "c.yaml"
    bad.write_text("robot:\n  speeds: {max: 1}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="speeds"):
        ReLIConfig.load(bad)


def test_config_checks_limits_and_destinations():
    with pytest.raises(ValueError):
        ReLIConfig.model_validate({"robot": {"limits": {"linear_speed_min": 2.0}}})
    with pytest.raises(ValueError, match="outside"):
        ReLIConfig.model_validate(
            {
                "safety": {"workspace": {"x_min": 0, "x_max": 1, "y_min": 0, "y_max": 1}},
                "destinations": {"far": {"x": 5, "y": 5}},
            }
        )
