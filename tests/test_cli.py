import pytest
import yaml

from reli.cli import main
from reli.config import ReLIConfig, bundled

SIM = "sim"  # bundled example, resolved by name


def test_simulate_runs_a_plan_without_a_model(capsys):
    main(["simulate", "-c", SIM, '[{"action": "POLYGON", "sides": 4, "side_length": 1}]'])
    out = capsys.readouterr().out
    assert "1 step(s) -> 8 primitive(s)" in out
    assert "robot> I moved forward 1 m." in out
    assert "end pose: x=0 m, y=0 m, heading 0 deg" in out and "(success)" in out


def test_simulate_rejects_invalid_and_unsafe_plans(capsys):
    with pytest.raises(SystemExit, match="missing required 'distance'"):
        main(["simulate", "-c", SIM, '[{"action": "MOVE"}]'])
    with pytest.raises(SystemExit, match="outside"):
        main(["simulate", "-c", SIM, '{"actions": [{"action": "MOVE", "distance": 40}]}'])


@pytest.mark.parametrize("name", sorted(bundled("configs")))
def test_bundled_configs_load_and_roundtrip(name, capsys, tmp_path):
    main(["config", "-c", name])
    resolved = tmp_path / "resolved.yaml"
    resolved.write_text(capsys.readouterr().out, encoding="utf-8")
    assert ReLIConfig.load(resolved) == ReLIConfig.load(name).model_copy(
        update={"base_dir": tmp_path}
    )
    assert yaml.safe_load(resolved.read_text())["robot"]["limits"]


def test_unknown_config_name_lists_examples():
    with pytest.raises(SystemExit, match=r"bundled: .*sim"):
        main(["config", "-c", "no_such_config"])


def test_user_config_can_extend_a_bundled_example(tmp_path):
    f = tmp_path / "mine.yaml"
    f.write_text("extends: sim\nrobot: {name: Mine}\n", encoding="utf-8")
    cfg = ReLIConfig.load(f)
    assert cfg.robot.name == "Mine" and "kitchen" in cfg.destinations
