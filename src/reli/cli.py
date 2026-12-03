"""Command-line entry point: ``reli {chat,web,ros,eval,config}``."""

from __future__ import annotations

import argparse
import logging
import queue
import signal
import sys
import threading

from .config import ReLIConfig, bundled, setup_logging

log = logging.getLogger("reli")


def _config(path: str | None) -> ReLIConfig:
    try:
        cfg = ReLIConfig.load(path) if path else ReLIConfig()
    except (FileNotFoundError, ValueError) as exc:
        sys.exit(str(exc))
    setup_logging(cfg)
    return cfg


def cmd_chat(args: argparse.Namespace) -> None:
    """Interactive terminal session."""
    from .runtime import build_system
    from .types import Event

    cfg = _config(args.config)

    def show(e: Event) -> None:
        if e.kind == "response":
            print(f"\nrobot [{e.language}]> {e.text}", flush=True)
        elif e.kind == "plan" and args.verbose:
            print(f"   plan: {e.data['primitives']}", flush=True)

    system = build_system(cfg, show)
    print(
        f"ReLI on '{cfg.robot.backend}' with {cfg.llm.provider}:{cfg.llm.model}. "
        "Type in any language; Ctrl-D quits."
    )
    try:
        while True:
            try:
                text = input("\nyou> ")
            except EOFError:
                break
            system.agent.handle(text, args.language)
    finally:
        system.close()


def cmd_web(args: argparse.Namespace) -> None:
    try:
        from .web.app import serve
    except ImportError as exc:
        sys.exit(f"The web interface needs: pip install 'reli-robot[web]' ({exc})")

    cfg = _config(args.config)
    if args.host:
        cfg.web.host = args.host
    if args.port:
        cfg.web.port = args.port
    serve(cfg)


def cmd_ros(args: argparse.Namespace) -> None:
    """Headless node: instructions on a ROS topic, answers on ROS topics."""
    from .robot.rosbridge import RosbridgeIO
    from .runtime import build_system
    from .types import Event

    cfg = _config(args.config)
    if cfg.robot.backend != "rosbridge":
        sys.exit("`reli ros` needs robot.backend: rosbridge")
    io: list[RosbridgeIO] = []

    def sink(e: Event) -> None:
        if not io:
            return
        if e.kind == "response":
            io[0].say(e.text)
        elif e.kind == "image":
            io[0].image(e.data)

    system = build_system(cfg, sink)
    inbox: queue.Queue[str] = queue.Queue()
    io.append(
        RosbridgeIO(
            system.connection,
            inbox.put,  # type: ignore[arg-type]
            system.agent.emergency_stop,
        )
    )
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    log.info("ReLI is listening on %s", cfg.robot.rosbridge.topics.input)
    try:
        while not stop.is_set():
            try:
                text = inbox.get(timeout=0.2)
            except queue.Empty:
                continue
            system.agent.handle(text)
    finally:
        system.close()


def cmd_eval(args: argparse.Namespace) -> None:
    from .evaluation import run
    from .llm import build_provider

    cfg = _config(args.config)
    split = lambda s: [x.strip() for x in s.split(",") if x.strip()] if s else []  # noqa: E731
    try:
        run(
            cfg,
            build_provider(cfg.llm),
            args.benchmark,
            args.out,
            args.by,
            split(args.languages),
            split(args.tiers),
            args.per_language,
        )
    except (FileNotFoundError, ValueError) as exc:
        sys.exit(str(exc))


def cmd_simulate(args: argparse.Namespace) -> None:
    """Validate, expand, safety-check and execute a JSON plan in the simulator (no LLM)."""
    import json

    from .actions import Catalog, expand
    from .executor import Executor, Reporter, fmt
    from .perception.grounder import SimGrounder
    from .prompts import Prompts, render
    from .robot.sim import SimRobot
    from .safety import SafetyGuard

    cfg = _config(args.config)
    cfg.robot.sim.realtime_factor = 0  # as fast as possible
    try:
        raw = json.loads(args.plan)
    except json.JSONDecodeError as exc:
        sys.exit(f"The plan is not valid JSON: {exc}")
    raw = raw.get("actions", raw) if isinstance(raw, dict) else raw
    sim_perception = cfg.perception.enabled and cfg.perception.detector == "sim"
    catalog = Catalog(
        {"camera"} if sim_perception else set(), list(cfg.destinations), cfg.safety.allowed_actions
    )
    actions, errors = catalog.validate(raw)
    if errors:
        sys.exit("Invalid plan:\n  " + "\n  ".join(errors))
    robot = SimRobot(cfg.robot)
    primitives = expand(actions)
    report = SafetyGuard(cfg).review(primitives, robot.pose())
    print(f"{len(actions)} step(s) -> {len(primitives)} primitive(s)")
    for i, a in enumerate(report.actions or primitives, 1):
        print(f"  {i:>2}. {a.to_dict()}")
    if not report.ok:
        sys.exit("Rejected by the safety guard:\n  " + "\n  ".join(report.violations))

    prompts = Prompts.load(cfg.resolve(cfg.prompts_file) if cfg.prompts_file else None)

    class Printer(Reporter):
        def say(self, key: str, **values) -> None:
            print("robot>", render(prompts.messages[key], **values))

        def speak(self, text: str) -> None:
            print("robot>", text)

    grounder = SimGrounder(cfg, robot.pose) if sim_perception else None
    result = Executor(cfg, robot, grounder, SafetyGuard(cfg)).run(
        report.actions, reporter=Printer()
    )
    p = robot.pose()
    status = "success" if result.success else "failed"
    print(f"end pose: x={fmt(p.x)} m, y={fmt(p.y)} m, heading {fmt(p.yaw_deg, 0)} deg ({status})")


def cmd_config(args: argparse.Namespace) -> None:
    import yaml

    cfg = _config(args.config)
    print(yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False, allow_unicode=True))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="reli", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, fn, help_: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_)
        p.add_argument(
            "-c",
            "--config",
            help="YAML file or bundled example: " + ", ".join(bundled("configs")),
        )
        p.set_defaults(func=fn)
        return p

    p = add("chat", cmd_chat, "talk to the robot in the terminal")
    p.add_argument("--language", help="fix the language (BCP-47), skipping detection")
    p.add_argument("-v", "--verbose", action="store_true", help="print parsed plans")
    p = add("web", cmd_web, "browser interface with speech, map and camera")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    add("ros", cmd_ros, "headless node using ROS topics through rosbridge")
    p = add("eval", cmd_eval, "evaluate IPA / TSR / ART on a benchmark file")
    p.add_argument(
        "benchmark",
        help="JSONL(.gz) file or bundled benchmark: " + ", ".join(bundled("benchmarks")),
    )
    p.add_argument("-o", "--out", help="per-item results (JSONL)")
    p.add_argument("--by", default="tier", choices=["tier", "language", "category"])
    p.add_argument("--languages", help="only these languages, e.g. de,fr,sw")
    p.add_argument("--tiers", help="only these tiers, e.g. LRL,VUL")
    p.add_argument("--per-language", type=int, help="random sample of N items per language")
    p = add("simulate", cmd_simulate, "run a JSON action plan in the simulator (no LLM needed)")
    p.add_argument(
        "plan", help='JSON list of actions, e.g. \'[{"action": "MOVE", "distance": 1}]\''
    )
    add("config", cmd_config, "validate a configuration and print it with all defaults")

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
