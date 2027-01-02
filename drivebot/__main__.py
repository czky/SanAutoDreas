"""python -m drivebot <command>. See --help."""
from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m drivebot",
                                 description="Vision-based driving for single-player GTA San Andreas.")
    sub = ap.add_subparsers(dest="command", required=True, metavar="command")
    sub.add_parser("setup", help="build the maps and sprites from your game files (once)")
    p = sub.add_parser("launch", help="start the game windowed and load save slot 1")
    p.add_argument("--no-save", action="store_true", help="stop at the main menu")
    p = sub.add_parser("drive", help="web map with driving")
    p.add_argument("--port", type=int)
    p.add_argument("--log", help="write one CSV row per driving tick to this file")
    p = sub.add_parser("watch", help="web map with live position only; never presses a key")
    p.add_argument("--port", type=int)
    p = sub.add_parser("car", help="test setup: put the player in a parked car")
    p.add_argument("model", nargs="?", help="a vehicle name such as infernus (default: any ordinary car)")
    p = sub.add_parser("calibrate", help="measure the current car's steering and save a profile")
    p.add_argument("name", help="profile name, saved as cars/NAME.toml")
    p = sub.add_parser("testbench", help="drive a simulated car live in the browser, without the game")
    p.add_argument("--port", type=int)
    p = sub.add_parser("sim", help="drive many routes with a simulated car and score them, without the game")
    p.add_argument("routes", nargs="*", help="route names from benchmarks/routes.toml (default: all)")
    p.add_argument("--random", type=int, default=0, metavar="N", help="drive N random routes instead")
    p.add_argument("--seed", type=int, default=0, help="which random routes and car variations")
    p.add_argument("--style", help="override the style from config.toml")
    p.add_argument("--spread", type=float, default=0.15, help="how far the car may differ from its profile")
    p.add_argument("--trouble", action="store_true", help="add walls, blocked roads and moments without radar")
    p.add_argument("--rain", action="store_true", help="wet roads, which are slippery")
    p.add_argument("--vision", action="store_true", help="draw the radar and read it back every tick (slower)")
    p = sub.add_parser("tune", help="search for the fastest safe [drive] settings for your car, in the simulator")
    p.add_argument("--seconds", type=float, default=60.0, help="how long to search")
    p = sub.add_parser("benchmark", help="drive the routes in the real game and score them")
    p.add_argument("routes", nargs="*", help="route names (default: all)")
    p.add_argument("--label", default="run", help="name for these results in build/benchmark.json")
    p.add_argument("--record", action="store_true", help="film each run, with a live map, to build/video")
    p.add_argument("--laps", type=int, default=1, help="how many times to drive each route")
    p.add_argument("--rain", action="store_true", help="on wet roads instead of dry ones")
    args = ap.parse_args()

    from .guard import NotSinglePlayer

    try:
        if args.command == "setup":
            from .radar import write_assets
            write_assets()
            from .ground import build
            print("building the ground map, this takes a minute")
            build()
        elif args.command == "launch":
            from .launch import start
            start(load_save=not args.no_save)
        elif args.command in ("drive", "watch"):
            from .drive import run
            run(port=args.port, watch_only=args.command == "watch", log_path=getattr(args, "log", None))
        elif args.command == "car":
            from .harness.bench import Bench
            print(Bench().get_in_car(args.model))
        elif args.command == "calibrate":
            from .harness.calibrate import main as calibrate
            calibrate(args.name)
        elif args.command == "testbench":
            from . import SETTINGS
            from .harness.webbench import main as testbench
            testbench(SETTINGS, args.port or SETTINGS.web.port)
        elif args.command == "sim":
            from . import SETTINGS
            from .config import STYLES, with_style
            from .harness.sim import main as sim
            if args.style and args.style not in STYLES:
                raise SystemExit(f"unknown style {args.style}. Known: {', '.join(STYLES)}")
            settings = with_style(SETTINGS, args.style) if args.style else SETTINGS
            if not sim(settings, args.routes, args.random, args.seed, args.spread, args.vision, args.trouble,
                       args.rain):
                raise SystemExit(1)
        elif args.command == "tune":
            from . import SETTINGS
            from .harness.tune import main as tune
            tune(SETTINGS, args.seconds)
        elif args.command == "benchmark":
            from .harness.benchmark import main as benchmark
            benchmark(args.routes, args.label, args.record, args.laps, args.rain)
    except NotSinglePlayer as e:
        raise SystemExit(f"refusing to run: {e}")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
