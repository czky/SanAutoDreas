"""All user settings, read from config.toml in the project folder.

Anything left out keeps its default, so an empty or missing file works. Pick
a driving style with `style` and override single values under [drive].
Misspelled names are errors rather than being ignored.
"""
from __future__ import annotations

import math
import os
import tomllib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class GameSettings:
    dir: str = "GTA San Andreas"     # folder with gta_sa.exe; relative paths start at the project folder
    monitor: str = "secondary"       # "primary" or "secondary"
    width: int = 1024                # keep the window 4:3, the game stretches anything wider
    height: int = 768
    traffic: bool = False            # ambient cars and pedestrians


@dataclass(frozen=True)
class DriveSettings:
    """How to drive. Speeds in m/s, accelerations in m/s^2, distances in metres."""
    highway_speed: float = 28.0
    road_speed: float = 17.0
    minor_speed: float = 9.0
    corner_speed: float = 4.5        # never plan slower than this, except to stop
    cornering: float = 5.0           # sideways acceleration allowed in bends
    braking: float = 4.5             # deceleration assumed when planning to slow down
    cresting: float = 7.0            # how hard to take the tops of hills, m/s^2; the car takes off at about 20
    steering: float = 0.75           # share of the car's turning ability a planned bend may use
    lane_offset: float = 2.5         # right of the centre line on two-way roads; negative drives on the left
    line_width: float = 1.3          # how far the racing line may move towards the middle of the road; 0 stays in lane
    edge_margin: float = 0.0         # above 0, use the whole road, both directions, to this far from its edges
    tracking: float = 1.6            # how firmly it holds the line, 1/s: higher is tighter but more nervous
    keep_line: float = 3.0           # what looking ahead counts as bad: metres off the line...
    keep_speed: float = 2.0          # ...speed above the plan...
    hurry: float = 1.0               # ...and how good it is to get further
    calm: float = 0.1                # cost of pressing a steering key at all: higher weaves less
    lookahead_min: float = 6.0       # aim point when getting back to the line, at walking pace
    lookahead_time: float = 0.75     # plus this many seconds of travel
    arrive_within: float = 8.0
    off_route: float = 30.0          # this far from the line, plan a new route


STYLES: dict[str, dict[str, float]] = {
    "calm": dict(highway_speed=20.0, road_speed=12.0, minor_speed=7.0, cornering=3.5, braking=3.5),
    "normal": {},
    "fast": dict(highway_speed=36.0, road_speed=22.0, minor_speed=11.0, cornering=6.5, braking=6.0),
    "race": dict(highway_speed=45.0, road_speed=27.0, minor_speed=13.0, cornering=8.0, braking=12.0, line_width=1.6),
    # No limits of its own: whatever the car profile says the car can do.
    "max": dict(highway_speed=90.0, road_speed=90.0, minor_speed=25.0, cornering=50.0, braking=50.0, steering=0.74,
                lane_offset=1.5, line_width=1.8, tracking=2.0, cresting=11.0, edge_margin=2.2),
}


@dataclass(frozen=True)
class CarProfile:
    """How a vehicle moves, see tyres.py. `python -m drivebot calibrate` measures one."""
    name: str = "default"
    steer_lag: float = 0.08          # seconds in which the steering follows the key
    steer_power: float = 2.0         # the higher, the less short taps do
    steer_lock: float = 0.5          # radians, the front wheels turned all the way
    steer_fade: float = 0.005        # at speed v they only turn 1 / (1 + steer_fade * v) of that
    steer_delay: float = 0.04        # seconds before the car feels a key
    front: float = 1.5               # metres from its middle to the front axle...
    rear: float = 1.5                # ...and to the back one
    spin: float = 2.5                # how much it resists being turned, m^2
    stiffness: float = 8.0           # how hard tyres push against sliding sideways, 1/s
    grip: float = 15.0               # m/s^2 the tyres hold...
    sliding: float = 0.95            # ...and the share left once they slide
    balance: float = 0.48            # share of the grip at the front; below half it runs wide rather than spins
    accel: float = 7.0               # m/s^2 at full throttle from low speed
    brake: float = 8.0               # m/s^2 at full brake; above the grip the wheels lock and it cannot be steered
    coast: float = 3.0               # m/s^2 lost with no pedal pressed
    top_speed: float = 55.0          # m/s
    thick_air: float = 0.0           # in the map's zones of thicker air, thick_air * speed^2 is lost, m/s^2
    pulls: tuple = ()                # measured m/s^2 at full throttle at 0, 5, 10... m/s, instead of accel and top_speed

    @property
    def cornering(self) -> float:
        """The most sideways acceleration it can hold, m/s^2: whichever axle lets go first."""
        both = self.front + self.rear
        return self.grip * min(self.balance * both / self.rear, (1.0 - self.balance) * both / self.front)

    @property
    def locks(self) -> bool:
        """Whether the brakes stop the wheels altogether. Then they do not steer either."""
        return self.brake > 0.95 * self.grip

    @property
    def min_radius(self) -> float:
        """Tightest turn at low speed, metres."""
        return (self.front + self.rear) / math.tan(self.steer_lock)

    def pull(self, speed: float) -> float:
        """Acceleration at full throttle on the level, m/s^2."""
        if self.pulls:
            at = min(max(speed, 0.0) / 5.0, len(self.pulls) - 1.0)
            i = min(int(at), len(self.pulls) - 2)
            return self.pulls[i] + (at - i) * (self.pulls[i + 1] - self.pulls[i])
        return self.accel * max(0.03, 1.0 - speed / self.top_speed)


@dataclass(frozen=True)
class KeySettings:
    accelerate: str = "w"
    brake: str = "s"
    left: str = "a"
    right: str = "d"
    handbrake: str = "space"
    enter_vehicle: str = "f"


@dataclass(frozen=True)
class WebSettings:
    port: int = 8765


@dataclass(frozen=True)
class Settings:
    game: GameSettings = field(default_factory=GameSettings)
    drive: DriveSettings = field(default_factory=DriveSettings)
    car: CarProfile = field(default_factory=CarProfile)
    keys: KeySettings = field(default_factory=KeySettings)
    web: WebSettings = field(default_factory=WebSettings)
    style: str = "normal"

    @property
    def game_dir(self) -> Path:
        return (ROOT / self.game.dir).resolve()


def _apply(section: str, base, values: dict):
    """`base` with `values` laid over it, checking names and types."""
    known = {f.name: f for f in fields(base)}
    clean = {}
    for name, value in values.items():
        if name not in known:
            raise ValueError(f"[{section}] has no setting {name!r}. Known: {', '.join(known)}")
        want = type(getattr(base, name))
        if want is float and type(value) is int:
            value = float(value)
        if want is tuple and type(value) is list and len(value) > 1 and all(type(v) in (int, float) for v in value):
            value = tuple(map(float, value))
        if type(value) is not want:
            raise ValueError(f"[{section}] {name} must be {want.__name__}, got {value!r}")
        clean[name] = value
    return replace(base, **clean)


def car_path(name: str) -> Path:
    return ROOT / "cars" / f"{name}.toml"


def load_car(name: str) -> CarProfile:
    if name == "default":
        return CarProfile()
    path = car_path(name)
    if not path.exists():
        raise ValueError(f"no car profile {name!r}: {path} does not exist")
    return _apply(f"cars/{name}.toml", CarProfile(name=name), tomllib.loads(path.read_text(encoding="utf-8")))


def parse(data: dict) -> Settings:
    data = dict(data)
    style, car = data.pop("style", "normal"), data.pop("car", "default")
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r}. Known: {', '.join(STYLES)}")
    out = Settings(style=style, car=load_car(car), drive=DriveSettings(**STYLES[style]))
    for section, values in data.items():
        if section not in ("game", "drive", "keys", "web") or not isinstance(values, dict):
            raise ValueError(f"unknown setting or section {section!r}")
        out = replace(out, **{section: _apply(section, getattr(out, section), values)})
    if out.game.monitor not in ("primary", "secondary"):
        raise ValueError('[game] monitor must be "primary" or "secondary"')
    return out


def with_style(settings: Settings, style: str) -> Settings:
    """The same settings driven in another style, dropping [drive] overrides."""
    return replace(settings, style=style, drive=DriveSettings(**STYLES[style]))


def load(path: str | Path | None = None) -> Settings:
    """Settings from `path`, else $DRIVEBOT_CONFIG, else config.toml if there is one."""
    chosen = path or os.environ.get("DRIVEBOT_CONFIG")
    file = Path(chosen) if chosen else ROOT / "config.toml"
    if not file.exists():
        if chosen:
            raise FileNotFoundError(file)
        return Settings()
    return parse(tomllib.loads(file.read_text(encoding="utf-8")))
