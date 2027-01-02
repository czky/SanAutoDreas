"""A game session that is reused between tests.

Bench() does only what is missing: starts the game if it is not running, loads
the save if it sits in the main menu, leaves the pause menu, and nothing at
all if the game is ready. Between runs the car is moved, which takes a few
seconds, instead of loading anything again. A damaged one is swapped for a new one.
"""
from __future__ import annotations

import math
import time

from .. import GAME_DIR, SETTINGS, capture, keys, menu
from ..gamemem import OFF_MATRIX, OFF_MODEL, PLAYER_PED, PLAYER_VEHICLE, Game
from ..launch import start

VEHICLE_HEALTH = 0x4C0
DAMAGE = 0x5A0           # of cars: float, then bytes for the engine, 4 wheels and 6 doors, one unused, 2 x uint32 for lights and body panels
PED_HEALTH, PED_MOST = 0x540, 0x544      # the driver's, and how much it can be
# Model ids that are not ordinary road cars: bikes, boats, aircraft, trailers, trains, RC toys.
NOT_CARS = {
    461, 462, 463, 468, 471, 481, 509, 510, 521, 522, 523, 581, 586,
    430, 446, 452, 453, 454, 472, 473, 484, 493, 539, 595,
    417, 425, 447, 460, 469, 476, 487, 488, 497, 511, 512, 513, 519, 520, 548, 553, 563, 577, 592, 593,
    435, 450, 584, 591, 606, 607, 608, 610, 611, 449, 537, 538, 569, 570, 590,
    441, 464, 465, 501, 564, 594,
    # Heavy or odd road vehicles: tank, dumper, monster trucks, dozer, combine, buses, big rigs.
    432, 406, 444, 556, 557, 486, 532, 601, 431, 437, 403, 514, 515, 407, 544, 408, 443, 524, 578,
}
# Places with parked cars: start with wherever the player already is.
SPOTS = [None, (2495.0, -1687.0, 14.0), (1480.0, -1730.0, 14.5), (1540.0, -1675.0, 14.0),
         (2130.0, -1140.0, 25.0), (1000.0, -1300.0, 14.0), (1690.0, -2250.0, 14.0)]


DELIVERY = (1500.0, -2493.0, 13.6)     # runway of Los Santos International, where requested cars are parked


def model_id(name: str) -> int:
    """Model number of a vehicle by its name in the game's data/vehicles.ide."""
    names = {}
    for line in (GAME_DIR / "data" / "vehicles.ide").read_text(encoding="latin1").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) > 5 and parts[0].isdigit():
            names[parts[1].lower()] = int(parts[0])
    if name.lower() not in names:
        raise SystemExit(f"no vehicle called {name!r}. Names: {', '.join(sorted(names))}")
    return names[name.lower()]


def same_model(profile: str) -> str | None:
    """The vehicle a car profile is named after, or None if the game has none of that name."""
    try:
        model_id(profile)
        return profile
    except SystemExit:
        return None


class Bench:
    """The running game, ready for a test."""

    def __init__(self):
        if not capture.find_game_window():
            start(load_save=True)
        self.hwnd = capture.find_game_window()
        self.game = Game()
        if not self.game.read(PLAYER_PED, "<I"):      # still in the main menu
            menu.load_first_save(self.hwnd)
        self.game.set_traffic(SETTINGS.game.traffic)   # also when the save was loaded by hand
        self.cap = capture.WindowCapture(self.hwnd)
        menu.resume(self.hwnd, self.cap)

    @property
    def vehicle(self) -> int:
        return self.game.read(PLAYER_VEHICLE, "<I")

    def model(self) -> int:
        """Model number of the car the player sits in, 0 if none."""
        return self.game.read(self.vehicle + OFF_MODEL, "<H") if self.vehicle else 0

    def need_focus(self) -> None:
        if not capture.is_foreground(self.hwnd):
            raise SystemExit("the game lost focus; stopped")

    def health(self) -> float:
        return self.game.read(self.vehicle + VEHICLE_HEALTH, "<f") if self.vehicle else 0.0

    def broken(self, car: int = 0) -> bool:
        """Whether anything on this car (the player's) is dented, burst, loose or off. The game keeps this apart from its health."""
        return any(self.game.read((car or self.vehicle) + DAMAGE, "<f11BxII")[1:])

    def undamaged(self) -> bool:
        return self.health() >= 1000.0 and not self.broken()

    def driver_health(self) -> float:
        return self.game.read(self.game.read(PLAYER_PED, "<I") + PED_HEALTH, "<f")

    def upright(self) -> bool:
        matrix = self.game.read(self.vehicle + OFF_MATRIX, "<I")
        return self.game.read(matrix + 0x28, "<f") > 0.2

    def leave_building(self) -> None:
        """The usual save starts inside a house, facing its exit: walk out."""
        deadline = time.monotonic() + 15
        try:
            while self.game.truth().interior != 0:
                self.need_focus()
                if time.monotonic() > deadline:
                    raise SystemExit("the player is in a building; walk outside and try again")
                keys.press("w")
                time.sleep(0.2)
        finally:
            keys.release("w")
        time.sleep(3.0)

    def hold_at(self, x: float, y: float, z: float, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.game.teleport(x, y, z)
            time.sleep(0.05)

    def place_car(self, x: float, y: float, z: float, heading: float) -> None:
        """Stand the car on the road, its driver in good health. Held in place while the area loads, then lowered."""
        me = self.game.truth()
        near = math.hypot(me.x - x, me.y - y) < 150.0        # the area is loaded already
        end = time.monotonic() + (0.5 if near else 3.0)
        while time.monotonic() < end:
            self.game.place(x, y, z + 1.0, heading)
            time.sleep(0.05)
        ped = self.game.read(PLAYER_PED, "<I")               # what hurts the driver adds up over many laps
        self.game.write(ped + PED_HEALTH, "<f", self.game.read(ped + PED_MOST, "<f"))
        time.sleep(1.0 if near else 2.0)

    def _enter(self, car: dict) -> bool:
        """Stands by the driver's door and gets in."""
        lx, ly = car["left"]
        self.hold_at(car["x"] + lx * 1.9, car["y"] + ly * 1.9, car["z"] + 0.5, seconds=1.0)
        self.need_focus()
        keys.tap(SETTINGS.keys.enter_vehicle)
        deadline = time.monotonic() + 9.0
        while time.monotonic() < deadline:
            if self.vehicle:
                time.sleep(2.5)            # finish sitting down and closing the door
                return True
            time.sleep(0.2)
        return False

    def get_in_car(self, name: str | None = None) -> str:
        """Puts the player in a parked car: the named model, or any ordinary one.

        A suitable car the player already sits in is kept if it is undamaged, or else swapped for a new one.
        """
        wanted = model_id(name) if name else None
        if self.driver_health() <= 0.0:
            deadline = time.monotonic() + 30.0             # the game brings the player back at a hospital
            while self.driver_health() <= 0.0 and time.monotonic() < deadline:
                time.sleep(0.5)
            time.sleep(8.0)
        if self.game.truth().interior != 0:
            self.leave_building()
        if self.vehicle:
            model = self.model()
            if (model == wanted if wanted else model not in NOT_CARS) and self.health() > 0:
                self.game.write(self.vehicle + VEHICLE_HEALTH, "<f", 1000.0)     # also puts out a fire
                if not self.broken():
                    return f"reusing the car (model {model})"
                wanted = model
            self.need_focus()
            keys.tap(SETTINGS.keys.enter_vehicle)
            deadline = time.monotonic() + 8.0
            while self.vehicle and time.monotonic() < deadline:
                time.sleep(0.2)
            time.sleep(1.5)
        if wanted:
            return self._fetch(name or "new car", wanted)
        for spot in SPOTS:
            if spot is not None:
                self.hold_at(*spot, seconds=2.5)
                time.sleep(4.0)                    # parked cars appear a moment after the area loads
            me = self.game.truth()
            cars = [v for v in self.game.vehicle_list() if v["model"] not in NOT_CARS]
            cars.sort(key=lambda v: math.hypot(v["x"] - me.x, v["y"] - me.y))
            for car in cars[:3]:
                if self._enter(car):
                    return f"in a car (model {car['model']})"
        raise SystemExit("no car could be entered")

    def _fetch(self, name: str, model: int) -> str:
        """Has the game park an undamaged car of this model on the runway and gets in."""
        x, y, z = DELIVERY

        def parked():
            return [v for v in self.game.vehicle_list()
                    if v["model"] == model and math.hypot(v["x"] - x, v["y"] - y) < 30 and not self.broken(v["at"])]

        if not parked():
            self.hold_at(x + 300.0, y, z + 1.0, seconds=1.5)
            saved = self.game.park(model, x, y, z, -math.pi / 2)
            try:
                for away in (158, 154, 150, 146, 142):
                    self.hold_at(x + away, y, z + 1.0, seconds=0.3)
                    deadline = time.monotonic() + 3.0
                    while not parked() and time.monotonic() < deadline:
                        time.sleep(0.1)
                    if parked():
                        break
            finally:
                self.game.unpark(saved)
        for car in parked()[:1]:
            if self._enter(car):
                return f"in a {name} (model {model})"
        raise SystemExit(f"no {name} could be entered")
