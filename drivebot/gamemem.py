"""Ground truth from the single-player game's memory (1.0 US executable).

Used only to label data and to score the vision pipeline. Nothing here runs
in the driving loop, which sees pixels only.
"""
from __future__ import annotations

import ctypes
import math
import struct
from ctypes import wintypes
from dataclasses import dataclass

from . import GAME_DIR
from .capture import _user32, find_game_window
from .guard import require_single_player

_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_kernel32.OpenProcess.restype = wintypes.HANDLE
_kernel32.ReadProcessMemory.argtypes = (wintypes.HANDLE, ctypes.c_void_p, ctypes.c_void_p,
                                        ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t))
_kernel32.WriteProcessMemory.argtypes = (wintypes.HANDLE, ctypes.c_void_p, ctypes.c_void_p,
                                         ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t))

PROCESS_ACCESS = 0x0008 | 0x0010 | 0x0020 | 0x0400  # VM_OPERATION, VM_READ, VM_WRITE, QUERY_INFORMATION

FORCED_WEATHER = 0xC81318    # int16, -1 to let it change by itself
NEW_WEATHER, OLD_WEATHER = 0xC8131C, 0xC81320     # int16, the weather it is changing to and from
WET_ROADS = 0xC81308         # float, 0 dry to 1 soaked
SUNNY, RAINY = 1, 8
PLAYER_PED = 0xB6F5F0        # CPed*
PLAYER_VEHICLE = 0xBA18FC    # CVehicle*, null on foot
THE_CAMERA = 0xB6F028        # CCamera, a placeable like peds and vehicles
RADAR_RANGE = 0xBA8314       # float, metres from the radar centre to its edge
CURRENT_AREA = 0xB72914      # int, interior id the world is rendering (0 = outdoors)
CAR_DENSITY = 0x8A5B20       # float, ambient vehicle density multiplier
CLOCK_MINUTE, CLOCK_HOUR = 0xB70152, 0xB70153     # bytes, the time of day in the game
PED_DENSITY = 0x8D2530       # float, ambient pedestrian density multiplier
VEHICLE_POOL = 0xB74494      # CPool*: objects, in-use flags, size
VEHICLE_SIZE = 0xA18         # bytes per vehicle slot
CAR_GENERATORS = 0xC27AD0    # 500 parked-car slots of 32 bytes: int16 model, 2 x int8 colours, 3 x int16 position * 8
OFF_MATRIX = 0x14            # placeable -> matrix pointer
OFF_MATRIX_FORWARD = 0x10
OFF_MATRIX_POS = 0x30
OFF_MOVE_SPEED = 0x44        # vec3, world units per 1/50 s
OFF_TURN_SPEED = 0x50        # vec3, angular velocity
OFF_MODEL = 0x22             # uint16 model id


@dataclass
class Truth:
    x: float
    y: float
    z: float
    heading: float         # radians, 0 = north, counter-clockwise positive
    speed: float           # m/s, horizontal
    in_vehicle: bool
    camera_heading: float  # same convention as heading
    radar_range: float
    interior: int
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)     # m/s


def _heading(fx: float, fy: float) -> float:
    return math.atan2(-fx, fy)


class Game:
    def __init__(self):
        hwnd = find_game_window()
        if not hwnd:
            raise RuntimeError("game window not found")
        require_single_player(hwnd, GAME_DIR)
        pid = wintypes.DWORD()
        _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        self._handle = _kernel32.OpenProcess(PROCESS_ACCESS, False, pid.value)
        if not self._handle:
            raise ctypes.WinError(ctypes.get_last_error())

    def read(self, address: int, fmt: str):
        size = struct.calcsize(fmt)
        buf = ctypes.create_string_buffer(size)
        got = ctypes.c_size_t()
        if not _kernel32.ReadProcessMemory(self._handle, address, buf, size, ctypes.byref(got)):
            raise ctypes.WinError(ctypes.get_last_error())
        values = struct.unpack(fmt, buf.raw)
        return values[0] if len(values) == 1 else values

    def write(self, address: int, fmt: str, *values) -> None:
        data = struct.pack(fmt, *values)
        got = ctypes.c_size_t()
        if not _kernel32.WriteProcessMemory(self._handle, address, data, len(data), ctypes.byref(got)):
            raise ctypes.WinError(ctypes.get_last_error())

    def _entity(self) -> tuple[int, bool]:
        vehicle = self.read(PLAYER_VEHICLE, "<I")
        return (vehicle, True) if vehicle else (self.read(PLAYER_PED, "<I"), False)

    def truth(self) -> Truth:
        entity, in_vehicle = self._entity()
        matrix = self.read(entity + OFF_MATRIX, "<I")
        fx, fy = self.read(matrix + OFF_MATRIX_FORWARD, "<2f")
        x, y, z = self.read(matrix + OFF_MATRIX_POS, "<3f")
        vx, vy, vz = self.read(entity + OFF_MOVE_SPEED, "<3f")
        cam = self.read(THE_CAMERA + OFF_MATRIX, "<I")
        cfx, cfy = self.read(cam + OFF_MATRIX_FORWARD, "<2f")
        return Truth(x, y, z, _heading(fx, fy), math.hypot(vx, vy) * 50.0, in_vehicle,
                     _heading(cfx, cfy), self.read(RADAR_RANGE, "<f"),
                     self.read(CURRENT_AREA, "<i"), (vx * 50.0, vy * 50.0, vz * 50.0))

    def teleport(self, x: float, y: float, z: float) -> None:
        """Move the player (or their vehicle) to an outdoor position.

        Only from outdoors: forcing the interior id from here crashed the game
        a few minutes later, so leave buildings through the door instead.
        """
        if self.read(CURRENT_AREA, "<i") != 0:
            raise RuntimeError("player is inside a building; walk out first")
        entity, _ = self._entity()
        matrix = self.read(entity + OFF_MATRIX, "<I")
        self.write(entity + OFF_MOVE_SPEED, "<3f", 0.0, 0.0, 0.0)
        self.write(matrix + OFF_MATRIX_POS, "<3f", x, y, z)

    def place(self, x: float, y: float, z: float, heading: float) -> None:
        """Teleport and also face the given heading, standing still and level."""
        self.teleport(x, y, z)
        entity, _ = self._entity()
        matrix = self.read(entity + OFF_MATRIX, "<I")
        c, s = math.cos(heading), math.sin(heading)
        self.write(matrix, "<3f", c, s, 0.0)                         # right
        self.write(matrix + OFF_MATRIX_FORWARD, "<3f", -s, c, 0.0)   # forward
        self.write(matrix + 0x20, "<3f", 0.0, 0.0, 1.0)              # up
        self.write(entity + OFF_TURN_SPEED, "<3f", 0.0, 0.0, 0.0)

    def set_traffic(self, enabled: bool) -> None:
        """Turn ambient cars and pedestrians on or off (the game's own density multipliers).

        Off stops new ones from spawning; those already around leave as the
        player moves away. Parked cars are not ambient traffic and stay.
        """
        value = 1.0 if enabled else 0.0
        self.write(CAR_DENSITY, "<f", value)
        self.write(PED_DENSITY, "<f", value)

    def set_clock(self, hour: int, minute: int = 0) -> None:
        """Sets the time of day."""
        self.write(CLOCK_HOUR, "<B", hour)
        self.write(CLOCK_MINUTE, "<B", minute)

    def set_weather(self, number: int | None) -> None:
        """Holds the weather at SUNNY or RAINY, or lets it go its own way again with None."""
        if number is not None:
            self.write(OLD_WEATHER, "<h", number)
            self.write(NEW_WEATHER, "<h", number)
        self.write(FORCED_WEATHER, "<h", -1 if number is None else number)

    def wet_roads(self) -> float:
        """0 dry to 1 soaked."""
        return self.read(WET_ROADS, "<f")

    def traffic(self) -> tuple[float, float]:
        """Current (car, pedestrian) density multipliers."""
        return self.read(CAR_DENSITY, "<f"), self.read(PED_DENSITY, "<f")

    def vehicles(self) -> tuple[int, int]:
        """(vehicles in the world, how many of them are moving)."""
        pool = self.read(VEHICLE_POOL, "<I")
        objects, flags, size = self.read(pool, "<IIi")
        total = moving = 0
        for i in range(size):
            if self.read(flags + i, "<B") & 0x80:
                continue  # free slot
            total += 1
            vx, vy = self.read(objects + i * VEHICLE_SIZE + OFF_MOVE_SPEED, "<2f")
            moving += math.hypot(vx, vy) * 50.0 > 1.0
        return total, moving

    def park(self, model: int, x: float, y: float, z: float, heading: float) -> tuple[int, bytes]:
        """Has the game park a car of this model at a spot, using a switched-off parking slot.

        The game creates parked cars only while the player is about 140 to 160 m
        away. Returns what `unpark` needs to put the slot back.
        """
        for slot in range(500):
            at = CAR_GENERATORS + 32 * slot
            old = struct.pack("<32B", *self.read(at, "<32B"))
            used, count, owner = struct.unpack_from("<h", old)[0], *struct.unpack_from("<hB", old, 26)
            if used >= 400 and count == 0 and owner == 0:
                break
        else:
            raise RuntimeError("no free parking slot")
        new = bytearray(old)
        struct.pack_into("<h2b3hb2BB2h", new, 0, model, -1, -1, round(x * 8), round(y * 8), round(z * 8),
                         round(math.remainder(heading, math.tau) / math.tau * 255), 0, 0, 0, 0, 1)
        struct.pack_into("<Ihh", new, 20, 0, -1, -1)       # due now, no car out, no limit
        self.write(at, "<32B", *new)
        return at, old

    def unpark(self, saved: tuple[int, bytes]) -> None:
        self.write(saved[0], "<32B", *saved[1])

    def vehicle_list(self) -> list[dict]:
        """Every vehicle in the world: address, model id, position, heading, and the offset to its driver's door."""
        pool = self.read(VEHICLE_POOL, "<I")
        objects, flags, size = self.read(pool, "<IIi")
        found = []
        for i in range(size):
            if self.read(flags + i, "<B") & 0x80:
                continue
            entity = objects + i * VEHICLE_SIZE
            matrix = self.read(entity + OFF_MATRIX, "<I")
            if not matrix:
                continue
            rx, ry = self.read(matrix, "<2f")
            fx, fy = self.read(matrix + OFF_MATRIX_FORWARD, "<2f")
            x, y, z = self.read(matrix + OFF_MATRIX_POS, "<3f")
            found.append({"at": entity, "model": self.read(entity + OFF_MODEL, "<H"), "x": x, "y": y, "z": z,
                          "heading": _heading(fx, fy), "left": (-rx, -ry)})
        return found

    def close(self) -> None:
        _kernel32.CloseHandle(self._handle)
