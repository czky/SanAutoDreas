"""Reads the game's own collision models and where they stand, from the user's game files.

Three things are combined: archives (`models/gta3.img`), collision models
(COL 1 to 3, inside the archive) and placements (text files under `data/maps`,
binary ones inside the archive). The result is every solid triangle of the
outdoor world, with its surface material.
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SECTOR = 2048
EXTRA_DRAG = 0x4000        # flag of a zone in cull.ipl
MISSION_ONLY = ("barriers", "crack", "carter", "truthsfarm")     # placements the story adds and removes, such as roadblocks
# The corners of a box, and its 12 triangles.
_BOX = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], np.float32)
_BOX_FACES = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
                       [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]])


class Archive:
    """An IMG archive, version 2."""

    def __init__(self, path: Path):
        self._file = open(path, "rb")
        magic, count = struct.unpack("<4sI", self._file.read(8))
        if magic != b"VER2":
            raise ValueError(f"{path.name}: not a San Andreas archive")
        self.entries = {}
        for raw in struct.iter_unpack("<IHH24s", self._file.read(32 * count)):
            self.entries[raw[3].split(b"\0")[0].decode("latin1").lower()] = (raw[0], raw[1] or raw[2])

    def read(self, name: str) -> bytes:
        at, size = self.entries[name]
        self._file.seek(at * SECTOR)
        return self._file.read(size * SECTOR)


@dataclass
class Model:
    """Solid parts of one object: triangles (N, 3, 3) in its own coordinates and a material for each."""
    triangles: np.ndarray
    material: np.ndarray
    radius: float           # around its own origin


def _solid(boxes, spheres, verts, faces, face_mat) -> Model:
    tris, mats = [verts[faces]] if len(faces) else [], [face_mat] if len(faces) else []
    for lo, hi, mat in boxes:
        lo, hi = np.array(lo, np.float32), np.array(hi, np.float32)
        tris.append((lo + _BOX * (hi - lo))[_BOX_FACES])
        mats.append(np.full(12, mat, np.uint8))
    for c, r, mat in spheres:              # as a box: only its outline at bumper height matters
        c = np.array(c, np.float32)
        tris.append((c + (_BOX * 2 - 1) * r * 0.9)[_BOX_FACES])
        mats.append(np.full(12, mat, np.uint8))
    tri = np.concatenate(tris).astype(np.float32) if tris else np.zeros((0, 3, 3), np.float32)
    mat = np.concatenate(mats).astype(np.uint8) if mats else np.zeros(0, np.uint8)
    return Model(tri, mat, float(np.linalg.norm(tri.reshape(-1, 3), axis=1).max()) if len(tri) else 0.0)


def read_collisions(data: bytes) -> dict[str, Model]:
    """All models of a .col file by lower-case name."""
    out, at = {}, 0
    while at + 32 <= len(data) and data[at:at + 3] == b"COL":
        kind, size = data[at:at + 4], struct.unpack_from("<I", data, at + 4)[0]
        name = data[at + 8:at + 30].split(b"\0")[0].decode("latin1").lower()
        p = at + 72                         # past name, id and bounds
        if kind == b"COLL":
            n = struct.unpack_from("<I", data, p)[0]; p += 4
            balls = [(s[1:4], s[0], s[4]) for s in struct.iter_unpack("<4f4B", data[p:p + 20 * n])]; p += 20 * n + 4
            n = struct.unpack_from("<I", data, p)[0]; p += 4
            boxes = [(b[0:3], b[3:6], b[6]) for b in struct.iter_unpack("<6f4B", data[p:p + 28 * n])]; p += 28 * n
            n = struct.unpack_from("<I", data, p)[0]; p += 4
            verts = np.frombuffer(data, "<f4", 3 * n, p).reshape(-1, 3); p += 12 * n
            n = struct.unpack_from("<I", data, p)[0]; p += 4
            f = np.frombuffer(data, np.dtype([("v", "<u4", 3), ("m", "u1", 4)]), n, p)
            out[name] = _solid(boxes, balls, verts, f["v"].astype(np.int64), f["m"][:, 0])
        else:
            nball, nbox, nface = struct.unpack_from("<3H", data, p)
            oball, obox, _, overt, oface = struct.unpack_from("<5I", data, p + 12)
            base = at + 4
            balls = [(s[0:3], s[3], s[4]) for s in struct.iter_unpack("<4f4B", data[base + oball:base + oball + 20 * nball])] if nball else []
            boxes = [(b[0:3], b[3:6], b[6]) for b in struct.iter_unpack("<6f4B", data[base + obox:base + obox + 28 * nbox])] if nbox else []
            faces = np.frombuffer(data, np.dtype([("v", "<u2", 3), ("m", "u1"), ("l", "u1")]), nface, base + oface) if nface else None
            idx = faces["v"].astype(np.int64) if nface else np.zeros((0, 3), np.int64)
            n = int(idx.max()) + 1 if nface else 0
            verts = np.frombuffer(data, "<i2", 3 * n, base + overt).reshape(-1, 3).astype(np.float32) / 128.0 if n else np.zeros((0, 3), np.float32)
            out[name] = _solid(boxes, balls, verts, idx, faces["m"] if nface else np.zeros(0, np.uint8))
        at += 8 + size
    return out


@dataclass
class Placement:
    model: str
    pos: np.ndarray
    rotation: np.ndarray    # 3 x 3, from the object's to world coordinates


def _rotation(x: float, y: float, z: float, w: float) -> np.ndarray:
    """Placement files store the inverse of the object's rotation."""
    x, y, z = -x, -y, -z
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], np.float32)


def _listed(game_dir: Path, kind: str) -> list[Path]:
    """Files named in gta.dat, whatever the case of their names on disk."""
    found = []
    for line in (game_dir / "data" / "gta.dat").read_text(encoding="latin1").splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2 and parts[0] == kind:
            path = game_dir / parts[1].strip().replace("\\", "/")
            if path.exists():
                found.append(path)
    return found


def model_names(game_dir: Path) -> dict[int, str]:
    names = {}
    for path in _listed(game_dir, "IDE") + [game_dir / "data" / "default.ide"]:
        section = ""
        for line in path.read_text(encoding="latin1").splitlines():
            line = line.split("#")[0].strip()
            if re.fullmatch(r"[a-z0-9]+", line):
                section = line
            elif section in ("objs", "tobj", "anim") and "," in line:
                parts = [p.strip() for p in line.split(",")]
                names[int(parts[0])] = parts[1].lower()
    return names


def placements(game_dir: Path, archive: Archive) -> list[Placement]:
    """Every object of the outdoor world."""
    names, out = model_names(game_dir), []

    def add(model: int, interior: int, pos, rot) -> None:
        if model in names and (interior & 0xFF) in (0, 13):        # 13: seen from every interior, so also outdoors
            out.append(Placement(names[model], np.array(list(pos), np.float64), _rotation(*rot)))

    for path in _listed(game_dir, "IPL"):
        section = ""
        for line in path.read_text(encoding="latin1").splitlines():
            line = line.split("#")[0].strip()
            if re.fullmatch(r"[a-z]+", line):
                section = line
            elif section == "inst" and "," in line:
                p = [q.strip() for q in line.split(",")]
                add(int(p[0]), int(p[2]), map(float, p[3:6]), map(float, p[6:10]))
    for name in archive.entries:
        if name.endswith(".ipl"):
            data = archive.read(name)
            if data[:4] != b"bnry" or name.startswith(MISSION_ONLY):
                continue
            count, at = struct.unpack_from("<I", data, 4)[0], struct.unpack_from("<I", data, 28)[0]
            for k in range(count):
                v = struct.unpack_from("<7f3i", data, at + 40 * k)
                add(v[7], v[8], v[0:3], v[3:7])
    return out


def collision_models(archive: Archive) -> dict[str, Model]:
    models = {}
    for name in archive.entries:
        if name.endswith(".col"):
            models |= read_collisions(archive.read(name))
    return models


def drag_zones(data_dir: Path) -> np.ndarray:
    """(N, 8) zones in which the air slows the player's car down more than elsewhere.

    The game uses them on long straights, the Las Venturas strip for one, to
    have time to load what lies ahead. Columns: middle x, y, two half sides as
    vectors, lowest and highest z.
    """
    found, path, section = [], data_dir / "maps" / "cull.ipl", ""
    if not path.exists():
        return np.zeros((0, 8))
    for line in path.read_text(encoding="latin1").splitlines():
        line = line.split("#")[0].strip()
        if re.fullmatch(r"[a-z]+", line):
            section = line
        elif section == "cull" and "," in line:
            p = [float(q) for q in line.split(",")]
            if int(p[9]) & EXTRA_DRAG:
                found.append((p[0], p[1], p[3], p[4], p[6], p[7], p[5], p[8]))
    return np.array(found, np.float64).reshape(-1, 8)


def in_zones(zones: np.ndarray, x, y, z) -> np.ndarray:
    """Whether a car on the ground at each point is inside any of the zones."""
    x, y, z = (np.atleast_1d(np.asarray(v, np.float64)) for v in (x, y, z))
    inside = np.zeros(len(x), bool)
    for cx, cy, ax, ay, bx, by, low, high in zones:
        dx, dy = x - cx, y - cy
        inside |= ((np.abs(dx * ax + dy * ay) <= ax * ax + ay * ay) & (np.abs(dx * bx + dy * by) <= bx * bx + by * by)
                   & (z + 0.7 >= low) & (z <= high))       # a car's middle is 0.7 m above the ground
    return inside


def parked_cars(archive: Archive) -> np.ndarray:
    """(N, 4): x, y, z and heading of every spot where the game may park a car."""
    found = []
    for name in archive.entries:
        if name.endswith(".ipl"):
            data = archive.read(name)
            if data[:4] == b"bnry":
                count, at = struct.unpack_from("<I", data, 20)[0], struct.unpack_from("<I", data, 60)[0]
                found += [struct.unpack_from("<4f", data, at + 48 * k) for k in range(count)]
    return np.array(found, np.float64).reshape(-1, 4)
