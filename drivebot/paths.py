"""Road graph loader for GTA San Andreas `data/Paths/NODES*.DAT`.

File layout (little endian), checked against the file size on load:
    header   5 x uint32: nodes, vehicle nodes, ped nodes, navi nodes, links
    nodes    28 bytes each (vehicle nodes first, then ped nodes)
    navi     14 bytes each (one per road segment: direction and lane counts)
    links    4 bytes each: uint16 area, uint16 node
    filler   768 bytes
    navilink 2 bytes per link: low 10 bits navi id, high 6 bits area
    length   1 byte per link
    isect    1 byte per link
    tail     384 bytes
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

AREAS = 64
_HEADER = struct.Struct("<5I")
_NODE = np.dtype([
    ("mem", "<u4"), ("zero", "<u4"),
    ("x", "<i2"), ("y", "<i2"), ("z", "<i2"),
    ("cost", "<i2"), ("link", "<u2"), ("area", "<u2"), ("node", "<u2"),
    ("width", "u1"), ("flood", "u1"), ("flags", "<u4"),
])
_NAVI = np.dtype([
    ("x", "<i2"), ("y", "<i2"), ("area", "<u2"), ("node", "<u2"),
    ("dx", "i1"), ("dy", "i1"), ("flags", "<u4"),
])
_LINK = np.dtype([("area", "<u2"), ("node", "<u2")])
assert _NODE.itemsize == 28 and _NAVI.itemsize == 14 and _LINK.itemsize == 4

FLAG_BOATS = 1 << 7
FLAG_MINOR = 1 << 8      # a quarter of all nodes: alleys and tracks ambient traffic avoids
FLAG_HIGHWAY = 1 << 13
FLAG_PARKING = 1 << 21
CLIFF = 0.8              # height per metre of a link that no car can drive: a few lead off a bridge or down a cliff


@dataclass
class RoadGraph:
    """Directed drivable graph. Edge i goes src[i] -> dst[i]."""
    pos: np.ndarray        # (N, 3) float32 world coordinates
    flags: np.ndarray      # (N,) uint32 raw node flags
    flood: np.ndarray      # (N,) uint8 the game's own connectivity group (1 = main roads)
    src: np.ndarray        # (E,) int32
    dst: np.ndarray        # (E,) int32
    length: np.ndarray     # (E,) float32 metres (3D euclidean)
    lanes: np.ndarray      # (E,) uint8 lanes in the direction of travel
    oncoming: np.ndarray   # (E,) uint8 lanes in the opposite direction
    indptr: np.ndarray     # (N + 1,) CSR row pointers into the edge arrays
    ground: object = None  # ground.Ground: where the road really is, if `setup` has built that map
    drag: np.ndarray | None = None     # gamemap.drag_zones

    @property
    def highway(self) -> np.ndarray:
        return (self.flags & FLAG_HIGHWAY) != 0

    @property
    def minor(self) -> np.ndarray:
        return (self.flags & FLAG_MINOR) != 0

    @property
    def drivable(self) -> np.ndarray:
        """Nodes that have at least one edge (water nodes have none)."""
        deg = np.diff(self.indptr) + np.bincount(self.dst, minlength=len(self.pos))
        return deg > 0

    def out_edges(self, node: int) -> range:
        return range(int(self.indptr[node]), int(self.indptr[node + 1]))

    def nearest(self, x: float, y: float) -> int:
        """Closest node of the main road network to a world position."""
        d = (self.pos[:, 0] - x) ** 2 + (self.pos[:, 1] - y) ** 2
        d[self.flood != 1] = np.inf
        return int(np.argmin(d))


def _read_area(path: Path):
    data = path.read_bytes()
    n, nveh, nped, nnavi, nlinks = _HEADER.unpack_from(data, 0)
    expected = 20 + 28 * n + 14 * nnavi + 4 * nlinks + 768 + 4 * nlinks + 384
    if n != nveh + nped or expected != len(data):
        raise ValueError(f"{path.name}: unexpected layout (size {len(data)}, expected {expected})")
    off = 20
    nodes = np.frombuffer(data, _NODE, n, off); off += 28 * n
    navi = np.frombuffer(data, _NAVI, nnavi, off); off += 14 * nnavi
    links = np.frombuffer(data, _LINK, nlinks, off); off += 4 * nlinks + 768
    navilinks = np.frombuffer(data, "<u2", nlinks, off)
    return nodes[:nveh], navi, links, navilinks


def load_graph(paths_dir: str | Path, with_ground: bool = True) -> RoadGraph:
    from .gamemap import drag_zones
    from .ground import load_ground
    paths_dir = Path(paths_dir)
    areas = [_read_area(paths_dir / f"NODES{i}.DAT") for i in range(AREAS)]
    base = np.cumsum([0] + [len(a[0]) for a in areas])
    nveh = [len(a[0]) for a in areas]

    pos = np.concatenate([
        np.stack([a[0]["x"], a[0]["y"], a[0]["z"]], axis=1).astype(np.float32) / 8.0
        for a in areas
    ])
    flags = np.concatenate([a[0]["flags"] for a in areas])
    flood = np.concatenate([a[0]["flood"] for a in areas])
    blocked = (flags & FLAG_BOATS) != 0
    minor = (flags & FLAG_MINOR) != 0

    src, dst, lanes, oncoming = [], [], [], []
    for area, (nodes, _navi, links, navilinks) in enumerate(areas):
        for i, node in enumerate(nodes):
            a = int(base[area]) + i
            first = int(node["link"])
            for k in range(first, first + (int(node["flags"]) & 0xF)):
                tgt_area, tgt_node = int(links[k]["area"]), int(links[k]["node"])
                if tgt_area >= AREAS or tgt_node >= nveh[tgt_area]:
                    continue  # link into a ped node or a missing area
                b = int(base[tgt_area]) + tgt_node
                if blocked[a] or blocked[b]:
                    continue
                if abs(pos[a, 2] - pos[b, 2]) > CLIFF * np.linalg.norm(pos[a] - pos[b]):
                    continue
                nl = int(navilinks[k])
                nav = areas[nl >> 10][1][nl & 0x3FF]
                left = (int(nav["flags"]) >> 8) & 7
                right = (int(nav["flags"]) >> 11) & 7
                # The navi node points at one end of the segment. Lanes on its
                # right carry traffic away from that end, lanes on its left
                # carry traffic towards it (verified in tests against
                # right-hand traffic on divided highways).
                towards = int(nav["area"]) == tgt_area and int(nav["node"]) == tgt_node
                fwd, back = (left, right) if towards else (right, left)
                if fwd == 0:
                    if not (minor[a] or minor[b]):
                        continue  # one-way road against us
                    # Single-lane tracks are one-way only for ambient traffic;
                    # without this 6% of the main network is cut off.
                    fwd, back = back, 0
                src.append(a); dst.append(b); lanes.append(fwd); oncoming.append(back)

    src = np.asarray(src, np.int32)
    dst = np.asarray(dst, np.int32)
    order = np.argsort(src, kind="stable")
    src, dst = src[order], dst[order]
    lanes = np.asarray(lanes, np.uint8)[order]
    oncoming = np.asarray(oncoming, np.uint8)[order]
    length = np.linalg.norm(pos[dst] - pos[src], axis=1).astype(np.float32)
    indptr = np.searchsorted(src, np.arange(len(pos) + 1)).astype(np.int32)
    return RoadGraph(pos, flags, flood, src, dst, length, lanes, oncoming, indptr, load_ground() if with_ground else None,
                     drag_zones(Path(paths_dir).parent))
