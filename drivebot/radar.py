"""Builds the full radar map from the game's own tiles.

`models/gta3.img` holds radar00.txd .. radar143.txd: a 12 x 12 grid of
128 x 128 DXT1 textures, row-major from the north-west corner, covering the
world square -3000..3000 on both axes.

Run: python -m drivebot setup
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

GRID = 12
TILE = 128
WORLD_MIN, WORLD_MAX = -3000.0, 3000.0
MAP_PX = GRID * TILE


def world_to_px(xy: np.ndarray, size: int = MAP_PX) -> np.ndarray:
    """World (x, y) to map pixel (col, row). North is up."""
    xy = np.asarray(xy, np.float64)
    scale = size / (WORLD_MAX - WORLD_MIN)
    return np.stack([(xy[..., 0] - WORLD_MIN) * scale, (WORLD_MAX - xy[..., 1]) * scale], axis=-1)


def px_to_world(px: np.ndarray, size: int = MAP_PX) -> np.ndarray:
    px = np.asarray(px, np.float64)
    scale = (WORLD_MAX - WORLD_MIN) / size
    return np.stack([px[..., 0] * scale + WORLD_MIN, WORLD_MAX - px[..., 1] * scale], axis=-1)


def read_img_entries(img_path: Path) -> dict[str, tuple[int, int]]:
    """IMG v2 directory: lower-case name -> (byte offset, byte size)."""
    with open(img_path, "rb") as f:
        magic, count = struct.unpack("<4sI", f.read(8))
        if magic != b"VER2":
            raise ValueError(f"{img_path.name}: not an IMG v2 archive")
        table = f.read(32 * count)
    entries = {}
    for i in range(count):
        off, size, _, name = struct.unpack_from("<IHH24s", table, 32 * i)
        entries[name.split(b"\0")[0].decode("latin1").lower()] = (off * 2048, size * 2048)
    return entries


def decode_dxt3(data: bytes, width: int, height: int) -> np.ndarray:
    """DXT3 block data to an (H, W, 4) uint8 RGBA image."""
    count = (width // 4) * (height // 4)
    raw = np.frombuffer(data, np.uint8, count * 16).reshape(count, 16)
    rgb = decode_dxt1(raw[:, 8:].tobytes(), width, height, four_colour=True)
    nibbles = np.stack([raw[:, :8] & 15, raw[:, :8] >> 4], axis=2).reshape(count, 16)
    alpha = (nibbles * 17).astype(np.uint8).reshape(height // 4, width // 4, 4, 4)
    alpha = alpha.transpose(0, 2, 1, 3).reshape(height, width)
    return np.dstack([rgb, alpha])


def decode_dxt1(data: bytes, width: int, height: int, four_colour: bool = False) -> np.ndarray:
    """DXT1 block data to an (H, W, 3) uint8 RGB image.

    `four_colour` forces the four-colour palette, as DXT3 colour blocks use.
    """
    blocks = np.frombuffer(data, np.dtype([("c0", "<u2"), ("c1", "<u2"), ("idx", "<u4")]),
                           (width // 4) * (height // 4))

    def rgb565(c):
        c = c.astype(np.uint32)
        r, g, b = (c >> 11) & 31, (c >> 5) & 63, c & 31
        return np.stack([(r * 255 + 15) // 31, (g * 255 + 31) // 63, (b * 255 + 15) // 31], axis=1)

    c0, c1 = rgb565(blocks["c0"]), rgb565(blocks["c1"])
    opaque = (blocks["c0"] > blocks["c1"])[:, None] | four_colour
    palette = np.stack([
        c0, c1,
        np.where(opaque, (2 * c0 + c1 + 1) // 3, (c0 + c1) // 2),
        np.where(opaque, (c0 + 2 * c1 + 1) // 3, 0),
    ], axis=1).astype(np.uint8)                                   # (blocks, 4, 3)
    shifts = np.arange(16, dtype=np.uint32) * 2
    sel = (blocks["idx"][:, None] >> shifts) & 3                  # (blocks, 16)
    texels = palette[np.arange(len(blocks))[:, None], sel]        # (blocks, 16, 3)
    texels = texels.reshape(height // 4, width // 4, 4, 4, 3)
    return texels.transpose(0, 2, 1, 3, 4).reshape(height, width, 3)


_DXT1, _DXT3 = 0x31545844, 0x33545844


def read_txd(data: bytes, only: str | None = None) -> dict[str, np.ndarray]:
    """Textures of a RenderWare TXD (D3D9; DXT1 as RGB, DXT3 as RGBA), by lower-case name.

    With `only`, other textures are skipped rather than decoded.
    """
    def chunk(o):
        return struct.unpack_from("<III", data, o)

    kind, _, _ = chunk(0)
    if kind != 0x16:
        raise ValueError("not a texture dictionary")
    _, size, _ = chunk(12)            # dictionary struct
    count = struct.unpack_from("<H", data, 24)[0]
    o = 24 + size
    out = {}
    for _ in range(count):
        kind, size, _ = chunk(o)
        if kind != 0x15:
            raise ValueError("expected a native texture")
        p = o + 24                    # past the texture chunk header and its struct header
        name = data[p + 8:p + 40].split(b"\0")[0].decode("latin1").lower()
        o += 12 + size
        if only is not None and name != only:
            continue
        platform = struct.unpack_from("<I", data, p)[0]
        d3d, width, height = struct.unpack_from("<IHH", data, p + 76)
        mip_size = struct.unpack_from("<I", data, p + 88)[0]
        pixels = data[p + 92:p + 92 + mip_size]
        if platform == 9 and d3d == _DXT1:
            out[name] = decode_dxt1(pixels, width, height)
        elif platform == 9 and d3d == _DXT3:
            out[name] = decode_dxt3(pixels, width, height)
        else:
            raise ValueError(f"{name}: unsupported texture (platform {platform}, format {d3d:#x})")
    return out


def hud_sprite(game_dir: Path, name: str) -> np.ndarray:
    """A HUD sprite as an RGBA image, from models/hud.txd."""
    return read_txd((Path(game_dir) / "models" / "hud.txd").read_bytes(), only=name)[name]


def north_marker(game_dir: Path) -> np.ndarray:
    """The radar's "N" sprite (16 x 16 RGBA)."""
    return hud_sprite(game_dir, "radar_north")


def centre_marker(game_dir: Path) -> np.ndarray:
    """The radar's player arrow (16 x 16 RGBA), pointing up."""
    return hud_sprite(game_dir, "radar_centre")


def build_map(game_dir: Path) -> np.ndarray:
    """Full radar map as an (1536, 1536, 3) RGB array."""
    img_path = Path(game_dir) / "models" / "gta3.img"
    entries = read_img_entries(img_path)
    out = np.zeros((MAP_PX, MAP_PX, 3), np.uint8)
    with open(img_path, "rb") as f:
        for i in range(GRID * GRID):
            off, size = entries[f"radar{i:02d}.txd"]
            f.seek(off)
            tile = next(iter(read_txd(f.read(size)).values()))
            r, c = divmod(i, GRID)
            out[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE] = tile
    return out


def write_assets() -> None:
    """Writes map.png, north.png and centre.png to the build folder."""
    import cv2

    from . import BUILD_DIR, GAME_DIR

    if not (GAME_DIR / "models" / "gta3.img").exists():
        raise SystemExit(f"no game files in {GAME_DIR}. Set [game] dir in config.toml")
    BUILD_DIR.mkdir(exist_ok=True)
    cv2.imwrite(str(BUILD_DIR / "map.png"), cv2.cvtColor(build_map(GAME_DIR), cv2.COLOR_RGB2BGR))
    for name, sprite in (("north", north_marker(GAME_DIR)), ("centre", centre_marker(GAME_DIR))):
        cv2.imwrite(str(BUILD_DIR / f"{name}.png"), cv2.cvtColor(sprite, cv2.COLOR_RGBA2BGRA))
    print(f"map and sprites written to {BUILD_DIR}")
