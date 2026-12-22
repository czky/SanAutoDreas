"""Vision-based driving for single-player GTA San Andreas."""
from .config import ROOT, load

SETTINGS = load()
GAME_DIR = SETTINGS.game_dir
BUILD_DIR = ROOT / "build"
