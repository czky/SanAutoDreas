"""Starts the game in a window on a chosen monitor, without modifying game files.

The 1.0 executable has no windowed option, but its "Device Selection" dialog
(shown when more than one display is attached) stores a video mode id behind
each list entry, and mode 0, which the list leaves out, is the windowed mode.
This launcher answers that dialog with mode 0 and then places the window.

Run: python -m drivebot launch   (window and traffic: [game] in config.toml)
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import time
from ctypes import wintypes

from . import GAME_DIR, SETTINGS
from .capture import GAME_WINDOW_CLASS, _user32, window_rect

_user32.SendMessageW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
_user32.SendMessageW.restype = ctypes.c_ssize_t
_user32.PostMessageW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
_user32.GetWindowLongW.restype = ctypes.c_ulong

WM_COMMAND, BM_CLICK = 0x0111, 0x00F5
CB_GETCOUNT, CB_SETCURSEL, CB_SETITEMDATA = 0x0146, 0x014E, 0x0151
CBN_SELCHANGE, CBN_SELENDOK = 1, 9
ID_DEVICE, ID_MODE, ID_OK = 1000, 1001, 1
WINDOWED_MODE = 0


def _owned_by(hwnd: int, pid: int) -> bool:
    owner = wintypes.DWORD()
    _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
    return owner.value == pid


def _wait_for(find, timeout: float):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        found = find()
        if found:
            return found
        time.sleep(0.1)
    return None


def _monitors() -> list[tuple[bool, tuple[int, int, int, int]]]:
    """(is_primary, physical rect) for every monitor, primary first."""
    found = []
    proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HANDLE, wintypes.HDC,
                              ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)

    def cb(_mon, _dc, rect, _lp):
        r = rect.contents
        found.append((r.left == 0 and r.top == 0, (r.left, r.top, r.right, r.bottom)))
        return True

    _user32.EnumDisplayMonitors(None, None, proc(cb), 0)
    return sorted(found, key=lambda m: not m[0])


def _select(dialog: int, combo_id: int, index: int) -> None:
    combo = _user32.GetDlgItem(dialog, combo_id)
    _user32.SendMessageW(combo, CB_SETCURSEL, index, 0)
    for code in (CBN_SELCHANGE, CBN_SELENDOK):
        _user32.SendMessageW(dialog, WM_COMMAND, (code << 16) | combo_id, combo)


def _place(hwnd: int, monitor: tuple[int, int, int, int], width: int, height: int) -> None:
    """Centre the window on a monitor with the given client size."""
    ml, mt, mr, mb = monitor
    style, ex = _user32.GetWindowLongW(hwnd, -16), _user32.GetWindowLongW(hwnd, -20)
    frame = wintypes.RECT(0, 0, width, height)
    _user32.AdjustWindowRectEx(ctypes.byref(frame), style, False, ex)
    w, h = frame.right - frame.left, frame.bottom - frame.top
    for _ in range(3):  # frame sizes differ between monitors of different DPI, so correct once placed
        x, y = ml + (mr - ml - w) // 2, mt + (mb - mt - h) // 2
        _user32.SetWindowPos(hwnd, 0, x, y, w, h, 0x0014)  # NOZORDER | NOACTIVATE
        time.sleep(0.3)
        l, t, r, b = window_rect(hwnd)
        if (r - l, b - t) == (width, height):
            return
        w, h = w + width - (r - l), h + height - (b - t)


def launch(width: int = 1024, height: int = 768, monitor: str = "secondary") -> tuple[int, int]:
    """Start the game windowed. Returns (process id, window handle).

    Keep the size 4:3: the 1.0 game stretches its picture and HUD to fit a
    wider window, which turns the round radar into an ellipse.
    """
    # HighDpiAware stops Windows from bitmap-stretching the game on a scaled
    # monitor, so one game pixel is one captured pixel.
    env = dict(os.environ, __COMPAT_LAYER="HighDpiAware")
    proc = subprocess.Popen([str(GAME_DIR / "gta_sa.exe")], cwd=str(GAME_DIR), env=env)

    def dialog():
        hwnd = _user32.FindWindowW("#32770", "Device Selection")
        return hwnd if hwnd and _owned_by(hwnd, proc.pid) else None

    def main_window():
        hwnd = _user32.FindWindowW(GAME_WINDOW_CLASS, None)
        return hwnd if hwnd and _owned_by(hwnd, proc.pid) and _user32.IsWindowVisible(hwnd) else None

    dlg = _wait_for(lambda: dialog() or main_window(), 30)
    if dlg is None:
        raise RuntimeError("the game did not open a window")
    if dlg == main_window():
        raise RuntimeError("no device dialog (single display): the game started fullscreen")

    monitors = _monitors()
    target = monitors[1] if monitor == "secondary" and len(monitors) > 1 else monitors[0]
    devices = _user32.SendMessageW(_user32.GetDlgItem(dlg, ID_DEVICE), CB_GETCOUNT, 0, 0)
    # shortcut: assumes dialog device 1 is the secondary monitor; revisit with three or more displays.
    _select(dlg, ID_DEVICE, 1 if not target[0] and devices > 1 else 0)
    _user32.SendMessageW(_user32.GetDlgItem(dlg, ID_MODE), CB_SETITEMDATA, 0, WINDOWED_MODE)
    _select(dlg, ID_MODE, 0)
    _user32.PostMessageW(_user32.GetDlgItem(dlg, ID_OK), BM_CLICK, 0, 0)

    hwnd = _wait_for(main_window, 30)
    if hwnd is None:
        raise RuntimeError("the game window did not appear after the device dialog")
    _place(hwnd, target[1], width, height)
    return proc.pid, hwnd


def start(load_save: bool = True) -> None:
    """Launch with the configured window; optionally load slot 1 and set traffic."""
    cfg = SETTINGS.game
    pid, hwnd = launch(cfg.width, cfg.height, cfg.monitor)
    print(f"game started, pid {pid}, window {window_rect(hwnd)}")
    if not load_save:
        return
    from .gamemem import Game
    from .menu import load_first_save

    load_first_save(hwnd)
    game = Game()
    game.set_traffic(cfg.traffic)
    game.close()
    print(f"save loaded, traffic {'on' if cfg.traffic else 'off'}")
