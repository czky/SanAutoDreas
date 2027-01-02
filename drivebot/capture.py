"""Screen capture of the game window through DXGI desktop duplication (dxcam).

This process is made per-monitor DPI aware so that window rectangles are in
physical pixels, the same space dxcam captures in.
"""
from __future__ import annotations

import ctypes
import time
from ctypes import wintypes

import dxcam
import numpy as np

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))  # per-monitor v2; no-op if already set
_user32.MonitorFromWindow.restype = wintypes.HANDLE
_user32.WindowFromPoint.argtypes = (wintypes.POINT,)
_user32.WindowFromPoint.restype = wintypes.HWND
_user32.GetAncestor.argtypes = (wintypes.HWND, wintypes.UINT)
_user32.GetAncestor.restype = wintypes.HWND
_user32.GetMonitorInfoW.argtypes = (wintypes.HANDLE, ctypes.c_void_p)

GAME_WINDOW_CLASS = "Grand theft auto San Andreas"


class _MONITORINFOEX(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT), ("rcWork", wintypes.RECT),
                ("dwFlags", wintypes.DWORD), ("szDevice", wintypes.WCHAR * 32)]


def find_game_window() -> int:
    """Window handle of the running game, or 0."""
    return _user32.FindWindowW(GAME_WINDOW_CLASS, None)


def window_rect(hwnd: int) -> tuple[int, int, int, int]:
    """Client area of a window in physical screen pixels (left, top, right, bottom)."""
    rect = wintypes.RECT()
    _user32.GetClientRect(hwnd, ctypes.byref(rect))
    origin = wintypes.POINT(0, 0)
    _user32.ClientToScreen(hwnd, ctypes.byref(origin))
    return origin.x, origin.y, origin.x + rect.right, origin.y + rect.bottom


def monitor_of(hwnd: int) -> tuple[str, tuple[int, int, int, int]]:
    """Device name and physical rectangle of the monitor a window is on."""
    info = _MONITORINFOEX()
    info.cbSize = ctypes.sizeof(info)
    _user32.GetMonitorInfoW(_user32.MonitorFromWindow(hwnd, 2), ctypes.byref(info))
    r = info.rcMonitor
    return info.szDevice, (r.left, r.top, r.right, r.bottom)


def focus(hwnd: int) -> bool:
    """Restore the window and bring it to the front.

    Windows only lets the foreground thread hand over focus, so attach to it
    for the duration of the call.
    """
    kernel32 = ctypes.WinDLL("kernel32")
    me = kernel32.GetCurrentThreadId()
    front = _user32.GetWindowThreadProcessId(_user32.GetForegroundWindow(), None)
    attached = front and front != me and _user32.AttachThreadInput(me, front, True)
    try:
        _user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        _user32.BringWindowToTop(hwnd)
        if not _user32.SetForegroundWindow(hwnd):
            _user32.keybd_event(0xFF, 0, 0, 0)      # Windows may ask for recent input first: a key that means nothing
            _user32.keybd_event(0xFF, 0, 2, 0)
            _user32.SetForegroundWindow(hwnd)
        return is_foreground(hwnd)
    finally:
        if attached:
            _user32.AttachThreadInput(me, front, False)


def is_foreground(hwnd: int) -> bool:
    return _user32.GetForegroundWindow() == hwnd


def _covered_at(hwnd: int, points) -> bool:
    l, t, r, b = window_rect(hwnd)
    for fx, fy in points:
        top = _user32.WindowFromPoint(wintypes.POINT(int(l + fx * (r - l)), int(t + fy * (b - t))))
        if top and _user32.GetAncestor(top, 2) != hwnd:      # GA_ROOT
            return True
    return False


def is_covered(hwnd: int) -> bool:
    """True if another window lies over the radar, in the lower left of the game's picture.

    Capture copies the screen, so it would show that window instead.
    """
    return _covered_at(hwnd, ((0.08, 0.85), (0.136, 0.78), (0.136, 0.92), (0.19, 0.85)))


def any_covered(hwnd: int) -> bool:
    """True if another window lies over any part of the game's picture."""
    return _covered_at(hwnd, [(x / 12 + 0.04, y / 9 + 0.05) for x in range(12) for y in range(9)])


class WindowCapture:
    """Grabs BGR frames of one window's client area.

    The window must be visible and unobscured: desktop duplication copies what
    is on the monitor, not the window's own surface.
    """

    def __init__(self, hwnd: int):
        self.hwnd = hwnd
        device_name, self._monitor = monitor_of(hwnd)
        # dxcam has no public lookup from a monitor to its output index.
        outputs = getattr(dxcam, "__factory").outputs[0]
        index = next(i for i, o in enumerate(outputs) if o.devicename == device_name)
        self._cam = dxcam.create(output_idx=index, output_color="BGR")
        self._last: np.ndarray | None = None

    def region(self) -> tuple[int, int, int, int]:
        """Client area relative to its monitor, clipped to the monitor."""
        l, t, r, b = window_rect(self.hwnd)
        ml, mt, mr, mb = self._monitor
        return max(l, ml) - ml, max(t, mt) - mt, min(r, mr) - ml, min(b, mb) - mt

    def grab(self) -> np.ndarray:
        """Latest frame. dxcam returns None when the screen has not changed
        since the previous grab, in which case the previous frame is still current."""
        frame = self._cam.grab(region=self.region())
        deadline = time.monotonic() + 1.0
        while frame is None and self._last is None:
            if time.monotonic() > deadline:
                raise TimeoutError("no frame from the display")
            time.sleep(0.01)
            frame = self._cam.grab(region=self.region())
        if frame is not None:
            self._last = frame
        return self._last

    def close(self) -> None:
        self._cam.release()
