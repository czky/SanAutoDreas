"""Refuses to run against anything but the single-player game.

This project drives the offline game. Multiplayer clients run the same
executable with extra libraries loaded, so the check is: the process is the
configured gta_sa.exe, its libraries can be listed, and none of them belongs
to a multiplayer client or an anti-cheat. If the check cannot be made, the
answer is no.
"""
from __future__ import annotations

import ctypes
import os
from ctypes import wintypes
from pathlib import Path

MULTIPLAYER = ("samp", "omp-client", "open.mp", "mta", "core.dll", "netc.dll", "client.dll",
               "easyanticheat", "eossdk", "battleye", "beclient", "libcef")


class NotSinglePlayer(RuntimeError):
    pass


def check_modules(paths: list[str], game_dir: Path) -> None:
    """Raises NotSinglePlayer unless `paths` (executable first) look like the offline game."""
    if not paths:
        raise NotSinglePlayer("could not list the game's libraries")
    want = os.path.normcase(str(Path(game_dir) / "gta_sa.exe"))
    if os.path.normcase(paths[0]) != want:
        raise NotSinglePlayer(f"the running game is {paths[0]}, not the configured {want}")
    for path in paths:
        name = os.path.basename(path).lower()
        if any(name.startswith(m) or name == m for m in MULTIPLAYER):
            raise NotSinglePlayer(f"{name} is loaded: this only drives the single-player game")


def module_paths(hwnd: int) -> list[str]:
    user32, kernel32 = ctypes.WinDLL("user32"), ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi")
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    psapi.EnumProcessModulesEx.argtypes = (wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                                           ctypes.POINTER(wintypes.DWORD), wintypes.DWORD)
    psapi.GetModuleFileNameExW.argtypes = (wintypes.HANDLE, ctypes.c_void_p, wintypes.LPWSTR, wintypes.DWORD)
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    process = kernel32.OpenProcess(0x0410, False, pid.value)     # QUERY_INFORMATION | VM_READ
    if not process:
        return []
    try:
        modules, needed = (ctypes.c_void_p * 1024)(), wintypes.DWORD()
        if not psapi.EnumProcessModulesEx(process, modules, ctypes.sizeof(modules), ctypes.byref(needed), 3):
            return []
        out = []
        for m in modules[:needed.value // ctypes.sizeof(ctypes.c_void_p)]:
            name = ctypes.create_unicode_buffer(1024)
            psapi.GetModuleFileNameExW(process, m, name, 1024)
            out.append(name.value)
        return out
    finally:
        kernel32.CloseHandle(process)


def require_single_player(hwnd: int, game_dir: Path) -> None:
    check_modules(module_paths(hwnd), game_dir)
