"""Closed-loop navigation of the game's front-end menu from pixels.

Blind key sequences are unreliable here: the mouse pointer resting over the
window highlights whatever entry is under it. So each step reads which row is
highlighted and presses up or down until the wanted row is.
"""
from __future__ import annotations

import time

import numpy as np

from . import capture, keys


def rows(frame: np.ndarray) -> list[tuple[int, bool]]:
    """Text rows of the menu as (y centre, highlighted), top to bottom.

    Looks at the dark left part of the screen below the title. Entries are
    dim grey-blue; the highlighted one is near white.
    """
    h, w = frame.shape[:2]
    top = int(h * 0.22)
    area = frame[top:int(h * 0.92), int(w * 0.05):int(w * 0.60)].max(axis=2)
    bright = (area > 170).sum(axis=1)
    text = (area > 70).sum(axis=1)
    found, start = [], None
    for y, n in enumerate(np.append(text, 0)):
        if n > 15 and start is None:
            start = y
        elif n <= 15 and start is not None:
            if y - start >= 6:
                found.append((top + (start + y) // 2, bool(bright[start:y].max() > 15)))
            start = None
    return found


def is_menu(frame: np.ndarray) -> bool:
    """True when the front-end menu covers the screen.

    Its left side is black with a bright gothic title at the top. The title
    check matters: a dark street at night is mostly black too.
    """
    h, w = frame.shape[:2]
    area = frame[int(h * 0.22):int(h * 0.92), int(w * 0.05):int(w * 0.60)].max(axis=2)
    title = frame[int(h * 0.06):int(h * 0.17), int(w * 0.06):int(w * 0.50)]
    lettering = float(((title.min(axis=2) > 120) & (title[..., 0] > 200)).mean())   # pale blue-white
    lit = [on for _, on in rows(frame)]
    return (float((area < 30).mean()) > 0.85 and 0.02 < lettering < 0.35
            and len(lit) >= 3 and sum(lit) == 1)


def is_main_menu(frame: np.ndarray) -> bool:
    """The first menu, as opposed to the ones below it, which also have three entries.

    Its entries are centred; those of the menus below start at the left edge.
    """
    h, w = frame.shape[:2]
    area = frame[int(h * 0.22):int(h * 0.60), :int(w * 0.60)].max(axis=2)
    lit = np.flatnonzero((area > 120).sum(axis=0) > 1)
    return is_menu(frame) and len(rows(frame)) == 3 and len(lit) > 0 and lit[0] > 0.2 * w


def resume(hwnd: int, cap: capture.WindowCapture) -> None:
    """Bring the game to the front and leave the pause menu it opens on losing focus."""
    capture.focus(hwnd)
    time.sleep(0.8)
    for _ in range(5):
        if not is_menu(cap.grab()):
            return
        keys.tap("esc")
        time.sleep(1.0)
    raise RuntimeError("could not leave the pause menu")


def _highlight(cap: capture.WindowCapture, count: int) -> int | None:
    """The highlighted row of a settled menu with `count` rows, else None."""
    first = cap.grab()
    time.sleep(0.15)
    second = cap.grab()
    a, b = rows(first), rows(second)
    lit = [i for i, (_, on) in enumerate(b) if on]
    return lit[0] if a == b and len(b) == count and len(lit) == 1 and is_menu(second) else None


def select(cap: capture.WindowCapture, index: int, count: int, timeout: float = 20.0) -> None:
    """Move the highlight to row `index` of a menu with `count` rows, then press Enter.

    Enter is sent only after two matching looks at the screen, because the
    entries next to the wanted one start a new game or delete a save.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not capture.is_foreground(cap.hwnd):
            raise RuntimeError("the game lost focus during menu navigation")
        lit = _highlight(cap, count)
        if lit == index:
            keys.tap("enter")
            time.sleep(1.0)
            return
        if lit is not None:
            keys.tap("down" if lit < index else "up")
        time.sleep(0.3)
    raise RuntimeError(f"expected a menu with {count} rows and row {index} highlighted; saw {rows(cap.grab())}")


def load_first_save(hwnd: int, timeout: float = 60.0) -> None:
    """From the main menu: Start Game, Load Game, slot 1. Returns once in game."""
    from .gamemem import PLAYER_PED, Game  # harness only: confirms the load finished

    capture.focus(hwnd)
    time.sleep(1.0)
    cap = capture.WindowCapture(hwnd)
    for _ in range(20):                    # park the menu's mouse pointer in the corner, away from the entries
        keys.mouse_move(-200, -200)
        time.sleep(0.01)
    deadline = time.monotonic() + timeout
    while not is_main_menu(cap.grab()):
        if time.monotonic() > deadline:
            raise RuntimeError("the main menu did not appear")
        if not capture.is_foreground(hwnd):
            raise RuntimeError("the game lost focus before the main menu")
        if is_menu(cap.grab()):
            keys.tap("esc")                # one menu too deep
        else:
            keys.tap("enter")              # skips the intro films
        time.sleep(1.5)
    select(cap, 0, 3)                      # Start Game, Options, Quit Game
    if is_main_menu(cap.grab()):
        raise RuntimeError("the game menu did not open")
    select(cap, 1, 3)                      # New Game, Load Game, Delete Game
    select(cap, 1, 9)                      # a caption, then the eight slots
    game, deadline = Game(), time.monotonic() + timeout
    while not game.read(PLAYER_PED, "<I"):
        if time.monotonic() > deadline:
            raise RuntimeError("the save did not finish loading")
        time.sleep(0.5)
    time.sleep(4.0)                        # fade-in
    game.close()
    cap.close()
