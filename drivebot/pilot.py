"""Decides the keys for every tick: follow the plan, and deal with trouble.

Used unchanged by the live loop and the simulator. Trouble means:

* Radar unreadable: carry on for a moment from the last known motion, then
  brake to a stop. Never let the car roll on blind.
* Not moving although it should: find out whether the car left the road or
  something blocks it, reverse with the nose swinging towards the road, and
  rejoin slowly. Blocked spots are remembered and driven around, first on one
  side, then the other; if that fails another road is taken.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .config import Settings
from .driver import Command, KeyMixer, MotionEstimator, RouteFollower
from .server import AppState

BELIEVE = 0.45          # share of the gap to a new position reading taken per tick
ODD = 2.5               # metres; a reading further off than this is probably wrong
ODD_FOR = 0.4           # seconds such readings must persist before they are believed
RECKON = 0.8            # seconds to keep driving on estimated position
STUCK_AFTER = 1.5       # seconds without PROGRESS metres of movement
PROGRESS = 1.0
OFF_ROAD = 3.5          # further than this from the line, a stop means hitting something beside the road
REPLAN_EVERY = 1.0      # seconds, at most this often when off the route
GIVE_UP = 8             # attempts at one place
GENTLE_SPEED = 7.0      # m/s for the first metres after a recovery
GENTLE_FOR = 20.0       # metres


@dataclass
class Reverse:
    x: float
    y: float
    since: float
    metres: float
    early: bool       # may stop sooner if the nose already points along the road


class Pilot:
    def __init__(self, state: AppState, settings: Settings):
        self._state, self._car = state, settings.car
        self._mixer, self._motion = KeyMixer(settings.keys), MotionEstimator()
        self._brake_key, self._handbrake = settings.keys.brake, settings.keys.handbrake
        self.speed = self.turn_rate = 0.0
        self.pose: tuple[float, float, float] | None = None
        self._seen = self._now = 0.0
        self._odd_since: float | None = None
        self.stop()

    def stop(self) -> None:
        """Forgets the drive in progress."""
        self.follower, self.cmd, self._route_id = None, Command(0, 0, "idle"), -1
        self._reverse: Reverse | None = None
        self._anchor: tuple[float, float, float] | None = None
        self._attempts, self._trouble, self._gentle = 0, None, None
        self._replanned = -REPLAN_EVERY

    def pause(self) -> None:
        """The game is not running: nothing that happened before counts."""
        self._motion.reset()
        self._anchor = None
        self._seen = self._now

    def tick(self, now: float, fix) -> set[str]:
        """Keys to hold, given this tick's position fix (None if the radar could not be read)."""
        state, dt = self._state, min(0.2, now - self._now)
        self._now = now
        if fix is not None:
            facing = fix.heading if fix.facing is None else fix.facing
            push = self.cmd.throttle * (self._car.accel if self.cmd.throttle > 0 else self._car.brake)
            if self._reverse or self.speed < 1.0:
                push = 0.0
            self.speed, self.turn_rate = self._motion.update(now, fix.x, fix.y, facing, push)
            x, y = self._fuse(now, dt, fix.x, fix.y, facing)
            self.pose, self._seen = (x, y, facing), now
            state.report(x, y, facing, self.speed)
        if not state.driving:
            if self.follower is not None or self._trouble:
                self.stop()
            return set()
        if self.pose is None:
            return set()
        if fix is None:
            blind = now - self._seen
            if blind > RECKON:
                self.cmd = Command(-1.0, 0.0, "blind")
                state.note = "Radar lost: stopping"
                self._anchor = None
                if self._reverse:
                    return set()                    # crawling backwards already: just let go
                # the brake key reverses once the car stands, so the handbrake does the last part
                hard = blind < RECKON + 0.9 * self.speed / self._car.brake
                return {self._brake_key if hard else self._handbrake}
            x, y, facing = self.pose
            if self.follower is not None and not self._reverse:
                # the last turn rate fades into the one the road asks for
                road = float(self.follower.plan.curvature[self.follower.index]) * self.speed
                self.turn_rate += (road - self.turn_rate) * min(1.0, dt / 0.25)
            way = facing - self._slip()
            self.pose = (x - math.sin(way) * self.speed * dt, y + math.cos(way) * self.speed * dt,
                         facing + self.turn_rate * dt)
        return self._drive(now)

    def _slip(self) -> float:
        """How far the nose points into the bend beyond the direction of travel."""
        return max(-0.15, min(0.15, self._car.slip * self.turn_rate * self.speed))

    def _fuse(self, now: float, dt: float, x: float, y: float, facing: float) -> tuple[float, float]:
        """Blends a position reading with where the car should be by its own motion.

        Single readings can be metres off; the car cannot jump. Readings that
        disagree are held back unless they keep saying the same thing.
        """
        if self.pose is None or now - self._seen > 1.0:
            self._odd_since = None
            return x, y
        px, py, before = self.pose
        mid = before + math.remainder(facing - before, math.tau) / 2 - self._slip()
        px, py = px - math.sin(mid) * self.speed * dt, py + math.cos(mid) * self.speed * dt
        gap = math.hypot(x - px, y - py)
        if gap > ODD + 0.03 * abs(self.speed):
            self._odd_since = self._odd_since or now
            if gap > 30.0 or now - self._odd_since > ODD_FOR:
                self._odd_since = None
                return x, y
            share = 0.08
        else:
            self._odd_since, share = None, BELIEVE
        return px + share * (x - px), py + share * (y - py)

    def _drive(self, now: float) -> set[str]:
        state, (x, y, facing) = self._state, self.pose
        if self.follower is None or self._route_id != state.route_id:
            self.follower, self._route_id = RouteFollower(state.plan), state.route_id
        if self._reverse:
            return self._back_up(now)
        limit = math.inf
        if self._gentle and math.hypot(x - self._gentle[0], y - self._gentle[1]) < GENTLE_FOR:
            limit = GENTLE_SPEED
        cmd = self.cmd = self.follower.update(x, y, facing, self.speed, self.turn_rate, limit)
        if cmd.status == "off-route":
            if now - self._replanned > REPLAN_EVERY:
                self._replanned = now
                state.note = "Off the route: planning again"
                if not state.replan():
                    state.set_driving(False)
            return {self._brake_key} if self.speed > 3.0 else set()
        if cmd.status == "arrived" and self.speed <= 1.0:
            state.note = "Arrived"
            state.set_driving(False)
            return set()
        if self._anchor is None or math.hypot(x - self._anchor[0], y - self._anchor[1]) > PROGRESS:
            self._anchor = (x, y, now)
            state.note = "Rejoining the road" if limit < math.inf else ""
            if self._trouble and math.hypot(x - self._trouble[0], y - self._trouble[1]) > 40.0:
                self._attempts, self._trouble = 0, None
        elif now - self._anchor[2] > STUCK_AFTER:
            return self._stuck(now)
        return self._mixer.keys(cmd)

    def _stuck(self, now: float) -> set[str]:
        state, (x, y, facing) = self._state, self.pose
        self._attempts += 1
        self._trouble = self._trouble or (x, y)
        if self._attempts > GIVE_UP:
            state.note = "Stuck: could not get free"
            state.set_driving(False)
            return set()
        beside = self.follower.off > OFF_ROAD
        if beside:
            state.note = "Hit something beside the road: reversing"
        else:
            state.note = "Something blocks the road: reversing to go around it"
            if self._attempts in (4, 7):
                state.avoid(x, y)
            else:
                # left, then right, then further left and right
                side = (1 if self._attempts % 2 else -1) * (3.5 if self._attempts < 3 else 5.5)
                state.go_around(x - math.sin(facing) * 3.5, y + math.cos(facing) * 3.5, side)
        # going around something takes a longer run-up than getting off a wall
        self._reverse = Reverse(x, y, now, min(16.0, (4.0 if beside else 9.0) + 1.5 * self._attempts), beside)
        self._anchor = (x, y, now)
        return self._back_up(now)

    def _back_up(self, now: float) -> set[str]:
        """Reverses until there is room and the nose points along the road."""
        (x, y, facing), back = self.pose, self._reverse
        moved = math.hypot(x - back.x, y - back.y)
        self.follower.update(x, y, facing, 0.0)             # keeps the nearest point up to date
        error = self.follower.heading_error(x, y, facing, 12.0)
        if self._anchor is None or math.hypot(x - self._anchor[0], y - self._anchor[1]) > PROGRESS:
            self._anchor = (x, y, now)
        jammed = now - self._anchor[2] > STUCK_AFTER
        if moved >= back.metres or (back.early and moved >= 4.0 and abs(error) < 0.2) or jammed or now - back.since > 7.0:
            self._reverse, self._anchor, self._gentle = None, None, (x, y)
            self._state.replan()
            self.cmd = Command(0.0, 0.0, "driving")
            return set()
        # going backwards the nose swings away from the steered side
        self.cmd = Command(-1.0, max(-1.0, min(1.0, -error / 0.4)), "reversing")
        return self._mixer.keys(self.cmd)
