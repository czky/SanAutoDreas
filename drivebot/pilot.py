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
from .driver import Command, KeyMixer, RouteFollower
from .estimate import Estimate
from .foresight import grip_left
from .tyres import GRAVITY
from .server import AppState

RECKON = 0.8            # seconds to keep driving on estimated position
STUCK_AFTER = 1.5       # seconds without PROGRESS metres of movement
PROGRESS = 1.0
OFF_ROAD = 3.5          # further than this from the line, a stop means hitting something beside the road
REPLAN_EVERY = 1.0      # seconds, at most this often when off the route
LOST_AFTER = 6.0        # seconds of moving beside the line without getting any further along it
GIVE_UP = 8             # attempts at one place
BACK_SPEED = 7.0        # m/s in reverse
GENTLE_SPEED = 7.0      # m/s for the first metres after a recovery
TICK_LATE = 0.07        # seconds between ticks, on average, above which the computer is too busy to drive fast...
TICK_METRES = 1.8       # ...and then the metres to cover per tick at most
EASE = 4.0              # m/s^2, how gently that limit comes and goes: braking hard in a bend is worse than being late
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
        self._mixer, self._estimate = KeyMixer(settings.keys), Estimate(settings.car)
        self._names, self._brake_key, self._handbrake = settings.keys, settings.keys.brake, settings.keys.handbrake
        self.speed = self.turn_rate = self.side = 0.0
        self.pose: tuple[float, float, float] | None = None
        self._seen = self._now = 0.0
        self._gap, self._cap = 0.05, math.inf       # seconds between ticks lately, and the speed they allow
        self.stop()

    def stop(self) -> None:
        """Forgets the drive in progress."""
        self.follower, self.cmd, self._route_id = None, Command(0, 0, "idle"), -1
        self._reverse: Reverse | None = None
        self._anchor: tuple[float, float, float] | None = None
        self._attempts, self._trouble, self._gentle = 0, None, None
        self._replanned = -REPLAN_EVERY
        self._mark = (-1, 0.0)                      # furthest point of the line reached, and when

    def pause(self) -> None:
        """The game is not running: nothing that happened before counts."""
        self._estimate.reset()
        self._anchor = None
        self._seen = self._now

    def tick(self, now: float, fix) -> set[str]:
        """Keys to hold, given this tick's position fix (None if the radar could not be read)."""
        down = self._tick(now, fix)
        if self.follower is not None:
            k = self._names            # what is really pressed, whoever decided it
            self.follower.foresight.keys = ((k.left in down) - (k.right in down) + 0.0,
                                            (k.accelerate in down) - (k.brake in down) + 0.0)
        return down

    def _tick(self, now: float, fix) -> set[str]:
        state, dt = self._state, min(0.6, now - self._now)
        if now - self._now > 0.6:
            self._anchor = None                     # the loop was held up, which says nothing about the car
        self._now = now
        self._gap += (dt - self._gap) * 0.025
        if self._gap > TICK_LATE:
            self._cap = max(TICK_METRES / self._gap, min(self._cap, self.speed + 1.0) - EASE * dt)
        else:
            self._cap = self._cap + EASE * dt if self._cap < self._car.top_speed else math.inf
        self._predict(dt)
        if fix is not None:
            facing = fix.heading if fix.facing is None else fix.facing
            if now - self._seen > 1.0:
                self._estimate.reset()
            self._estimate.correct(now - self._seen, fix.x, fix.y, facing)
            self._seen = now
        if self._estimate.s is not None:
            x, y, facing, self.speed = map(float, self._estimate.s[:4])
            self.turn_rate, self.pose = float(self._estimate.s[5]), (x, y, facing)
            self.side = float(self._estimate.s[4])
            if fix is not None:
                state.report(x, y, math.remainder(facing, math.tau), self.speed)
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
        return self._drive(now)

    def _predict(self, dt: float) -> None:
        """Moves the estimate on by what the car felt of the keys since the last tick."""
        if self.follower is None or not self._state.driving:
            return self._estimate.predict(dt, ours=False)
        f = self.follower
        slope = GRAVITY * float(f.plan.slope[f.index]) + float(f.plan.drag[f.index]) * self.speed ** 2
        load = float(grip_left(f.plan, f.index, self.speed))
        for seconds, wheel, pedal in f.foresight.held(dt):
            self._estimate.predict(seconds, wheel, pedal, slope, self._reverse is None, load)

    def _drive(self, now: float) -> set[str]:
        state, (x, y, facing) = self._state, self.pose
        if state.waiting and self.follower is not None:
            self._anchor, self.cmd = None, Command(0.0, 0.0, "planning")
            return {self._brake_key} if self.speed > 3.0 else set()
        if self.follower is None or self._route_id != state.route_id:
            self.follower, self._route_id, self._mark = RouteFollower(state.plan), state.route_id, (-1, now)
        if self._reverse:
            return self._back_up(now)
        limit = math.inf
        if self._gentle and math.hypot(x - self._gentle[0], y - self._gentle[1]) < GENTLE_FOR:
            limit = GENTLE_SPEED
        note = "Rejoining the road" if limit < math.inf else "The computer is busy: driving slower" if self._cap < math.inf else ""
        limit = min(limit, self._cap)
        self.follower.adapt(self._estimate.hold, self._estimate.doubt)
        cmd = self.cmd = self.follower.update(x, y, facing, self.speed, self.turn_rate, limit, 0.0, self.side)
        if self.follower.index > self._mark[0] or self.follower.off < OFF_ROAD:
            self._mark = (self.follower.index, now)
        if cmd.status == "off-route" or now - self._mark[1] > LOST_AFTER:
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
            state.note = note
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
        self.cmd = Command(-1.0 if self.speed > -BACK_SPEED else 0.0, max(-1.0, min(1.0, -error / 0.4)), "reversing")
        return self._mixer.keys(self.cmd)
