"""Turns raw vision frames into filtered robot and ball states.

Two details matter for good control in grSim:

* **Capture time, not arrival time.** grSim's cameras capture at different
  moments and several frames often arrive in one poll. Each detection is
  filtered at its own capture time, mapped to the local clock. Using arrival
  time instead makes the velocity estimate jump by up to ~0.8 m/s.
* **A Kalman filter per axis** (constant-velocity model) gives position and
  velocity that are smooth but still follow full-rate acceleration, and
  handles irregular frame spacing and repeated or out-of-order frames.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .trajectory import wrap_angle
from .wire import DetectionFrame


@dataclass(frozen=True)
class RobotState:
    """Filtered robot state, predicted to time ``t`` (local clock)."""

    team: str
    id: int
    t: float
    x: float
    y: float
    theta: float
    vx: float
    vy: float
    omega: float
    age: float          # seconds since the newest measurement used

    @property
    def pos(self) -> np.ndarray:
        return np.array([self.x, self.y])

    @property
    def vel(self) -> np.ndarray:
        return np.array([self.vx, self.vy])

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)


@dataclass(frozen=True)
class BallState:
    t: float
    x: float
    y: float
    vx: float
    vy: float
    age: float

    @property
    def pos(self) -> np.ndarray:
        return np.array([self.x, self.y])


class _Axis:
    """1D constant-velocity Kalman filter: state (p, v)."""

    __slots__ = ("x", "P", "q", "r")

    def __init__(self, p: float, q: float, r: float) -> None:
        self.x = np.array([p, 0.0])
        self.P = np.diag([r, 4.0])     # velocity unknown at start (2 m/s sigma)
        self.q, self.r = q, r

    def predict(self, dt: float) -> None:
        if dt <= 0:
            return
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = self.q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, z: float) -> float:
        S = self.P[0, 0] + self.r
        K = self.P[:, 0] / S
        innov = z - self.x[0]
        self.x = self.x + K * innov
        self.P = self.P - np.outer(K, self.P[0, :])
        return innov


class _Track:
    """x, y and heading filters for one object."""

    # Process noise: white acceleration, spectral density in (m/s^2)^2/Hz.
    # Tuned on synthetic 60 Hz vision of a 3.4 m/s^2 bang-bang move: q = 2 keeps
    # the velocity error near 0.07 m/s RMS with 1.5 mm vision noise and lags
    # less than 0.21 m/s at the corners of the profile.
    Q_POS = 2.0
    Q_ANG = 20.0
    R_POS = 0.002 ** 2      # vision position noise (m^2)
    R_ANG = 0.01 ** 2       # vision heading noise (rad^2)
    RESET_JUMP = 0.5        # m: a larger innovation is a teleport -> restart the track

    def __init__(self, t: float, x: float, y: float, theta: float | None) -> None:
        self.reset(t, x, y, theta)

    def reset(self, t, x, y, theta) -> None:
        self.t = t
        self.ax = _Axis(x, self.Q_POS, self.R_POS)
        self.ay = _Axis(y, self.Q_POS, self.R_POS)
        self.ath = _Axis(theta or 0.0, self.Q_ANG, self.R_ANG) if theta is not None else None

    def update(self, t: float, x: float, y: float, theta: float | None) -> None:
        if t < self.t - 1e-6:
            return                         # older than what we already used
        dt = t - self.t
        self.ax.predict(dt)
        self.ay.predict(dt)
        if math.hypot(x - self.ax.x[0], y - self.ay.x[0]) > self.RESET_JUMP:
            self.reset(t, x, y, theta)
            return
        self.ax.update(x)
        self.ay.update(y)
        if self.ath is None and theta is not None:
            self.ath = _Axis(theta, self.Q_ANG, self.R_ANG)     # first heading seen
        elif self.ath is not None and theta is not None:
            self.ath.predict(dt)
            # Measure the angle relative to the (unwrapped) prediction.
            self.ath.update(self.ath.x[0] + wrap_angle(theta - self.ath.x[0]))
        self.t = t

    def state_at(self, t: float) -> tuple[float, float, float, float, float, float]:
        dt = t - self.t
        x = self.ax.x[0] + self.ax.x[1] * dt
        y = self.ay.x[0] + self.ay.x[1] * dt
        th = w = 0.0
        if self.ath is not None:
            th = wrap_angle(self.ath.x[0] + self.ath.x[1] * dt)
            w = self.ath.x[1]
        return x, y, th, self.ax.x[1], self.ay.x[1], w


class World:
    """Everything vision knows: robots of both teams and the ball."""

    LOST_AFTER = 0.5     # s without a detection -> object considered gone
    MAX_DELAY = 0.15     # s: cap on the assumed capture-to-now delay

    def __init__(self) -> None:
        self._robots: dict[tuple[str, int], _Track] = {}
        self._ball: _Track | None = None
        self._offsets: deque[tuple[float, float]] = deque()   # (now, now - t_capture)
        self.frames = 0

    # -- clock mapping -------------------------------------------------------
    def _offset(self, now: float, t_capture: float) -> float:
        """local_time = t_capture + offset. The offset is the smallest observed
        (now - t_capture) over the last 2 s: the frame that arrived fastest."""
        d = now - t_capture
        if self._offsets and abs(d - self._offsets[-1][1]) > 1.0:
            self._offsets.clear()            # simulator restarted or clocks jumped
            self._robots.clear()
            self._ball = None
        self._offsets.append((now, d))
        while self._offsets and now - self._offsets[0][0] > 2.0:
            self._offsets.popleft()
        return min(o for _, o in self._offsets)

    # -- input ---------------------------------------------------------------
    def update(self, frames: list[DetectionFrame], now: float) -> None:
        for f in sorted(frames, key=lambda f: f.t_capture):
            off = self._offset(now, f.t_capture)
            t = min(f.t_capture + off, now)
            t = max(t, now - self.MAX_DELAY)
            self.frames += 1
            for d in f.robots:
                key = (d.team, d.id)
                theta = None if math.isnan(d.theta) else d.theta
                tr = self._robots.get(key)
                if tr is None:
                    self._robots[key] = _Track(t, d.x, d.y, theta)
                else:
                    tr.update(t, d.x, d.y, theta)
            if f.balls:
                x, y, _ = max(f.balls, key=lambda b: b[2])
                if self._ball is None:
                    self._ball = _Track(t, x, y, None)
                else:
                    self._ball.update(t, x, y, None)

    # -- queries -------------------------------------------------------------
    def robot(self, team: str, rid: int, t: float) -> RobotState | None:
        """State of one robot predicted to time t, or None if not (recently) seen."""
        tr = self._robots.get((team, rid))
        if tr is None or t - tr.t > self.LOST_AFTER:
            return None
        x, y, th, vx, vy, w = tr.state_at(t)
        return RobotState(team, rid, t, x, y, th, vx, vy, w, t - tr.t)

    def robots(self, t: float) -> list[RobotState]:
        out = []
        for team, rid in sorted(self._robots):
            s = self.robot(team, rid, t)
            if s is not None:
                out.append(s)
        return out

    def ball(self, t: float) -> BallState | None:
        b = self._ball
        if b is None or t - b.t > self.LOST_AFTER:
            return None
        x, y, _, vx, vy, _ = b.state_at(t)
        return BallState(t, x, y, vx, vy, t - b.t)

    def forget(self) -> None:
        """Drop all tracks (after teleporting a scene)."""
        self._robots.clear()
        self._ball = None
