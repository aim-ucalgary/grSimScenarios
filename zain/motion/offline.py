"""A small stand-in for grSim, so scenarios and tests run on any laptop.

``OfflineSim`` has the same interface as ``GrSimLink`` but runs on a virtual
clock (as fast as the computer allows). Robots are omnidirectional discs that
follow velocity commands after a delay, with limited acceleration and a short
response lag; vision frames arrive at 60 Hz with noise and latency; touching
robots are pushed apart.

It is NOT a physics simulator and its numbers are not grSim results: use it to
check that code runs and behaves sensibly, then measure in grSim. Every result
it produces is labelled ``backend = "offline"``.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .planner import ROBOT_RADIUS
from .trajectory import wrap_angle
from .wire import Detection, DetectionFrame, Placement, RobotCommand


@dataclass
class OfflineConfig:
    accel: float = 3.8            # m/s^2, the robot's real limit (planner plans with 3.4)
    alpha: float = 30.0           # rad/s^2
    vmax: float = 3.5             # m/s
    response: float = 0.02        # s, first-order velocity response
    command_delay: float = 0.02   # s, command -> wheels
    vision_rate: float = 60.0     # Hz
    vision_latency: float = 0.01  # s, capture -> delivery
    pos_noise: float = 0.0015     # m (1 sigma)
    angle_noise: float = 0.005    # rad (1 sigma)
    step: float = 0.002           # s, integration step
    seed: int = 1


@dataclass
class _Body:
    team: str
    id: int
    p: np.ndarray
    v: np.ndarray
    th: float
    w: float
    cmd: np.ndarray            # (vx, vy, w) field frame, currently applied


class OfflineSim:
    name = "offline"

    def __init__(self, config: OfflineConfig = OfflineConfig()) -> None:
        self.cfg = config
        self.t = 0.0
        self._next_frame = 0.0
        self._frame_no = 0
        self.bodies: dict[tuple[str, int], _Body] = {}
        self._pending: deque = deque()        # (apply_time, team, RobotCommand)
        self._outbox: deque = deque()         # (deliver_time, DetectionFrame)
        self._ball: np.ndarray | None = None
        self.rng = np.random.default_rng(config.seed)
        self.contacts = 0

    # -- backend interface ---------------------------------------------------
    def now(self) -> float:
        return self.t

    def sleep_until(self, t: float) -> None:
        while self.t < t - 1e-12:
            self._step(min(self.cfg.step, t - self.t))

    def poll(self) -> list[DetectionFrame]:
        out = []
        while self._outbox and self._outbox[0][0] <= self.t:
            out.append(self._outbox.popleft()[1])
        return out

    def send(self, team: str, commands: list[RobotCommand]) -> None:
        for c in commands:
            self._pending.append((self.t + self.cfg.command_delay, team, c))

    def teleport(self, robots: list[Placement] = (), ball=None) -> None:
        for r in robots:
            key = (r.team, r.id)
            if not r.present:
                self.bodies.pop(key, None)
                continue
            self.bodies[key] = _Body(r.team, r.id, np.array([r.x, r.y], float), np.array([r.vx, r.vy], float),
                                     r.theta, 0.0, np.zeros(3))
        if ball is not None:
            self._ball = np.array(ball[:2], float)

    def close(self) -> None:
        pass

    # -- simulation ----------------------------------------------------------
    def _step(self, h: float) -> None:
        cfg = self.cfg
        while self._pending and self._pending[0][0] <= self.t:
            _, team, c = self._pending.popleft()
            b = self.bodies.get((team, c.id))
            if b is None:
                continue
            vx, vy = c.vx, c.vy
            if c.frame == "local":
                cs, sn = math.cos(b.th), math.sin(b.th)
                vx, vy = cs * c.vx - sn * c.vy, sn * c.vx + cs * c.vy
            b.cmd = np.array([vx, vy, c.w], float)
        k = min(h / cfg.response, 1.0)
        for b in self.bodies.values():
            target = b.cmd[:2]
            n = np.hypot(*target)
            if n > cfg.vmax:
                target = target * cfg.vmax / n
            dv = (target - b.v) * k
            n = np.hypot(*dv)
            if n > cfg.accel * h:
                dv *= cfg.accel * h / n
            b.v = b.v + dv
            dw = float(np.clip((b.cmd[2] - b.w) * k, -cfg.alpha * h, cfg.alpha * h))
            b.w += dw
            b.p = b.p + b.v * h
            b.th = wrap_angle(b.th + b.w * h)
        self._collide()
        self.t += h
        if self.t >= self._next_frame:
            self._capture()
            self._next_frame += 1.0 / cfg.vision_rate

    def _collide(self) -> None:
        bodies = list(self.bodies.values())
        for i in range(len(bodies)):
            for j in range(i + 1, len(bodies)):
                a, b = bodies[i], bodies[j]
                d = b.p - a.p
                dist = float(np.hypot(*d))
                pen = 2 * ROBOT_RADIUS - dist
                if pen <= 0:
                    continue
                n = d / dist if dist > 1e-9 else np.array([1.0, 0.0])
                a.p -= n * pen / 2
                b.p += n * pen / 2
                rel = float((b.v - a.v) @ n)
                if rel < 0:
                    a.v += n * rel / 2
                    b.v -= n * rel / 2

    def _capture(self) -> None:
        cfg = self.cfg
        frame = DetectionFrame(self.t, 0, self._frame_no)
        self._frame_no += 1
        for b in self.bodies.values():
            nx, ny = self.rng.normal(0.0, cfg.pos_noise, 2)
            frame.robots.append(Detection(b.team, b.id, b.p[0] + nx, b.p[1] + ny,
                                          wrap_angle(b.th + self.rng.normal(0.0, cfg.angle_noise))))
        if self._ball is not None:
            frame.balls.append((float(self._ball[0]), float(self._ball[1]), 1.0))
        self._outbox.append((self.t + cfg.vision_latency, frame))
