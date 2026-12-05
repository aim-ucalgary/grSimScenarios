"""Time-optimal bang-bang trajectories (Python port of the AIM C++ planner).

A bang-bang profile drives one axis from (s0, v0) to (s1, v1) as fast as the
limits allow: full acceleration, an optional cruise at the speed limit, then
full braking. ``BangBang2D`` runs one profile per axis and searches the split
of the limits between x and y so that both axes finish at the same time, which
gives straight, predictable motion. (TIGERs Mannheim describe the same
technique; this is an independent implementation, cross-checked against the
AIM C++ planner in ``tests/test_trajectory.py``.)

Units: metres, seconds, radians. Every ``at``/``sample`` call takes the time
since the start of the trajectory. Before the start (t < 0) the trajectory
extrapolates backwards at its initial velocity; after the end it holds the
final position (or keeps moving at a non-zero final velocity). The backward
extrapolation matters: a trajectory planned to start slightly in the future
(latency compensation) must not pull the reference ahead of the robot.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_EPS = 1e-9


def wrap_angle(a: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class Limits:
    """Motion limits for one robot.

    The defaults are grSim calibration values (measured acceleration and
    braking of grSim's robot model, with a small margin), NOT AIM hardware
    measurements.
    """

    vmax: float = 3.0     # m/s, translational speed
    acc: float = 3.4      # m/s^2, when speeding up
    brk: float = 3.4      # m/s^2, when slowing down
    wmax: float = 8.0     # rad/s, rotation rate
    alpha: float = 25.0   # rad/s^2, rotational acceleration

    def scaled(self, speed: float = 1.0, accel: float = 1.0) -> "Limits":
        """A copy with the speed and/or acceleration limits scaled."""
        return Limits(self.vmax * speed, self.acc * accel, self.brk * accel, self.wmax, self.alpha)


# --------------------------------------------------------------------------- 1D
def _sgn(v: float) -> float:
    return 1.0 if v > 0 else (-1.0 if v < 0 else 0.0)


def _change_dist(va: float, vb: float, acc: float, brk: float) -> float:
    """Distance covered while changing velocity from va to vb."""
    if va * vb >= 0.0:
        if abs(vb) >= abs(va):
            return (vb * vb - va * va) / (2.0 * acc) * _sgn(vb)
        return (va * va - vb * vb) / (2.0 * brk) * _sgn(va)
    return va * va / (2.0 * brk) * _sgn(va) + vb * vb / (2.0 * acc) * _sgn(vb)


def _change_time(va: float, vb: float, acc: float, brk: float) -> float:
    """Time needed to change velocity from va to vb."""
    if va * vb >= 0.0:
        return abs(vb - va) / (acc if abs(vb) >= abs(va) else brk)
    return abs(va) / brk + abs(vb) / acc


class BangBang1D:
    """Time-optimal 1D profile from (s0, v0) to (s1, v1).

    Uses ``acc`` when |v| increases and ``brk`` when it decreases, and never
    exceeds ``vmax``. Build with :meth:`generate`.
    """

    __slots__ = ("_t_end", "_s0", "_v0", "_a", "s_end", "v_end")

    def __init__(self) -> None:
        self._t_end: list[float] = []   # absolute end time of each constant-acceleration part
        self._s0: list[float] = []
        self._v0: list[float] = []
        self._a: list[float] = []
        self.s_end = 0.0
        self.v_end = 0.0

    @property
    def total_time(self) -> float:
        return self._t_end[-1] if self._t_end else 0.0

    # -- construction ------------------------------------------------------
    def _part(self, s: float, t: float, v0: float, a: float, dur: float) -> tuple[float, float]:
        if dur <= _EPS:
            return s, t
        self._s0.append(s)
        self._v0.append(v0)
        self._a.append(a)
        t += dur
        self._t_end.append(t)
        return s + v0 * dur + 0.5 * a * dur * dur, t

    def _change(self, s: float, t: float, va: float, vb: float, acc: float, brk: float) -> tuple[float, float]:
        if va * vb >= 0.0:
            a = acc if abs(vb) >= abs(va) else brk
            return self._part(s, t, va, _sgn(vb - va) * a, abs(vb - va) / a)
        s, t = self._part(s, t, va, -_sgn(va) * brk, abs(va) / brk)
        return self._part(s, t, 0.0, _sgn(vb) * acc, abs(vb) / acc)

    @staticmethod
    def _solve(s0: float, v0: float, s1: float, v1: float,
               vmax: float, acc: float, brk: float) -> tuple[float, float, float]:
        """Peak velocity ``vp`` and cruise time of the time-optimal profile
        v0 -> vp (-> cruise at vp) -> v1. Returns (v1 clamped to vmax, vp, cruise)."""
        v1 = min(max(v1, -vmax), vmax)
        delta = s1 - s0

        def dist(vp: float) -> float:   # distance covered going v0 -> vp -> v1 (no cruise)
            return _change_dist(v0, vp, acc, brk) + _change_dist(vp, v1, acc, brk)

        d_hi, d_lo = dist(vmax), dist(-vmax)
        if d_hi <= delta:
            return v1, vmax, (delta - d_hi) / vmax
        if d_lo >= delta:
            return v1, -vmax, (delta - d_lo) / -vmax
        # dist() is non-decreasing in vp and quadratic (c2*vp^2 + c0) between
        # the breakpoints below: solve on the interval that brackets delta.
        bp = sorted((-vmax, 0.0, min(max(v0, -vmax), vmax), v1, vmax))
        for lo, hi in zip(bp, bp[1:]):
            if hi - lo < 1e-12:
                continue
            dl, dh = dist(lo), dist(hi)
            if not (dl - 1e-12 <= delta <= dh + 1e-12):
                continue
            den = hi * hi - lo * lo
            if abs(den) < 1e-15 or abs(dh - dl) < 1e-15:
                return v1, lo, 0.0
            c2 = (dh - dl) / den
            c0 = dl - c2 * lo * lo
            root = math.sqrt(max(0.0, (delta - c0) / c2))
            return v1, min(max(_sgn(0.5 * (lo + hi)) * root, lo), hi), 0.0
        lo, hi = -vmax, vmax       # numerical safety net: bisection on the monotone dist()
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if dist(mid) < delta else (lo, mid)
        return v1, 0.5 * (lo + hi), 0.0

    @classmethod
    def duration(cls, s0: float, v0: float, s1: float, v1: float,
                 vmax: float, acc: float, brk: float) -> float:
        """Total time of the profile :meth:`generate` would build (no allocation)."""
        vmax, acc, brk = max(vmax, 1e-6), max(acc, 1e-6), max(brk, 1e-6)
        v1, vp, cruise = cls._solve(s0, v0, s1, v1, vmax, acc, brk)
        return _change_time(v0, vp, acc, brk) + cruise + _change_time(vp, v1, acc, brk)

    @classmethod
    def generate(cls, s0: float, v0: float, s1: float, v1: float,
                 vmax: float, acc: float, brk: float) -> "BangBang1D":
        self = cls()
        s0, v0, s1, v1 = float(s0), float(v0), float(s1), float(v1)
        vmax, acc, brk = max(float(vmax), 1e-6), max(float(acc), 1e-6), max(float(brk), 1e-6)
        v1, vp, cruise = self._solve(s0, v0, s1, v1, vmax, acc, brk)
        s, t = s0, 0.0
        s, t = self._change(s, t, v0, vp, acc, brk)
        s, t = self._part(s, t, vp, 0.0, cruise)
        self._change(s, t, vp, v1, acc, brk)
        if not self._t_end:   # already at the target state
            self._t_end, self._s0, self._v0, self._a = [0.0], [s0], [v1], [0.0]
        self.s_end, self.v_end = s1, v1
        return self

    # -- evaluation --------------------------------------------------------
    def at(self, t: float) -> tuple[float, float, float]:
        """(position, velocity, acceleration) at time t."""
        T = self.total_time
        if t >= T:
            return self.s_end + self.v_end * (t - T), self.v_end, 0.0
        if t < 0.0:
            return self._s0[0] + self._v0[0] * t, self._v0[0], 0.0
        i = 0
        while t >= self._t_end[i]:
            i += 1
        d = t - (self._t_end[i - 1] if i else 0.0)
        a = self._a[i]
        return self._s0[i] + self._v0[i] * d + 0.5 * a * d * d, self._v0[i] + a * d, a

    def sample(self, ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorised positions and velocities for an array of times."""
        ts = np.asarray(ts, dtype=float)
        ends = np.asarray(self._t_end)
        starts = np.concatenate(([0.0], ends[:-1]))
        i = np.clip(np.searchsorted(ends, ts, side="right"), 0, len(ends) - 1)
        s0, v0, a = np.asarray(self._s0)[i], np.asarray(self._v0)[i], np.asarray(self._a)[i]
        d = ts - starts[i]
        pos = s0 + v0 * d + 0.5 * a * d * d
        vel = v0 + a * d
        before, after = ts < 0.0, ts >= self.total_time
        pos = np.where(before, self._s0[0] + self._v0[0] * ts, pos)
        vel = np.where(before, self._v0[0], vel)
        pos = np.where(after, self.s_end + self.v_end * (ts - self.total_time), pos)
        vel = np.where(after, self.v_end, vel)
        return pos, vel


# --------------------------------------------------------------------------- 2D
class BangBang2D:
    """Synchronised 2D bang-bang trajectory.

    Each axis gets the share (cos a, sin a) of the limits, so the vector speed
    never exceeds vmax, and ``a`` is chosen by bisection so both axes arrive
    within 1 ms of each other.
    """

    __slots__ = ("x", "y")

    SYNC_ACCURACY = 1e-3   # s

    def __init__(self, x: BangBang1D, y: BangBang1D) -> None:
        self.x, self.y = x, y

    @classmethod
    def generate(cls, p0, v0, p1, v1, limits: Limits) -> "BangBang2D":
        p0x, p0y = float(p0[0]), float(p0[1])
        v0x, v0y = float(v0[0]), float(v0[1])
        p1x, p1y = float(p1[0]), float(p1[1])
        v1x, v1y = float(v1[0]), float(v1[1])
        n1 = math.hypot(v1x, v1y)
        if n1 > limits.vmax:
            v1x, v1y = v1x * limits.vmax / n1, v1y * limits.vmax / n1
        vmax = limits.vmax
        # The split angle is searched first among the angles at which both
        # axes' shares cover their initial and final speeds; otherwise one axis
        # brakes while the other accelerates and the speed briefly exceeds vmax.
        # Some end velocities cannot be met with both axes arriving together
        # (e.g. a large final speed that the geometry only allows after a
        # loop). Then the final velocity is reduced until they can: the end
        # position is always exact, the pass-through speed is best effort.
        for scale in (1.0, 0.5, 0.25, 0.0):
            fx, fy = v1x * scale, v1y * scale
            args = (p0x, v0x, p1x, fx, p0y, v0y, p1y, fy, limits)
            lo, hi = 0.0, math.pi / 2
            vx, vy = max(abs(v0x), abs(fx)), max(abs(v0y), abs(fy))
            if vx <= vmax and vy <= vmax:
                l, h = math.asin(min(1.0, vy / vmax)), math.acos(min(1.0, vx / vmax))
                if l <= h:
                    lo, hi = l, h
            alpha, err = cls._bisect(*args, lo, hi)
            if err >= cls.SYNC_ACCURACY and (lo, hi) != (0.0, math.pi / 2):
                alpha, err = cls._bisect(*args, 0.0, math.pi / 2)
            if err >= cls.SYNC_ACCURACY and scale == 0.0:
                alpha, err = cls._scan(*args, lo, hi)   # slow; only as the last resort
            if err < cls.SYNC_ACCURACY or scale == 0.0:
                return cls(*cls._axes(alpha, *args))
        raise AssertionError("unreachable")

    @staticmethod
    def _shares(alpha: float) -> tuple[float, float]:
        return max(math.cos(alpha), 1e-4), max(math.sin(alpha), 1e-4)

    @classmethod
    def _dt(cls, alpha, p0x, v0x, p1x, v1x, p0y, v0y, p1y, v1y, limits: Limits) -> float:
        """x-axis time minus y-axis time when x gets share cos(alpha) of the limits."""
        c, s = cls._shares(alpha)
        vmax, acc, brk = limits.vmax, limits.acc, limits.brk
        return (BangBang1D.duration(p0x, v0x, p1x, v1x, vmax * c, acc * c, brk * c)
                - BangBang1D.duration(p0y, v0y, p1y, v1y, vmax * s, acc * s, brk * s))

    @classmethod
    def _axes(cls, alpha, p0x, v0x, p1x, v1x, p0y, v0y, p1y, v1y, limits: Limits):
        c, s = cls._shares(alpha)
        vmax, acc, brk = limits.vmax, limits.acc, limits.brk
        return (BangBang1D.generate(p0x, v0x, p1x, v1x, vmax * c, acc * c, brk * c),
                BangBang1D.generate(p0y, v0y, p1y, v1y, vmax * s, acc * s, brk * s))

    @classmethod
    def _bisect(cls, *args_and_range):
        """Bisect the split angle in [lo, hi] until both axes take the same time.
        Returns (alpha, |time difference|)."""
        *args, lo, hi = args_and_range
        alpha = 0.5 * (lo + hi)
        for _ in range(50):
            dt = cls._dt(alpha, *args)
            if abs(dt) < cls.SYNC_ACCURACY or hi - lo < 1e-9:
                break
            if dt > 0:      # x is slower: give it a larger share
                hi = alpha
            else:
                lo = alpha
            alpha = 0.5 * (lo + hi)
        return alpha, abs(dt)

    @classmethod
    def _scan(cls, *args_and_range, n: int = 32):
        """Fallback when the axis times are not monotone in the split angle (a
        1D profile can jump between "reach directly" and "overshoot and come
        back" as its share of the limits shrinks). Scan all splits, bisect every
        sign change, and keep the fastest synchronised result, preferring splits
        inside the speed-feasible range [lo, hi]. Returns (alpha, |dt|)."""
        *args, lo, hi = args_and_range
        grid = np.linspace(1e-3, math.pi / 2 - 1e-3, n)
        dts = [cls._dt(a, *args) for a in grid]
        best, best_key = None, None
        for k in range(n - 1):
            if dts[k] == 0 or dts[k] * dts[k + 1] < 0:
                alpha, err = cls._bisect(*args, grid[k], grid[k + 1])
                if err >= cls.SYNC_ACCURACY:
                    continue        # a jump, not a crossing
                tx, ty = cls._axes(alpha, *args)
                key = (not (lo <= alpha <= hi), max(tx.total_time, ty.total_time))
                if best_key is None or key < best_key:
                    best, best_key = (alpha, err), key
        if best is not None:
            return best
        # Nothing synchronises (degenerate input): take the closest match.
        k = int(np.argmin(np.abs(dts)))
        return grid[k], abs(dts[k])

    @property
    def total_time(self) -> float:
        return max(self.x.total_time, self.y.total_time)

    @property
    def final_pos(self) -> np.ndarray:
        return np.array([self.x.s_end, self.y.s_end])

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """(position, velocity) at time t, as numpy 2-vectors."""
        px, vx, _ = self.x.at(t)
        py, vy, _ = self.y.at(t)
        return np.array([px, py]), np.array([vx, vy])

    def pos(self, t: float) -> np.ndarray:
        return self.at(t)[0]

    def vel(self, t: float) -> np.ndarray:
        return self.at(t)[1]

    def sample(self, ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Positions (N, 2) and velocities (N, 2) for an array of times."""
        px, vx = self.x.sample(ts)
        py, vy = self.y.sample(ts)
        return np.stack((px, py), axis=-1), np.stack((vx, vy), axis=-1)


class Path2D:
    """A trajectory made of BangBang2D pieces played one after another.

    Each piece may be cut short; the next piece is generated from the state at
    the cut. This is how the obstacle planner expresses "head toward this
    intermediate point, then turn toward the goal".
    """

    __slots__ = ("pieces", "starts", "durations")

    def __init__(self, first: BangBang2D) -> None:
        self.pieces = [first]
        self.starts = [0.0]
        self.durations = [first.total_time]

    def then(self, cut: float, goal_p, goal_v, limits: Limits) -> "Path2D":
        """Cut the last piece at ``cut`` seconds (from its start) and continue to the goal."""
        last = self.pieces[-1]
        cut = min(max(cut, 0.0), last.total_time)
        p, v = last.at(cut)
        self.durations[-1] = cut
        nxt = BangBang2D.generate(p, v, goal_p, goal_v, limits)
        self.pieces.append(nxt)
        self.starts.append(self.starts[-1] + cut)
        self.durations.append(nxt.total_time)
        return self

    @property
    def total_time(self) -> float:
        return self.starts[-1] + self.durations[-1]

    @property
    def final_pos(self) -> np.ndarray:
        return self.pieces[-1].final_pos

    def _index(self, t: float) -> int:
        i = 0
        while i < len(self.pieces) - 1 and t >= self.starts[i] + self.durations[i]:
            i += 1
        return i

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        i = self._index(t)
        return self.pieces[i].at(t - self.starts[i])

    def pos(self, t: float) -> np.ndarray:
        return self.at(t)[0]

    def vel(self, t: float) -> np.ndarray:
        return self.at(t)[1]

    def sample(self, ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ts = np.asarray(ts, dtype=float)
        if len(self.pieces) == 1:
            return self.pieces[0].sample(ts)
        P = np.empty((len(ts), 2))
        V = np.empty((len(ts), 2))
        bounds = [s + d for s, d in zip(self.starts, self.durations)]
        idx = np.searchsorted(np.asarray(bounds[:-1]), ts, side="right")
        for i, piece in enumerate(self.pieces):
            m = idx == i
            if m.any():
                P[m], V[m] = piece.sample(ts[m] - self.starts[i])
        return P, V


def straight(p0, v0, p1, v1, limits: Limits) -> Path2D:
    """Single-piece time-optimal trajectory."""
    return Path2D(BangBang2D.generate(p0, v0, p1, v1, limits))


# --------------------------------------------------------------------- heading
class OrientTrajectory:
    """Time-optimal rotation from (theta0, omega0) to theta1 along the shortest way."""

    __slots__ = ("_p",)

    def __init__(self, theta0: float, omega0: float, theta1: float, wmax: float, alpha: float) -> None:
        target = theta0 + wrap_angle(theta1 - theta0)
        omega0 = min(max(omega0, -wmax), wmax)
        self._p = BangBang1D.generate(theta0, omega0, target, 0.0, wmax, alpha, alpha)

    @property
    def total_time(self) -> float:
        return self._p.total_time

    def at(self, t: float) -> tuple[float, float]:
        """(unwrapped angle, rate) at time t."""
        a, w, _ = self._p.at(t)
        return a, w
