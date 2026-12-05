r"""Hybrid A* + trajectory obstacle planner (a compact Python version of the AIM planner).

How a plan is made (``HybridPlanner.plan``):

1. **Direct.** Try the time-optimal trajectory straight to the goal. If it
   collides with nothing over time, use it (the common case, and the cheapest).
2. **A\* for static structure.** Robots standing still are rasterised into a
   grid; A* finds a route around them and line-of-sight smoothing turns it into
   a few waypoints. A* only runs when the straight line is blocked.
3. **Trajectory sampling.** Candidate trajectories head toward intermediate
   points (A* waypoints, points fanned around the robot, points beside the
   straight line), then switch toward the goal after a while. Every candidate
   is checked against all obstacles *over time*: moving robots are where they
   will be, not where they are now. The fastest safe one wins, with a small
   bonus for keeping the previous choice so the robot does not dither.
4. **Fallback.** If nothing is safe, the candidate that collides latest is used
   when that is far enough away; otherwise the robot brakes.

Obstacles are circles. A moving obstacle is extrapolated at constant velocity
with an uncertainty radius that grows with time; a teammate's committed
trajectory can be given exactly (``TrajectoryObstacle``).
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass
from dataclasses import field as _dc_field

import numpy as np

from .trajectory import BangBang2D, Limits, Path2D

ROBOT_RADIUS = 0.09   # m, SSL robot


# ----------------------------------------------------------------- obstacles
@dataclass(frozen=True)
class Obstacle:
    """A circular obstacle at (x, y) moving at (vx, vy) as observed at time ``t``.

    ``radius`` is the obstacle's own radius; ``growth`` (m/s) inflates it over
    the prediction horizon to cover acceleration and estimation error.
    """

    x: float
    y: float
    radius: float = ROBOT_RADIUS
    vx: float = 0.0
    vy: float = 0.0
    t: float = 0.0
    growth: float = 0.0
    horizon: float = math.inf     # s: only check this far ahead (e.g. lower-priority teammates)

    @property
    def moving(self) -> bool:
        return math.hypot(self.vx, self.vy) > 0.25 or self.growth > 0.0

    def centers(self, abs_ts: np.ndarray) -> np.ndarray:
        dt = abs_ts - self.t
        return np.stack((self.x + self.vx * dt, self.y + self.vy * dt), axis=-1)

    def radii(self, abs_ts: np.ndarray) -> np.ndarray:
        return self.radius + self.growth * np.clip(abs_ts - self.t, 0.0, None)


@dataclass(frozen=True)
class TrajectoryObstacle:
    """Another robot that will follow ``path`` from absolute time ``t0`` (e.g. a teammate)."""

    path: Path2D
    t0: float
    radius: float = ROBOT_RADIUS
    horizon: float = math.inf
    moving = True

    def centers(self, abs_ts: np.ndarray) -> np.ndarray:
        return self.path.sample(abs_ts - self.t0)[0]

    def radii(self, abs_ts: np.ndarray) -> np.ndarray:
        return np.full(len(abs_ts), self.radius)


@dataclass(frozen=True)
class Field:
    """Division B field. Robots may use the run-off area but must stay inside the walls."""

    length: float = 9.0
    width: float = 6.0
    boundary: float = 0.3

    @property
    def half_x(self) -> float:
        return self.length / 2 + self.boundary

    @property
    def half_y(self) -> float:
        return self.width / 2 + self.boundary


# ------------------------------------------------------------------------ A*
class GridAStar:
    """8-connected A* over an occupancy grid built from static circles."""

    def __init__(self, field: Field, resolution: float = 0.1) -> None:
        self.field = field
        self.res = resolution
        self.nx = int(round(2 * field.half_x / resolution)) + 1
        self.ny = int(round(2 * field.half_y / resolution)) + 1
        xs = -field.half_x + np.arange(self.nx) * resolution
        ys = -field.half_y + np.arange(self.ny) * resolution
        self._gx, self._gy = np.meshgrid(xs, ys, indexing="ij")

    def cell(self, p) -> tuple[int, int]:
        i = int(round((p[0] + self.field.half_x) / self.res))
        j = int(round((p[1] + self.field.half_y) / self.res))
        return min(max(i, 0), self.nx - 1), min(max(j, 0), self.ny - 1)

    def point(self, c) -> np.ndarray:
        return np.array([-self.field.half_x + c[0] * self.res, -self.field.half_y + c[1] * self.res])

    def occupancy(self, circles: np.ndarray, wall_margin: float) -> np.ndarray:
        """Blocked cells: inside an inflated circle (x, y, r) or too close to the walls."""
        occ = (np.abs(self._gx) > self.field.half_x - wall_margin) | \
              (np.abs(self._gy) > self.field.half_y - wall_margin)
        for x, y, r in circles:
            occ |= (self._gx - x) ** 2 + (self._gy - y) ** 2 < r * r
        return occ

    def _nearest_free(self, occ: np.ndarray, c: tuple[int, int]) -> tuple[int, int] | None:
        if not occ[c]:
            return c
        free = np.argwhere(~occ)
        if len(free) == 0:
            return None
        k = int(np.argmin((free[:, 0] - c[0]) ** 2 + (free[:, 1] - c[1]) ** 2))
        return int(free[k, 0]), int(free[k, 1])

    def search(self, start, goal, occ: np.ndarray) -> list[np.ndarray] | None:
        """Grid path from start to goal (inclusive, as points), or None."""
        s = self._nearest_free(occ, self.cell(start))
        g = self._nearest_free(occ, self.cell(goal))
        if s is None or g is None:
            return None
        nx, ny = self.nx, self.ny
        steps = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                 (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2))]

        def h(c):
            dx, dy = abs(c[0] - g[0]), abs(c[1] - g[1])
            return max(dx, dy) + (math.sqrt(2) - 1) * min(dx, dy)

        best = {s: 0.0}
        parent = {s: None}
        heap = [(h(s), 0.0, s)]
        while heap:
            _, cost, c = heapq.heappop(heap)
            if c == g:
                path = []
                while c is not None:
                    path.append(self.point(c))
                    c = parent[c]
                path.reverse()
                path[0], path[-1] = np.asarray(start, float), np.asarray(goal, float)
                return path
            if cost > best[c]:
                continue
            for dx, dy, w in steps:
                n = (c[0] + dx, c[1] + dy)
                if not (0 <= n[0] < nx and 0 <= n[1] < ny) or occ[n]:
                    continue
                if dx and dy and (occ[c[0] + dx, c[1]] or occ[c[0], c[1] + dy]):
                    continue                 # no corner cutting
                nc = cost + w
                if nc < best.get(n, math.inf):
                    best[n] = nc
                    parent[n] = c
                    heapq.heappush(heap, (nc + h(n), nc, n))
        return None


def _segment_clear(a, b, circles: np.ndarray) -> bool:
    """True if segment a-b stays outside every inflated circle (x, y, r)."""
    if len(circles) == 0:
        return True
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    L2 = float(ab @ ab)
    c = circles[:, :2]
    u = np.clip(((c - a) @ ab) / L2, 0.0, 1.0) if L2 > 1e-12 else np.zeros(len(c))
    closest = a + u[:, None] * ab
    return bool(np.all(np.hypot(*(closest - c).T) >= circles[:, 2]))


def smooth(path: list[np.ndarray], circles: np.ndarray) -> list[np.ndarray]:
    """Line-of-sight shortcutting: keep only the waypoints that are needed."""
    out = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not _segment_clear(path[i], path[j], circles):
            j -= 1
        out.append(path[j])
        i = j
    return out


# --------------------------------------------------------------------- planner
@dataclass
class PlannerConfig:
    clearance: float = 0.05          # m kept from every obstacle (on top of both radii)
    speed_margin: float = 0.05       # m extra at full speed, grows with (v/vmax)^2
    soft_clearance: float = 0.12     # m: below this, candidates pay a cost
    w_clearance: float = 2.0         # s per m of missing soft clearance
    w_switch: float = 0.08           # s penalty for abandoning the previous choice
    horizon: float = 2.5             # s: moving obstacles are checked this far ahead
    dt_check: float = 0.04           # s between collision samples
    grid_resolution: float = 0.1     # m (0.1 m was as good as 0.025 m in AIM tests)
    emergency_ttc: float = 0.5       # s: brake if the best candidate collides sooner
    robot_radius: float = ROBOT_RADIUS


@dataclass
class Plan:
    """A planned trajectory. ``path`` time 0 is absolute (local clock) time ``t_start``."""

    path: Path2D
    t_start: float
    kind: str                         # direct | sampled | astar | fallback | brake
    feasible: bool
    clearance: float                  # m, minimum predicted clearance (inf if none)
    subdest: np.ndarray | None = None
    waypoints: list = _dc_field(default_factory=list)   # smoothed A* waypoints (if A* ran)
    candidates: int = 1
    plan_ms: float = 0.0


@dataclass
class _MoverTable:
    ts: np.ndarray          # (n,) seconds after t_start
    centers: np.ndarray     # (M, n, 2)
    radii: np.ndarray       # (M, n); -inf where the obstacle is beyond its horizon


@dataclass
class _Check:
    feasible: bool
    clearance: float
    t_hit: float


class HybridPlanner:
    """A* + time-optimal trajectory sampling. One instance per robot (keeps hysteresis)."""

    def __init__(self, limits: Limits = Limits(), config: PlannerConfig = PlannerConfig(),
                 field: Field = Field()) -> None:
        self.limits = limits
        self.cfg = config
        self.field = field
        self.astar = GridAStar(field, config.grid_resolution)
        self._prev_subdest: np.ndarray | None = None

    # -- collision checking --------------------------------------------------
    def movers_table(self, t_start: float, movers) -> "_MoverTable":
        """Positions and radii of all moving obstacles on the collision-check time
        grid, computed once and shared by every candidate of a planning cycle."""
        cfg = self.cfg
        movers = list(movers)
        n = int(math.ceil(cfg.horizon / cfg.dt_check)) + 1
        ts = np.arange(n) * cfg.dt_check
        if not movers:
            return _MoverTable(ts, np.zeros((0, n, 2)), np.zeros((0, n)))
        abs_ts = t_start + ts
        cen = np.stack([ob.centers(abs_ts) for ob in movers])                      # (M, n, 2)
        rad = np.stack([ob.radii(abs_ts) for ob in movers])                        # (M, n)
        hz = np.array([min(cfg.horizon, ob.horizon) for ob in movers])
        rad = np.where(ts[None, :] <= hz[:, None], rad, -np.inf)                  # beyond horizon: ignore
        return _MoverTable(ts, cen, rad)

    def check(self, path: Path2D, t_start: float, statics: np.ndarray, movers) -> _Check:
        """Predicted clearance of ``path`` against all obstacles over time.

        ``movers`` is a list of moving obstacles or a table from :meth:`movers_table`
        built for the same ``t_start``. The path is sampled every ``dt_check``
        seconds until it has ended (it stays at its end state afterwards)."""
        cfg = self.cfg
        if not isinstance(movers, _MoverTable):
            movers = self.movers_table(t_start, movers)
        T = path.total_time
        ts = np.arange(int(math.ceil(T / cfg.dt_check)) + 1) * cfg.dt_check
        P, V = path.sample(ts)
        speed = np.hypot(V[:, 0], V[:, 1])
        margin = cfg.robot_radius + cfg.clearance + cfg.speed_margin * np.minimum(speed / self.limits.vmax, 1.0) ** 2

        cols = []
        # Walls: clearance to the boundary of the playable area.
        hx, hy = self.field.half_x, self.field.half_y
        cols.append(np.minimum(hx - np.abs(P[:, 0]), hy - np.abs(P[:, 1]))[:, None] - cfg.robot_radius)
        if len(statics):
            d = np.hypot(P[:, None, 0] - statics[None, :, 0], P[:, None, 1] - statics[None, :, 1])
            cols.append(d - statics[None, :, 2] - margin[:, None])
        if len(movers.centers):
            k = min(len(ts), len(movers.ts))
            cen, rad = movers.centers[:, :k], movers.radii[:, :k]
            d = np.hypot(P[None, :k, 0] - cen[..., 0], P[None, :k, 1] - cen[..., 1]) - rad - margin[None, :k]
            c = np.full((len(ts), len(cen)), np.inf)
            c[:k] = d.T                                    # -inf radius (beyond horizon) gives +inf
            cols.append(c)
        C = np.hstack(cols)
        init = C[0]
        # Overlapping at the start is only a violation if it gets worse (lets a
        # robot that is already too close move away).
        bad = (C < 0) & ((init >= 0) | (C < init - 0.005))
        hit_rows = np.flatnonzero(bad.any(axis=1))
        clear = float(C[:, init >= 0].min()) if (init >= 0).any() else float("inf")
        if hit_rows.size:
            return _Check(False, clear, float(ts[hit_rows[0]]))
        return _Check(True, clear, math.inf)

    # -- planning ------------------------------------------------------------
    def plan(self, t_start: float, p0, v0, goal, goal_v=(0.0, 0.0), obstacles=()) -> Plan:
        """Plan from state (p0, v0) at absolute time t_start to goal (position, velocity)."""
        t_wall = time.perf_counter()
        cfg, lim = self.cfg, self.limits
        p0, v0 = np.asarray(p0, float), np.asarray(v0, float)
        goal, goal_v = self._clamp_to_field(np.asarray(goal, float)), np.asarray(goal_v, float)
        statics = np.array([(o.x, o.y, o.radius) for o in obstacles
                            if isinstance(o, Obstacle) and not o.moving]).reshape(-1, 3)
        movers = self.movers_table(t_start, [o for o in obstacles if not (isinstance(o, Obstacle) and not o.moving)])

        def done(plan: Plan) -> Plan:
            plan.plan_ms = (time.perf_counter() - t_wall) * 1000.0
            self._prev_subdest = plan.subdest
            return plan

        direct = Path2D(BangBang2D.generate(p0, v0, goal, goal_v, lim))
        chk = self.check(direct, t_start, statics, movers)
        if chk.feasible:
            return done(Plan(direct, t_start, "direct", True, chk.clearance))

        # Static structure in the way: A* waypoints (inflated by radius + clearance).
        inflate = cfg.robot_radius + cfg.clearance + 0.02
        circles = statics + np.array([0.0, 0.0, inflate]) if len(statics) else statics
        waypoints: list[np.ndarray] = []
        if len(statics) and not _segment_clear(p0, goal, circles):
            occ = self.astar.occupancy(circles, cfg.robot_radius + 0.02)
            raw = self.astar.search(p0, goal, occ)
            if raw is not None:
                waypoints = smooth(raw, circles)[1:-1]

        best: tuple[float, Plan] | None = None
        least_bad: tuple[float, Path2D, np.ndarray | None] = (chk.t_hit, direct, None)
        n = 1

        def consider(path: Path2D, kind: str, sd) -> None:
            nonlocal best, least_bad, n
            n += 1
            c = self.check(path, t_start, statics, movers)
            if not c.feasible:
                if c.t_hit > least_bad[0]:
                    least_bad = (c.t_hit, path, sd)
                return
            cost = path.total_time + cfg.w_clearance * max(0.0, cfg.soft_clearance - c.clearance)
            if self._prev_subdest is not None and (sd is None or np.linalg.norm(sd - self._prev_subdest) > 0.15):
                cost += cfg.w_switch
            if best is None or cost < best[0]:
                best = (cost, Plan(path, t_start, kind, True, c.clearance, sd, waypoints))

        if waypoints:   # follow the A* route through its waypoints without stopping
            consider(self._chain(p0, v0, waypoints + [goal], goal_v), "astar", waypoints[0])

        # Sub-destinations, cheapest lower-bound first; stop once none can win.
        self._v0 = v0
        for lb, sd in self._subdests(p0, goal, waypoints, circles):
            if best is not None and lb > best[0]:
                break
            first = BangBang2D.generate(p0, v0, sd, (0.0, 0.0), lim)
            for cut in (0.4, first.total_time):
                if cut > first.total_time + 1e-9:
                    continue
                consider(Path2D(first).then(cut, goal, goal_v, lim), "sampled", sd)

        if best is not None:
            plan = best[1]
            plan.candidates = n
            return done(plan)
        t_hit, path, sd = least_bad
        if t_hit >= cfg.emergency_ttc:
            return done(Plan(path, t_start, "fallback", False, 0.0, sd, waypoints, n))
        return done(Plan(self._brake(p0, v0), t_start, "brake", False, 0.0, None, waypoints, n))

    # -- helpers -------------------------------------------------------------
    def _clamp_to_field(self, p: np.ndarray) -> np.ndarray:
        m = self.cfg.robot_radius + 0.02
        return np.array([np.clip(p[0], -self.field.half_x + m, self.field.half_x - m),
                         np.clip(p[1], -self.field.half_y + m, self.field.half_y - m)])

    def _subdests(self, p0, goal, waypoints, circles):
        """Candidate intermediate points with a lower bound on the trip time through them."""
        to_goal = goal - p0
        dist = float(np.hypot(*to_goal))
        heading = math.atan2(to_goal[1], to_goal[0]) if dist > 1e-6 else 0.0
        pts = list(waypoints[:2])
        for r in (0.5, 1.0, 1.7):
            for k in range(12):
                a = heading + (k + 0.5) * math.pi / 6
                pts.append(p0 + r * np.array([math.cos(a), math.sin(a)]))
        if dist > 1e-6:
            normal = np.array([-to_goal[1], to_goal[0]]) / dist
            for f in (0.35, 0.65):
                for off in (-1.2, -0.6, -0.3, 0.3, 0.6, 1.2):
                    pts.append(p0 + f * to_goal + off * normal)
        if self._prev_subdest is not None:
            pts.append(self._prev_subdest)
        out = []
        speed0 = float(np.hypot(*self._v0))
        m = self.cfg.robot_radius + 0.03
        for sd in pts:
            if abs(sd[0]) > self.field.half_x - m or abs(sd[1]) > self.field.half_y - m:
                continue
            if len(circles) and np.any(np.hypot(*(circles[:, :2] - sd).T) < circles[:, 2]):
                continue
            length = float(np.hypot(*(sd - p0)) + np.hypot(*(goal - sd)))
            out.append((self._time_bound(length, speed0), np.asarray(sd, float)))
        out.sort(key=lambda e: e[0])
        return out

    def _time_bound(self, length: float, speed0: float) -> float:
        """Approximate lower bound on the time to travel ``length`` starting at ``speed0``:
        the rest-to-rest bang-bang time, minus the head start the initial speed gives."""
        lim = self.limits
        k = 1.0 / lim.acc + 1.0 / lim.brk
        if length <= lim.vmax ** 2 * k / 2:          # never reaches vmax
            vp = math.sqrt(2 * length / k)
            t = vp * k
        else:
            t = lim.vmax * k + (length - lim.vmax ** 2 * k / 2) / lim.vmax
        return max(0.0, t - speed0 / lim.acc)

    def _chain(self, p0, v0, points, goal_v) -> Path2D:
        """Time-optimal pieces through each point, passing intermediate ones at a
        speed that depends on how sharply the route turns there."""
        lim = self.limits
        pts = [np.asarray(p0, float)] + [np.asarray(p, float) for p in points]
        vels = []
        for i in range(1, len(pts) - 1):
            a, b = pts[i] - pts[i - 1], pts[i + 1] - pts[i]
            la, lb = np.hypot(*a), np.hypot(*b)
            if la < 1e-6 or lb < 1e-6:
                vels.append(np.zeros(2))
                continue
            cos_turn = float(a @ b) / (la * lb)
            speed = lim.vmax * 0.6 * max(0.0, cos_turn)
            speed = min(speed, math.sqrt(2 * lim.brk * lb))    # must still be able to stop
            vels.append(b / lb * speed)
        vels.append(np.asarray(goal_v, float))
        path = Path2D(BangBang2D.generate(pts[0], v0, pts[1], vels[0], lim))
        for i in range(2, len(pts)):
            path.then(path.pieces[-1].total_time, pts[i], vels[i - 1], lim)
        return path

    def _brake(self, p0, v0) -> Path2D:
        speed = float(np.hypot(*v0))
        stop = p0 + v0 * (speed / (2 * self.limits.brk)) if speed > 1e-6 else p0
        return Path2D(BangBang2D.generate(p0, v0, stop, (0.0, 0.0), self.limits))
