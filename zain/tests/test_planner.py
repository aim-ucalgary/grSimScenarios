"""Hybrid planner: direct when clear, A*/sampling when blocked, moving obstacles, the field."""

import numpy as np
import pytest

from motion.planner import Field, GridAStar, HybridPlanner, Obstacle, TrajectoryObstacle
from motion.trajectory import BangBang2D, Limits, Path2D

L = Limits()
R = 0.09


def column(x, y0, y1, step=0.19):
    n = int(round(abs(y1 - y0) / step))
    return [(x, y0 + (y1 - y0) * k / n) for k in range(n + 1)]


def statics(pts):
    return [Obstacle(x, y, R) for x, y in pts]


def min_gap(plan, obstacles, dt=0.01):
    ts = np.arange(0, plan.path.total_time, dt)
    P, _ = plan.path.sample(ts)
    gaps = [np.hypot(P[:, 0] - o.x, P[:, 1] - o.y) - o.radius - R for o in obstacles]
    return float(np.min(gaps))


def assert_reaches(plan, goal):
    assert plan.feasible
    assert np.allclose(plan.path.final_pos, goal, atol=1e-6)


def test_clear_field_uses_the_direct_trajectory():
    plan = HybridPlanner(L).plan(0.0, (-3, 0), (0, 0), (3, 0))
    assert plan.kind == "direct"
    assert_reaches(plan, (3, 0))
    assert plan.path.total_time == pytest.approx(BangBang2D.generate((-3, 0), (0, 0), (3, 0), (0, 0), L).total_time)


def test_wall_with_offset_gap():
    obs = statics([p for p in column(0.0, -1.6, 1.6) if abs(p[1]) > 0.35])
    plan = HybridPlanner(L).plan(0.0, (-3.2, 1.2), (0, 0), (3.2, 1.2), obstacles=obs)
    assert plan.kind != "direct"
    assert_reaches(plan, (3.2, 1.2))
    assert min_gap(plan, obs) > 0.0


def test_u_trap_escape_needs_astar():
    sx = -1.0
    pts = column(sx + 0.55, -0.6, 0.6) + [(sx + 0.55 - 0.19 * k, y) for k in range(1, 5) for y in (-0.6, 0.6)]
    obs = statics(pts)
    plan = HybridPlanner(L).plan(0.0, (sx, 0), (0, 0), (3.2, 0), obstacles=obs)
    assert plan.kind == "astar"
    assert_reaches(plan, (3.2, 0))
    assert min_gap(plan, obs) > 0.0
    assert plan.waypoints, "A* waypoints are reported"


def test_crossing_robot_is_avoided_in_time():
    # A robot crosses our straight route at 1.5 m/s; it reaches the line when we would.
    mover = Obstacle(0.0, -2.0, R, 0.0, 1.5, 0.0)
    planner = HybridPlanner(L)
    direct = Path2D(BangBang2D.generate((-3, 0), (0, 0), (3, 0), (0, 0), L))
    empty = np.zeros((0, 3))
    assert not planner.check(direct, 0.0, empty, [mover]).feasible
    plan = planner.plan(0.0, (-3, 0), (0, 0), (3, 0), obstacles=[mover])
    assert plan.feasible and plan.kind != "direct"
    ts = np.arange(0, plan.path.total_time, 0.01)
    P, _ = plan.path.sample(ts)
    gap = np.hypot(P[:, 0] - 0.0, P[:, 1] - (-2.0 + 1.5 * ts)) - 2 * R
    assert gap.min() > 0.0


def test_teammate_trajectory_obstacle():
    mate = Path2D(BangBang2D.generate((0, -2), (0, 0), (0, 2), (0, 0), L))
    planner = HybridPlanner(L)
    plan = planner.plan(0.0, (-2, 0), (0, 0), (2, 0), obstacles=[TrajectoryObstacle(mate, 0.0, R)])
    assert plan.feasible
    ts = np.arange(0, max(plan.path.total_time, mate.total_time), 0.01)
    P, _ = plan.path.sample(ts)
    M, _ = mate.sample(ts)
    assert (np.hypot(*(P - M).T) - 2 * R).min() > 0.0


def test_goal_outside_field_is_clamped_and_path_stays_inside():
    f = Field()
    plan = HybridPlanner(L, field=f).plan(0.0, (0, 0), (0, 0), (10, 10))
    end = plan.path.final_pos
    assert abs(end[0]) <= f.half_x and abs(end[1]) <= f.half_y


def test_unreachable_goal_inside_obstacle_still_returns_a_plan():
    obs = statics([(2.0, 0.0)])
    plan = HybridPlanner(L).plan(0.0, (-2, 0), (0, 0), (2.0, 0.0), obstacles=obs)
    assert plan.path is not None    # best effort (stops short or brakes), never raises


def test_grid_astar_finds_a_path_around_a_wall_without_cutting_corners():
    f = Field()
    wall = np.array([(0.0, y, R + 0.1) for _, y in column(0.0, -2.5, 2.5)])
    a = GridAStar(f, 0.1)
    occ = a.occupancy(wall, wall_margin=0.1)
    path = a.search(np.array([-2.0, 0.0]), np.array([2.0, 0.0]), occ)
    assert path is not None and len(path) >= 2
    assert np.allclose(path[0], [-2, 0]) and np.allclose(path[-1], [2, 0])
    for p in path[1:-1]:
        assert not occ[a.cell(p)]
    assert max(abs(p[1]) for p in path) > 2.5          # went round the end of the wall


def test_grid_astar_reports_no_path():
    f = Field()
    a = GridAStar(f, 0.1)
    occ = a.occupancy(np.zeros((0, 3)), wall_margin=0.1)
    occ[a.cell((0.0, 0.0))[0], :] = True                # a full-height barrier
    assert a.search(np.array([-2.0, 0.0]), np.array([2.0, 0.0]), occ) is None
