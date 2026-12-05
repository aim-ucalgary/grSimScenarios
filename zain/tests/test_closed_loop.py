"""End-to-end on the offline stand-in simulator (not grSim): vision -> filter -> plan -> control."""

import math

import numpy as np
import pytest

from motion import (ControlConfig, OfflineConfig, OfflineSim, Pose, ResultWriter, Session, follow_waypoints,
                    move_team, move_to, rotate_to, summarize)
from motion.trajectory import BangBang2D


@pytest.fixture
def session():
    with Session(OfflineSim(OfflineConfig(seed=4)), "blue") as s:
        yield s


def test_move_to_reaches_pose_quickly_and_precisely(session):
    session.place({0: Pose(-3.0, -1.5, 0.0)})
    log = move_to(session, 0, Pose(3.0, 1.5, math.pi / 2), avoid=False)
    r = summarize(log)["robots"][0]
    optimal = BangBang2D.generate((-3, -1.5), (0, 0), (3, 1.5), (0, 0), ControlConfig().limits).total_time
    assert r["arrived"]
    assert r["final_pos_err_m"] <= 0.02 and r["final_theta_err_deg"] <= 2.0
    assert r["time_s"] < optimal + 0.6           # settle time and latency included
    assert r["track_rms_m"] < 0.04
    assert r["contacts"] == 0


def test_rotate_in_place(session):
    session.place({1: Pose(0.0, 0.0, 0.0)})
    log = rotate_to(session, 1, math.pi * 0.9)
    r = summarize(log)["robots"][1]
    assert r["arrived"] and r["final_pos_err_m"] < 0.02


def test_obstacle_avoidance_wall(session):
    wall = {i: Pose(0.0, y, 0.0) for i, y in enumerate(y for y in np.linspace(-1.2, 1.2, 14) if abs(y) > 0.35)}
    session.place({0: Pose(-3.2, 0.9, 0.0)}, wall)
    log = move_to(session, 0, Pose(3.2, 0.9, 0.0), timeout=10.0)
    summ = summarize(log)
    r = summ["robots"][0]
    assert summ["success"], r
    assert r["min_clearance_m"] > 0.0 and r["contacts"] == 0


def test_six_robot_swap_has_no_contacts(session):
    ring = [Pose(1.5 * math.cos(a), 1.5 * math.sin(a), a + math.pi) for a in np.arange(6) * math.pi / 3 + 0.2]
    session.place({k: ring[k] for k in range(6)})
    log = move_team(session, {k: ring[(k + 3) % 6] for k in range(6)}, timeout=15.0)
    summ = summarize(log)
    assert summ["all_arrived"] and summ["contacts"] == 0, summ


def test_waypoints_are_passed_at_speed_on_gentle_turns(session):
    pts = [(-3.0, -1.0), (-1.0, -0.4), (1.0, -1.0), (3.0, -0.4)]       # ~33 degree turns
    session.place({0: Pose(*pts[0], 0.0)})
    legs = follow_waypoints(session, 0, [Pose(x, y, 0.0) for x, y in pts[1:]], through_speed=1.5, avoid=False)
    assert len(legs) == 3 and all(0 in lg.arrived_at for lg in legs)
    for lg in legs[:-1]:                              # still moving when the waypoint is passed
        s = lg.series(0)
        assert np.hypot(s["vx"][-1], s["vy"][-1]) > 0.8


def test_right_angle_corner_is_a_stop(session):
    pts = [(-1.2, -1.2), (1.2, -1.2), (1.2, 1.2)]
    session.place({0: Pose(*pts[0], 0.0)})
    legs = follow_waypoints(session, 0, [Pose(x, y, 0.0) for x, y in pts[1:]], through_speed=1.5, avoid=False)
    assert all(0 in lg.arrived_at for lg in legs)
    s = legs[0].series(0)
    assert np.hypot(s["vx"][-1], s["vy"][-1]) < 0.2   # cos(90 deg) = 0 -> full stop


def test_results_are_written(tmp_path, session):
    session.place({0: Pose(0.0, 0.0, 0.0)})
    log = move_to(session, 0, Pose(1.0, 0.0, 0.0), avoid=False)
    w = ResultWriter(tmp_path, "unit")
    w.trace(log, "t0")
    w.summary(summarize(log))
    w.table([{"a": 1, "b": 2.5}])
    files = {p.name for p in w.dir.iterdir()}
    assert {"t0_trace.csv", "summary.json", "trials.csv"} <= files
