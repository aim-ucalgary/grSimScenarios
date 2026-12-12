"""Controller behaviour when the control loop runs late (busy or slow machine)."""

import numpy as np

from motion.controller import ControlConfig, MotionController, Pose
from motion.planner import HybridPlanner, Obstacle
from motion.tracking import RobotState

CFG = ControlConfig()


def state(t, pos, vel=(0.0, 0.0)):
    return RobotState("blue", 0, t, float(pos[0]), float(pos[1]), 0.0, float(vel[0]), float(vel[1]), 0.0, 0.0)


def on_reference(c, t):
    p, v = c.path.at(t - c.path_t0)
    return state(t, p, v)


def test_command_change_scales_with_the_real_cycle_time():
    # A late cycle (80 ms) must allow 8x the velocity change of a 10 ms one,
    # otherwise robots accelerate and brake far below their limits.
    changes = []
    for dt in (0.01, 0.08):
        c = MotionController(0, CFG)
        c.set_goal(Pose(3.0, 0.0, 0.0))
        first = c.step(0.0, state(0.0, (0.0, 0.0)), dt=0.01).command
        # 0.2 s later the robot has not moved: the reference asks for ~1 m/s.
        second = c.step(0.2, state(0.2, (0.0, 0.0)), dt=dt).command
        changes.append(np.hypot(second.vx - first.vx, second.vy - first.vy))
    limit = 2 * CFG.limits.acc
    assert changes[0] <= limit * 0.01 + 1e-9
    assert changes[1] > 6 * changes[0] and changes[1] <= limit * 0.08 + 1e-9


def test_lost_tracking_replan_waits_for_a_slot_but_not_forever():
    c = MotionController(0, CFG, HybridPlanner(CFG.limits))
    c.set_goal(Pose(3.0, 0.0, 0.0))
    assert c.step(0.0, state(0.0, (0.0, 0.0))).replanned            # first plan always runs
    far = state(0.02, (0.0, 0.5))                                      # 0.5 m off the reference
    assert not c.step(0.02, far, may_replan=False, may_replan_urgent=False).replanned
    assert not c.step(0.06, state(0.06, (0.0, 0.5)), may_replan=False, may_replan_urgent=False).replanned
    late = 0.02 + CFG.max_defer + 0.01
    assert c.step(late, state(late, (0.0, 0.5)), may_replan=False, may_replan_urgent=False).replanned


def test_lost_tracking_replans_at_once_when_a_slot_is_free():
    c = MotionController(0, CFG, HybridPlanner(CFG.limits))
    c.set_goal(Pose(3.0, 0.0, 0.0))
    c.step(0.0, state(0.0, (0.0, 0.0)))
    assert c.step(0.02, state(0.02, (0.0, 0.5)), may_replan=False).replanned


def test_blocked_path_never_waits_for_a_slot():
    c = MotionController(0, CFG, HybridPlanner(CFG.limits))
    c.set_goal(Pose(3.0, 0.0, 0.0))
    c.step(0.0, state(0.0, (0.0, 0.0)))
    assert c.plan.feasible and c.plan.kind == "direct"
    wall = [Obstacle(1.5, 0.0, 0.09)]                                  # robot appears on the route
    info = c.step(0.02, on_reference(c, 0.02), wall, may_replan=False, may_replan_urgent=False)
    assert info.replanned and c.plan.kind != "direct"


def test_six_robot_swap_survives_a_late_control_loop():
    # Regression: on a slow machine each cycle ran ~60 ms late; the robots
    # accelerated at a fraction of their limit, fell behind, re-planned all at
    # once (making cycles later still) and stalled near the start.
    import math

    from motion import OfflineSim, Session, move_team, summarize

    class LateSim(OfflineSim):
        def send(self, team, commands):
            super().send(team, commands)
            self.sleep_until(self.t + 0.06)

    with Session(LateSim(), "blue") as s:
        ring = [Pose(1.5 * math.cos(a), 1.5 * math.sin(a), a + math.pi)
                for a in (2 * math.pi * k / 6 for k in range(6))]
        s.place({k: ring[k] for k in range(6)})
        summary = summarize(move_team(s, {k: ring[(k + 3) % 6] for k in range(6)}, timeout=15.0))
    assert summary["success"], summary
    assert summary["contacts"] == 0
