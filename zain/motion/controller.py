"""Trajectory tracking for one robot: turns a goal pose into velocity commands.

Every control cycle (``MotionController.step``):

1. **Latency compensation.** Commands take effect about ``latency`` seconds
   after they are sent, so the plan starts from where the robot will be then.
2. **Reference continuity.** While the robot tracks its reference well, the new
   plan starts from the *reference* state instead of the noisy measurement, so
   vision noise does not feed back into the plan. Only if the tracking error
   grows past ``replan_error`` does the plan restart from the measured state.
3. **Feed-forward + position feedback.** The command is the reference velocity
   (looked ``lead`` seconds ahead to cover actuation delay) plus ``kp_pos``
   times the position error. Heading uses the same scheme.
4. **Rate limit.** The commanded velocity may only change by a bounded amount
   per cycle, so a re-plan can never produce a step the wheels cannot follow.

Planning is the expensive part. With an obstacle planner attached, a fresh plan
is made every ``replan_period`` seconds, when the goal changes, or as soon as
the current plan is predicted to collide; in between the current plan is only
re-checked (cheap).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .planner import HybridPlanner, Plan
from .trajectory import BangBang2D, Limits, OrientTrajectory, Path2D, wrap_angle
from .tracking import RobotState
from .wire import RobotCommand


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    theta: float = 0.0

    @property
    def pos(self) -> np.ndarray:
        return np.array([self.x, self.y])


@dataclass(frozen=True)
class Tolerance:
    """When a goal counts as reached (all must hold for ``settle`` seconds)."""

    pos: float = 0.02        # m
    theta: float = 0.035     # rad (2 degrees)
    speed: float = 0.15      # m/s
    settle: float = 0.10     # s
    pass_radius: float = 0.10  # m, how close a pass-through waypoint must be passed


@dataclass(frozen=True)
class ControlConfig:
    """Controller settings. Defaults were tuned in grSim (simulator values)."""

    limits: Limits = Limits()
    kp_pos: float = 4.0          # 1/s, position error -> velocity
    kp_theta: float = 6.0        # 1/s, heading error -> rotation rate
    latency: float = 0.03        # s, command-to-motion delay to compensate
    lead: float = 0.03           # s, feed-forward look-ahead
    replan_error: float = 0.10   # m, tracking error that forces a plan from the measured state
    replan_period: float = 0.10  # s, obstacle planner refresh interval
    max_correction: float = 1.0  # m/s, cap on the feedback part of the command
    final_approach: float = 0.25  # s, stop re-planning this close to a pass-through goal
    max_defer: float = 0.10      # s, longest an urgent re-plan may wait for a planning slot
    tolerance: Tolerance = Tolerance()


@dataclass
class StepInfo:
    """What the controller did in one cycle (for logging and metrics)."""

    t: float
    ref_pos: np.ndarray
    ref_vel: np.ndarray
    ref_theta: float
    tracking_error: float
    command: RobotCommand
    plan: Plan | None = None
    replanned: bool = False


class MotionController:
    """Drives one robot to a goal pose along time-optimal trajectories."""

    def __init__(self, robot_id: int, config: ControlConfig = ControlConfig(),
                 planner: HybridPlanner | None = None) -> None:
        self.id = robot_id
        self.cfg = config
        self.planner = planner
        self.goal: Pose | None = None
        self.goal_vel = np.zeros(2)
        self.path: Path2D | None = None
        self.path_t0 = 0.0
        self.plan: Plan | None = None
        self._orient: OrientTrajectory | None = None
        self._orient_t0 = 0.0
        self._last_plan_t = -math.inf
        self._urgent_since: float | None = None   # when a deferred urgent re-plan was first due
        self._cmd = np.zeros(2)
        self._in_tol_since: float | None = None
        self.arrived = False

    # -- goals ---------------------------------------------------------------
    def set_goal(self, pose: Pose, vel=(0.0, 0.0)) -> None:
        """New target pose (and optional velocity to pass through it with)."""
        changed = self.goal is None or np.hypot(pose.x - self.goal.x, pose.y - self.goal.y) > 1e-3 \
            or abs(wrap_angle(pose.theta - self.goal.theta)) > 1e-3
        self.goal, self.goal_vel = pose, np.asarray(vel, float)
        if changed:
            self.arrived = False
            self._in_tol_since = None
            self._last_plan_t = -math.inf      # plan immediately

    # -- control -------------------------------------------------------------
    def step(self, now: float, me: RobotState, obstacles=(), dt: float = 0.01,
             may_replan: bool = True, may_replan_urgent: bool = True) -> StepInfo:
        """One control cycle. ``me`` is this robot's state at ``now``; ``dt`` is
        the real time since the previous command.

        ``may_replan=False`` skips the periodic (improvement) re-plan this cycle.
        ``may_replan_urgent=False`` also defers an urgent re-plan (the robot keeps
        tracking its current trajectory), but never for longer than
        ``max_defer`` and never when there is no trajectory yet. The session uses
        both to share the planning time between robots."""
        cfg = self.cfg
        lim = cfg.limits
        t_cmd = now + cfg.latency
        goal = self.goal or Pose(me.x, me.y, me.theta)
        if self.goal is None:
            self.goal = goal

        # Where the robot will be when this command takes effect.
        p_cmd = me.pos + me.vel * cfg.latency
        v_cmd = me.vel
        track_err = 0.0
        if self.path is not None:
            ref_now = self.path.pos(now - self.path_t0)
            track_err = float(np.hypot(*(ref_now - me.pos)))
            if track_err < cfg.replan_error:
                p_cmd, v_cmd = self.path.at(t_cmd - self.path_t0)

        replanned = False
        if self.planner is None:
            # Keep following the current trajectory while it is tracked: a fresh
            # time-optimal plan from the reference state is not the remainder of
            # the old one (for pass-through goals each re-plan can finish later
            # than the last, so the robot would chase a receding goal). Re-plan
            # on a new goal or when tracking is lost.
            if self.path is None or self._last_plan_t == -math.inf or track_err >= cfg.replan_error:
                self.path = Path2D(BangBang2D.generate(p_cmd, v_cmd, goal.pos, self.goal_vel, lim))
                self.path_t0 = t_cmd
                self._last_plan_t = now
                replanned = True
        else:
            remaining = math.inf if self.path is None else self.path.total_time - (t_cmd - self.path_t0)
            passing = np.hypot(*self.goal_vel) > 0.05
            # Urgent: no plan yet, a new goal, an obstacle now blocks a plan that
            # was clear, or lost tracking. Only the last may wait (up to
            # ``max_defer``) for a planning slot. Periodic: look for a better
            # plan, but only if one can exist (a clear direct trajectory is
            # already optimal) and only when the session gives this robot a slot.
            fresh = self.path is None or self._last_plan_t == -math.inf
            improvable = True
            blocked = False
            if not fresh:
                statics = np.array([(o.x, o.y, o.radius) for o in obstacles
                                    if getattr(o, "moving", True) is False]).reshape(-1, 3)
                movers = [o for o in obstacles if getattr(o, "moving", True) is not False]
                clear = self.planner.check(self.path, self.path_t0, statics, movers).feasible
                blocked = not clear and self.plan is not None and self.plan.feasible
                improvable = not (clear and self.plan is not None and self.plan.kind == "direct")
            lost = not fresh and track_err >= cfg.replan_error
            if lost and not may_replan_urgent:
                if self._urgent_since is None:
                    self._urgent_since = now
                lost = now - self._urgent_since >= cfg.max_defer
            urgent = fresh or blocked or lost
            due = urgent or (may_replan and improvable and now - self._last_plan_t >= cfg.replan_period
                             and not (passing and remaining <= cfg.final_approach))
            if due:
                self.plan = self.planner.plan(t_cmd, p_cmd, v_cmd, goal.pos, self.goal_vel, obstacles)
                self.path, self.path_t0 = self.plan.path, t_cmd
                self._last_plan_t = now
                self._urgent_since = None
                replanned = True

        # Heading: re-plan the rotation from the reference (or measurement) every cycle.
        th0, w0 = me.theta + me.omega * cfg.latency, me.omega
        if self._orient is not None:
            th_ref_now, _ = self._orient.at(now - self._orient_t0)
            if abs(wrap_angle(th_ref_now - me.theta)) < 0.3:
                th0, w0 = self._orient.at(t_cmd - self._orient_t0)
        self._orient = OrientTrajectory(th0, w0, goal.theta, lim.wmax, lim.alpha)
        self._orient_t0 = t_cmd

        # Feed-forward + feedback.
        tau = now - self.path_t0
        ref_p, _ = self.path.at(tau)
        _, ff_v = self.path.at(tau + cfg.lead)
        corr = cfg.kp_pos * (ref_p - me.pos)
        n = np.hypot(*corr)
        if n > cfg.max_correction:
            corr *= cfg.max_correction / n
        v = ff_v + corr
        speed = np.hypot(*v)
        if speed > lim.vmax:
            v *= lim.vmax / speed
        dv = v - self._cmd
        max_dv = 2.0 * max(lim.acc, lim.brk) * max(dt, 1e-3)
        n = np.hypot(*dv)
        if n > max_dv:
            dv *= max_dv / n
        self._cmd = self._cmd + dv

        th_ref, w_ff = self._orient.at(now - self._orient_t0 + cfg.lead)
        th_ref_now, _ = self._orient.at(now - self._orient_t0)
        w = w_ff + cfg.kp_theta * wrap_angle(th_ref_now - me.theta)
        w = float(np.clip(w, -lim.wmax, lim.wmax))

        self._update_arrival(now, me, goal)
        cmd = RobotCommand(self.id, float(self._cmd[0]), float(self._cmd[1]), w)
        return StepInfo(now, ref_p, ff_v, wrap_angle(th_ref_now), track_err, cmd, self.plan, replanned)

    def _update_arrival(self, now: float, me: RobotState, goal: Pose) -> None:
        tol = self.cfg.tolerance
        ok = (np.hypot(me.x - goal.x, me.y - goal.y) <= tol.pos
              and abs(wrap_angle(me.theta - goal.theta)) <= tol.theta
              and me.speed <= tol.speed)
        if np.hypot(*self.goal_vel) > 0.05:
            # Pass-through goal: position only. Counts once the robot is within
            # ``tol.pass_radius`` and has reached or crossed the line through the
            # goal perpendicular to the pass-through velocity.
            off = me.pos - goal.pos
            ok = np.hypot(*off) <= tol.pass_radius and float(off @ self.goal_vel) >= 0.0
            self.arrived = self.arrived or ok
            return
        if not ok:
            self._in_tol_since = None
            return
        if self._in_tol_since is None:
            self._in_tol_since = now
        if now - self._in_tol_since >= tol.settle:
            self.arrived = True

    def reset_motion(self) -> None:
        """Forget the current plan and command (after a teleport)."""
        self.path = self.plan = self._orient = None
        self._cmd = np.zeros(2)
        self._last_plan_t = -math.inf
