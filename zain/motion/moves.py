"""High-level moves built on ``Session`` and ``MotionController``.

Each function drives robots of the session's team and returns a ``RunLog``
(see ``motion.metrics.summarize`` for the metrics). They block until the move
is finished or times out. ``rotate_to``, ``hold_pose`` and ``follow_waypoints``
share their names with stubs in ``helpers/helpers_behaviors.py`` so they can
back those stubs later.
"""

from __future__ import annotations

import numpy as np

from .controller import ControlConfig, MotionController, Pose, Tolerance
from .metrics import RunLog
from .planner import HybridPlanner, PlannerConfig
from .session import Session


def _controller(rid: int, config: ControlConfig, avoid: bool, planner_config: PlannerConfig) -> MotionController:
    planner = HybridPlanner(config.limits, planner_config) if avoid else None
    return MotionController(rid, config, planner)


def move_to(session: Session, robot_id: int, pose: Pose, *, config: ControlConfig = ControlConfig(),
            avoid: bool = True, planner_config: PlannerConfig = PlannerConfig(),
            timeout: float = 15.0, extra_obstacles=None) -> RunLog:
    """Drive one robot to ``pose`` (avoiding every other robot when ``avoid``)."""
    c = _controller(robot_id, config, avoid, planner_config)
    return session.run([c], {robot_id: pose}, timeout=timeout, extra_obstacles=extra_obstacles)


def rotate_to(session: Session, robot_id: int, theta: float, *, config: ControlConfig = ControlConfig(),
              timeout: float = 5.0) -> RunLog:
    """Turn on the spot to heading ``theta`` (rad), holding position."""
    now = session.backend.now()
    session.world.update(session.backend.poll(), now)
    me = session.world.robot(session.team, robot_id, now)
    if me is None:
        raise RuntimeError(f"robot {robot_id} is not visible")
    return move_to(session, robot_id, Pose(me.x, me.y, theta), config=config, avoid=False, timeout=timeout)


def hold_pose(session: Session, robot_id: int, pose: Pose, duration: float, *,
              config: ControlConfig = ControlConfig()) -> RunLog:
    """Actively hold ``pose`` for ``duration`` seconds (e.g. to measure drift or resist pushes)."""
    c = MotionController(robot_id, config)
    return session.run([c], {robot_id: pose}, timeout=duration, stop_when_arrived=False)


def follow_waypoints(session: Session, robot_id: int, waypoints: list[Pose], *,
                     through_speed: float = 1.5, config: ControlConfig = ControlConfig(),
                     avoid: bool = True, planner_config: PlannerConfig = PlannerConfig(),
                     timeout_per_leg: float = 10.0) -> list[RunLog]:
    """Visit waypoints in order. Intermediate ones are passed at up to ``through_speed``
    (m/s, reduced on sharp turns) instead of stopping; the last one is a full stop.
    Returns one log per leg."""
    c = _controller(robot_id, config, avoid, planner_config)
    logs = []
    now = session.backend.now()
    session.world.update(session.backend.poll(), now)
    me = session.world.robot(session.team, robot_id, now)
    pts = [np.array([w.x, w.y]) for w in waypoints]
    prevs = [me.pos if me is not None else None] + pts[:-1]
    for i, wp in enumerate(waypoints):
        vel = np.zeros(2)
        if i < len(waypoints) - 1 and through_speed > 0:
            out_dir = pts[i + 1] - pts[i]
            n_out = np.hypot(*out_dir)
            if n_out > 1e-6:
                factor = 1.0
                if prevs[i] is not None:
                    in_dir = pts[i] - prevs[i]
                    n_in = np.hypot(*in_dir)
                    if n_in > 1e-6:
                        factor = max(0.0, float(in_dir @ out_dir) / (n_in * n_out))
                vel = out_dir / n_out * through_speed * factor
        c.set_goal(wp, vel)
        logs.append(session.run([c], timeout=timeout_per_leg))
        if not c.arrived:
            break
    return logs


def move_team(session: Session, goals: dict[int, Pose], *, priority: list[int] | None = None,
              config: ControlConfig = ControlConfig(), planner_config: PlannerConfig = PlannerConfig(),
              timeout: float = 15.0) -> RunLog:
    """Move several robots at once. Robots earlier in ``priority`` go first;
    later ones plan around their trajectories."""
    order = priority or sorted(goals)
    controllers = [_controller(rid, config, True, planner_config) for rid in order]
    return session.run(controllers, goals, timeout=timeout)


__all__ = ["Pose", "Tolerance", "ControlConfig", "move_to", "rotate_to", "hold_pose",
           "follow_waypoints", "move_team"]
