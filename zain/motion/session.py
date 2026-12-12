"""The control loop: vision in, plans and commands out, everything logged.

    with Session(GrSimLink()) as s:
        s.place({0: Pose(-3, 0)})
        log = s.run([MotionController(0)], goals={0: Pose(3, 0)})

``Session.run`` executes at a fixed rate (100 Hz by default). Each cycle it
reads vision, updates the world model, steps every controller in priority
order (first in the list = highest priority), sends one command packet per
team and logs one row per robot.

Obstacles each controller sees:
* robots not driven by this run (both teams), as moving circles from vision;
* teammates earlier in the list, as their exact planned trajectories;
* teammates later in the list, as short-horizon circles (they yield to us);
* any ``extra_obstacles`` given by the scenario.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .controller import MotionController, Pose
from .metrics import RunLog
from .planner import ROBOT_RADIUS, Obstacle, TrajectoryObstacle
from .tracking import World
from .wire import Placement, RobotCommand

MAX_ROBOT_ID = 16


class Session:
    def __init__(self, backend, team: str = "blue", rate_hz: float = 100.0,
                 opponent_growth: float = 0.25, planning_share: float = 0.4,
                 urgent_budget: float = 0.005) -> None:
        if team not in ("blue", "yellow"):
            raise ValueError("team must be 'blue' or 'yellow'")
        self.backend = backend
        self.team = team
        self.other = "yellow" if team == "blue" else "blue"
        self.dt = 1.0 / rate_hz
        self.opponent_growth = opponent_growth
        # Fraction of wall time that periodic (improvement) re-plans may use.
        # Robots take turns; urgent re-plans always run but count against it.
        self.planning_share = planning_share
        # Planning time (s) per cycle after which other robots' lost-tracking
        # re-plans wait for a later cycle (see MotionController.max_defer).
        self.urgent_budget = urgent_budget
        self.world = World()

    # -- scene ---------------------------------------------------------------
    def place(self, ours: dict[int, Pose], theirs: dict[int, Pose] | None = None,
              ball=None, timeout: float = 3.0) -> None:
        """Teleport a scene: only the listed robots stay on the field.

        Waits until vision sees every placed robot at rest near its pose, and
        raises ``RuntimeError`` if that does not happen within ``timeout``.
        """
        theirs = theirs or {}
        placements = []
        for team, poses in ((self.team, ours), (self.other, theirs)):
            for rid in range(MAX_ROBOT_ID):
                p = poses.get(rid)
                placements.append(Placement(rid, team, *(p.x, p.y, p.theta) if p else (0.0, 0.0, 0.0),
                                            present=p is not None))
        self.hold()
        self.backend.teleport(placements, ball if ball is not None else (0.0, -3.2))
        self.world.forget()
        t0 = self.backend.now()
        while True:
            now = self.backend.now()
            self._sense(now)
            self.backend.send(self.team, [RobotCommand(i) for i in ours])
            self.backend.send(self.other, [RobotCommand(i) for i in theirs])
            ready = True
            for team, poses in ((self.team, ours), (self.other, theirs)):
                for rid, p in poses.items():
                    s = self.world.robot(team, rid, now)
                    if s is None or math.hypot(s.x - p.x, s.y - p.y) > 0.05 or s.speed > 0.2:
                        ready = False
            if ready and now - t0 > 0.3:
                return
            if now - t0 > timeout:
                missing = [f"{team} {rid}" for team, poses in ((self.team, ours), (self.other, theirs))
                           for rid in poses if self.world.robot(team, rid, now) is None]
                raise RuntimeError("scene not ready: " + (f"not seen by vision: {', '.join(missing)}"
                                   if missing else "robots did not settle at their poses")
                                   + f" (backend {self.backend.name}; is it running on the configured ports?)")
            self.backend.sleep_until(now + 0.02)

    def hold(self, repeats: int = 3) -> None:
        """Zero-velocity commands to every robot id of both teams."""
        for _ in range(repeats):
            for team in (self.team, self.other):
                self.backend.send(team, [RobotCommand(i) for i in range(MAX_ROBOT_ID)])

    def _sense(self, now: float) -> None:
        self.world.update(self.backend.poll(), now)

    # -- control loop --------------------------------------------------------
    def run(self, controllers: list[MotionController], goals: dict[int, Pose] | None = None, *,
            timeout: float = 15.0, extra_obstacles: list | None = None,
            until: Callable[[float, "Session"], bool] | None = None,
            on_cycle: Callable[[float, "Session"], None] | None = None,
            stop_when_arrived: bool = True, log: RunLog | None = None) -> RunLog:
        """Drive ``controllers`` until all arrive, ``until`` returns True, or ``timeout`` (s)."""
        if goals:
            for c in controllers:
                if c.id in goals:
                    c.set_goal(goals[c.id])
        log = log or RunLog(self.backend.name)
        ids = [c.id for c in controllers]
        b = self.backend
        start = b.now()
        self._sense(start)
        for c in controllers:
            s = self.world.robot(self.team, c.id, start)
            if s is not None:
                log.starts.setdefault(c.id, (s.x, s.y))
            if c.goal is not None:
                log.goals[c.id] = (c.goal.x, c.goal.y, c.goal.theta)
        t_next = start
        plan_debt = 0.0          # s of planning time not yet "paid for" by elapsed time
        turn = 0                 # whose turn it is for a periodic re-plan
        t_prev = start
        while True:
            now = b.now()
            if now - t_next > self.dt:
                log.overruns += 1
                t_next = now
            self._sense(now)
            elapsed = now - start
            plan_debt = max(0.0, plan_debt - (now - t_prev) * self.planning_share)
            # Real time since the last command (the loop can run late on a busy
            # machine); controllers scale their acceleration limit by it.
            cycle_dt = min(max(now - t_prev, self.dt), 0.1)
            t_prev = now
            slot = turn % len(controllers) if controllers and plan_debt <= 0.0 else -1
            if on_cycle is not None:
                on_cycle(now, self)

            others = [s for s in self.world.robots(now) if not (s.team == self.team and s.id in ids)]
            base_obs = [Obstacle(s.x, s.y, ROBOT_RADIUS, s.vx, s.vy, now,
                                 self.opponent_growth if s.speed > 0.25 else 0.0) for s in others]
            base_obs += list(extra_obstacles or [])
            ours = {c.id: self.world.robot(self.team, c.id, now) for c in controllers}

            commands = []
            # Per-cycle planning budget: once one robot has re-planned this
            # cycle, the others defer urgent re-plans (briefly) so a slow
            # machine cannot stack several plans into one long cycle.
            cycle_plan_s = 0.0
            for k, c in enumerate(controllers):
                me = ours[c.id]
                if me is None:
                    log.missing_cycles += 1
                    commands.append(RobotCommand(c.id))
                    continue
                obs = list(base_obs)
                for j, other in enumerate(controllers):
                    if other is c or ours[other.id] is None:
                        continue
                    if j < k and other.path is not None:     # higher priority: respect its plan
                        obs.append(TrajectoryObstacle(other.path, other.path_t0))
                    else:                                   # lower priority: near-term only
                        o = ours[other.id]
                        obs.append(Obstacle(o.x, o.y, ROBOT_RADIUS, o.vx, o.vy, now, 0.0, horizon=0.4))
                info = c.step(now, me, obs, cycle_dt, may_replan=k == slot,
                              may_replan_urgent=cycle_plan_s < self.urgent_budget)
                if info.replanned and info.plan is not None:
                    plan_debt += info.plan.plan_ms / 1000.0
                    cycle_plan_s += info.plan.plan_ms / 1000.0
                commands.append(info.command)
                if c.arrived and c.id not in log.arrived_at:
                    log.arrived_at[c.id] = elapsed
                gap = min((math.hypot(me.x - s.x, me.y - s.y) - 2 * ROBOT_RADIUS
                           for s in self.world.robots(now) if not (s.team == self.team and s.id == c.id)),
                          default=math.inf)
                plan = info.plan
                log.add({
                    "t": round(now, 4), "id": c.id,
                    "x": me.x, "y": me.y, "theta": me.theta, "vx": me.vx, "vy": me.vy,
                    "ref_x": float(info.ref_pos[0]), "ref_y": float(info.ref_pos[1]), "ref_theta": info.ref_theta,
                    "cmd_vx": info.command.vx, "cmd_vy": info.command.vy, "cmd_w": info.command.w,
                    "track_err": info.tracking_error, "clearance": gap,
                    "plan_kind": plan.kind if plan else "direct",
                    "plan_ms": plan.plan_ms if (plan and info.replanned) else 0.0,
                    "replanned": int(info.replanned and plan is not None),
                })
            b.send(self.team, commands)
            log.cycles += 1
            if slot >= 0:
                turn += 1

            if stop_when_arrived and controllers and all(c.arrived for c in controllers):
                break
            if until is not None and until(now, self):
                break
            if elapsed > timeout:
                break
            t_next += self.dt
            b.sleep_until(t_next)
        log.duration_s = b.now() - start
        self.hold()
        return log

    # -- context manager -------------------------------------------------------
    def close(self) -> None:
        try:
            self.hold()
        finally:
            self.backend.close()

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def drive_opponents(team: str, velocities: dict[int, tuple[float, float]]):
    """``on_cycle`` hook that drives scripted robots of ``team`` at constant
    field velocities, bouncing them back off the field edges. Scripted robots
    are obstacles only: they never use the planner."""
    vel = {rid: np.array(v, float) for rid, v in velocities.items()}

    def hook(now: float, session: Session) -> None:
        cmds = []
        for rid, v in vel.items():
            s = session.world.robot(team, rid, now)
            if s is not None:
                if abs(s.x) > 4.0 and s.x * v[0] > 0:
                    v[0] = -v[0]
                if abs(s.y) > 2.6 and s.y * v[1] > 0:
                    v[1] = -v[1]
            cmds.append(RobotCommand(rid, float(v[0]), float(v[1]), 0.0))
        session.backend.send(team, cmds)

    return hook
