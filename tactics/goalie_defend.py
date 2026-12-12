import math
import time
from collections import deque

from helpers import behaviors as _b
from skills.kick_to import kick_to
from skills.receive_ball import _VelocityEstimator

GOALIE_DEPTH_M = 0.15       # centre this far in front of the goal line (minimum)
GOALIE_ARC_M = 0.5          # idle distance from the goal centre toward the ball
GOALIE_KP = 8.0
GOALIE_MAX_SPEED_MPS = 2.5
# The robot answers a velocity command late (vision delay + wheel/velocity lag, a few
# hundred ms in total in your log), so pure P control on the position it sees overshoots
# the target at nearly full speed. Instead steer toward where it will be, and never ask
# for more speed than it can brake from:
GOALIE_LEAD_S = 0.2         # look this far ahead along the robot's current velocity
GOALIE_BRAKE_MPS2 = 5.0     # braking limit: speed <= sqrt(2 * this * distance to target)
# Deceleration used ONLY for "will this ball reach the line?". kick_to's 1.4 m/s^2 is an
# average over a whole kick (fast sliding phase + slow rolling phase). A slow ball is
# already rolling: your log shows its speed falling 1.78 -> 1.67 m/s in ~9 samples
# (~0.6-0.7 m/s^2). Lower value = more balls count as shots, which is the safe side.
GOALIE_BALL_DECEL_MPS2 = 0.6
SHOT_MIN_MPS = 0.3          # ball slower than this is not treated as a shot
SHOT_MARGIN_M = 0.10        # also defend shots this far outside the posts
ROBOT_RADIUS_M = 0.09
BALL_RADIUS_M = 0.0215
TURN_FREEZE_GAP_M = 0.01    # ball closer than this to the robot's body: stop turning

# Shot path fit: the crossing point is read off a straight line fitted through the
# ball's recent positions (a long baseline), not extrapolated from the newest
# position plus a short-window velocity, which amplifies vision noise.
PATH_WINDOW_S = 0.4         # use ball samples from this long ago
PATH_MIN_POINTS = 4
PATH_MIN_SPAN_M = 0.15      # the samples must cover at least this much path
PATH_JUMP_M = 0.5           # a new sample this far from the last one = teleport/bounce: restart
PATH_KINK_M = 0.06          # a new sample this far off the fitted line = deflection: restart
SHOT_HOLD_S = 0.5           # after a shot, keep the last blocking spot this long (see _ShotLatch)

CLEAR_MIN_M = 0.30          # ball must be this far from the goal line to be cleared
CLEAR_MAX_M = 1.20
CLEAR_SIDE_M = 0.8          # ... and within the posts' width plus this
CLEAR_STILL_MPS = 0.2
CLEAR_HOLD_S = 0.5          # ball must be still this long before we go for it
CLEAR_TIMEOUT_S = 8.0
CLEAR_TARGET_DIST_M = 3.0   # clearance target: this far out from the goal line
CLEAR_TARGET_SIDE_M = 2.0   # ... and this far to the ball's side

_ZERO = {"vx": 0.0, "vy": 0.0, "w": 0.0}


class _PathFit:
    """Straight-line fit through the ball's recent distinct positions."""

    def __init__(self):
        self.pts = deque()  # (t, x, y)

    def update(self, ball, now):
        if ball is None:
            return
        if self.pts and (ball[0], ball[1]) == self.pts[-1][1:]:
            return  # same vision frame read again
        if self.pts and math.hypot(ball[0] - self.pts[-1][1],
                                   ball[1] - self.pts[-1][2]) > PATH_JUMP_M:
            self.pts.clear()
        axis = self._axis()
        if axis is not None:
            cx, cy, ax, ay = axis
            if abs((ball[0] - cx) * ay - (ball[1] - cy) * ax) > PATH_KINK_M:
                self.pts.clear()   # the ball hit something and changed direction
        self.pts.append((now, ball[0], ball[1]))
        while self.pts and now - self.pts[0][0] > PATH_WINDOW_S:
            self.pts.popleft()

    def _axis(self):
        """(cx, cy, ax, ay) of the best-fit line (direction sign arbitrary), or None."""
        n = len(self.pts)
        if n < PATH_MIN_POINTS:
            return None
        cx = sum(p[1] for p in self.pts) / n
        cy = sum(p[2] for p in self.pts) / n
        sxx = sum((p[1] - cx) ** 2 for p in self.pts)
        syy = sum((p[2] - cy) ** 2 for p in self.pts)
        sxy = sum((p[1] - cx) * (p[2] - cy) for p in self.pts)
        theta = 0.5 * math.atan2(2.0 * sxy, sxx - syy)   # principal axis
        ax, ay = math.cos(theta), math.sin(theta)
        proj = [(p[1] - cx) * ax + (p[2] - cy) * ay for p in self.pts]
        if max(proj) - min(proj) < PATH_MIN_SPAN_M:
            return None
        return cx, cy, ax, ay

    def line(self, direction_hint):
        """(cx, cy, ax, ay): a point on the path and its unit direction, or None.

        The direction is oriented to agree with direction_hint (the velocity estimate).
        """
        axis = self._axis()
        if axis is None:
            return None
        cx, cy, ax, ay = axis
        if ax * direction_hint[0] + ay * direction_hint[1] < 0:
            ax, ay = -ax, -ay
        return cx, cy, ax, ay


class _ShotLatch:
    """Keeps the last blocking spot for a short time after the shot ends.

    Once the ball has passed the goalie (or touched it), its path can no longer be
    predicted (it deflects, the fit has too few points) and the idle logic would
    send the goalie off to the middle of the goal. Holding the last spot avoids that.
    """

    def __init__(self):
        self.target, self.t = None, 0.0

    def apply(self, target, mode, now):
        if mode == "shot":
            self.target, self.t = target, now
            return target, mode
        if self.target is not None and now - self.t < SHOT_HOLD_S:
            return self.target, "shot"
        self.target = None
        return target, mode


def drive_command(pos, robot_vel, target):
    """Velocity command (vx, vy) toward target that does not overshoot a laggy robot."""
    ex = target[0] - (pos[0] + robot_vel[0] * GOALIE_LEAD_S)
    ey = target[1] - (pos[1] + robot_vel[1] * GOALIE_LEAD_S)
    dist = math.hypot(ex, ey)
    if dist < 1e-6:
        return 0.0, 0.0
    speed = min(GOALIE_MAX_SPEED_MPS, GOALIE_KP * dist,
                math.sqrt(2.0 * GOALIE_BRAKE_MPS2 * dist))
    return ex / dist * speed, ey / dist * speed


def goalie_target(ball, vel, goal_x, goal_y, half_width, inward_sign, path=None):
    """Where the goalie should stand: ((x, y), mode) with mode 'shot' or 'idle'.

    A shot is met where the ball's path crosses the goalie's own line, GOALIE_DEPTH_M in
    front of the goal line (not where it crosses the goal line itself).
    path, if given, is (cx, cy, ax, ay) from _PathFit.line and replaces the
    direction of vel (and the extrapolation from the newest ball position).
    """
    depth_x = goal_x + inward_sign * GOALIE_DEPTH_M
    if ball is None:
        return (depth_x, goal_y), "idle1"

    def clamp_y(y):
        return max(goal_y - half_width, min(goal_y + half_width, y))
    rv =""
    speed = math.hypot(*vel)
    if speed >= SHOT_MIN_MPS:
        ux, uy = vel[0] / speed, vel[1] / speed
        if path is not None:
            ux, uy = path[2], path[3]                              # direction of the fitted line
        if abs(ux) > 1e-6 and (depth_x - ball[0]) * ux > 0:      # still on its way to the goalie's line
            def y_at(x):
                if path is not None:
                    return path[1] + path[3] * (x - path[0]) / path[2]
                return ball[1] + uy * (x - ball[0]) / ux
            s_goal = (goal_x - ball[0]) / ux                       # path length to the goal line
            if speed * speed >= 2.0 * GOALIE_BALL_DECEL_MPS2 * s_goal:    # it gets there
                if abs(y_at(goal_x) - goal_y) <= half_width + SHOT_MARGIN_M:   # and scores
                    return (depth_x, clamp_y(y_at(depth_x))), "shot"   # block where it crosses OUR line
                else:
                    rv = "idleIf3"
            else:
                rv ="idleIf2"
        else:
            rv ="idleIf1"
    dx, dy = ball[0] - goal_x, ball[1] - goal_y
    dist = math.hypot(dx, dy)
    if dist < 1e-3 or dx * inward_sign <= 0:                       # ball level with/behind the line
        return (depth_x, goal_y), "idle2"
    d = max(GOALIE_DEPTH_M, min(GOALIE_ARC_M, 0.5 * dist))
    x = goal_x + dx / dist * d
    y = goal_y + dy / dist * d
    if (x - goal_x) * inward_sign < GOALIE_DEPTH_M:
        x = depth_x
    if rv != "":
        return (x, clamp_y(y)), rv
    return (x, clamp_y(y)), "idle3"


def goalie_defend(
    sock, endpoint, goalie_id, get_pose, get_ball, *,
    goal_x_m, goal_y_m=0.0, goal_half_width_m=0.5,
    clear_ball=True, should_stop=None, timeout_s=30.0,
):
    """Defend a goal: block shots, cover the angle, and clear loose balls.

    Inputs:
        sock (socket.socket): UDP command socket.
        endpoint (tuple[str, int]): Target team address tuple.
        goalie_id (int): Non-negative robot ID.
        get_pose (callable): Returns (x_m, y_m, heading_rad) or None.
        get_ball (callable): Returns (x_m, y_m) or None.
        goal_x_m (float): X of the goal line being defended, metres.
        goal_y_m (float, optional): Y of the goal centre. Default 0.0.
        goal_half_width_m (float, optional): Half the goal width, metres.
            Division B goals are 1.0 m wide (0.5), Division A 1.8 m (0.9).
        clear_ball (bool, optional): Kick away a ball that stops in front of the goal.
        should_stop (callable, optional): Returns True to end the skill early.
        timeout_s (float, optional): Maximum run time in seconds. Default is 30.0s.

    Outputs:
        bool: True if no goal was conceded while running, False otherwise. The
            goalie keeps defending after a goal (it does not stop).

    Raises:
        ValueError: On invalid arguments.

    Example:
        >>> goalie_defend(sock, endpoint, 0, get_pose, get_ball, goal_x_m=-4.5)
    """
    _b._check_positive("timeout_s", timeout_s)
    _b._check_positive("goal_half_width_m", goal_half_width_m)

    inward_sign = 1.0 if goal_x_m < 0 else -1.0   # +1 when the field is at larger x
    inward_heading = 0.0 if goal_x_m < 0 else math.pi
    deadline = time.monotonic() + timeout_s
    est = _VelocityEstimator()
    fit = _PathFit()
    robot_est = _VelocityEstimator()   # the goalie's own velocity, from its pose
    latch = _ShotLatch()
    state = {"ball": None, "goals": 0, "in_net": False,
             "still_since": None, "clear_from": None, "stopped": False}

    def in_clear_zone(b):
        along = (b[0] - goal_x_m) * inward_sign
        return (CLEAR_MIN_M <= along <= CLEAR_MAX_M
                and abs(b[1] - goal_y_m) <= goal_half_width_m + CLEAR_SIDE_M)

    def step():
        if should_stop is not None and should_stop():
            state["stopped"] = True
            return _ZERO, True
        pose, ball_now = get_pose(), get_ball()
        now = time.monotonic()
        if pose is None:
            return None, False
        if ball_now is not None:
            est.update(ball_now, now)
            fit.update(ball_now, now)
            state["ball"] = ball_now
        robot_est.update((pose[0], pose[1]), now)
        b = state["ball"]
        vel = est.velocity()
        speed = math.hypot(*vel)
        path = fit.line(vel) if speed >= SHOT_MIN_MPS else None

        if b is not None:
            in_net = ((b[0] - goal_x_m) * inward_sign < 0
                      and abs(b[1] - goal_y_m) <= goal_half_width_m)
            if in_net and not state["in_net"]:
                state["goals"] += 1
            state["in_net"] = in_net
            if clear_ball and not in_net and speed < CLEAR_STILL_MPS and in_clear_zone(b):
                state["still_since"] = state["still_since"] or now
                if now - state["still_since"] >= CLEAR_HOLD_S:
                    state["clear_from"] = b
                    state["still_since"] = None
                    return _ZERO, True
            else:
                state["still_since"] = None

        (tx, ty), mode = goalie_target(b, vel, goal_x_m, goal_y_m, goal_half_width_m,
                                   inward_sign, path=path)
        (tx, ty), mode = latch.apply((tx, ty), mode, now)
        if mode == "shot":
            print(f"target: {tx:.4f}, {ty:.4f}, robot: {pose[0]:.4f}, {pose[1]:.4f}, ball: {b[0]:.4f}, {b[1]:.4f}")
        if "idle" in mode:
            mode = "idle"
        vx, vy = drive_command((pose[0], pose[1]), robot_est.velocity(), (tx, ty))
        if b is None:
            face, gap = inward_heading, math.inf
        else:
            face = math.atan2(b[1] - pose[1], b[0] - pose[0])
            gap = math.hypot(b[0] - pose[0], b[1] - pose[1]) - ROBOT_RADIUS_M - BALL_RADIUS_M
        if mode == "shot" and gap < TURN_FREEZE_GAP_M:
            # Blocking a shot: all wheel speed goes to moving (turning would eat into it).
            # Ball at contact: the bearing swings wildly, so stop turning.
            w = 0.0
            print(f"stop turning, gap = {gap}")
        else:
            w = max(-_b.MAX_ANGULAR_RADPS, min(
                _b.MAX_ANGULAR_RADPS, _b.KP_ANGULAR * _b.angle_error(face, pose[2])))
        return {"vx": vx, "vy": vy, "w": w}, False

    while time.monotonic() < deadline:
        state["clear_from"] = None
        _b._run(sock, endpoint, goalie_id, deadline, step, settle_cycles=1)
        if state["stopped"] or state["clear_from"] is None:
            break
        # A ball is resting in front of the goal: kick it out toward its own side.
        b = state["clear_from"]
        side = 1.0 if b[1] >= goal_y_m else -1.0
        kick_to(sock, endpoint, goalie_id, get_pose, get_ball,
                target_x_m=goal_x_m + inward_sign * CLEAR_TARGET_DIST_M,
                target_y_m=goal_y_m + side * CLEAR_TARGET_SIDE_M,
                timeout_s=max(0.1, min(CLEAR_TIMEOUT_S, deadline - time.monotonic())))

    return state["goals"] == 0