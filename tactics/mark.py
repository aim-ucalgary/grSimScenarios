"""Tactic: mark, shadow an enemy robot at a fixed distance, between it and our goal and the ball.

Units: metres, seconds, radians. Field frame, counter-clockwise positive.

The marker stays `distance_m` from the enemy, on the bisector of the angle
goal - enemy - ball (the angle at the enemy between the direction to the point we
protect and the direction to the ball). On that line it covers both the enemy's shot
at the goal and the pass to it. It always faces the ball.

When the enemy stands exactly between the ball and the goal the angle is 180 degrees and
the bisector is perpendicular to that line; the marker then keeps to whichever side
it is already on, so it does not flip from side to side.

The point being protected is (goal_x_m, goal_y_m): the goal centre by default; pass a
goalpost's coordinates to bisect against that post instead.

The marker drives with goalie_defend's drive_command (lead + braking, which keeps a
laggy robot from overshooting) plus the enemy's own velocity as feed-forward.

The enemy is an obstacle. When the straight line to the marking spot would pass within
AVOID_RADIUS_M of the enemy (the spot is on the far side of it, or the bisector just
flipped), the marker steers along a tangent around the enemy instead and only heads for
the spot once the line is clear. It picks the shorter way round and keeps to that side
until the way is clear, and it is pushed out if it ever gets closer than AVOID_HARD_M.
"""

import math
import time

from helpers import behaviors as _b
from skills.receive_ball import _VelocityEstimator
from tactics.goalie_defend import drive_command, GOALIE_MAX_SPEED_MPS  # adjust to where goalie_defend lives

MIN_MARK_DISTANCE_M = 0.2      # robots are 0.18 m across: closer than this means touching
MARK_FEEDFORWARD = 1.0         # fraction of the enemy's velocity added to the command
TARGET_MAX_SPEED_MPS = 3.0     # the marking spot may not jump faster than this
OPPOSITE_EPS = 0.05            # |u_ball + u_goal| below this = the 180-degree case
ENEMY_LOST_S = 0.5             # keep using the last enemy position this long if it vanishes
AVOID_RADIUS_M = 0.35          # keep at least this far (centre to centre) when going round the enemy
AVOID_HARD_M = 0.28            # closer than this: push straight out
AVOID_LOOKAHEAD_M = 0.4        # how far ahead along the tangent the robot steers
AVOID_PUSH_MPS = 1.5           # outward speed when inside AVOID_HARD_M

_ZERO = {"vx": 0.0, "vy": 0.0, "w": 0.0}


def mark_target(enemy, ball, goal, distance_m, prefer=None):
    """The spot distance_m from the enemy on the bisector of goal-enemy-ball.

    Inputs:
        enemy, ball, goal (tuple[float, float]): Positions in metres.
        distance_m (float): Distance from the enemy.
        prefer (tuple[float, float], optional): Where the marker is now; used to pick
            a side when the bisector is ambiguous (enemy exactly between ball and goal).

    Outputs:
        tuple[float, float]: The marking spot.
    """
    def unit(p):
        dx, dy = p[0] - enemy[0], p[1] - enemy[1]
        n = math.hypot(dx, dy)
        return (dx / n, dy / n) if n > 1e-6 else None

    u_ball, u_goal = unit(ball), unit(goal)
    if u_ball is None and u_goal is None:
        u_ball = u_goal = (1.0, 0.0)
    elif u_ball is None:
        u_ball = u_goal
    elif u_goal is None:
        u_goal = u_ball

    bx, by = u_ball[0] + u_goal[0], u_ball[1] + u_goal[1]
    norm = math.hypot(bx, by)
    if norm < OPPOSITE_EPS:                      # ~180 degrees: use the perpendicular
        bx, by = -u_ball[1], u_ball[0]
        if prefer is not None and (prefer[0] - enemy[0]) * bx + (prefer[1] - enemy[1]) * by < 0:
            bx, by = -bx, -by
    else:
        bx, by = bx / norm, by / norm
    return enemy[0] + distance_m * bx, enemy[1] + distance_m * by


def _segment_distance(p, a, b):
    """Distance from point p to the segment a-b."""
    abx, aby = b[0] - a[0], b[1] - a[1]
    length2 = abx * abx + aby * aby
    t = 0.0 if length2 == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / length2))
    return math.hypot(p[0] - (a[0] + t * abx), p[1] - (a[1] + t * aby))


def avoid_enemy(pos, target, enemy, radius_m, side=None):
    """Where to steer so the path to target does not cut through the enemy.

    Inputs:
        pos, target, enemy (tuple[float, float]): Positions in metres.
        radius_m (float): Clearance wanted around the enemy (centre to centre).
        side (int, optional): +1 or -1, the way round chosen on an earlier call; kept
            while the way stays blocked.

    Outputs:
        (waypoint, side, blocked): waypoint is the point to steer to (the target itself
            when the straight line is clear); side is the way round in use (None when
            not blocked); blocked says whether the straight line was blocked.
    """
    dx, dy = pos[0] - enemy[0], pos[1] - enemy[1]
    dist = math.hypot(dx, dy)
    if _segment_distance(enemy, pos, target) >= radius_m:
        return target, None, False
    if dist < 1e-6:
        dx, dy, dist = 1.0, 0.0, 1.0
    if dist <= radius_m:                       # already inside the circle: get out first
        return (enemy[0] + dx / dist * (radius_m + 0.1),
                enemy[1] + dy / dist * (radius_m + 0.1)), side, True

    theta = math.atan2(enemy[1] - pos[1], enemy[0] - pos[0])   # direction to the enemy
    alpha = math.asin(radius_m / dist)                           # half-angle of the circle seen from pos
    tangent_len = math.sqrt(dist * dist - radius_m * radius_m)
    best = None
    for sgn in (1, -1):
        ang = theta + sgn * alpha
        tp = (pos[0] + tangent_len * math.cos(ang), pos[1] + tangent_len * math.sin(ang))
        length = tangent_len + math.hypot(target[0] - tp[0], target[1] - tp[1])
        if side == sgn:
            length -= 1e6                       # stick to the side already chosen
        if best is None or length < best[0]:
            best = (length, sgn, ang)
    _, sgn, ang = best
    # Steer a fixed distance ahead along the tangent, so the carrot never sits right under the robot.
    return (pos[0] + AVOID_LOOKAHEAD_M * math.cos(ang),
            pos[1] + AVOID_LOOKAHEAD_M * math.sin(ang)), sgn, True


def mark(
    sock, endpoint, robot_id, get_pose, get_ball, get_enemy, *,
    distance_m, goal_x_m, goal_y_m=0.0, should_stop=None, timeout_s=30.0,
):
    """Stay distance_m from an enemy robot, on the bisector of goal - enemy - ball.

    Inputs:
        sock (socket.socket): UDP command socket.
        endpoint (tuple[str, int]): Target team address tuple.
        robot_id (int): Non-negative robot ID of the marker.
        get_pose (callable): Returns the marker's (x_m, y_m, heading_rad) or None.
        get_ball (callable): Returns (x_m, y_m) or None.
        get_enemy (callable): Returns the marked enemy's position, a tuple whose
            first two items are (x_m, y_m), or None.
        distance_m (float): Distance to keep from the enemy, metres (at least 0.2).
        goal_x_m (float): X of the point we protect (our goal centre, or a post).
        goal_y_m (float, optional): Y of that point. Default 0.0.
        should_stop (callable, optional): Returns True to end the skill early.
        timeout_s (float, optional): Maximum run time in seconds. Default is 30.0s.

    Outputs:
        bool: True if the enemy and ball were seen and the skill ran to its end
            (should_stop or timeout); False if the enemy or ball was never seen.

    Raises:
        ValueError: On invalid arguments.

    Example:
        >>> mark(sock, endpoint, 2, get_pose, get_ball, get_enemy,
        ...      distance_m=0.5, goal_x_m=-4.5)
    """
    _b._check_positive("timeout_s", timeout_s)
    if not math.isfinite(distance_m) or distance_m < MIN_MARK_DISTANCE_M:
        raise ValueError(f"distance_m must be >= {MIN_MARK_DISTANCE_M}, got {distance_m!r}")

    deadline = time.monotonic() + timeout_s
    robot_est, enemy_est = _VelocityEstimator(), _VelocityEstimator()
    state = {"enemy": None, "enemy_t": 0.0, "ball": None, "target": None,
             "t": None, "seen": False, "stopped": False, "side": None}
    radius = min(AVOID_RADIUS_M, distance_m - 0.02)      # the spot itself must stay outside it
    hard = min(AVOID_HARD_M, distance_m - 0.02)

    def step():
        if should_stop is not None and should_stop():
            state["stopped"] = True
            return _ZERO, True
        pose, ball_now, enemy_now = get_pose(), get_ball(), get_enemy()
        now = time.monotonic()
        if pose is None:
            return None, False
        robot_est.update((pose[0], pose[1]), now)
        if ball_now is not None:
            state["ball"] = ball_now
        if enemy_now is not None:
            state["enemy"], state["enemy_t"] = (enemy_now[0], enemy_now[1]), now
            enemy_est.update(state["enemy"], now)
        if (state["enemy"] is None or state["ball"] is None
                or now - state["enemy_t"] > ENEMY_LOST_S):
            return _ZERO, False       # nothing to mark (yet): stand still
        state["seen"] = True

        goal = (goal_x_m, goal_y_m)
        want = mark_target(state["enemy"], state["ball"], goal, distance_m,
                           prefer=(pose[0], pose[1]))
        # Rate-limit the spot so a sudden flip of the bisector cannot send the robot off.
        if state["target"] is None:
            state["target"] = want
        else:
            dt = max(now - state["t"], 1e-3)
            dx, dy = want[0] - state["target"][0], want[1] - state["target"][1]
            dist = math.hypot(dx, dy)
            step_len = min(dist, TARGET_MAX_SPEED_MPS * dt)
            if dist > 1e-9:
                state["target"] = (state["target"][0] + dx / dist * step_len,
                                   state["target"][1] + dy / dist * step_len)
        state["t"] = now

        evx, evy = enemy_est.velocity() if now - state["enemy_t"] < 0.1 else (0.0, 0.0)
        # Go round the enemy rather than through it.
        steer, state["side"], blocked = avoid_enemy(
            (pose[0], pose[1]), state["target"], state["enemy"], radius, state["side"])
        vx, vy = drive_command((pose[0], pose[1]), robot_est.velocity(), steer)
        if not blocked:
            vx, vy = vx + MARK_FEEDFORWARD * evx, vy + MARK_FEEDFORWARD * evy
        gap = math.hypot(pose[0] - state["enemy"][0], pose[1] - state["enemy"][1])
        if gap < hard and gap > 1e-6:            # too close: back straight off
            vx += (pose[0] - state["enemy"][0]) / gap * AVOID_PUSH_MPS
            vy += (pose[1] - state["enemy"][1]) / gap * AVOID_PUSH_MPS
        norm = math.hypot(vx, vy)
        if norm > GOALIE_MAX_SPEED_MPS:
            vx, vy = vx * GOALIE_MAX_SPEED_MPS / norm, vy * GOALIE_MAX_SPEED_MPS / norm

        face = math.atan2(state["ball"][1] - pose[1], state["ball"][0] - pose[0])
        w = max(-_b.MAX_ANGULAR_RADPS, min(
            _b.MAX_ANGULAR_RADPS, _b.KP_ANGULAR * _b.angle_error(face, pose[2])))
        return {"vx": vx, "vy": vy, "w": w}, False

    _b._run(sock, endpoint, robot_id, deadline, step, settle_cycles=1)
    return state["seen"]