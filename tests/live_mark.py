"""Live test: mark an enemy robot that patrols, in a running grSim.

Usage (from the repo root, grSim already running):
    python tests/live_mark.py --team blue --robot 1 --enemy-id 0 --distance 0.5
    python tests/live_mark.py --ball-x 0.5 --ball-y 1.5 --enemy-speed 1.0 --duration 20
Our goal (the point being protected) is at --goal-x/--goal-y; the enemy patrols between
(--ex1, --ey1) and (--ex2, --ey2) while the ball rolls back and forth between
(--ball-x, --ball-y) and (--ball-x2, --ball-y2) at --ball-speed m/s (default 1.0; 0 keeps
it still at the first point). The ball is moved by teleporting it 20 times a second
along its path with the matching velocity, so it follows the path exactly.

Once the marker has had --settle seconds to catch up, the test samples it every 50 ms and
reports how far it is from the ideal marking spot, how far it is from the enemy compared
with --distance, and how far its direction from the enemy is off the bisector of
goal - enemy - ball. PASS needs the mean distance error under 0.10 m, the mean
angle error under 15 degrees, and the marker never to come closer to the enemy than
0.22 m centre to centre (robots touch at 0.18 m), measured over the whole run.

By default the marker starts on the far side of the enemy from its marking spot, so the
straight path to the spot runs through the enemy and it has to go round it
(--start-same-side starts next to the spot instead).
"""

import argparse
import math
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "grSim" / "pb"))   # generated *_pb2.py files

from helpers import communication as com
from helpers import setup
from skills.go_to_point import go_to_point
from tactics import mark  # make sure tactics/__init__.py exports it
from tactics.mark import mark_target
from skills.vision import VisionTracker, open_vision_socket

CONTROL_PORT = 10300
TEAM_PORTS = {"blue": 10301, "yellow": 10302}
ENEMY_CHUNK_S = 0.5        # go_to_point call length, so the enemy thread can be stopped
MAX_MEAN_DIST_ERR_M = 0.10
MAX_MEAN_ANGLE_ERR_DEG = 15.0
MIN_ENEMY_GAP_M = 0.22      # closer than this (centre to centre) counts as a collision risk


def ball_state(t, p1, p2, speed):
    """Ball position and velocity t seconds after the start, bouncing between p1 and p2."""
    length = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    if speed <= 0 or length < 1e-6:
        return p1[0], p1[1], 0.0, 0.0
    ux, uy = (p2[0] - p1[0]) / length, (p2[1] - p1[1]) / length
    s = (speed * t) % (2.0 * length)
    if s <= length:
        pos, direction = s, 1.0
    else:
        pos, direction = 2.0 * length - s, -1.0
    return (p1[0] + ux * pos, p1[1] + uy * pos,
            ux * speed * direction, uy * speed * direction)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", default="blue", choices=["blue", "yellow"])
    ap.add_argument("--robot", type=int, default=1, help="our marking robot")
    ap.add_argument("--enemy-id", type=int, default=0)
    ap.add_argument("--distance", type=float, default=0.5, help="marking distance, m")
    ap.add_argument("--goal-x", type=float, default=-4.5, help="point we protect: our goal, X")
    ap.add_argument("--goal-y", type=float, default=0.0)
    ap.add_argument("--ball-x", type=float, default=-0.5, help="ball path point 1")
    ap.add_argument("--ball-y", type=float, default=-2.5)
    ap.add_argument("--ball-x2", type=float, default=-0.5, help="ball path point 2")
    ap.add_argument("--ball-y2", type=float, default=2.5)
    ap.add_argument("--ball-speed", type=float, default=1.0,
                    help="ball speed along its path, m/s (0 = ball stays still)")
    ap.add_argument("--ex1", type=float, default=-2.0, help="enemy patrol point 1")
    ap.add_argument("--ey1", type=float, default=-1.0)
    ap.add_argument("--ex2", type=float, default=-2.0, help="enemy patrol point 2")
    ap.add_argument("--ey2", type=float, default=1.0)
    ap.add_argument("--enemy-speed", type=float, default=0.8, help="enemy patrol speed, m/s")
    ap.add_argument("--duration", type=float, default=15.0, help="seconds to mark for")
    ap.add_argument("--settle", type=float, default=3.0, help="seconds before measuring")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--start-same-side", action="store_true",
                    help="start next to the marking spot instead of on the far side of the enemy")
    ap.add_argument("--no-teleport", action="store_true")
    args = ap.parse_args()

    enemy_team = "yellow" if args.team == "blue" else "blue"
    cmd_endpoint = (args.host, TEAM_PORTS[args.team])
    enemy_endpoint = (args.host, TEAM_PORTS[enemy_team])
    ctl_endpoint = (args.host, CONTROL_PORT)
    sock = com.open_socket()

    # One vision socket + tracker + lock per robot; the ball is read via the marker's.
    vision_a, vision_b = open_vision_socket(), open_vision_socket()
    marker_tracker = VisionTracker(vision_a, args.team, args.robot)
    enemy_tracker = VisionTracker(vision_b, enemy_team, args.enemy_id)
    lock_a, lock_b = threading.Lock(), threading.Lock()

    def get_pose():
        with lock_a:
            return marker_tracker.get_pose()

    def get_ball():
        with lock_a:
            return marker_tracker.get_ball()

    def get_enemy_pose():
        with lock_b:
            return enemy_tracker.get_pose()

    def get_enemy():
        pose = get_enemy_pose()
        return None if pose is None else (pose[0], pose[1])

    stop = threading.Event()

    def enemy_patrol():
        points = [(args.ex2, args.ey2), (args.ex1, args.ey1)]
        k = 0
        while not stop.is_set():
            if go_to_point(sock, enemy_endpoint, args.enemy_id, get_enemy_pose,
                           x_m=points[k][0], y_m=points[k][1],
                           max_speed_mps=args.enemy_speed, timeout_s=ENEMY_CHUNK_S):
                k = 1 - k

    def ball_mover():
        p1, p2 = (args.ball_x, args.ball_y), (args.ball_x2, args.ball_y2)
        t0 = time.monotonic()
        while not stop.is_set():
            x, y, vx, vy = ball_state(time.monotonic() - t0, p1, p2, args.ball_speed)
            setup.teleport_ball(sock, ctl_endpoint, x_m=x, y_m=y, vx_mps=vx, vy_mps=vy)
            time.sleep(0.05)

    result = {}

    def marker_thread():
        result["ran"] = mark(sock, cmd_endpoint, args.robot, get_pose, get_ball, get_enemy,
                             distance_m=args.distance, goal_x_m=args.goal_x,
                             goal_y_m=args.goal_y, should_stop=stop.is_set,
                             timeout_s=args.duration + 30.0)

    try:
        if not args.no_teleport:
            setup.teleport_ball(sock, ctl_endpoint, x_m=args.ball_x, y_m=args.ball_y)
            setup.teleport_robot(sock, ctl_endpoint, enemy_team, args.enemy_id,
                                 x_m=args.ex1, y_m=args.ey1, heading_rad=0.0)
            # The marking spot for the starting layout, and its mirror image across the enemy.
            spot0 = mark_target((args.ex1, args.ey1), (args.ball_x, args.ball_y),
                                (args.goal_x, args.goal_y), args.distance)
            if args.start_same_side:
                sx, sy = spot0[0] + 0.3, spot0[1] + 0.3
            else:
                sx, sy = 2 * args.ex1 - spot0[0], 2 * args.ey1 - spot0[1]
            setup.teleport_robot(sock, ctl_endpoint, args.team, args.robot,
                                 x_m=sx, y_m=sy, heading_rad=math.pi)
            time.sleep(0.7)
        deadline = time.monotonic() + 3.0
        while get_pose() is None or get_ball() is None or get_enemy_pose() is None:
            if time.monotonic() > deadline:
                sys.exit("No vision for the marker, the enemy and/or the ball. Check grSim "
                         "vision settings and that all are on the field.")
            time.sleep(0.01)
        print("marker:", get_pose(), "enemy:", get_enemy_pose(), "ball:", get_ball())

        threading.Thread(target=enemy_patrol, daemon=True).start()
        mark_thread = threading.Thread(target=marker_thread, daemon=True)
        mark_thread.start()
        if args.ball_speed > 0:
            threading.Thread(target=ball_mover, daemon=True).start()

        goal = (args.goal_x, args.goal_y)
        spot_err, dist_err, ang_err, ball_track = [], [], [], []
        min_gap = math.inf
        t0 = time.monotonic()
        while time.monotonic() - t0 < args.duration:
            time.sleep(0.05)
            pose, enemy, ball = get_pose(), get_enemy(), get_ball()
            if pose and enemy:   # the whole run counts for collisions, not just after settling
                min_gap = min(min_gap, math.hypot(pose[0] - enemy[0], pose[1] - enemy[1]))
            if not (pose and enemy and ball) or time.monotonic() - t0 < args.settle:
                continue
            ball_track.append(ball)
            spot = mark_target(enemy, ball, goal, args.distance, prefer=(pose[0], pose[1]))
            spot_err.append(math.hypot(pose[0] - spot[0], pose[1] - spot[1]))
            dist_err.append(abs(math.hypot(pose[0] - enemy[0], pose[1] - enemy[1]) - args.distance))
            a_robot = math.atan2(pose[1] - enemy[1], pose[0] - enemy[0])
            a_ideal = math.atan2(spot[1] - enemy[1], spot[0] - enemy[0])
            ang_err.append(abs(math.degrees(math.atan2(math.sin(a_robot - a_ideal),
                                                       math.cos(a_robot - a_ideal)))))
        stop.set()
        mark_thread.join(timeout=3.0)

        if not spot_err:
            print("FAIL: no samples (marker, enemy or ball not seen after the settle time)")
            return
        mean = lambda v: sum(v) / len(v)
        print(f"{len(spot_err)} samples after {args.settle:.0f} s of settling; the ball moved "
              f"{sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(ball_track, ball_track[1:])):.1f} m "
              f"in that time")
        print(f"distance to the ideal spot : mean {mean(spot_err):.3f} m, max {max(spot_err):.3f} m")
        print(f"distance to the enemy      : error mean {mean(dist_err):.3f} m, max {max(dist_err):.3f} m "
              f"(wanted {args.distance:.2f} m)")
        print(f"off the bisector           : mean {mean(ang_err):.1f} deg, max {max(ang_err):.1f} deg")
        print(f"closest approach to the enemy: {min_gap:.3f} m centre to centre "
              f"(robots touch at 0.18 m)" + ("" if min_gap >= MIN_ENEMY_GAP_M else "  <-- TOO CLOSE"))
        ok = (mean(dist_err) <= MAX_MEAN_DIST_ERR_M and mean(ang_err) <= MAX_MEAN_ANGLE_ERR_DEG
              and min_gap >= MIN_ENEMY_GAP_M)
        print("PASS" if ok else "FAIL")
    finally:
        stop.set()
        time.sleep(0.2)
        sock.close()
        vision_a.close()
        vision_b.close()


if __name__ == "__main__":
    main()