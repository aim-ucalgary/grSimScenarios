"""Waypoint course: drive a route without stopping at every corner.

Purpose:
    Show ``follow_waypoints``: the robot passes intermediate waypoints at speed
    (slowing down only as much as each turn requires) and stops at the last one.

Parameters:
    Blue robot 0. ``--course``: square (2.4 m side), slalom (6 gates across the
    field), or star (5-point star, sharp turns). ``--through-speed`` (default
    1.5 m/s) is the speed for straight-through waypoints; it is scaled by the
    cosine of the turn angle. ``--trials`` repetitions (default 3).

Setup:
    grSim (or ``--offline``), every other robot removed.

Actions:
    1. Teleport to the first waypoint.
    2. ``follow_waypoints`` through the rest of the course.

Results:
    Per trial: total course time, how many waypoints were reached, worst
    tracking error, final error. A plot of the driven path against the planned
    reference. Files in ``zain/results/motion/waypoint_course/<time>/``.

    python zain/waypoint_course.py --course slalom
    python zain/waypoint_course.py --course star --through-speed 0
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from motion import Pose, ResultWriter, RunLog, follow_waypoints, summarize  # noqa: E402
from motion.cli import control_config, open_session, parser, report  # noqa: E402

COURSES = {
    "square": [(-1.2, -1.2), (1.2, -1.2), (1.2, 1.2), (-1.2, 1.2), (-1.2, -1.2)],
    "slalom": [(-3.6, 0.0)] + [(-2.4 + 1.0 * i, 0.9 if i % 2 == 0 else -0.9) for i in range(6)] + [(3.6, 0.0)],
    "star": [(1.8 * math.cos(math.pi / 2 + k * 4 * math.pi / 5), 1.8 * math.sin(math.pi / 2 + k * 4 * math.pi / 5))
             for k in range(6)],
}


def merge(logs: list[RunLog]) -> RunLog:
    """Join the per-leg logs into one (for the whole-course plot and metrics)."""
    out = RunLog(logs[0].backend)
    for lg in logs:
        out.rows += lg.rows
        out.cycles += lg.cycles
        out.overruns += lg.overruns
        out.duration_s += lg.duration_s
    out.starts = dict(logs[0].starts)
    out.goals = dict(logs[-1].goals)
    if all(0 in lg.arrived_at for lg in logs):
        out.arrived_at[0] = out.duration_s
    return out


def main() -> None:
    p = parser(__doc__.splitlines()[0])
    p.add_argument("--course", choices=sorted(COURSES), default="slalom")
    p.add_argument("--through-speed", type=float, default=1.5, help="m/s at straight-through waypoints")
    args = p.parse_args()
    cfg = control_config(args)
    pts = COURSES[args.course]
    heading = math.atan2(pts[1][1] - pts[0][1], pts[1][0] - pts[0][0])
    poses = [Pose(x, y, heading) for x, y in pts]
    writer = ResultWriter(args.out, f"waypoint_course_{args.course}")
    rows, summaries = [], []
    with open_session(args) as s:
        for trial in range(args.trials):
            s.place({0: poses[0]})
            legs = follow_waypoints(s, 0, poses[1:], through_speed=args.through_speed, config=cfg, avoid=False)
            log = merge(legs)
            summ = summarize(log)
            reached = sum(0 in lg.arrived_at for lg in legs)
            summ["success"] = summ["success"] and reached == len(poses) - 1
            r = summ["robots"][0]
            summaries.append(summ)
            rows.append({"trial": trial, "course": args.course, "backend": summ["backend"],
                         "success": summ["success"], "waypoints_reached": reached,
                         "waypoints": len(poses) - 1, "time_s": round(log.duration_s, 3),
                         **{k: r[k] for k in ("final_pos_err_m", "track_rms_m", "track_max_m", "max_speed_mps")}})
            writer.trace(log, f"trial{trial}")
            if trial == 0 and not args.no_plot:
                writer.plot(log, "trial0", title=f"waypoint course: {args.course}")
            print(f"trial {trial}: {'OK ' if summ['success'] else 'FAIL'} {reached}/{len(poses) - 1} waypoints "
                  f"in {log.duration_s:.2f} s, tracking RMS {r['track_rms_m'] * 1000:.1f} mm, "
                  f"top speed {r['max_speed_mps']} m/s")
    report(writer, f"waypoint_course_{args.course}", args, rows, summaries, waypoints=pts)


if __name__ == "__main__":
    main()
