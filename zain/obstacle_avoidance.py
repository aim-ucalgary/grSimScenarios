"""Obstacle avoidance with the hybrid A* + trajectory planner.

Purpose:
    One robot crosses the field through obstacles. Static obstacles (robots
    standing still) are routed around with A*; moving ones are avoided by
    checking candidate trajectories against where those robots will be.

Parameters:
    Blue robot 0 drives from (-3.2, 0) to (3.2, 0) (alternating direction per
    trial). Obstacles are yellow robots. ``--layout``:
      wall     a 2.4 m wall of robots with a 0.7 m gap in the middle; start
               and goal are 0.9 m off-centre, so the straight line is blocked
      u_trap   the robot starts inside a U-shaped trap that opens away from
               the goal (needs the A* fallback to escape)
      slalom   staggered robots across the route
      crossing two robots driving across the route at ``--opponent-speed``
      random   ``--count`` robots at random spots (seeded by ``--seed`` + trial)
      all      every layout above, ``--trials`` times each
    ``--trials`` (default 3).

Setup:
    grSim (or ``--offline``). Obstacles are teleported into place. Moving
    obstacles are scripted at constant velocity (they bounce off the field
    edges) and never use the planner.

Actions:
    1. Teleport the robot and obstacles.
    2. ``move_to`` the goal with obstacle avoidance on.

Results:
    Per trial: success (arrived without touching anything), time, minimum gap
    to any obstacle, contacts, path type used (direct / sampled / astar), and
    planner time. Files in ``zain/results/motion/obstacle_avoidance/<time>/``.

    python zain/obstacle_avoidance.py --layout all --trials 3
    python zain/obstacle_avoidance.py --layout crossing --opponent-speed 2.0
"""

import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from motion import Pose, ResultWriter, drive_opponents, move_to, summarize  # noqa: E402
from motion.cli import control_config, open_session, parser, report  # noqa: E402

START, GOAL = Pose(-3.2, 0.0, 0.0), Pose(3.2, 0.0, 0.0)
SPACING = 0.19   # m between obstacle centres in walls (robots are 0.18 m wide)
MAX_OBSTACLES = 11   # grSim Division B default robots per team


def column(x: float, y0: float, y1: float) -> list[tuple[float, float]]:
    n = int(round(abs(y1 - y0) / SPACING))
    return [(x, y0 + (y1 - y0) * k / n) for k in range(n + 1)]


def layout(name: str, rng: np.random.Generator, count: int, flip: bool):
    """Obstacle positions {id: (x, y)}, scripted velocities {id: (vx, vy)}, and our start."""
    start = START
    if name == "wall":
        pts = [p for p in column(0.0, -1.2, 1.2) if abs(p[1]) > 0.35]
        start = Pose(START.x, 0.9, 0.0)
        vel = {}
    elif name == "u_trap":
        # Back of the U at x = -0.5 (7 robots), arms of 2 robots each pointing
        # toward -x; the robot starts between the arms.
        back = -0.5
        pts = column(back, -0.6, 0.6) + [(back - SPACING * k, y) for k in (1, 2) for y in (-0.6, 0.6)]
        start = Pose(back - 0.25, 0.0, 0.0)
        vel = {}
    elif name == "slalom":
        pts = [(-1.8 + 0.9 * k, (0.25 if k % 2 == 0 else -0.25)) for k in range(5)]
        vel = {}
    elif name == "crossing":
        pts = [(-0.8, -2.2), (0.8, 2.2)]
        vel = {}
    elif name == "random":
        pts = []
        while len(pts) < count:
            p = (float(rng.uniform(-2.4, 2.4)), float(rng.uniform(-1.8, 1.8)))
            if all(math.hypot(p[0] - q[0], p[1] - q[1]) > 0.45 for q in pts) and abs(p[0]) < 2.6:
                pts.append(p)
        vel = {}
    else:
        raise ValueError(name)
    if len(pts) > MAX_OBSTACLES:
        raise ValueError(f"layout {name} needs {len(pts)} robots; grSim shows {MAX_OBSTACLES} per team "
                         "(Division B default 'Robots Count')")
    goal = Pose(GOAL.x, start.y, GOAL.theta) if name == "wall" else GOAL
    if flip and name != "u_trap":
        start, goal = Pose(-start.x, start.y, math.pi), Pose(-goal.x, goal.y, math.pi)
    return {i: p for i, p in enumerate(pts)}, vel, start, goal


def main() -> None:
    p = parser(__doc__.splitlines()[0])
    p.add_argument("--layout", choices=("wall", "u_trap", "slalom", "crossing", "random", "all"), default="all")
    p.add_argument("--count", type=int, default=10, help=f"obstacles in the random layout (max {MAX_OBSTACLES})")
    p.add_argument("--opponent-speed", type=float, default=1.5, help="m/s of the crossing robots")
    args = p.parse_args()
    cfg = control_config(args)
    layouts = ["wall", "u_trap", "slalom", "crossing", "random"] if args.layout == "all" else [args.layout]
    writer = ResultWriter(args.out, "obstacle_avoidance")
    rows, summaries = [], []
    with open_session(args) as s:
        theirs_team = s.other
        for name in layouts:
            for trial in range(args.trials):
                rng = np.random.default_rng(args.seed + trial)
                obs, _, start, goal = layout(name, rng, args.count, flip=trial % 2 == 1)
                hook = None
                if name == "crossing":
                    v = args.opponent_speed
                    hook = drive_opponents(theirs_team, {0: (0.0, v), 1: (0.0, -v)})
                s.place({0: start}, {i: Pose(x, y, 0.0) for i, (x, y) in obs.items()})
                log = move_to(s, 0, goal, config=cfg, avoid=True, timeout=12.0) if hook is None else \
                    _move_with_hook(s, goal, cfg, hook)
                summ = summarize(log)
                r = summ["robots"][0]
                kinds = Counter(row["plan_kind"] for row in log.rows)
                summaries.append(summ)
                rows.append({"layout": name, "trial": trial, "backend": summ["backend"], "success": summ["success"],
                             "time_s": r["time_s"], "min_clearance_m": r["min_clearance_m"], "contacts": r["contacts"],
                             "track_rms_m": r["track_rms_m"], "final_pos_err_m": r["final_pos_err_m"],
                             "max_speed_mps": r["max_speed_mps"], "plan_p50_ms": r["plan_p50_ms"],
                             "plan_max_ms": r["plan_max_ms"], "path_types": dict(kinds),
                             "fallback_cycles": r["fallback_cycles"]})
                writer.trace(log, f"{name}_trial{trial}")
                if trial == 0 and not args.no_plot:
                    circles = [(x, y, 0.09) for x, y in obs.values()]
                    writer.plot(log, f"{name}_trial0", obstacles=circles if name != "crossing" else (),
                                title=f"obstacle avoidance: {name}")
                print(f"{name:<9} trial {trial}: {'OK ' if summ['success'] else 'FAIL'} time {r['time_s']} s, "
                      f"min gap {r['min_clearance_m']} m, contacts {r['contacts']}, "
                      f"plan max {r['plan_max_ms']} ms, path {dict(kinds)}")
    report(writer, "obstacle_avoidance", args, rows, summaries, layouts=layouts)


def _move_with_hook(session, goal, cfg, hook):
    """move_to with scripted moving obstacles (driven every cycle by ``hook``)."""
    from motion import HybridPlanner, MotionController
    c = MotionController(0, cfg, HybridPlanner(cfg.limits))
    return session.run([c], {0: goal}, timeout=12.0, on_cycle=hook)


if __name__ == "__main__":
    main()
