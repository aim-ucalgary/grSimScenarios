"""Six robots swap places through the centre at the same time.

Purpose:
    Exercise team coordination: six robots on a circle each drive to the
    opposite point, so every path crosses the centre at once. Robots plan in
    priority order; each one avoids the planned trajectories of the robots
    ahead of it, so they weave past each other instead of colliding.

Parameters:
    Blue robots 0-5 on a circle of radius ``--radius`` (default 1.5 m) around
    the centre, facing inward. ``--rounds`` swaps per trial (default 2: there
    and back). Priority order 0..5. ``--trials`` (default 3); each trial
    rotates the circle by a random angle (``--seed``).

Setup:
    grSim (or ``--offline``) with only these six robots on the field.

Actions:
    1. Teleport the six robots onto the circle.
    2. ``move_team`` everyone to the antipodal point; repeat for each round.

Results:
    Per trial: success (all arrived, no contact), team completion time,
    minimum robot-to-robot gap, contacts, planner time. Files in
    ``zain/results/motion/six_robot_swap/<time>/``.

    python zain/six_robot_swap.py --trials 5
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from motion import Pose, ResultWriter, move_team, summarize  # noqa: E402
from motion.cli import control_config, open_session, parser, report  # noqa: E402

N = 6


def main() -> None:
    p = parser(__doc__.splitlines()[0])
    p.add_argument("--radius", type=float, default=1.5)
    p.add_argument("--rounds", type=int, default=2)
    args = p.parse_args()
    cfg = control_config(args)
    rng = np.random.default_rng(args.seed)
    writer = ResultWriter(args.out, "six_robot_swap")
    rows, summaries = [], []
    with open_session(args) as s:
        for trial in range(args.trials):
            phase = float(rng.uniform(0, 2 * math.pi))
            angles = [phase + 2 * math.pi * k / N for k in range(N)]
            ring = [Pose(args.radius * math.cos(a), args.radius * math.sin(a), a + math.pi) for a in angles]
            s.place({k: ring[k] for k in range(N)})
            for rnd in range(args.rounds):
                shift = N // 2 if rnd % 2 == 0 else 0
                goals = {k: ring[(k + shift) % N] for k in range(N)}
                log = move_team(s, goals, config=cfg, timeout=15.0)
                summ = summarize(log)
                robots = summ["robots"].values()
                gaps = [r["min_clearance_m"] for r in robots if r["min_clearance_m"] is not None]
                plan_ms = [r["plan_max_ms"] for r in robots if r["plan_max_ms"] is not None]
                row = {"trial": trial, "round": rnd, "backend": summ["backend"], "success": summ["success"],
                       "arrived": sum(r["arrived"] for r in robots), "contacts": summ["contacts"],
                       "time_s": summ["team_time_s"], "min_clearance_m": min(gaps) if gaps else None,
                       "track_rms_m": round(max(r["track_rms_m"] for r in robots), 4),
                       "final_pos_err_m": max(r["final_pos_err_m"] for r in robots),
                       "plan_max_ms": max(plan_ms) if plan_ms else None}
                rows.append(row)
                summaries.append(summ)
                writer.trace(log, f"trial{trial}_round{rnd}")
                if trial == 0 and rnd == 0 and not args.no_plot:
                    writer.plot(log, "trial0_round0", title="six-robot swap (trial 0, round 0)")
                print(f"trial {trial} round {rnd}: {'OK ' if summ['success'] else 'FAIL'} "
                      f"{row['arrived']}/{N} arrived in {row['time_s']} s, contacts {row['contacts']}, "
                      f"min gap {row['min_clearance_m']} m")
                if not summ["all_arrived"]:
                    break
    report(writer, "six_robot_swap", args, rows, summaries)


if __name__ == "__main__":
    main()
