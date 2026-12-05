"""Full-length sprint: top speed, braking and how close to time-optimal the robot gets.

Purpose:
    Drive the length of the field as fast as the limits allow and stop on the
    mark. Compares the measured time with the theoretical time-optimal time for
    the planning limits, and measures the braking phase.

Parameters:
    Blue robot 0. From (-4.0, -2.4) to (4.0, -2.4), heading 0, and back on odd
    trials (8 m each way). ``--vmax`` (default 3.0 m/s) and ``--acc`` (default
    3.4 m/s^2) set the planning limits; ``--trials`` repetitions (default 4).

Setup:
    grSim (or ``--offline``) with every other robot removed and the ball parked
    out of the way. The run happens along the bottom touch line.

Actions:
    1. Teleport to one end, wait for vision.
    2. ``move_to`` the other end (no obstacles: direct time-optimal trajectory).
    3. Repeat in the opposite direction.

Results:
    Per trial: arrival time vs optimal time (efficiency %), top speed, braking
    distance (from the last moment at 95 % of top speed to standstill),
    overshoot, final error and tracking error. Files in
    ``zain/results/motion/max_speed_run/<time>/``.

    python zain/max_speed_run.py --trials 4
    python zain/max_speed_run.py --vmax 2.0 --acc 3.0
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from motion import BangBang2D, Pose, ResultWriter, move_to, summarize  # noqa: E402
from motion.cli import control_config, open_session, parser, report, trial_row  # noqa: E402


def braking(log, rid: int = 0) -> tuple[float | None, float | None]:
    """Distance and time from the start of braking (the last moment at 95 % of
    top speed) to standstill (< 0.1 m/s)."""
    s = log.series(rid)
    speed = np.hypot(s["vx"], s["vy"])
    k = int(np.flatnonzero(speed >= 0.95 * speed.max())[-1])
    after = np.flatnonzero(speed[k:] < 0.1)
    if after.size == 0:
        return None, None
    j = k + int(after[0])
    dist = float(np.hypot(s["x"][j] - s["x"][k], s["y"][j] - s["y"][k]))
    return round(dist, 3), round(float(s["t"][j] - s["t"][k]), 3)


def main() -> None:
    p = parser(__doc__.splitlines()[0])
    p.set_defaults(trials=4)
    args = p.parse_args()
    cfg = control_config(args)
    a, b = Pose(-4.0, -2.4, 0.0), Pose(4.0, -2.4, 0.0)
    optimal = BangBang2D.generate(a.pos, (0, 0), b.pos, (0, 0), cfg.limits).total_time
    writer = ResultWriter(args.out, "max_speed_run")
    rows, summaries = [], []
    with open_session(args) as s:
        for trial in range(args.trials):
            start, goal = (a, b) if trial % 2 == 0 else (b, a)
            s.place({0: start})
            log = move_to(s, 0, goal, config=cfg, avoid=False)
            summ = summarize(log)
            r = summ["robots"][0]
            brake_d, brake_t = braking(log)
            eff = round(100 * optimal / r["time_s"], 1) if r["time_s"] else None
            summaries.append(summ)
            rows += trial_row(trial, summ, optimal_s=round(optimal, 3), efficiency_pct=eff,
                              braking_dist_m=brake_d, braking_time_s=brake_t)
            writer.trace(log, f"trial{trial}")
            if trial == 0 and not args.no_plot:
                writer.plot(log, "trial0", title=f"max_speed_run (vmax {args.vmax}, acc {args.acc})")
            print(f"trial {trial}: {'OK ' if summ['success'] else 'FAIL'} {r['time_s']} s "
                  f"(optimal {optimal:.2f} s, {eff}%), top speed {r['max_speed_mps']} m/s, "
                  f"braking {brake_d} m in {brake_t} s, overshoot {r['overshoot_m'] * 100:.1f} cm")
    report(writer, "max_speed_run", args, rows, summaries, optimal_time_s=round(optimal, 3))


if __name__ == "__main__":
    main()
