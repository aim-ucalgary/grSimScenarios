"""Point-to-point move with a heading change.

Purpose:
    Show the basic movement primitive: one robot drives to a target pose along
    a time-optimal (bang-bang) trajectory, turning to the target heading on the
    way, and stops within 2 cm / 2 degrees.

Parameters:
    Blue robot 0 (``--team`` to change). Start (-3.0, -1.5, 0 rad), goal
    (3.0, 1.5, pi/2), swapped on every other trial so the robot shuttles back
    and forth. Planning limits ``--vmax`` 3.0 m/s, ``--acc`` 3.4 m/s^2 (grSim
    calibration). Control at 100 Hz. ``--trials`` repetitions (default 3).

Setup:
    grSim running on this machine (default ports, or ``--vision-port`` /
    ``--control-port``), or ``--offline``. Every other robot is removed and
    the ball is parked at (0, -3.2).

Actions:
    1. Teleport the robot to the start pose and wait until vision sees it at rest.
    2. ``move_to`` the goal (no obstacles on the field, so the direct trajectory is used).
    3. Repeat with start and goal swapped.

Results:
    Per trial: arrival time, final position and heading error, tracking error
    (planned vs driven), overshoot, top speed. Written to
    ``zain/results/motion/move_to_point/<time>/`` (trials.csv, summary.json,
    trace CSVs, plot of the first trial).

    python zain/move_to_point.py --trials 5
    python zain/move_to_point.py --offline
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from motion import Pose, ResultWriter, move_to, summarize  # noqa: E402
from motion.cli import control_config, open_session, parser, report, trial_row  # noqa: E402


def main() -> None:
    p = parser(__doc__.splitlines()[0])
    p.add_argument("--start", type=float, nargs=3, default=(-3.0, -1.5, 0.0), metavar=("X", "Y", "THETA"))
    p.add_argument("--goal", type=float, nargs=3, default=(3.0, 1.5, math.pi / 2), metavar=("X", "Y", "THETA"))
    args = p.parse_args()
    cfg = control_config(args)
    writer = ResultWriter(args.out, "move_to_point")
    rows, summaries = [], []
    with open_session(args) as s:
        for trial in range(args.trials):
            a, b = (args.start, args.goal) if trial % 2 == 0 else (args.goal, args.start)
            s.place({0: Pose(*a)})
            log = move_to(s, 0, Pose(*b), config=cfg, avoid=False)
            summ = summarize(log)
            summaries.append(summ)
            rows += trial_row(trial, summ)
            writer.trace(log, f"trial{trial}")
            if trial == 0 and not args.no_plot:
                writer.plot(log, "trial0", title="move_to_point (trial 0)")
            r = summ["robots"][0]
            print(f"trial {trial}: {'OK ' if summ['success'] else 'FAIL'} time {r['time_s']} s, "
                  f"final error {r['final_pos_err_m'] * 1000:.1f} mm / {r['final_theta_err_deg']} deg, "
                  f"tracking RMS {r['track_rms_m'] * 1000:.1f} mm")
    report(writer, "move_to_point", args, rows, summaries)


if __name__ == "__main__":
    main()
