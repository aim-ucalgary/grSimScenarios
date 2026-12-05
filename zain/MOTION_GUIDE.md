# Motion guide: how to move robots in grSim

`zain/motion/` drives robots to a pose as fast as the limits allow. It avoids
other robots and can coordinate several of ours at once. Use it from any
scenario in a few lines.

## 1. Setup

- Python 3.10+
- `pip install numpy matplotlib pytest` (matplotlib only for plots, pytest only for tests)
- No protobuf code is needed.

Start grSim on the same machine. On macOS, run it headless (`grSim -H`).
Commands only ever go to `127.0.0.1`, so this code cannot reach a real robot.

## 2. Check it works (no grSim needed)

From the repo root:

```bash
python -m pytest zain/tests -q
```

```bash
python zain/six_robot_swap.py --offline
```

`--offline` uses a small built-in simulator instead of grSim. It is only for
checking that code runs, not for results.

## 3. Use it in your own scenario

```python
import sys
sys.path.insert(0, "zain")          # path to the zain/ folder (adjust from your file's location)

from motion import GrSimLink, Pose, Session, move_to, summarize

with Session(GrSimLink(), team="blue") as s:
    s.place({0: Pose(-3.0, 0.0)})               # teleport robot 0, wait until it is seen at rest
    log = move_to(s, 0, Pose(3.0, 1.0, 1.57))   # x, y in metres, heading in radians
    print(summarize(log)["robots"][0])          # time, final error, ...
```

To try it without grSim, swap `GrSimLink()` for `OfflineSim()`.

Field coordinates are grSim's: origin at the centre, metres, heading in radians.

## 4. What you can call

All moves take the session `s` first and return a log. Pass the log to `summarize(log)` to get the metrics.

| Call | What it does |
|---|---|
| `s.place({id: Pose}, theirs={id: Pose})` | Teleport robots. Robots not listed are removed. |
| `move_to(s, id, Pose(x, y, th))` | Drive to a pose, avoiding all other robots. Pass `avoid=False` for a straight move. |
| `rotate_to(s, id, th)` | Turn on the spot. |
| `hold_pose(s, id, Pose(...), seconds)` | Hold a pose actively. |
| `follow_waypoints(s, id, [Pose, ...])` | Pass waypoints without stopping and stop at the last one. Returns one log per leg. |
| `move_team(s, {id: Pose, ...})` | Move several robots at once without them hitting each other. |
| `drive_opponents("yellow", {id: (vx, vy)})` | Make opponents move at a constant velocity. Pass it as `on_cycle=` to `s.run(...)`. |

Using another grSim port:

```python
from motion import GrSimConfig, GrSimLink
link = GrSimLink(GrSimConfig.with_base_ports(vision_port=10020, control_port=10300))
```

## 5. Tuning

```python
from motion import ControlConfig, Limits
cfg = ControlConfig(limits=Limits(vmax=2.0, acc=2.5, brk=2.5))
move_to(s, 0, Pose(1, 1, 0), config=cfg)
```

| Setting | Default | Meaning |
|---|---|---|
| `Limits.vmax` | 3.0 m/s | top speed |
| `Limits.acc` / `brk` | 3.4 m/s² | speed-up / braking |
| `ControlConfig.kp_pos` | 4.0 | how hard it corrects position error |
| `ControlConfig.latency` | 0.03 s | delay compensated for |
| `Tolerance` | 2 cm, 2° | when a robot counts as arrived |

These defaults were tuned for grSim. They are not measurements of our real robots.

## 6. Ready-made scenarios

Run any of these with `-h` to see the options. Add `--offline` to run without grSim.

| Script | Shows |
|---|---|
| `move_to_point.py` | point-to-point move with a turn |
| `max_speed_run.py` | 8 m sprint vs the fastest possible time |
| `waypoint_course.py --course slalom\|square\|star` | waypoints at speed |
| `six_robot_swap.py` | six robots swap through the centre |
| `obstacle_avoidance.py --layout wall\|u_trap\|slalom\|crossing\|random\|all` | static and moving obstacles |

Results (CSV, JSON, plots) go to `zain/results/motion/<scenario>/<time>/`.

The obstacle layouts need grSim to show 11 robots per team, which is the Division B default.

## 7. Good to know

- It plans in Python. Blocked paths take about 10–50 ms to plan, while clear paths are near-instant.
- In grSim, robots stop about 1.3 cm from the target. That is within the 2 cm tolerance.
- Opponents are predicted as moving in a straight line.
- More detail (how it works, grSim results, limits) is in [motion/README.md](motion/README.md).
